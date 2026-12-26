"""How dialectal does speech sound to the region Gaussians? (`common.data.dialect`, notebook 15 of maloney)

    # Does the dialect survive VAE and vocoder? Real held-out speakers, before and after:
    uv run gen-score-dialect --vae-ckpt logs/train_vae/vae_stt4sg/runs/stt4sg_v1/checkpoints/best.pt
    # Generated speech, one folder per dialect (gen-synthesize --dialect all --dialect none):
    uv run gen-score-dialect --wavs synth/

Embeds every clip with Whisper (the layer the Gaussians were fitted on) and prints the mean dialect vector per
region or folder, and how often the highest score is the intended region: for single clips and for the mean of
`--pool` clips, which is far more reliable (real held-out speakers: 0.51 for 1 clip, 0.76 for 10).

The same Gaussians supply the vectors a model is steered with. A high score therefore shows that the steering
works, not that a listener would recognise the dialect.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import rootutils
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.functional as AF

from common.data.audio_h5 import AudioH5
from common.data.dialect import DialectVectors
from common.data.filelist import parse_filelist
from common.lengths import pad_to_multiple
from common.training.utils import resolve_device

ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=False)  # also loads .env
DATA = Path(os.environ.get("STT4SG_DIR") or ROOT / "data/stt4sg-350_v2-1")
WHISPER_RATE = 16000


def to_whisper_rate(wav: torch.Tensor, rate: int) -> np.ndarray:
    """Resampled with a sharp filter: the scores react to the band near 8 kHz, which torchaudio's default blurs."""
    return AF.resample(wav, rate, WHISPER_RATE, lowpass_filter_width=64, rolloff=0.9475937167399596,
                       resampling_method="sinc_interp_kaiser", beta=14.769656459379492).numpy()


class WhisperEmbedder:
    """Mean over a clip's frames of one Whisper encoder layer, as in maloney's `embeddings/whisper.py`."""

    def __init__(self, model: str, layer: int, device):
        from transformers import WhisperFeatureExtractor, WhisperModel  # pylint: disable=import-outside-toplevel

        self.features = WhisperFeatureExtractor.from_pretrained(model)
        self.encoder = WhisperModel.from_pretrained(model, dtype=torch.float32).get_encoder()
        self.encoder.layers = self.encoder.layers[: layer + 1]  # later layers are not needed
        self.encoder = self.encoder.to(device).eval()
        self.layer, self.device = layer, device

    @torch.inference_mode()
    def __call__(self, wavs: list[np.ndarray]) -> np.ndarray:
        """16 kHz mono clips of at most 30 s -> `(N, D)`."""
        f = self.features(wavs, sampling_rate=WHISPER_RATE, return_tensors="pt", return_attention_mask=True)
        frames = ((f["attention_mask"].sum(1) + 1) // 2).to(self.device)
        hidden = self.encoder(f["input_features"].to(self.device), output_hidden_states=True).hidden_states[self.layer]
        mask = torch.arange(hidden.shape[1], device=self.device)[None] < frames[:, None]
        return ((hidden * mask[..., None]).sum(1) / frames[:, None]).float().cpu().numpy()


def report(title: str, vectors: np.ndarray, groups: list[str], target: list[int], regions: list[str], pool: int, seed: int = 0):
    """`groups`: what to average over (speaker or folder); `target`: intended region per clip, -1 for none."""
    target, groups = np.asarray(target), np.asarray(groups)
    rng = np.random.default_rng(seed)
    pooled, pooled_target = [], []
    for g in dict.fromkeys(groups.tolist()):
        rows = rng.permutation(np.flatnonzero(groups == g))
        for part in np.array_split(rows, max(1, len(rows) // pool)):
            pooled.append(vectors[part].mean(0))
            pooled_target.append(target[part[0]])
    pooled, pooled_target = np.stack(pooled), np.asarray(pooled_target)

    print(f"\n{title}: {len(vectors)} clips\n{'':16}" + "".join(f"{r[:10]:>11}" for r in regions) + f"{'clip acc':>11}{f'acc@{pool}':>9}")
    clip_acc, pool_acc = [], []
    for k in sorted(set(target.tolist())):
        rows, prows = target == k, pooled_target == k
        line = f"{regions[k] if k >= 0 else '(no target)':16}" + "".join(f"{v:11.1f}" for v in vectors[rows].mean(0))
        if k >= 0:
            clip_acc.append((vectors[rows].argmax(1) == k).mean())
            pool_acc.append((pooled[prows].argmax(1) == k).mean())
            line += f"{clip_acc[-1]:11.2f}{pool_acc[-1]:9.2f}"
        else:
            share = np.bincount(vectors[rows].argmax(1), minlength=len(regions)) / rows.sum()
            line += "\n" + f"{'  top region':16}" + "".join(f"{s:11.0%}" for s in share)
        print(line)
    if clip_acc:
        print(f"balanced accuracy: {np.mean(clip_acc):.3f} single clips, {np.mean(pool_acc):.3f} mean of ~{pool} (chance {1 / len(regions):.2f})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wavs", type=Path, help="folder of wavs, or of one subfolder per dialect (named like the region)")
    p.add_argument("--vae-ckpt", type=Path, help="score real held-out clips before and after this VAE and the vocoder")
    p.add_argument("--dialect-h5", type=Path, default=DATA / "dialect_vectors.h5")
    p.add_argument("--audio-h5", type=Path, default=DATA / "audio_24k.h5")
    p.add_argument("--filelist", type=Path, action="append", help="default: val.txt and test.txt of data/filelists/stt4sg")
    p.add_argument("--speaker-embedding", type=Path, default=ROOT / "data/stt4sg_speaker_embedding.pt", help="for the vocoder")
    p.add_argument("--limit", type=int, default=None, help="only the first N clips (of each folder)")
    p.add_argument("--pool", type=int, default=8, help="clips averaged for the pooled accuracy")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--csv", type=Path, help="also write every clip's vector")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    if (args.wavs is None) == (args.vae_ckpt is None):
        p.error("pass either --wavs or --vae-ckpt")
    device = resolve_device(args.device)
    dialect = DialectVectors(args.dialect_h5)
    embedder = WhisperEmbedder(dialect.whisper_model, dialect.layer, device)
    rows = []

    def score(items, load, name):
        out = []
        for start in range(0, len(items), args.batch_size):
            out.append(dialect.score(embedder([load(x) for x in items[start : start + args.batch_size]])))
            if start // args.batch_size % 10 == 0:
                print(f"  {name}: {start + len(out[-1])}/{len(items)}", flush=True)
        # The first batch once more: on Apple GPUs it was seen to come out wrong now and then, without any error.
        again = dialect.score(embedder([load(x) for x in items[: args.batch_size]]))
        if np.abs(again - out[0]).max() > 0.5:
            print(f"WARNING: {name}: the first batch gave other scores when repeated (up to {np.abs(again - out[0]).max():.1f}); "
                  "using the second result, rerun to be sure")
            out[0] = again
        out = np.concatenate(out)
        rows.extend([name, str(x), *np.round(v, 3)] for x, v in zip(items, out))
        return out

    if args.wavs is not None:
        def load_wav(path):
            wav, rate = sf.read(path, dtype="float32", always_2d=True)
            return to_whisper_rate(torch.from_numpy(wav.mean(1)), rate)

        folders = sorted(d for d in args.wavs.iterdir() if d.is_dir() and any(d.glob("*.wav"))) or [args.wavs]
        files = [(d, f) for d in folders for f in sorted(d.glob("*.wav"))[: args.limit]]
        if not files:
            p.error(f"no wavs in {args.wavs}")
        vectors = score([f for _, f in files], load_wav, "generated")
        named = {d: dialect.regions.index(d.name) if d.name in dialect.regions else -1 for d in folders}
        steered = np.array([named[d] >= 0 for d, _ in files])
        if steered.any():
            sel = [x for x, s in zip(files, steered) if s]
            report("folders named after a region", vectors[steered], [d.name for d, _ in sel], [named[d] for d, _ in sel],
                   dialect.regions, args.pool)
        for d in folders:
            if named[d] < 0:
                sel = np.array([x == d for x, _ in files])
                report(d.name, vectors[sel], [d.name] * sel.sum(), [-1] * sel.sum(), dialect.regions, args.pool)
    else:
        from common.audio.vocoder import VocBulwark  # pylint: disable=import-outside-toplevel
        from vae import load_pretrained  # pylint: disable=import-outside-toplevel

        lists = args.filelist or [ROOT / f"data/filelists/stt4sg/{s}.txt" for s in ("val", "test")]
        clips = [u for f in lists for u in parse_filelist(f)][: args.limit]
        audio = AudioH5(args.audio_h5)
        vae = load_pretrained(args.vae_ckpt, device)
        vocoder = VocBulwark.load(args.speaker_embedding, device=str(device))

        @torch.no_grad()
        def round_trip(path):
            mel = vae.normalize_mel(vae.mel(audio.read(path, vae.mel.sample_rate)))
            T = mel.shape[-1]
            x = F.pad(mel, (0, pad_to_multiple(T, vae.compression) - T))[None].to(device)
            mu, _ = vae.encode(x, torch.tensor([T], device=device))
            wav = vocoder(vae.denormalize_mel(vae.decode(mu)[..., :T]))[0]
            return to_whisper_rate(wav.cpu(), vocoder.sample_rate)

        paths = [u.path for u in clips]
        speakers, target = [str(u.speaker) for u in clips], [dialect.region_of(x) for x in paths]
        before = score(paths, lambda x: to_whisper_rate(audio.read(x), audio.sample_rate), "original")
        stored = [(i, dialect.stored(x)) for i, x in enumerate(paths) if dialect.held_out(x)]
        if stored:
            error = max(np.abs(before[i] - v).max() for i, v in stored)
            print(f"self-check: largest difference to the exported vectors of the same clips {error:.2f} (expected: below 0.5)")
            if error > 1:
                print("WARNING: the embeddings do not match the ones the Gaussians were fitted on; do not trust these scores")
        after = score(paths, round_trip, "vae_vocoder")
        report("original clips", before, speakers, target, dialect.regions, args.pool)
        report("after VAE and vocoder", after, speakers, target, dialect.regions, args.pool)
        r = np.corrcoef(before.ravel(), after.ravel())[0, 1]
        print(f"\ncorrelation of the vectors before and after: {r:.3f}; mean shift per region: "
              + ", ".join(f"{n} {v:+.1f}" for n, v in zip(dialect.regions, (after - before).mean(0))))

    if args.csv:
        with open(args.csv, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([["set", "clip", *dialect.regions], *rows])
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
