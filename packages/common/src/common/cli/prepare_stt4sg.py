"""Filelists and vocoder speaker embedding for multi-speaker training on STT4SG-350.

    uv run prepare-stt4sg                       # $STT4SG_DIR or data/stt4sg-350_v2-1
    uv run prepare-stt4sg --mel-stats 5000      # also print the mel mean/std for the VAE's data config

Reads the speaker-disjoint split `<data-dir>/splits/<split>/{train,valid,test}.tsv` and the packed
audio, and writes

    data/filelists/stt4sg/train.txt      every training clip, `path|speaker|text`
    data/filelists/stt4sg/{val,test}.txt `--clips-per-speaker` random clips of every held-out speaker
    data/filelists/stt4sg/speakers.csv   speaker id -> client_id, split, dialect region, canton, zip, ...
    data/stt4sg_speaker_embedding.pt     mean VocBulwark speaker embedding of the training speakers

`path` is the clip's key in the packed audio file. The model does not see the speaker ids or the
dialects; speakers.csv keeps them for a later conditional model. Existing outputs are kept unless
--force is given, so the submit scripts can call this every time.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from pathlib import Path

import rootutils
import torch

from common.data.audio_h5 import AudioH5

ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=False)  # also loads .env
SPEAKER_COLUMNS = ("dialect_region", "canton", "zipcode", "gender", "age")
SPLITS = {"train": "train", "valid": "val", "test": "test"}  # tsv name -> filelist name


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:  # sentences contain unescaped quotes
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def write_filelists(split_dir: Path, audio: AudioH5, out_dir: Path, clips_per_speaker: int, seed: int):
    splits = {name: read_tsv(split_dir / f"{name}.tsv") for name in SPLITS}
    speakers = {}  # client_id -> row of speakers.csv; ids are stable: sorted by split, then client_id
    for name, rows in splits.items():
        first = {}
        for row in rows:
            first.setdefault(row["client_id"], row)
        for client_id in sorted(first):
            if client_id in speakers:
                raise ValueError(f"speaker {client_id} is in {speakers[client_id]['split']} and {name}")
            speakers[client_id] = {"speaker": len(speakers), "client_id": client_id, "split": name,
                                   **{c: first[client_id][c].removesuffix(".0") for c in SPEAKER_COLUMNS}}

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        kept = [r for r in rows if r["path"] in audio and r["sentence"].strip()]
        if len(kept) < 0.99 * len(rows):
            raise ValueError(f"{len(rows) - len(kept)} of {len(rows)} {name} clips are missing from {audio.file}")
        random.Random(seed).shuffle(kept)  # held-out lists mix speakers, so logged samples differ in voice
        if name != "train":
            count, subset = {}, []
            for r in kept:
                count[r["client_id"]] = count.get(r["client_id"], 0) + 1
                if count[r["client_id"]] <= clips_per_speaker:
                    subset.append(r)
            kept = subset
        lines = [f"{r['path']}|{speakers[r['client_id']]['speaker']}|{' '.join(r['sentence'].split())}\n" for r in kept]
        tmp = out_dir / f"{SPLITS[name]}.txt.tmp"
        tmp.write_text("".join(lines), encoding="utf-8")
        tmp.replace(out_dir / f"{SPLITS[name]}.txt")
        hours = sum(audio.duration(r["path"]) for r in kept) / 3600
        print(f"{SPLITS[name]}.txt: {len(kept)} of {len(rows)} clips, {len({r['client_id'] for r in kept})} speakers, {hours:.1f} h")
    with open(out_dir / "speakers.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["speaker", "client_id", "split", *SPEAKER_COLUMNS])
        writer.writeheader()
        writer.writerows(speakers.values())


def clips_by_speaker(filelist: Path) -> dict[int, list[str]]:
    from common.data.filelist import parse_filelist  # pylint: disable=import-outside-toplevel

    clips = {}
    for u in parse_filelist(filelist):
        clips.setdefault(u.speaker, []).append(str(u.path))
    return clips


@torch.no_grad()
def mean_speaker_embedding(filelist: Path, audio: AudioH5, n_clips: int = 4) -> torch.Tensor:
    """Mean over speakers of the embedding of `n_clips` joined clips each. The vocoder needs one, and
    an unconditional model does not know which voice it is generating."""
    from common.audio.vocoder import load_speaker_encoder  # pylint: disable=import-outside-toplevel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = load_speaker_encoder(device)
    rate = encoder.config.raw_sample_rate
    embeddings = [encoder.embed(torch.cat([audio.read(p, rate) for p in paths[:n_clips]])[None].to(device))[0].cpu()
                  for paths in clips_by_speaker(filelist).values()]
    return torch.stack(embeddings).mean(0)


def mel_stats(filelist: Path, audio: AudioH5, n: int) -> tuple[float, float]:
    from common.audio.mel import WhisperMel  # pylint: disable=import-outside-toplevel
    from common.data.filelist import parse_filelist  # pylint: disable=import-outside-toplevel

    mel = WhisperMel()
    total, total_sq, count = 0.0, 0.0, 0
    for u in parse_filelist(filelist)[:n]:  # already shuffled
        m = mel(audio.read(u.path, mel.sample_rate)).double()
        total, total_sq, count = total + float(m.sum()), total_sq + float(m.square().sum()), count + m.numel()
    mean = total / count
    return mean, (total_sq / count - mean**2) ** 0.5


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("STT4SG_DIR") or ROOT / "data/stt4sg-350_v2-1"))
    p.add_argument("--audio-h5", type=Path, default=None, help="default: <data-dir>/audio_24k.h5")
    p.add_argument("--split", default="speakers_v2")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data/filelists/stt4sg")
    p.add_argument("--speaker-embedding", type=Path, default=ROOT / "data/stt4sg_speaker_embedding.pt")
    p.add_argument("--clips-per-speaker", type=int, default=8, help="clips per held-out speaker in val.txt / test.txt")
    p.add_argument("--mel-stats", type=int, default=0, metavar="N", help="print mel mean/std over N training clips")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true", help="overwrite existing outputs")
    args = p.parse_args()

    audio = AudioH5(args.audio_h5 or args.data_dir / "audio_24k.h5")
    if audio.sample_rate < 24000:
        print(f"WARNING: {audio.file} is {audio.sample_rate} Hz: the mels' upper bands will be empty and the "
              "generated speech will sound band-limited; pack the clips at 24 kHz (see README.md)")
    if args.force or not (args.out_dir / "speakers.csv").is_file():  # written last
        write_filelists(args.data_dir / "splits" / args.split, audio, args.out_dir, args.clips_per_speaker, args.seed)
    else:
        print(f"keeping {args.out_dir}")
    if args.force or not args.speaker_embedding.is_file():
        torch.save(mean_speaker_embedding(args.out_dir / "train.txt", audio), args.speaker_embedding)
        print(f"wrote {args.speaker_embedding}")
    if args.mel_stats:
        mean, std = mel_stats(args.out_dir / "train.txt", audio, args.mel_stats)
        print(f"mel_stats over {args.mel_stats} clips:\n  mean: {mean}\n  std: {std}")


if __name__ == "__main__":
    main()
