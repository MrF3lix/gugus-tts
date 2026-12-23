"""Cache of VAE latents for downstream generative models.

One `.npy` per utterance holding `(2, C, L)` = posterior mean and log-variance, both in the
*normalised* latent space (`encode(..., normalize=True)`), plus `meta.json` with the VAE
identity, latent and mel statistics, and every utterance's mel frame count.

The directory is keyed by VAE run, checkpoint and step (`<run>_<ckpt>_step<k>`), so latents of
a retrained or resumed VAE are never mixed with older ones.

Corpora read from a packed audio file (`audio_h5`) get one HDF5 file per filelist in that
directory instead (`ensure_packed_latents` / `PackedLatents`): hundreds of thousands of `.npy`
files are slow on a cluster file system, and their names would not be unique.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.data.mel_dataset import MelDataset
from common.lengths import pad_to_multiple
from vae.pretrained import PretrainedVAE

log = logging.getLogger(__name__)


def cache_key(vae: PretrainedVAE) -> str:
    path = vae.ckpt_path
    run = path.parent.parent.name if path.parent.name == "checkpoints" else path.parent.name
    return f"{run}_{path.stem}_step{vae.step}"


@torch.no_grad()
def ensure_latent_cache(vae: PretrainedVAE, filelists: list[str | Path], cache_root: str | Path,
                        mel_cache_dir: str | Path | None = None, root: str | Path | None = None) -> tuple[Path, dict]:
    """Encode every utterance of `filelists` that is not cached yet; returns `(dir, meta)`.

    `mel_cache_dir` is the VAE stage's mel cache (shared, so mels are extracted only once)."""
    out_dir = Path(cache_root) / cache_key(vae)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    lengths = meta.get("lengths", {})

    todo = []
    for filelist in filelists:
        ds = MelDataset(filelist, vae.mel, vae.mel_stats, None, 1, mel_cache_dir, root)
        todo += [(ds, i) for i, u in enumerate(ds.items)
                 if u.path.stem not in lengths or not (out_dir / f"{u.path.stem}.npy").is_file()]
    if todo:
        log.info("Encoding %d utterances with %s -> %s", len(todo), vae.ckpt_path, out_dir)
        r = vae.compression
        for ds, i in todo:
            stem = ds.items[i].path.stem
            mel = ds.normalize(ds.raw_mel(i))
            T = mel.shape[-1]
            x = F.pad(mel, (0, pad_to_multiple(T, r) - T))[None].to(vae.device)
            mu, logvar = vae.encode(x, torch.tensor([T], device=vae.device))
            L = -(-T // r)
            lat = torch.stack([mu[0, :, :L], logvar[0, :, :L]]).cpu().numpy().astype(np.float32)
            np.save(out_dir / f"{stem}.npy", lat)
            lengths[stem] = T

    meta = {
        "vae_ckpt": str(vae.ckpt_path.resolve()),
        "vae_step": vae.step,
        "latent_dim": vae.latent_dim,
        "compression": vae.compression,
        "mel_stats": vae.mel_stats,
        "z_mean": vae.model.z_mean.flatten().tolist(),
        "z_std": vae.model.z_std.flatten().tolist(),
        "lengths": lengths,
    }
    meta_path.write_text(json.dumps(meta, indent=1))
    return out_dir, meta


class PackedLatents:
    """Latents of one filelist, held in memory (float16, ~1 GB per 100 h) and addressed by path."""

    def __init__(self, file: str | Path):
        with h5py.File(file, "r") as f:
            self.latents = f["latents"][:]  # (total frames, 2, C)
            self.offset, self.length = f["offset"][:], f["length"][:]
            self.index = {p: i for i, p in enumerate(f["path"].asstr()[:])}

    def frames(self, path) -> int:
        return int(self.length[self.index[str(path)]])

    def load(self, path) -> np.ndarray:
        """`(2, C, L)` float32: normalised posterior mean and log-variance."""
        i = self.index[str(path)]
        start = int(self.offset[i])
        return np.ascontiguousarray(self.latents[start : start + int(self.length[i])].transpose(1, 2, 0)).astype(np.float32)


def _is_complete(file: Path, paths: list[str], audio_name: str) -> bool:
    if not file.is_file():
        return False
    with h5py.File(file, "r") as f:
        return f.attrs["audio_h5"] == audio_name and set(paths) <= set(f["path"].asstr()[:])


@torch.no_grad()
def ensure_packed_latents(vae: PretrainedVAE, filelist: str | Path, cache_root: str | Path, audio_h5: str | Path,
                          num_workers: int = 0) -> Path:
    """Encode a filelist of packed clips into `<cache_root>/<vae>/<corpus>_<split>.h5`; returns the file.

    Rebuilt when it lacks clips of the filelist or came from another audio file. Written to a
    temporary name first, so an interrupted job leaves no half-filled cache behind."""
    filelist, audio_h5 = Path(filelist), Path(audio_h5)
    out = Path(cache_root) / cache_key(vae) / f"{filelist.parent.name}_{filelist.stem}.h5"
    ds = MelDataset(filelist, vae.mel, vae.mel_stats, audio_h5=audio_h5)
    if _is_complete(out, [str(u.path) for u in ds.items], audio_h5.name):
        return out

    out.parent.mkdir(parents=True, exist_ok=True)
    log.info("Encoding %d utterances with %s -> %s", len(ds), vae.ckpt_path, out)
    r, start = vae.compression, time.time()
    paths, latents = [], []
    # One utterance at a time: the encoder is not invariant to padding, and mels are the bottleneck.
    for n, item in enumerate(DataLoader(ds, batch_size=None, num_workers=num_workers), 1):
        T = item["length"]
        x = F.pad(item["mel"], (0, pad_to_multiple(T, r) - T))[None].to(vae.device)
        mu, logvar = vae.encode(x, torch.tensor([T], device=vae.device))
        L = -(-T // r)
        latents.append(torch.stack([mu[0, :, :L], logvar[0, :, :L]]).permute(2, 0, 1).cpu().numpy().astype(np.float16))
        paths.append(item["path"])
        if n % 10000 == 0:
            rate = n / (time.time() - start)
            log.info("%d/%d utterances, %.0f/s, eta %.0f min", n, len(ds), rate, (len(ds) - n) / rate / 60)

    # Written only now: processes started while the file is open would inherit its HDF5 lock.
    lengths = np.asarray([len(lat) for lat in latents], dtype=np.int64)
    offsets = np.cumsum(lengths) - lengths
    tmp = out.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as f:
        data = f.create_dataset("latents", (int(lengths.sum()), 2, vae.latent_dim), dtype="float16")
        for offset, lat in zip(offsets, latents):
            data[offset : offset + len(lat)] = lat
        f.create_dataset("path", data=paths, dtype=h5py.string_dtype())
        f.create_dataset("length", data=lengths)
        f.create_dataset("offset", data=offsets)
        f.attrs["audio_h5"] = audio_h5.name
        f.attrs["vae_ckpt"] = str(vae.ckpt_path.resolve())
    tmp.replace(out)
    return out
