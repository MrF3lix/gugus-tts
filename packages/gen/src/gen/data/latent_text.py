"""Paired (text, latent) data for the text-conditioned generative models.

Latents come from the VAE's latent cache (`vae.latents`), built on first use for every
utterance of both filelists. Whole utterances only, never crops: the text must match the audio.
Batches group utterances of similar length, so little compute is spent on padding.

With `audio_h5` (multi-speaker corpora) audio and latents live in packed HDF5 files, see
`vae.latents`. The filelists' speaker ids are not passed to the model.

With `dialect_h5` every item also gets a continuous dialect vector (`common.data.dialect`), computed from other
clips of the same speaker: never from the utterance itself, and from new random ones every epoch.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from common.data.dialect import DialectVectors
from common.data.filelist import parse_filelist
from common.training.utils import resolve_device
from vae import load_pretrained
from vae.latents import PackedLatents, ensure_latent_cache, ensure_packed_latents

log = logging.getLogger(__name__)


class LatentTextDataset(Dataset):
    """Returns `{"z": (C, L) normalised latent, "text": str, "path": str}`.

    With `sample_latent`, `z` is a posterior sample instead of the posterior mean (augmentation)."""

    def __init__(self, filelist, latent_dir: str | Path, root=None, sample_latent: bool = False,
                 packed: PackedLatents | None = None, dialect: DialectVectors | None = None, fixed_dialect: bool = False):
        self.items = parse_filelist(filelist, None if packed else root)
        self.latent_dir = Path(latent_dir)
        self.sample_latent = sample_latent
        self.packed = packed
        self.dialect, self.fixed_dialect = dialect, fixed_dialect  # fixed: the same clips at every validation
        if dialect is not None:
            missing = [str(u.path) for u in self.items if u.path not in dialect]
            if missing:
                raise ValueError(f"{len(missing)} clips of {filelist} have no dialect vector, e.g. {missing[:3]}")
        if packed is not None:
            self.lengths = [packed.frames(u.path) for u in self.items]
        else:
            self.lengths = [np.load(self.latent_dir / f"{u.path.stem}.npy", mmap_mode="r").shape[-1] for u in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        utt = self.items[index]
        lat = self.packed.load(utt.path) if self.packed is not None else np.load(self.latent_dir / f"{utt.path.stem}.npy")
        lat = torch.from_numpy(lat)
        mu, logvar = lat[0], lat[1]
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.sample_latent else mu
        item = {"z": z, "text": utt.text, "path": str(utt.path)}
        if self.dialect is not None:
            item["dialect"] = self.dialect.from_other_clips(utt.path, seed=index if self.fixed_dialect else None)
        return item


def collate_latents(batch: list[dict]) -> dict:
    """Zero-pad to the longest latent: `z (B, C, L)`, `z_lengths (B,)`, `texts`, `paths`, and `dialect (B, R)` if given."""
    z_lengths = torch.tensor([b["z"].shape[-1] for b in batch], dtype=torch.long)
    z = torch.zeros(len(batch), batch[0]["z"].shape[0], int(z_lengths.max()))
    for i, b in enumerate(batch):
        z[i, :, : z_lengths[i]] = b["z"]
    out = {"z": z, "z_lengths": z_lengths, "texts": [b["text"] for b in batch], "paths": [b["path"] for b in batch]}
    if "dialect" in batch[0]:
        out["dialect"] = torch.stack([b["dialect"] for b in batch])
    return out


class BucketBatchSampler(Sampler):
    """Shuffle, cut into pools of `pool_batches` batches, sort each pool by length, batch it,
    shuffle the batches. A new permutation every epoch.

    `max_frames` caps a batch's padded size (utterances x longest utterance, in latent frames):
    a batch above it is split into equal parts, so rare long utterances do not decide how much
    memory the usual batches may use."""

    def __init__(self, lengths: list[int], batch_size: int, pool_batches: int = 50, shuffle: bool = True,
                 drop_last: bool = True, seed: int = 0, max_frames: int | None = None):
        self.lengths, self.batch_size, self.pool = lengths, batch_size, pool_batches * batch_size
        self.shuffle, self.drop_last, self.seed, self.epoch = shuffle, drop_last, seed, 0
        self.max_frames = max_frames

    def _split(self, batch: list[int]) -> list[list[int]]:
        """`batch` (sorted by length) in as few equal parts as `max_frames` needs."""
        if self.max_frames is None:
            return [batch]
        fits = max(1, self.max_frames // self.lengths[batch[-1]])  # utterances of the longest length
        k = -(-len(batch) // fits)
        return [batch[len(batch) * i // k : len(batch) * (i + 1) // k] for i in range(k)]

    def _batches(self, epoch: int) -> list[list[int]]:
        rng = random.Random(self.seed + epoch)
        idx = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(idx)
        batches = []
        for start in range(0, len(idx), self.pool):
            pool = sorted(idx[start : start + self.pool], key=lambda i: self.lengths[i])
            batches += [pool[i : i + self.batch_size] for i in range(0, len(pool), self.batch_size)]
        if self.drop_last:
            batches = [b for b in batches if len(b) == self.batch_size]
        batches = [part for b in batches for part in self._split(b)]
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        batches = self._batches(self.epoch)
        self.epoch += 1
        return iter(batches)

    def __len__(self):
        """Batches in the coming epoch; with `max_frames` this varies slightly between epochs."""
        return len(self._batches(self.epoch))


class LatentTextDataModule:
    """Loads the VAE (frozen; also used by validation to decode samples), makes sure the latent
    cache is complete, and builds the loaders."""

    def __init__(self, name: str, train_filelist: str, valid_filelist: str, vae_ckpt: str, latent_cache_root: str,
                 batch_size: int, num_workers: int, pin_memory: bool, mel_cache_dir: str | None = None,
                 sample_latent: bool = False, pool_batches: int = 50, root: str | None = None, seed: int = 0,
                 device: str = "auto", audio_h5: str | None = None, max_frames: int | None = None,
                 dialect_h5: str | None = None):
        self.name, self.batch_size, self.num_workers, self.pin_memory = name, batch_size, num_workers, pin_memory
        self.pool_batches, self.seed, self.max_frames = pool_batches, seed, max_frames
        self.vae = load_pretrained(vae_ckpt, resolve_device(device))
        train_packed = valid_packed = None
        if audio_h5:
            train_file, valid_file = (ensure_packed_latents(self.vae, f, latent_cache_root, audio_h5, num_workers)
                                      for f in (train_filelist, valid_filelist))
            self.latent_dir = train_file.parent
            train_packed, valid_packed = PackedLatents(train_file), PackedLatents(valid_file)
        else:
            self.latent_dir, _ = ensure_latent_cache(
                self.vae, [train_filelist, valid_filelist], latent_cache_root, mel_cache_dir, root
            )
        log.info("Latents: %s", self.latent_dir)
        self.dialect = DialectVectors(dialect_h5) if dialect_h5 else None
        self.train_set = LatentTextDataset(train_filelist, self.latent_dir, root, sample_latent, train_packed, self.dialect)
        self.valid_set = LatentTextDataset(valid_filelist, self.latent_dir, root, False, valid_packed, self.dialect, True)

    @property
    def latent_dim(self) -> int:
        return self.vae.latent_dim

    def train_dataloader(self):
        sampler = BucketBatchSampler(self.train_set.lengths, self.batch_size, self.pool_batches, True, True, self.seed,
                                     self.max_frames)
        # Packed latents are already in memory; workers would only copy them.
        num_workers = 0 if self.train_set.packed is not None else self.num_workers
        return DataLoader(self.train_set, batch_sampler=sampler, num_workers=num_workers, pin_memory=self.pin_memory,
                          persistent_workers=num_workers > 0, collate_fn=collate_latents)

    def valid_dataloader(self):
        return DataLoader(self.valid_set, batch_size=self.batch_size, shuffle=False, num_workers=0,
                          pin_memory=self.pin_memory, collate_fn=collate_latents)
