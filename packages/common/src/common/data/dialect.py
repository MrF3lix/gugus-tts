"""Continuous dialect vectors (`dialect_vectors.h5`, written by maloney's `scripts/export_dialect_vectors.py`).

A vector holds one centred score per dialect region: how well a voice fits that region's Gaussian over
Whisper embeddings, relative to the other regions. It is linear in the embedding, so the vector of several
clips is the mean of the clips' vectors, weighted by their length.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch import Tensor


class DialectVectors:
    def __init__(self, file: str | Path):
        file = Path(file)
        if not file.is_file():
            raise FileNotFoundError(f"dialect vectors not found: {file} (see 'Dialect steering' in README.md)")
        with h5py.File(file, "r") as f:
            self.regions = [str(r) for r in f.attrs["regions"]]
            self.n_clips = int(f.attrs["clips"])
            self.whisper_model, self.layer = str(f.attrs["whisper_model"]), int(f.attrs["layer"])
            self.speaker, self.frames, self.vector = f["speaker"][:], f["frames"][:].astype(np.float32), f["vector"][:]
            self.region_mean, self.region_cov = f["region_mean"][:], f["region_cov"][:]
            self.W, self.b = f["W"][:], f["b"][:]
            self.index = {p: i for i, p in enumerate(f["path"].asstr()[:])}
            regions, self.speaker_split = f["speaker_region"].asstr()[:], f["speaker_split"].asstr()[:]
        self.speaker_region = np.array([self.regions.index(r) for r in regions])
        self.clips = np.split(np.argsort(self.speaker, kind="stable"), np.cumsum(np.bincount(self.speaker))[:-1])

    def __contains__(self, path) -> bool:
        return str(path) in self.index

    def region_of(self, path) -> int:
        """Index of the clip's labelled region (for evaluation only)."""
        return int(self.speaker_region[self.speaker[self.index[str(path)]]])

    def held_out(self, path) -> bool:
        """Is the clip's speaker outside the training split? Only then is `stored(path) == score(embedding)`:
        a training speaker's vectors come from Gaussians fitted without that speaker."""
        return self.speaker_split[self.speaker[self.index[str(path)]]] != "train"

    def stored(self, path) -> np.ndarray:
        """`(R,)`: the vector of this single clip."""
        return self.vector[self.index[str(path)]]

    def from_other_clips(self, path, seed: int | None = None) -> Tensor:
        """`(R,)`: the vector of `n_clips` random other clips of the clip's speaker. `seed` fixes the choice."""
        i = self.index[str(path)]
        clips = self.clips[self.speaker[i]]
        generator = None if seed is None else torch.Generator().manual_seed(seed)
        # Clips are drawn with replacement: speakers have hundreds, so repeats are rare and harmless.
        pick = clips[torch.randint(len(clips), (self.n_clips + 1,), generator=generator).numpy()]
        pick = pick[pick != i][: self.n_clips]
        if len(pick) == 0:
            raise ValueError(f"no other clip of the speaker of {path}")
        w = self.frames[pick]
        return torch.from_numpy((self.vector[pick] * w[:, None]).sum(0) / w.sum())

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        """`(N, R)` vectors of Whisper embeddings `(N, D)`."""
        return embeddings @ self.W.T + self.b

    def prototypes(self) -> dict:
        """What steering needs, stored in the checkpoints: the regions' typical vectors and the spread around them."""
        return {"regions": self.regions, "mean": torch.from_numpy(self.region_mean), "cov": torch.from_numpy(self.region_cov)}


def parse_dialect(spec: str, prototypes: dict, generator: torch.Generator | None = None) -> Tensor:
    """`Bern`, a blend `Bern=0.7,Zürich=0.3` (typical vectors, weights as given), or the numbers themselves
    `0.1,-2.3,...` (one per region) -> `(R,)`. With `generator`, a named vector is drawn from the region's
    Gaussian instead of being its mean."""
    regions, mean = prototypes["regions"], prototypes["mean"]
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) == len(regions) and "=" not in spec:
        try:
            return torch.tensor([float(p) for p in parts])
        except ValueError:
            pass
    vector = torch.zeros(len(regions))
    for part in parts:
        name, _, weight = part.partition("=")
        match = [i for i, r in enumerate(regions) if r.casefold() == name.strip().casefold()]
        if not match:
            raise ValueError(f"unknown dialect {name!r}: use {', '.join(regions)}, a blend like "
                             f"{regions[1]}=0.7,{regions[-1]}=0.3, or {len(regions)} numbers")
        vector += (float(weight) if weight else 1.0) * mean[match[0]]
    if generator is not None:
        w, V = torch.linalg.eigh(prototypes["cov"].double())
        noise = torch.randn(len(regions), generator=generator, dtype=torch.float64)
        vector += ((V * w.clamp_min(0).sqrt()) @ noise).float()
    return vector
