"""Clips packed into one HDF5 file, for corpora with too many clips for one file each.

Layout (written by maloney's `scripts/pack_stt4sg_h5.py`): `audio` int16 (all clips back to back),
`path` / `offset` / `length` per clip, attribute `sample_rate`. A clip is addressed by its whole
`path` (`<client_id>/<hash>.<ext>`): the hash alone is not unique, since speakers share sentences.
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import Tensor


class AudioH5:
    def __init__(self, file: str | Path):
        self.file = Path(file)
        if not self.file.is_file():
            raise FileNotFoundError(f"packed audio not found: {self.file} (see 'Multi-speaker' in README.md)")
        with h5py.File(self.file, "r") as f:
            self.sample_rate = int(f.attrs["sample_rate"])
            paths = f["path"].asstr()[:]
            self.offset, self.length = f["offset"][:], f["length"][:]
        self.index = {p: i for i, p in enumerate(paths)}
        self._handle, self._pid = None, None

    def __getstate__(self):  # HDF5 handles cannot be sent to spawned dataloader workers
        return {**self.__dict__, "_handle": None, "_pid": None}

    def __contains__(self, path) -> bool:
        return str(path) in self.index

    def __len__(self) -> int:
        return len(self.index)

    def duration(self, path) -> float:
        return float(self.length[self.index[str(path)]]) / self.sample_rate

    def read(self, path, sample_rate: int | None = None) -> Tensor:
        """Mono float32 `(samples,)` in [-1, 1], resampled when `sample_rate` differs."""
        if self._pid != os.getpid():  # nor shared with forked ones
            self._handle, self._pid = h5py.File(self.file, "r"), os.getpid()
        i = self.index[str(path)]
        start = int(self.offset[i])
        wav = torch.from_numpy(self._handle["audio"][start : start + int(self.length[i])].astype(np.float32) / 32767)
        if sample_rate is not None and sample_rate != self.sample_rate:
            import torchaudio.functional as AF  # pylint: disable=import-outside-toplevel

            wav = AF.resample(wav, self.sample_rate, sample_rate)
        return wav
