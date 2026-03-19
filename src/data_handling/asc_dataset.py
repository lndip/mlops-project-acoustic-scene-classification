# -*- coding: utf-8 -*-
""" """
__all__ = []
__author__ = "Diep Luong"


from pathlib import Path
from typing import Union
from pandas import read_csv

from torch import Tensor
from torch.utils.data import Dataset
from torchaudio import load
from torchaudio.functional import resample


class ASCDataset(Dataset):
    def __init__(
        self,
        split: str,
        data_dir: Union[str, Path],
        *args,
        sr: int = 22050,
        metadata_file: str = "metadata.csv",
        **kwargs,
    ) -> None:

        super().__init__(*args, **kwargs)

        data_dir = Path(data_dir)
        self._data_dir = data_dir
        self._sr = sr

        metadata = read_csv(data_dir / metadata_file)
        self._split_metadata = metadata[metadata["split"] == split]

    def __len__(
        self,
    ) -> int:
        return len(self._split_metadata)

    def _load_audio(
        self,
        file_path: Path,
    ) -> Tensor:
        audio, sr = load(file_path)
        if sr != self._sr:
            audio = resample(audio, orig_freq=sr, new_freq=self._sr)

        return audio

    def __getitem__(
        self,
        idx: int,
    ) -> tuple[Tensor, int]:
        row = self._split_metadata.iloc[idx]
        file_path = self._data_dir / row["file_path"]
        label = row["label_id"]

        audio = self._load_audio(file_path)

        return audio, label


# EOF
