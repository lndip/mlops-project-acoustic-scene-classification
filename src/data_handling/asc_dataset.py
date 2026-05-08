# -*- coding: utf-8 -*-
""" """

__all__ = []
__author__ = "Diep Luong"


from pathlib import Path
from typing import Optional, Union
from pandas import read_csv

from torch import Tensor
from torch.utils.data import Dataset
from torchaudio import load
from torchaudio.functional import resample

from logging import getLogger
logger = getLogger(__name__)


class ASCDataset(Dataset):
    def __init__(
        self,
        split: str,
        data_dir: Union[str, Path],
        *args,
        sr: int = 22050,
        metadata_path: Optional[Union[str, Path]] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self._data_dir = Path(data_dir)
        self._sr = sr

        csv_path = Path(metadata_path)
        metadata = read_csv(csv_path)
        self._split_metadata = metadata[metadata["split"] == split].reset_index(
            drop=True
        )

        logger.info(
            f"Loaded {len(self._split_metadata)} samples for split '{split}'"
        )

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
        file_path = self._data_dir / row["filename"]
        label = row["scene_id"]

        audio = self._load_audio(file_path)

        return audio, label


# EOF
