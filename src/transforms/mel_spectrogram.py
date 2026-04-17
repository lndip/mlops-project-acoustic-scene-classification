# -*- coding: utf-8 -*-
""" """

__all__ = []
__author__ = "Diep Luong"

from typing import Optional, Union

from torch import Tensor
from torchaudio.transforms import MelScale
from torchaudio.functional import amplitude_to_DB

from .spectrogram import Spectrogram


class MelSpectrogram(Spectrogram):
    def __init__(
        self,
        n_mel: int,
        sr: int,
        *args,
        f_min: Optional[Union[int, float]] = None,
        f_max: Optional[Union[int, float]] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        f_min = 0.0 if f_min is None else f_min
        f_max = None if f_max is None else f_max

        self._mel_scale = MelScale(
            n_mels=n_mel,
            sample_rate=sr,
            f_min=f_min,
            f_max=f_max,
            n_stft=self._n_fft // 2 + 1,
        )

    def forward(
        self,
        x: Tensor,
    ) -> tuple[Tensor, ...]:
        magn, phase = super().forward(x)  # (b,1,t,f)

        mel = self._mel_scale(magn.movedim(-1, -2).pow(2))  # (b,1,mel,t)
        mel_db = amplitude_to_DB(
            mel,
            multiplier=10.0,
            amin=1e-10,
            db_multiplier=0.0,
        ).movedim(
            -1, -2
        )  # (b,1,t,mel)

        return magn, phase, mel_db


# EOF
