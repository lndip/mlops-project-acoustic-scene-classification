# -*- coding: utf-8 -*-
""" """
__all__ = []
__author__ = "Diep Luong"

from typing import Optional, Union, Callable

from torch import Tensor, hann_window, stft
from torch.nn import Module


class Spectrogram(Module):
    def __init__(
        self,
        n_fft: int,
        hop_length: int,
        *args,
        win_length: int = None,
        win_func: Callable[..., Tensor] = hann_window,
        **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)

        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = n_fft if win_length is None else win_length

        self.register_buffer("window", win_func(self.win_length))

    def forward(
        self,
        x: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if x.dim() > 2:
            x = x.squeeze(1)  # (b,1,t) -> (b,t)

        spec = stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
        )  # (b,f,t)

        magn = spec.abs().movedim(-1, -2).unsqueeze(1)  # (b,f,t) -> (b,1,t,f)
        phase = spec.angle().movedim(-1, -2).unsqueeze(1)

        return magn, phase


# EOF
