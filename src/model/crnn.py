# -*- coding: utf-8 -*-
""" """

__all__ = []
__author__ = "Diep Luong"


from torch import Tensor
from torch.nn import Module, ModuleList

from .modules.cnn_block import CnnBlock
from .modules.mlp_block import MlpBlock

from logging import getLogger

logger = getLogger(__name__)


class CRNN(Module):
    def __init__(
        self,
        cnn_blocks: list[CnnBlock],
        rnn_layer: Module,
        pooling_layer: Module,
        mlp_blocks: list[MlpBlock],
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self._cnns = ModuleList(cnn_blocks)
        self._rnn = rnn_layer
        self._pooling = pooling_layer
        self._fcs = ModuleList(mlp_blocks)

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        for i, cnn in enumerate(self._cnns):
            logger.debug(f"CNN {i} input shape: {x.shape}")
            x = cnn(x)

        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)

        logger.debug(f"RNN input shape: {x.shape}")
        x, _ = self._rnn(x)

        logger.debug(f"Pooling input shape: {x.shape}")
        x = self._pooling(x)

        for i, fc in enumerate(self._fcs):
            logger.debug(f"MLP {i} input shape: {x.shape}")
            x = fc(x)

        return x


# EOF
