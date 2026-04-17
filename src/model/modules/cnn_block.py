# -*- coding: utf-8 -*-
""" """

__all__ = []
__author__ = "Diep Luong"


from torch import Tensor
from torch.nn import Module, Identity

from logging import getLogger

logger = getLogger(__name__)


class CnnBlock(Module):
    def __init__(
        self,
        cnn: Module,
        norm: Module,
        activation: Module,
        *args,
        dropout: Module = Identity(),
        use_residual: bool = True,
        **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)

        self._cnn = cnn
        self._norm = norm
        self._activation = activation
        self._dropout = dropout
        self._use_residual = use_residual

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        out = self._dropout(x)
        out = self._cnn(out)

        if self._use_residual and out.shape == x.shape:
            logger.debug("Using residual connection")
            out = out + x

        out = self._norm(out)
        out = self._activation(out)

        return out


# EOF
