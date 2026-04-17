# -*- coding: utf-8 -*-
""" """

__all__ = []
__author__ = "Diep Luong"


from torch import Tensor
from torch.nn import Module, Linear, Identity

from logging import getLogger

logger = getLogger(__name__)


class MlpBlock(Module):
    def __init__(
        self,
        linear: Module,
        norm: Module,
        activation: Module,
        *args,
        dropout: Module = Identity(),
        **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)

        self._linear = linear
        self._norm = norm
        self._activation = activation
        self._dropout = dropout

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        out = self._dropout(x)
        out = self._linear(out)
        out = self._norm(out)
        out = self._activation(out)

        return out


# EOF
