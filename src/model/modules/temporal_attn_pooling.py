# -*- coding: utf-8 -*-
""" """

__all__ = []
__author__ = "Diep Luong"


from torch import Tensor
from torch.nn import Module, Linear

from logging import getLogger

logger = getLogger(__name__)


class TemporalAttnPooling(Module):
    def __init__(
        self,
        feature_dim: int,
        *args,
        **kwargs,
    ) -> None:

        super().__init__(*args, **kwargs)

        self._attn = Linear(feature_dim, 1)  # (b,t,f) -> (b,t,1)

    def forward(self, x: Tensor) -> Tensor:
        attn_weights = self._attn(x).softmax(dim=1)  # (b,t,1)

        logger.debug(f"Attn weights shape: {attn_weights.shape}")
        logger.debug(f"Sum of attn weights: {attn_weights.sum(dim=1)}")

        pooled = (x * attn_weights).sum(dim=1)

        return pooled


# EOF
