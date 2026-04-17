# -*- coding: utf-8 -*-
""" """

__all__ = []
__author__ = "Diep Luong"


from torchmetrics import MetricCollection

from omegaconf import DictConfig, OmegaConf


class MetricCollectionWrapper(MetricCollection):
    def __init__(
        self,
        metrics: DictConfig,
        *args,
        **kwargs,
    ) -> None:
        metrics = OmegaConf.to_container(metrics, resolve=True)
        super().__init__(metrics=metrics, *args, **kwargs)


# EOF
