# -*- coding: utf-8 -*-
""" """
__all__ = []
__author__ = "Diep Luong"


import mlflow
import os
from logging import getLogger

logger = getLogger(__name__)

class ModelLoader:
    def __init__(
        self,
        mlflow_tracking_uri: str,
        model_uri: str,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", mlflow_tracking_uri))
        self._model = mlflow.pytorch.load_model(model_uri)
        logger.info(f"Loaded model from {model_uri}")

    def get_model(self):
        return self._model


# EOF
