# -*- coding: utf-8 -*-
""" """

__all__ = []
__author__ = "Diep Luong"


import mlflow
import os
from logging import getLogger
from pathlib import Path

logger = getLogger(__name__)


class ModelLoader:
    def __init__(
        self,
        mlflow_tracking_uri: str,
        model_uri: str = "models:/acoustic-scene-classifier@champion",
    ):
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", mlflow_tracking_uri))

        self.client = mlflow.tracking.MlflowClient()
        self.model_uri = model_uri

        self.model_name = self._extract_model_name(model_uri)
        self.model_alias = self._extract_model_alias(model_uri)

    def _extract_model_name(self, uri: str):
        return uri.split(":/")[1].split("@")[0]

    def _extract_model_alias(self, uri: str):
        parts = uri.split("@")
        return parts[1] if len(parts) > 1 else None

    def get_model_info(self):
        version = self.client.get_model_version_by_alias(
            name=self.model_name,
            alias=self.model_alias,
        )

        run = self.client.get_run(version.run_id)

        return {
            "model_name": self.model_name,
            "model_alias": self.model_alias,
            "model_version": version.version,
            "run_id": version.run_id,
            "experiment_id": run.info.experiment_id,
        }

    def load_remote(self):
        logger.info(f"Loading remote model: {self.model_uri}")
        return mlflow.pytorch.load_model(self.model_uri)

    def load_local(self):
        info = self.get_model_info()

        local_path = Path(
            "models",
            info["experiment_id"],
            info["run_id"],
            "artifacts",
            "model",
            "best_model",
        )

        if not local_path.exists():
            raise FileNotFoundError(f"Local fallback model not found: {local_path}")

        logger.info(f"Loading local fallback model: {local_path}")

        return mlflow.pytorch.load_model(str(local_path))

    def load_with_fallback(self):
        try:
            return self.load_remote()

        except Exception as e:
            logger.warning(f"Remote load failed, using local fallback: {e}")

            return self.load_local()


# EOF
