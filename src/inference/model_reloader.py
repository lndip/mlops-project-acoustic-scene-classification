# -*- coding: utf-8 -*-
""" """

__all__ = []
__author__ = "Diep Luong"


import threading
import time
import logging

from src.inference.model_loader import ModelLoader
from src.inference.inference_core import InferenceCore

logger = logging.getLogger(__name__)


class ModelReloader:
    def __init__(
        self,
        model_loader: ModelLoader,
        inference_core: InferenceCore,
        current_version: str = None,
        check_interval: int = 60,
    ):

        self._model_loader = model_loader
        self._inference_core = inference_core
        self._check_interval = check_interval

        self._current_version = current_version

    def start(self):
        logger.info("Starting model reloader thread")
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        logger.info("Reloader watch loop started")
        while True:
            try:
                logger.info(f"Checking for model updates...")

                model_info = self._model_loader.get_model_info()
                latest_version = model_info["model_version"]
                if self._current_version != latest_version:
                    logger.info(
                        f"New model version detected: {latest_version}. Reloading model..."
                    )
                    new_model = self._model_loader.load_with_fallback()
                    self._inference_core.update_model(new_model)
                    self._current_version = latest_version
                    logger.info(f"Model updated to version {latest_version}")
            except Exception as e:
                logger.error(f"Error checking for model updates: {e}")

            time.sleep(self._check_interval)


# EOF
