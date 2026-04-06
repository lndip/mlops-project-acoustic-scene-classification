# -*- coding: utf-8 -*-
""" """
__all__ = []
__author__ = "Diep Luong"


from flask import Flask, request, jsonify
from pathlib import Path

from hydra import initialize, compose
from hydra.utils import instantiate

import logging

logging.basicConfig(level="INFO")


def create_app():
    app = Flask("Acoustic Scene Classification API")

    # Load model and inference core
    with initialize(config_path="../../settings", version_base=None):
        config = compose(config_name="inference_config")

    try:
        model = instantiate(config.inference.model_loader).get_model()
    except Exception as e:
        logging.info("Failed to load model from tracking server:", e)

        local_model_path = "best_model"
        if local_model_path.exists():
            logging.info(f"Loading model from local path: {local_model_path}")
            model = instantiate(
                config.inference.model_loader, model_uri=local_model_path
            ).get_model()
        else:
            raise FileNotFoundError("Model not found in tracking server or local path.")

    inference_core = instantiate(config.inference.core)(model=model)

    # api endpoint
    @app.route("/predict", methods=["POST"])
    def predict():
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]
        temp_path = Path("/tmp/uploaded_audio.wav")
        file.save(temp_path)

        try:
            probs, label = inference_core.predict(temp_path)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

        return jsonify(
            {
                "predicted_scene": label,
                "confidence": float(probs[0].max()),
            }
        )

    return app


app = create_app()

# EOF
