# -*- coding: utf-8 -*-
""" """
__all__ = []
__author__ = "Diep Luong"


from flask import Flask, request, jsonify, Response
from pathlib import Path

from hydra import initialize, compose
from hydra.utils import instantiate

from prometheus_client import (
    Counter,
    Histogram,
    REGISTRY,
    generate_latest,
    CONTENT_TYPE_LATEST,
)
from prometheus_client.core import GaugeMetricFamily

import json
import time
import logging

logging.basicConfig(level="INFO")

REQUEST_COUNT = Counter(
    "inference_requests_total",
    "Total number of inference requests",
    ["status"],
)
REQUEST_LATENCY = Histogram(
    "inference_latency_seconds",
    "End-to-end inference request latency in seconds",
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
)

DRIFT_JSON_PATH = Path("monitoring/drift.json")


class DriftCollector:
    """
    Custom Prometheus collector that reads monitoring/drift.json on each
    scrape. The file is written by the drift monitoring pipeline (a separate
    scheduled process) so no drift computation happens inside the API.
    """

    def collect(self):
        drift_score = GaugeMetricFamily(
            "mel_drift_score",
            "Mean absolute z-score of production mel vs training reference distribution",
        )
        drift_detected = GaugeMetricFamily(
            "mel_drift_detected",
            "1 if mel drift is detected, 0 otherwise",
        )
        drift_window = GaugeMetricFamily(
            "mel_drift_window_size",
            "Number of prediction samples in the current drift window",
        )

        try:
            with open(DRIFT_JSON_PATH) as f:
                d = json.load(f)
            drift_score.add_metric([], d["drift_score"])
            drift_detected.add_metric([], int(d["drift_detected"]))
            drift_window.add_metric([], d["window_size"])
        except (FileNotFoundError, KeyError, json.JSONDecodeError):
            pass  # pipeline hasn't run yet — expose no drift metrics

        yield drift_score
        yield drift_detected
        yield drift_window

REGISTRY.register(DriftCollector())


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
        if Path(local_model_path).exists():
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
            REQUEST_COUNT.labels(status="error").inc()
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]
        temp_path = Path("/tmp/uploaded_audio.wav")
        file.save(temp_path)

        start = time.time()
        try:
            prediction = inference_core.predict(temp_path)
            inference_core.log_prediction(prediction)
            REQUEST_COUNT.labels(status="success").inc()
        except Exception as e:
            REQUEST_COUNT.labels(status="error").inc()
            return jsonify({"error": str(e)}), 500
        finally:
            REQUEST_LATENCY.observe(time.time() - start)

        return jsonify(
            {
                "predicted_scene": prediction["predicted_scene"],
                "confidence": prediction["confidence"],
            }
        )

    @app.route("/metrics")
    def metrics():
        return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

    @app.route("/health")
    def health():
        return jsonify({"status": "ok"})

    return app


app = create_app()

# EOF
