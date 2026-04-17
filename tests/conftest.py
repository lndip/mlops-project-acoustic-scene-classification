import numpy as np
import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture(scope="session")
def flask_app():
    mock_loader = MagicMock()
    mock_loader.load_with_fallback.return_value = MagicMock()

    mock_core = MagicMock()
    mock_core.predict.return_value = {
        "predicted_scene": "airport",
        "confidence": 0.85,
        "input_audio": np.zeros((1, 22050)),
        "input_mel": np.zeros((1, 1, 22, 64)),
        "sr": 22050,
    }
    mock_core_class = MagicMock(return_value=mock_core)

    with (
        patch("src.app.app.initialize"),
        patch("src.app.app.compose", return_value=MagicMock()),
        patch("src.app.app.instantiate", side_effect=[mock_loader, mock_core_class]),
    ):
        from src.app.app import create_app

        app = create_app()
        app.config["TESTING"] = True
        yield app


@pytest.fixture
def client(flask_app):
    with flask_app.test_client() as c:
        yield c
