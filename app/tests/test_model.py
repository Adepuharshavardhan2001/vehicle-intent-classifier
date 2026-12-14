import os
from pathlib import Path

import pytest

from app.model import Classifier

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "models/distilbert_finetuned")))
LABEL_FILE = Path(os.getenv("LABEL_PATH", str(BASE_DIR / "models/label_map.json")))

MODEL_AVAILABLE = MODEL_DIR.is_dir() and LABEL_FILE.is_file()

pytestmark = pytest.mark.skipif(
    not MODEL_AVAILABLE,
    reason="Trained model artifacts not present locally",
)


@pytest.fixture(scope="module")
def classifier():
    return Classifier(model_path=str(MODEL_DIR), label_path=str(LABEL_FILE))


def test_classifier_loads_and_is_ready(classifier):
    assert classifier.is_ready() is True
    assert len(classifier.labels) >= 5


def test_predict_single_command(classifier):
    intent, confidence = classifier.predict("navigate to the nearest hospital")
    assert intent in classifier.labels
    assert 0.0 <= confidence <= 1.0


def test_predict_empty_raises(classifier):
    with pytest.raises(ValueError):
        classifier.predict("   ")


def test_predict_batch(classifier):
    commands = [
        "navigate to the airport",
        "play some jazz music",
        "set temperature to 22 degrees",
    ]
    results = classifier.predict_batch(commands)
    assert len(results) == 3
    for intent, confidence in results:
        assert intent in classifier.labels
        assert 0.0 <= confidence <= 1.0


def test_model_predictions_above_random_baseline(classifier):
    samples = [
        "navigate to the nearest gas station",
        "play my workout playlist",
        "turn on the air conditioning",
        "call mom on speakerphone",
        "check tire pressure",
    ]
    min_expected_confidence = 5.0 / len(classifier.labels)
    for text in samples:
        intent, confidence = classifier.predict(text)
        assert intent in classifier.labels
        assert confidence > min_expected_confidence
