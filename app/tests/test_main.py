import os

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_vehicle_logs.db")

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.main as main_module
from app.database import Base, get_db
from app.main import app

TEST_DATABASE_URL = "sqlite:///./test_vehicle_logs.db"
engine = create_engine(TEST_DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture(autouse=True)
def setup_database_and_model():
    Base.metadata.create_all(bind=engine)
    app.dependency_overrides[get_db] = override_get_db

    mock_classifier = MagicMock()
    mock_classifier.predict.return_value = ("navigate", 0.95)
    mock_classifier.is_ready.return_value = True
    main_module.classifier = mock_classifier

    yield

    app.dependency_overrides.clear()
    main_module.classifier = None
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def client():
    return TestClient(app)


def test_read_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "In-Vehicle Classifier is running!"}


def test_liveness(client):
    response = client.get("/live")
    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_readiness_healthy(client):
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_readiness_unhealthy_when_model_missing(client):
    main_module.classifier = None
    response = client.get("/ready")
    assert response.status_code == 503


def test_health_check_healthy(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "checks": {"database": "ok", "model": "ok"},
    }


def test_predict_success(client):
    response = client.post("/predict", json={"text": "navigate to the nearest hospital"})
    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "navigate"
    assert data["confidence"] == 0.95


def test_predict_rejects_blank_text(client):
    response = client.post("/predict", json={"text": "   "})
    assert response.status_code == 422


def test_predict_503_when_model_unloaded(client):
    main_module.classifier = None
    response = client.post("/predict", json={"text": "play music"})
    assert response.status_code == 503


def test_logs_endpoint_returns_saved_predictions(client):
    client.post("/predict", json={"text": "turn up the AC"})
    response = client.get("/logs?skip=0&limit=10")
    assert response.status_code == 200
    logs = response.json()
    assert len(logs) == 1
    assert logs[0]["command_text"] == "turn up the AC"
    assert logs[0]["predicted_intent"] == "navigate"
