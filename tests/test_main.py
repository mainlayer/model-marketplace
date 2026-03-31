"""Tests for the Model Marketplace API."""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from src.main import app


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["models"] >= 10  # seeded


# ---------------------------------------------------------------------------
# GET /models
# ---------------------------------------------------------------------------


def test_list_models_default(client):
    resp = client.get("/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] >= 10
    assert len(data["items"]) <= 20


def test_list_models_by_category(client):
    resp = client.get("/models", params={"category": "text"})
    assert resp.status_code == 200
    data = resp.json()
    assert all(m["category"] == "text" for m in data["items"])


def test_list_models_by_task_type(client):
    resp = client.get("/models", params={"task_type": "sentiment_analysis"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] >= 1


def test_list_models_search(client):
    resp = client.get("/models", params={"search": "sentiment"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] >= 1


# ---------------------------------------------------------------------------
# GET /models/{id}
# ---------------------------------------------------------------------------


def test_get_model_not_found(client):
    resp = client.get("/models/nonexistent-model")
    assert resp.status_code == 404


def test_get_model_seeded(client):
    # Get list first to find a valid ID
    resp = client.get("/models")
    first_id = resp.json()["items"][0]["id"]

    resp = client.get(f"/models/{first_id}")
    assert resp.status_code == 200
    assert resp.json()["id"] == first_id


# ---------------------------------------------------------------------------
# POST /models
# ---------------------------------------------------------------------------


@patch("src.main._register_model_resource", new_callable=AsyncMock, return_value="res_test_001")
def test_publish_model(mock_register, client):
    resp = client.post(
        "/models",
        headers={"x-mainlayer-key": "test-key", "x-publisher-id": "publisher-1"},
        json={
            "name": "Test Sentiment Model",
            "description": "A test model for sentiment analysis tasks",
            "task_type": "sentiment_analysis",
            "price_per_call": 0.001,
            "input_schema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            "output_schema": {
                "type": "object",
                "properties": {"label": {"type": "string"}},
            },
            "tags": ["test"],
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    assert "model_id" in data
    assert data["mainlayer_resource_id"] == "res_test_001"


def test_publish_model_requires_key(client):
    resp = client.post("/models", json={"name": "X"})
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# POST /models/{id}/infer
# ---------------------------------------------------------------------------


@patch("src.main._charge_inference", new_callable=AsyncMock, return_value="pay_inference_001")
def test_run_inference(mock_charge, client):
    # Get a real model ID from seed data
    first_id = client.get("/models").json()["items"][0]["id"]
    first_model = client.get(f"/models/{first_id}").json()

    # Build minimal valid input matching the model's required fields
    required_fields = first_model["input_schema"].get("required", [])
    input_data = {field: "test input text here" for field in required_fields}

    resp = client.post(
        f"/models/{first_id}/infer",
        headers={"x-caller-token": "test-token"},
        json={"input": input_data},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_id"] == first_id
    assert data["payment_id"] == "pay_inference_001"
    assert "output" in data
    assert data["charged_amount"] > 0


def test_infer_requires_caller_token(client):
    resp = client.post("/models/some-model/infer", json={"input": {}})
    assert resp.status_code == 422
