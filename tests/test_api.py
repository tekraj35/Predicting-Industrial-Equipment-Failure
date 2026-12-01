"""Integration tests of the FastAPI endpoints."""
import pytest
from fastapi.testclient import TestClient

from pdm.api import app

client = TestClient(app)
GOOD = dict(type="L", air_temp=298.1, process_temp=308.6, rpm=1551, torque=42.8, tool_wear=0)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_predict_normal_reading():
    r = client.post("/predict", json=GOOD)
    body = r.json()
    assert r.status_code == 200
    assert 0 <= body["probability"] <= 1 and body["failure"] is False
    assert len(body["top_factors"]) == 5 and body["rules_met"] == []


def test_predict_power_failure():
    body = client.post("/predict", json={**GOOD, "rpm": 2800, "torque": 8, "type": "M"}).json()
    assert body["failure"] is True and body["risk"] == "high"
    assert body["rules_met"][0]["mode"] == "PWF"


def test_top_parameter():
    assert len(client.post("/predict?top=3", json=GOOD).json()["top_factors"]) == 3


@pytest.mark.parametrize("bad", [
    {**GOOD, "rpm": 9000},
    {**GOOD, "type": "Z"},
    {k: v for k, v in GOOD.items() if k != "torque"},
    {**GOOD, "torque": "high"},
])
def test_invalid_input_returns_422(bad):
    assert client.post("/predict", json=bad).status_code == 422


def test_batch_prediction():
    readings = [GOOD, {**GOOD, "rpm": 1300, "torque": 70, "tool_wear": 50}]
    body = client.post("/predict/batch", json={"readings": readings}).json()
    assert body["n"] == 2 and body["n_failures"] == 1
    assert [r["failure"] for r in body["results"]] == [False, True]


def test_empty_batch_is_rejected():
    assert client.post("/predict/batch", json={"readings": []}).status_code == 422
