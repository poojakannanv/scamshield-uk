import pytest
from fastapi.testclient import TestClient

from api.index import MAX_LENGTH, app, risk_level

client = TestClient(app)

SCAM = "HMRC: You are due a tax refund of £320. Claim now at https://hmrc-claims.example"
GENUINE = "Running ten minutes late, save me a seat and order me a coffee"


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_terms"] > 1000


def test_scam_message_is_flagged():
    body = client.post("/api/classify", json={"text": SCAM}).json()
    assert body["is_scam"] is True
    assert body["risk_level"] == "high"
    assert 0.0 <= body["probability"] <= 1.0
    assert body["top_terms"], "a flagged message should explain itself"


def test_genuine_message_is_not_flagged():
    body = client.post("/api/classify", json={"text": GENUINE}).json()
    assert body["is_scam"] is False
    assert body["risk_level"] == "low"


def test_surrounding_whitespace_does_not_change_the_score():
    plain = client.post("/api/classify", json={"text": SCAM}).json()
    padded = client.post("/api/classify", json={"text": f"   {SCAM}\n\n"}).json()
    assert plain == padded


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_or_blank_text_is_rejected(text):
    assert client.post("/api/classify", json={"text": text}).status_code == 422


def test_missing_text_is_rejected():
    assert client.post("/api/classify", json={}).status_code == 422


def test_text_at_the_limit_is_accepted():
    assert client.post("/api/classify", json={"text": "a" * MAX_LENGTH}).status_code == 200


def test_text_over_the_limit_is_rejected():
    assert client.post("/api/classify", json={"text": "a" * (MAX_LENGTH + 1)}).status_code == 422


@pytest.mark.parametrize(
    ("probability", "expected"),
    [(0.0, "low"), (0.29, "low"), (0.3, "medium"), (0.69, "medium"), (0.7, "high"), (1.0, "high")],
)
def test_risk_level_boundaries(probability, expected):
    assert risk_level(probability) == expected
