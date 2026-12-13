from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_page_renders():
    response = client.get("/")
    assert response.status_code == 200
    assert "Blood donation AutoML" in response.text
    assert "Score donor" in response.text


def test_prediction_returns_a_probability():
    response = client.post("/predict", data={
        "recency_months": 6, "frequency": 4,
        "monetary_cc": 1250, "time_months": 30,
    })
    assert response.status_code == 200
    assert "probability" in response.text
    assert "likely to donate" in response.text or "below threshold" in response.text


def test_invalid_input_is_rejected():
    response = client.post("/predict", data={"recency_months": "not-a-number"})
    assert response.status_code == 422
