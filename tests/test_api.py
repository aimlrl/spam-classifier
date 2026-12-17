from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint():

    with TestClient(app) as client:

        response = client.get("/health")

        assert response.status_code == 200

        assert response.json()["status"] == "healthy"


def test_readiness_endpoint():

    with TestClient(app) as client:

        response = client.get("/ready")

        assert response.status_code == 200

        assert response.json()["model_loaded"] is True


def test_single_prediction():

    with TestClient(app) as client:

        response = client.post(
            "/predict",
            json={
                "text": "Congratulations! You won a free prize."
            }
        )

        assert response.status_code == 200

        result = response.json()

        assert result["prediction"] in ["spam", "ham"]

        assert isinstance(result["is_spam"], bool)

        assert 0 <= result["spam_probability"] <= 1


def test_batch_prediction():

    with TestClient(app) as client:

        response = client.post(
            "/predict/batch",
            json={
                "texts": [
                    "You won a free lottery.",
                    "Please attend the meeting."
                ]
            }
        )

        assert response.status_code == 200

        result = response.json()

        assert result["total_records"] == 2

        assert len(result["predictions"]) == 2


def test_empty_text():

    with TestClient(app) as client:

        response = client.post(
            "/predict",
            json={
                "text": "   "
            }
        )

        assert response.status_code == 422
