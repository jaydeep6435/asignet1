"""Tests for system health and project information endpoints."""

from fastapi.testclient import TestClient


def test_health_endpoint_returns_200(client: TestClient) -> None:
    """GET /api/v1/health should respond with HTTP 200."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200


def test_health_endpoint_response_structure(client: TestClient) -> None:
    """GET /api/v1/health should return expected structured metadata."""
    response = client.get("/api/v1/health")
    payload = response.json()

    assert payload["status"] == "healthy"
    assert payload["application"] == "Zero-Day IDS"
    assert payload["version"] == "0.1.0"
    assert payload["environment"] == "development"
    assert payload["database"] == "connected"
    assert "timestamp" in payload


def test_info_endpoint_returns_valid_project_info(client: TestClient) -> None:
    """GET /api/v1/info should return project metadata and 10 architecture stages."""
    response = client.get("/api/v1/info")
    assert response.status_code == 200

    payload = response.json()
    assert payload["application"] == "Zero-Day IDS"
    assert (
        payload["project_title"]
        == "Self-Supervised Zero-Day Intrusion Detection for Unknown Cyber Attacks"
    )
    assert payload["milestone"] == "Milestone 1 — Project Foundation"
    assert payload["ml_engine_status"] == "not_implemented"
    assert len(payload["planned_architecture"]) == 10
    assert all(
        stage["status"] == "not_implemented"
        for stage in payload["planned_architecture"]
    )


def test_not_found_returns_structured_error(client: TestClient) -> None:
    """Unknown routes should return the centralized structured error response."""
    response = client.get("/api/v1/does-not-exist")
    assert response.status_code == 404
    payload = response.json()
    assert payload["error"] == "HTTP_ERROR"
    assert "message" in payload
