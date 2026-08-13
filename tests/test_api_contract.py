"""The HTTP contract, exercised without loading any model."""

from __future__ import annotations

import pytest

fastapi_testclient = pytest.importorskip("fastapi.testclient")


@pytest.fixture
def client(isolated_settings):
    from cognitive_action_model.api.app import create_app

    return fastapi_testclient.TestClient(create_app())


def test_health_reports_the_service_and_profile(client):
    payload = client.get("/api/v1/health").json()
    assert payload["service"] == "Cognitive Action Model"
    assert payload["embodiment"]
    assert "models" in payload


def test_openapi_lists_every_documented_route(client):
    paths = client.get("/api/v1/openapi.json").json()["paths"]
    for expected in (
        "/api/v1/health",
        "/api/v1/embodiments",
        "/api/v1/plans",
        "/api/v1/plans/{run_id}",
        "/api/v1/plans/{run_id}/events",
        "/api/v1/plans/{run_id}/artifacts",
        "/api/v1/models/warmup",
    ):
        assert expected in paths


def test_embodiments_lists_aihand(client):
    names = [e["name"] for e in client.get("/api/v1/embodiments").json()["embodiments"]]
    assert "aihand" in names
    profile = client.get("/api/v1/embodiments/aihand").json()
    assert profile["actors"] and profile["tools"]


def test_unknown_embodiment_is_a_404_with_a_code(client):
    response = client.get("/api/v1/embodiments/nosuchrobot")
    assert response.status_code == 404
    assert response.json()["code"] == "profile_not_found"


def test_empty_task_is_rejected_with_a_code(client):
    response = client.post("/api/v1/plans", json={"task": ""})
    assert response.status_code == 400
    assert response.json()["code"] == "invalid_request"


def test_missing_image_is_reported_clearly(client):
    response = client.post("/api/v1/plans", json={"task": "close the box"})
    assert response.status_code == 400
    assert response.json()["code"] == "image_source_error"


def test_unknown_run_is_a_404(client):
    response = client.get("/api/v1/plans/doesnotexist")
    assert response.status_code == 404
    assert response.json()["code"] == "run_not_found"
