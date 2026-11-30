"""
Tests for the /api/health and /api/model-info endpoints.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app, raise_server_exceptions=False)


class TestHealthCheck:
    """Tests for GET /api/health."""

    def test_health_check_returns_200(self) -> None:
        """Health endpoint must always return HTTP 200."""
        response = client.get("/api/health")
        assert response.status_code == 200

    def test_health_check_response_structure(self) -> None:
        """Response body must contain the expected keys with correct types."""
        response = client.get("/api/health")
        data = response.json()

        assert "status" in data
        assert "model_loaded" in data
        assert "database_available" in data
        assert "timestamp" in data

        assert data["status"] == "ok"
        assert isinstance(data["model_loaded"], bool)
        assert isinstance(data["database_available"], bool)
        assert isinstance(data["timestamp"], str)

    def test_health_check_timestamp_is_iso8601(self) -> None:
        """Timestamp field must be parseable as an ISO-8601 string."""
        from datetime import datetime

        response = client.get("/api/health")
        data = response.json()
        # Should not raise
        datetime.fromisoformat(data["timestamp"].replace("Z", "+00:00"))


class TestModelInfo:
    """Tests for GET /api/model-info."""

    def test_model_info_returns_200_or_503(self) -> None:
        """
        When the model is loaded the endpoint returns 200.
        When it is not loaded it must return 503 (not 500 or any other code).
        """
        response = client.get("/api/model-info")
        assert response.status_code in (200, 503), (
            f"Expected 200 or 503, got {response.status_code}"
        )

    def test_model_info_503_has_detail(self) -> None:
        """A 503 response must include a 'detail' key explaining the cause."""
        response = client.get("/api/model-info")
        if response.status_code == 503:
            data = response.json()
            assert "detail" in data

    def test_model_info_200_has_required_keys(self) -> None:
        """When model is loaded, response must include feature_names and model_loaded."""
        response = client.get("/api/model-info")
        if response.status_code == 200:
            data = response.json()
            assert "feature_names" in data
            assert "feature_count" in data
            assert data["model_loaded"] is True
