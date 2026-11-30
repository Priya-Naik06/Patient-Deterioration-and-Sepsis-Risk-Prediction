"""
Tests for the /api/predict and /api/predict/csv prediction endpoints.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_observation(
    offset_minutes: int = 0,
    heart_rate: float = 75.0,
    temperature: float = 37.0,
    respiratory_rate: float = 16.0,
    spo2: float = 98.0,
    systolic_bp: float = 120.0,
    diastolic_bp: float = 80.0,
    lactate: float = 1.2,
    wbc: float = 8.0,
    creatinine: float = 1.0,
    platelets: float = 250.0,
) -> Dict[str, Any]:
    ts = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc) + timedelta(minutes=offset_minutes)
    return {
        "timestamp": ts.isoformat(),
        "heart_rate": heart_rate,
        "temperature": temperature,
        "respiratory_rate": respiratory_rate,
        "spo2": spo2,
        "systolic_bp": systolic_bp,
        "diastolic_bp": diastolic_bp,
        "lactate": lactate,
        "wbc": wbc,
        "creatinine": creatinine,
        "platelets": platelets,
    }


def _make_valid_observations(n: int = 6) -> List[Dict[str, Any]]:
    return [_make_observation(offset_minutes=i * 30) for i in range(n)]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPredictJSON:
    """Tests for POST /api/predict (JSON body)."""

    def test_predict_valid_manual_returns_risk_score_in_range(self) -> None:
        """
        A valid request with 6 normal observations should return:
          - HTTP 200 (model loaded) or HTTP 503 (model not loaded)
          - If 200: risk_score ∈ [0, 1]
        """
        payload = {
            "patient_id": "TEST-001",
            "observations": _make_valid_observations(6),
        }
        response = client.post("/api/predict", json=payload)

        assert response.status_code in (200, 503), (
            f"Expected 200 or 503 (model may not be loaded in test env), "
            f"got {response.status_code}: {response.text}"
        )

        if response.status_code == 200:
            data = response.json()
            assert "risk_score" in data
            assert 0.0 <= data["risk_score"] <= 1.0, (
                f"risk_score out of range: {data['risk_score']}"
            )
            assert data["risk_category"] in ("LOW", "ELEVATED", "HIGH")
            assert "trends" in data
            assert "observation_data" in data
            assert "timestamp" in data

    def test_predict_valid_8_observations(self) -> None:
        """More than 6 observations should also be accepted."""
        payload = {
            "patient_id": "TEST-002",
            "observations": _make_valid_observations(8),
        }
        response = client.post("/api/predict", json=payload)
        assert response.status_code in (200, 503)

    def test_predict_insufficient_data_returns_422(self) -> None:
        """Fewer than 6 observations must be rejected with HTTP 422."""
        payload = {
            "patient_id": "TEST-003",
            "observations": _make_valid_observations(3),  # only 3 – below minimum
        }
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 422, (
            f"Expected 422 for insufficient observations, got {response.status_code}"
        )

    def test_predict_zero_observations_returns_422(self) -> None:
        """Empty observations list must be rejected with HTTP 422."""
        payload = {
            "patient_id": "TEST-004",
            "observations": [],
        }
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 422

    def test_predict_invalid_heart_rate_returns_422(self) -> None:
        """Heart rate of 5 bpm (below 20) must fail validation with 422."""
        obs = _make_valid_observations(6)
        obs[0]["heart_rate"] = 5  # below minimum (20)
        payload = {"patient_id": "TEST-005", "observations": obs}
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 422

    def test_predict_invalid_spo2_returns_422(self) -> None:
        """SpO2 of 110 % (above 100) must fail validation with 422."""
        obs = _make_valid_observations(6)
        obs[2]["spo2"] = 110  # above maximum (100)
        payload = {"patient_id": "TEST-006", "observations": obs}
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 422

    def test_predict_invalid_temperature_too_high_returns_422(self) -> None:
        """Temperature of 50 °C must fail validation with 422."""
        obs = _make_valid_observations(6)
        obs[1]["temperature"] = 50.0  # above maximum (45)
        payload = {"patient_id": "TEST-007", "observations": obs}
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 422

    def test_predict_invalid_values_multiple_fields_returns_422(self) -> None:
        """Multiple out-of-range values should still produce a 422."""
        obs = _make_valid_observations(6)
        for o in obs:
            o["heart_rate"] = 999    # way above 300
            o["lactate"] = -1.0      # below 0.1
        payload = {"patient_id": "TEST-008", "observations": obs}
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 422

    def test_predict_missing_patient_id_returns_422(self) -> None:
        """Missing patient_id must be rejected with 422."""
        payload = {"observations": _make_valid_observations(6)}
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 422

    def test_predict_response_contains_trends_for_all_vitals(self) -> None:
        """If the model is loaded, the trends dict must contain all 10 vital keys."""
        payload = {
            "patient_id": "TEST-009",
            "observations": _make_valid_observations(6),
        }
        response = client.post("/api/predict", json=payload)
        if response.status_code == 200:
            data = response.json()
            expected_trend_keys = {
                "Heart Rate", "Temperature", "Respiratory Rate", "SpO2",
                "Systolic BP", "Diastolic BP", "Lactate", "WBC",
                "Creatinine", "Platelets",
            }
            assert expected_trend_keys == set(data["trends"].keys()), (
                f"Unexpected trend keys: {set(data['trends'].keys())}"
            )
