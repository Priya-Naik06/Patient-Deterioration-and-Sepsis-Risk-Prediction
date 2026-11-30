"""
Tests for the preprocessing pipeline (CSV validation and parsing).
"""
from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from app.services.preprocessing import (
    REQUIRED_CSV_COLUMNS,
    observations_to_dataframe,
    validate_and_parse_csv,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_csv_bytes(
    n_rows: int = 6,
    include_columns: list[str] | None = None,
    extra_columns: dict | None = None,
) -> bytes:
    """
    Build a minimal valid CSV as bytes.

    Parameters
    ----------
    n_rows : int
        Number of data rows.
    include_columns : list[str] | None
        Subset of REQUIRED_CSV_COLUMNS to include. Defaults to all.
    extra_columns : dict | None
        Additional columns to add (column_name → list of values).
    """
    base_time = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

    rows = []
    for i in range(n_rows):
        ts = base_time + timedelta(minutes=30 * i)
        row = {
            "timestamp": ts.isoformat(),
            "heart_rate": 72 + i,
            "temperature": 37.0,
            "respiratory_rate": 16,
            "spo2": 98,
            "systolic_bp": 120,
            "diastolic_bp": 80,
            "lactate": 1.2,
            "wbc": 8.0,
            "creatinine": 1.0,
            "platelets": 250,
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # Keep only the requested columns
    if include_columns is not None:
        df = df[[c for c in include_columns if c in df.columns]]

    # Add any extra columns
    if extra_columns:
        for col_name, values in extra_columns.items():
            df[col_name] = values

    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    return csv_buffer.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# validate_and_parse_csv tests
# ---------------------------------------------------------------------------

class TestValidateCSVValid:
    """Tests that valid CSVs pass validation successfully."""

    def test_valid_csv_returns_dataframe(self) -> None:
        """A 6-row valid CSV should return a DataFrame without raising."""
        csv_bytes = _make_csv_bytes(n_rows=6)
        df = validate_and_parse_csv(csv_bytes)
        assert isinstance(df, pd.DataFrame)

    def test_valid_csv_has_correct_row_count(self) -> None:
        """The returned DataFrame must have the same number of rows as the CSV."""
        csv_bytes = _make_csv_bytes(n_rows=8)
        df = validate_and_parse_csv(csv_bytes)
        assert len(df) == 8

    def test_valid_csv_timestamp_is_parsed(self) -> None:
        """'timestamp' column must be parsed to a datetime type."""
        csv_bytes = _make_csv_bytes(n_rows=6)
        df = validate_and_parse_csv(csv_bytes)
        assert pd.api.types.is_datetime64_any_dtype(df["timestamp"]), (
            f"Expected datetime dtype, got {df['timestamp'].dtype}"
        )

    def test_valid_csv_contains_all_required_columns(self) -> None:
        """All required columns must be present in the parsed DataFrame."""
        csv_bytes = _make_csv_bytes(n_rows=6)
        df = validate_and_parse_csv(csv_bytes)
        for col in REQUIRED_CSV_COLUMNS:
            assert col in df.columns, f"Missing column: {col}"

    def test_valid_csv_more_than_6_rows(self) -> None:
        """CSVs with more than 6 rows must also be accepted."""
        csv_bytes = _make_csv_bytes(n_rows=12)
        df = validate_and_parse_csv(csv_bytes)
        assert len(df) == 12

    def test_extra_columns_are_preserved(self) -> None:
        """Extra columns in the CSV must not cause a validation error."""
        csv_bytes = _make_csv_bytes(n_rows=6, extra_columns={"ward": ["ICU"] * 6})
        df = validate_and_parse_csv(csv_bytes)
        assert isinstance(df, pd.DataFrame)


class TestValidateCSVMissingColumns:
    """Tests that CSVs with missing required columns are rejected."""

    def test_missing_heart_rate_raises_value_error(self) -> None:
        """CSV without 'heart_rate' must raise ValueError."""
        cols = [c for c in REQUIRED_CSV_COLUMNS if c != "heart_rate"]
        csv_bytes = _make_csv_bytes(n_rows=6, include_columns=cols)
        with pytest.raises(ValueError, match="heart_rate"):
            validate_and_parse_csv(csv_bytes)

    def test_missing_timestamp_raises_value_error(self) -> None:
        """CSV without 'timestamp' must raise ValueError."""
        cols = [c for c in REQUIRED_CSV_COLUMNS if c != "timestamp"]
        csv_bytes = _make_csv_bytes(n_rows=6, include_columns=cols)
        with pytest.raises(ValueError):
            validate_and_parse_csv(csv_bytes)

    def test_missing_multiple_columns_raises_value_error(self) -> None:
        """CSV missing multiple required columns must raise ValueError."""
        cols = ["timestamp", "heart_rate"]  # only 2 of 11 required columns
        csv_bytes = _make_csv_bytes(n_rows=6, include_columns=cols)
        with pytest.raises(ValueError):
            validate_and_parse_csv(csv_bytes)

    def test_error_message_lists_missing_columns(self) -> None:
        """The ValueError message must name the missing column(s)."""
        cols = [c for c in REQUIRED_CSV_COLUMNS if c != "lactate"]
        csv_bytes = _make_csv_bytes(n_rows=6, include_columns=cols)
        with pytest.raises(ValueError, match="lactate"):
            validate_and_parse_csv(csv_bytes)


class TestValidateCSVInsufficientRows:
    """Tests that CSVs with fewer than 6 rows are rejected."""

    def test_5_rows_raises_value_error(self) -> None:
        """Exactly 5 rows (below minimum 6) must raise ValueError."""
        csv_bytes = _make_csv_bytes(n_rows=5)
        with pytest.raises(ValueError):
            validate_and_parse_csv(csv_bytes)

    def test_1_row_raises_value_error(self) -> None:
        """A single-row CSV must raise ValueError."""
        csv_bytes = _make_csv_bytes(n_rows=1)
        with pytest.raises(ValueError):
            validate_and_parse_csv(csv_bytes)

    def test_insufficient_rows_error_message_mentions_count(self) -> None:
        """The error message must mention the minimum required row count."""
        csv_bytes = _make_csv_bytes(n_rows=3)
        with pytest.raises(ValueError, match="6"):
            validate_and_parse_csv(csv_bytes)

    def test_empty_file_raises_value_error(self) -> None:
        """An empty file (zero bytes) must raise ValueError."""
        with pytest.raises(ValueError):
            validate_and_parse_csv(b"")

    def test_header_only_csv_raises_value_error(self) -> None:
        """A CSV with only a header row and no data rows must raise ValueError."""
        header_only = ",".join(REQUIRED_CSV_COLUMNS).encode("utf-8")
        with pytest.raises(ValueError):
            validate_and_parse_csv(header_only)


class TestObservationsToDataframe:
    """Tests for the observations_to_dataframe helper."""

    def test_returns_dataframe(self) -> None:
        """Should return a pd.DataFrame instance."""
        from app.schemas.patient import ObservationInput
        from datetime import datetime, timezone

        obs = [
            ObservationInput(
                timestamp=datetime(2024, 1, 1, i, 0, 0, tzinfo=timezone.utc),
                heart_rate=72,
                temperature=37.0,
                respiratory_rate=16,
                spo2=98,
                systolic_bp=120,
                diastolic_bp=80,
                lactate=1.2,
                wbc=8.0,
                creatinine=1.0,
                platelets=250,
            )
            for i in range(6)
        ]
        df = observations_to_dataframe("P001", obs)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 6
        assert "patient_id" in df.columns
        assert df["patient_id"].iloc[0] == "P001"
