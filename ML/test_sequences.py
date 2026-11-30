# =============================================================================
# test_sequences.py
# AI-Based Early Warning System - Sequence Integrity Tests
#
# ⚠️  SYNTHETIC DATA ONLY - FOR EDUCATIONAL/DEVELOPMENT USE ONLY ⚠️
# Run with: pytest ml/tests/test_sequences.py -v
# =============================================================================

import os
import sys
import pytest
import numpy as np
import pandas as pd

# Allow importing from scripts/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from preprocess_data import (
    engineer_features,
    build_sequences,
    ALL_FEATURES,
    SEQUENCE_LENGTH,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEQ_LEN    = SEQUENCE_LENGTH        # 6
N_FEATURES = len(ALL_FEATURES)      # 21


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_df(n_patients: int = 5, n_hours: int = 12, seed: int = 7) -> pd.DataFrame:
    """
    Build a reproducible synthetic DataFrame after feature engineering.
    All patients are stable (label=0) except the last, which is label=1.
    """
    rng = np.random.default_rng(seed)
    records = []
    for pid in range(1, n_patients + 1):
        label = 1 if pid == n_patients else 0
        for hour in range(n_hours):
            records.append({
                "patient_id":        pid,
                "timestamp":         pd.Timestamp("2024-01-01") + pd.Timedelta(hours=hour),
                "heart_rate":        rng.uniform(62, 98),
                "temperature":       rng.uniform(36.5, 37.5),
                "respiratory_rate":  rng.uniform(12, 20),
                "spo2":              rng.uniform(96, 100),
                "systolic_bp":       rng.uniform(110, 130),
                "diastolic_bp":      rng.uniform(70, 85),
                "lactate":           rng.uniform(0.5, 2.0),
                "wbc":               rng.uniform(4.0, 11.0),
                "creatinine":        rng.uniform(0.6, 1.2),
                "platelets":         rng.uniform(150, 400),
                "label":             label,
            })
    df = pd.DataFrame(records).sort_values(["patient_id", "timestamp"]).reset_index(drop=True)
    return engineer_features(df)


@pytest.fixture(scope="module")
def standard_df():
    """5 patients × 12 hours — standard fixture used by most tests."""
    return _make_df(n_patients=5, n_hours=12)


@pytest.fixture(scope="module")
def sequences(standard_df):
    """Pre-built (X, y) from the standard fixture."""
    return build_sequences(standard_df, ALL_FEATURES, SEQ_LEN)


# ---------------------------------------------------------------------------
# test_sequence_shape
# ---------------------------------------------------------------------------

class TestSequenceShape:

    def test_x_is_three_dimensional(self, sequences):
        """X must be a 3-D array."""
        X, _ = sequences
        assert X.ndim == 3, f"Expected 3D X, got shape {X.shape}"

    def test_x_sequence_length_axis(self, sequences):
        """Second axis of X must equal SEQUENCE_LENGTH (6)."""
        X, _ = sequences
        assert X.shape[1] == SEQ_LEN, (
            f"X.shape[1] = {X.shape[1]}, expected {SEQ_LEN}"
        )

    def test_x_feature_axis(self, sequences):
        """Third axis of X must equal N_FEATURES (21)."""
        X, _ = sequences
        assert X.shape[2] == N_FEATURES, (
            f"X.shape[2] = {X.shape[2]}, expected {N_FEATURES}"
        )

    def test_y_is_one_dimensional(self, sequences):
        """y must be a 1-D array."""
        _, y = sequences
        assert y.ndim == 1, f"Expected 1D y, got shape {y.shape}"

    def test_x_y_sample_count_match(self, sequences):
        """X and y must have the same number of samples."""
        X, y = sequences
        assert X.shape[0] == y.shape[0], (
            f"X has {X.shape[0]} samples, y has {y.shape[0]}"
        )

    def test_expected_total_sequences(self, standard_df, sequences):
        """
        With 5 patients × 12 hours and SEQ_LEN=6,
        each patient yields 12 - 6 + 1 = 7 sequences → total = 35.
        """
        X, _ = sequences
        n_patients = standard_df["patient_id"].nunique()
        n_hours    = standard_df.groupby("patient_id").size().iloc[0]
        expected   = n_patients * max(0, n_hours - SEQ_LEN + 1)
        assert X.shape[0] == expected, (
            f"Expected {expected} sequences, got {X.shape[0]}"
        )

    def test_dtype_float32(self, sequences):
        """X should have float32 dtype (memory-efficient for GPU training)."""
        X, _ = sequences
        assert X.dtype == np.float32, (
            f"Expected float32 dtype, got {X.dtype}"
        )

    def test_no_nan_in_sequences(self, sequences):
        """X must not contain NaN values."""
        X, _ = sequences
        assert not np.isnan(X).any(), "NaN values found in sequence array X."

    def test_no_inf_in_sequences(self, sequences):
        """X must not contain infinite values."""
        X, _ = sequences
        assert not np.isinf(X).any(), "Inf values found in sequence array X."

    def test_shape_with_few_hours(self):
        """
        When a patient has exactly SEQ_LEN observations,
        exactly 1 sequence should be produced for that patient.
        """
        df = _make_df(n_patients=2, n_hours=SEQ_LEN)
        X, y = build_sequences(df, ALL_FEATURES, SEQ_LEN)
        # 2 patients × 1 sequence each = 2 total
        assert X.shape == (2, SEQ_LEN, N_FEATURES), (
            f"Expected shape (2, {SEQ_LEN}, {N_FEATURES}), got {X.shape}"
        )

    def test_no_sequences_when_too_few_rows(self):
        """
        A patient with fewer than SEQ_LEN observations should contribute
        no sequences.
        """
        df = _make_df(n_patients=1, n_hours=SEQ_LEN - 1)
        X, y = build_sequences(df, ALL_FEATURES, SEQ_LEN)
        assert X.shape[0] == 0, (
            f"Expected 0 sequences for patient with {SEQ_LEN - 1} rows, "
            f"got {X.shape[0]}"
        )


# ---------------------------------------------------------------------------
# test_label_alignment
# ---------------------------------------------------------------------------

class TestLabelAlignment:

    def test_label_equals_last_observation_in_window(self, standard_df):
        """
        For every sequence, y[i] must equal the label of the last row
        in that sliding window.
        """
        X, y = build_sequences(standard_df, ALL_FEATURES, SEQ_LEN)

        seq_idx = 0
        for pid, group in standard_df.groupby("patient_id"):
            group = group.reset_index(drop=True)
            n_rows = len(group)
            for start in range(n_rows - SEQ_LEN + 1):
                end = start + SEQ_LEN - 1          # index of last row in window
                expected_label = int(group.loc[end, "label"])
                actual_label   = int(y[seq_idx])
                assert actual_label == expected_label, (
                    f"Patient {pid}, sequence starting at row {start}: "
                    f"expected label {expected_label}, got {actual_label}."
                )
                seq_idx += 1

    def test_labels_are_binary(self, sequences):
        """y must only contain 0 or 1."""
        _, y = sequences
        unique_labels = set(np.unique(y).tolist())
        assert unique_labels.issubset({0, 1}), (
            f"Non-binary labels found: {unique_labels}"
        )

    def test_stable_patient_sequences_label_zero(self):
        """All sequences from a purely stable patient must have label 0."""
        df = _make_df(n_patients=1, n_hours=12, seed=99)
        # Force label = 0 for the only patient
        df["label"] = 0
        _, y = build_sequences(df, ALL_FEATURES, SEQ_LEN)
        assert (y == 0).all(), (
            "Stable-patient sequences contain label=1."
        )

    def test_deteriorating_patient_sequences_label_one(self):
        """All sequences from a purely deteriorating patient must have label 1."""
        df = _make_df(n_patients=1, n_hours=12, seed=99)
        df["label"] = 1
        _, y = build_sequences(df, ALL_FEATURES, SEQ_LEN)
        assert (y == 1).all(), (
            "Deteriorating-patient sequences contain label=0."
        )

    def test_feature_values_match_original_rows(self, standard_df):
        """
        The feature values in X[i, :, :] must match the corresponding rows
        in the original DataFrame for the first patient's first sequence.
        """
        X, _ = build_sequences(standard_df, ALL_FEATURES, SEQ_LEN)

        # Get the first patient's group
        first_pid = standard_df["patient_id"].iloc[0]
        group = standard_df[standard_df["patient_id"] == first_pid].reset_index(drop=True)

        expected_window = group.loc[0:SEQ_LEN - 1, ALL_FEATURES].values.astype(np.float32)

        np.testing.assert_allclose(
            X[0],
            expected_window,
            rtol=1e-5,
            err_msg="Feature values in first sequence do not match the original DataFrame rows.",
        )
