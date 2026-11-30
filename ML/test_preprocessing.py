# =============================================================================
# test_preprocessing.py
# AI-Based Early Warning System - Preprocessing Unit Tests
#
# ⚠️  SYNTHETIC DATA ONLY - FOR EDUCATIONAL/DEVELOPMENT USE ONLY ⚠️
# Run with: pytest ml/tests/test_preprocessing.py -v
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
    patient_level_split,
    ALL_FEATURES,
    SEQUENCE_LENGTH,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_df() -> pd.DataFrame:
    """
    Minimal synthetic DataFrame: 3 patients, 8 observations each.
    Enough rows to create at least one sequence per patient (seq_len=6).
    """
    rng = np.random.default_rng(0)
    records = []
    for pid in range(1, 4):
        label = 1 if pid == 3 else 0
        for hour in range(8):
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
    return df


@pytest.fixture
def engineered_df(sample_df) -> pd.DataFrame:
    return engineer_features(sample_df)


# ---------------------------------------------------------------------------
# test_feature_engineering
# ---------------------------------------------------------------------------

class TestFeatureEngineering:

    def test_map_column_exists(self, engineered_df):
        """MAP column must be present after feature engineering."""
        assert "map" in engineered_df.columns, "Column 'map' is missing."

    def test_map_formula(self, engineered_df):
        """MAP = diastolic_bp + (1/3)*(systolic_bp - diastolic_bp)."""
        expected = (
            engineered_df["diastolic_bp"]
            + (1 / 3) * (engineered_df["systolic_bp"] - engineered_df["diastolic_bp"])
        )
        np.testing.assert_allclose(
            engineered_df["map"].values,
            expected.values,
            rtol=1e-5,
            err_msg="MAP values do not match the formula.",
        )

    def test_change_columns_exist(self, engineered_df):
        """All 10 _change columns must be present."""
        change_cols = [
            "hr_change", "temp_change", "rr_change", "spo2_change",
            "sbp_change", "dbp_change", "lactate_change", "wbc_change",
            "creatinine_change", "platelet_change",
        ]
        for col in change_cols:
            assert col in engineered_df.columns, f"Change column '{col}' is missing."

    def test_first_observation_change_is_zero(self, engineered_df):
        """First observation per patient must have change = 0 (no prior row)."""
        first_rows = engineered_df.groupby("patient_id").first().reset_index()
        change_cols = [
            "hr_change", "temp_change", "rr_change", "spo2_change",
            "sbp_change", "dbp_change", "lactate_change", "wbc_change",
            "creatinine_change", "platelet_change",
        ]
        for col in change_cols:
            assert (first_rows[col] == 0.0).all(), (
                f"First-row change column '{col}' is not 0 for all patients."
            )

    def test_heart_rate_change_second_row(self, engineered_df):
        """hr_change at row 2 = heart_rate[row2] - heart_rate[row1] (per patient)."""
        for pid, group in engineered_df.groupby("patient_id"):
            group = group.reset_index(drop=True)
            if len(group) < 2:
                continue
            expected_change = group.loc[1, "heart_rate"] - group.loc[0, "heart_rate"]
            actual_change   = group.loc[1, "hr_change"]
            assert abs(actual_change - expected_change) < 1e-5, (
                f"Patient {pid}: hr_change mismatch at row 1. "
                f"Expected {expected_change:.4f}, got {actual_change:.4f}."
            )

    def test_all_feature_columns_present(self, engineered_df):
        """Every feature in ALL_FEATURES must exist in the DataFrame."""
        for feat in ALL_FEATURES:
            assert feat in engineered_df.columns, (
                f"Feature '{feat}' from ALL_FEATURES is absent after engineering."
            )

    def test_no_nan_after_engineering(self, sample_df):
        """No NaN values should remain in feature columns after engineering."""
        df = engineer_features(sample_df)
        nan_counts = df[ALL_FEATURES].isna().sum()
        assert nan_counts.sum() == 0, (
            f"NaN values found after feature engineering:\n{nan_counts[nan_counts > 0]}"
        )


# ---------------------------------------------------------------------------
# test_sequence_creation
# ---------------------------------------------------------------------------

class TestSequenceCreation:

    def test_sequence_shape_correct(self, engineered_df):
        """
        build_sequences must return X with shape (n_seq, SEQUENCE_LENGTH, n_features).
        """
        X, y = build_sequences(engineered_df, ALL_FEATURES, SEQUENCE_LENGTH)
        assert X.ndim == 3, f"Expected 3D array, got {X.ndim}D."
        assert X.shape[1] == SEQUENCE_LENGTH, (
            f"Expected sequence length {SEQUENCE_LENGTH}, got {X.shape[1]}."
        )
        assert X.shape[2] == len(ALL_FEATURES), (
            f"Expected {len(ALL_FEATURES)} features, got {X.shape[2]}."
        )

    def test_label_array_shape(self, engineered_df):
        """y must be 1-D with same number of elements as the first X dimension."""
        X, y = build_sequences(engineered_df, ALL_FEATURES, SEQUENCE_LENGTH)
        assert y.ndim == 1, f"Expected 1D label array, got {y.ndim}D."
        assert X.shape[0] == y.shape[0], (
            f"X has {X.shape[0]} samples but y has {y.shape[0]}."
        )

    def test_correct_number_of_sequences(self, engineered_df):
        """
        For each patient with N rows, expect max(0, N - SEQUENCE_LENGTH + 1) sequences.
        """
        expected_total = 0
        for _, group in engineered_df.groupby("patient_id"):
            n = len(group)
            expected_total += max(0, n - SEQUENCE_LENGTH + 1)

        X, y = build_sequences(engineered_df, ALL_FEATURES, SEQUENCE_LENGTH)
        assert X.shape[0] == expected_total, (
            f"Expected {expected_total} sequences, got {X.shape[0]}."
        )

    def test_label_matches_last_observation(self, engineered_df):
        """Label of each sequence must equal the label at the LAST position."""
        X, y = build_sequences(engineered_df, ALL_FEATURES, SEQUENCE_LENGTH)

        # Manually verify the first few sequences for patient 1
        pid = 1
        group = engineered_df[engineered_df["patient_id"] == pid].reset_index(drop=True)
        for i in range(min(3, len(group) - SEQUENCE_LENGTH + 1)):
            end_idx = i + SEQUENCE_LENGTH - 1
            expected_label = group.loc[end_idx, "label"]
            # Match this sequence in y (patient 1 comes first due to sort)
            assert y[i] == expected_label, (
                f"Sequence {i}: expected label {expected_label}, got {y[i]}."
            )


# ---------------------------------------------------------------------------
# test_no_data_leakage
# ---------------------------------------------------------------------------

class TestNoDataLeakage:

    @pytest.fixture
    def split_result(self, engineered_df):
        """Run patient-level split and return (train_df, val_df, test_df)."""
        return patient_level_split(engineered_df, seed=42)

    def test_no_patient_overlap_train_val(self, split_result):
        """No patient ID should appear in both train and val."""
        train_df, val_df, _ = split_result
        train_ids = set(train_df["patient_id"].unique())
        val_ids   = set(val_df["patient_id"].unique())
        overlap   = train_ids & val_ids
        assert len(overlap) == 0, (
            f"Data leakage! Patients in both train and val: {overlap}"
        )

    def test_no_patient_overlap_train_test(self, split_result):
        """No patient ID should appear in both train and test."""
        train_df, _, test_df = split_result
        train_ids = set(train_df["patient_id"].unique())
        test_ids  = set(test_df["patient_id"].unique())
        overlap   = train_ids & test_ids
        assert len(overlap) == 0, (
            f"Data leakage! Patients in both train and test: {overlap}"
        )

    def test_no_patient_overlap_val_test(self, split_result):
        """No patient ID should appear in both val and test."""
        _, val_df, test_df = split_result
        val_ids  = set(val_df["patient_id"].unique())
        test_ids = set(test_df["patient_id"].unique())
        overlap  = val_ids & test_ids
        assert len(overlap) == 0, (
            f"Data leakage! Patients in both val and test: {overlap}"
        )

    def test_all_patients_assigned(self, engineered_df, split_result):
        """Every patient must appear in exactly one split."""
        train_df, val_df, test_df = split_result
        all_original = set(engineered_df["patient_id"].unique())
        all_assigned = (
            set(train_df["patient_id"].unique())
            | set(val_df["patient_id"].unique())
            | set(test_df["patient_id"].unique())
        )
        assert all_original == all_assigned, (
            f"Some patients not assigned to any split: "
            f"{all_original - all_assigned}"
        )

    def test_split_reproducibility(self, engineered_df):
        """Running split twice with the same seed must give identical patient IDs."""
        train1, val1, test1 = patient_level_split(engineered_df, seed=42)
        train2, val2, test2 = patient_level_split(engineered_df, seed=42)

        np.testing.assert_array_equal(
            np.sort(train1["patient_id"].unique()),
            np.sort(train2["patient_id"].unique()),
            err_msg="Train split is not reproducible.",
        )
        np.testing.assert_array_equal(
            np.sort(val1["patient_id"].unique()),
            np.sort(val2["patient_id"].unique()),
            err_msg="Val split is not reproducible.",
        )
        np.testing.assert_array_equal(
            np.sort(test1["patient_id"].unique()),
            np.sort(test2["patient_id"].unique()),
            err_msg="Test split is not reproducible.",
        )
