# =============================================================================
# preprocess_data.py
# AI-Based Early Warning System - Data Preprocessing Pipeline
#
# ⚠️  SYNTHETIC DATA ONLY - FOR EDUCATIONAL/DEVELOPMENT USE ONLY ⚠️
# =============================================================================

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RAW_CSV     = r"c:\healthcare\ml\data\synthetic\synthetic_patients.csv"
PROCESSED   = r"c:\healthcare\ml\data\processed"
MODELS_DIR  = r"c:\healthcare\ml\models"

SEQUENCE_LENGTH = 6

# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------
BASE_VITALS = [
    "heart_rate", "temperature", "respiratory_rate", "spo2",
    "systolic_bp", "diastolic_bp", "lactate", "wbc",
    "creatinine", "platelets",
]

CHANGE_COLS = [
    "hr_change", "temp_change", "rr_change", "spo2_change",
    "sbp_change", "dbp_change", "lactate_change", "wbc_change",
    "creatinine_change", "platelet_change",
]

ALL_FEATURES = BASE_VITALS + ["map"] + CHANGE_COLS


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features to the DataFrame (must already be sorted by
    patient_id + timestamp):
      - map  : Mean Arterial Pressure = diastolic_bp + (1/3)*(systolic_bp - diastolic_bp)
      - *_change columns : difference from previous observation within the same patient
    """
    df = df.copy()

    # MAP
    df["map"] = df["diastolic_bp"] + (1 / 3) * (df["systolic_bp"] - df["diastolic_bp"])

    # Per-patient lag differences
    vital_to_change = {
        "heart_rate":        "hr_change",
        "temperature":       "temp_change",
        "respiratory_rate":  "rr_change",
        "spo2":              "spo2_change",
        "systolic_bp":       "sbp_change",
        "diastolic_bp":      "dbp_change",
        "lactate":           "lactate_change",
        "wbc":               "wbc_change",
        "creatinine":        "creatinine_change",
        "platelets":         "platelet_change",
    }

    for vital, change_col in vital_to_change.items():
        df[change_col] = df.groupby("patient_id")[vital].diff().fillna(0.0)

    return df


# ---------------------------------------------------------------------------
# Missing value handling
# ---------------------------------------------------------------------------
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill within each patient, then fill remaining NaN with median."""
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Forward fill per patient
    df[numeric_cols] = (
        df.groupby("patient_id")[numeric_cols]
        .transform(lambda g: g.ffill())
    )

    # Median imputation for any remaining NaN (e.g. first row of patient)
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    return df


# ---------------------------------------------------------------------------
# Patient-level train/val/test split
# ---------------------------------------------------------------------------
def patient_level_split(df: pd.DataFrame, seed: int = 42):
    """
    Split patient IDs into train / val / test (70 / 15 / 15).
    Returns three DataFrames — no patient appears in more than one set.
    """
    patient_ids = df["patient_id"].unique()
    labels_per_patient = (
        df.groupby("patient_id")["label"].max().loc[patient_ids].values
    )

    # First split: 70% train, 30% temp  (stratified)
    train_ids, temp_ids = train_test_split(
        patient_ids,
        test_size=0.30,
        random_state=seed,
        stratify=labels_per_patient,
    )

    # Stratify temp split too
    temp_labels = df[df["patient_id"].isin(temp_ids)].groupby("patient_id")["label"].max()
    temp_labels = temp_labels.loc[temp_ids].values

    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=0.50,
        random_state=seed,
        stratify=temp_labels,
    )

    train_df = df[df["patient_id"].isin(train_ids)].copy()
    val_df   = df[df["patient_id"].isin(val_ids)].copy()
    test_df  = df[df["patient_id"].isin(test_ids)].copy()

    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# Sequence builder
# ---------------------------------------------------------------------------
def build_sequences(df: pd.DataFrame, feature_cols: list[str], seq_len: int):
    """
    Slide a window of `seq_len` consecutive observations per patient.
    Label = label of the LAST observation in each window.

    Returns:
        X : np.ndarray of shape (n_sequences, seq_len, n_features)
        y : np.ndarray of shape (n_sequences,)
    """
    X_list, y_list = [], []

    for pid, group in df.groupby("patient_id"):
        group = group.reset_index(drop=True)
        n_rows = len(group)

        if n_rows < seq_len:
            # Not enough rows for even one sequence — skip
            continue

        features = group[feature_cols].values   # (n_rows, n_features)
        targets  = group["label"].values         # (n_rows,)

        for start in range(n_rows - seq_len + 1):
            end = start + seq_len
            X_list.append(features[start:end])
            y_list.append(targets[end - 1])     # label of last step

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    return X, y


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 65)
    print("  ⚠️  PREPROCESSING SYNTHETIC DATA - EDUCATIONAL USE ONLY  ⚠️")
    print("=" * 65)

    os.makedirs(PROCESSED,  exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load raw data
    # ------------------------------------------------------------------
    print("\n[1/6] Loading raw CSV …")
    df = pd.read_csv(RAW_CSV, parse_dates=["timestamp"])
    df = df.sort_values(["patient_id", "timestamp"]).reset_index(drop=True)
    print(f"      Loaded {len(df):,} rows, {df['patient_id'].nunique()} patients.")

    # ------------------------------------------------------------------
    # 2. Handle missing values
    # ------------------------------------------------------------------
    print("[2/6] Handling missing values …")
    df = handle_missing(df)

    # ------------------------------------------------------------------
    # 3. Feature engineering
    # ------------------------------------------------------------------
    print("[3/6] Engineering features …")
    df = engineer_features(df)

    # Verify all expected features exist
    missing_feats = [f for f in ALL_FEATURES if f not in df.columns]
    if missing_feats:
        raise ValueError(f"Missing features after engineering: {missing_feats}")

    print(f"      Feature set ({len(ALL_FEATURES)}): {ALL_FEATURES}")

    # ------------------------------------------------------------------
    # 4. Patient-level split
    # ------------------------------------------------------------------
    print("[4/6] Splitting into train / val / test (patient-level) …")
    train_df, val_df, test_df = patient_level_split(df, seed=42)

    print(f"      Train patients : {train_df['patient_id'].nunique()}")
    print(f"      Val   patients : {val_df['patient_id'].nunique()}")
    print(f"      Test  patients : {test_df['patient_id'].nunique()}")

    # ------------------------------------------------------------------
    # 5. Scale features (fit only on training data)
    # ------------------------------------------------------------------
    print("[5/6] Fitting StandardScaler on training data only …")
    scaler = StandardScaler()
    train_df[ALL_FEATURES] = scaler.fit_transform(train_df[ALL_FEATURES])
    val_df[ALL_FEATURES]   = scaler.transform(val_df[ALL_FEATURES])
    test_df[ALL_FEATURES]  = scaler.transform(test_df[ALL_FEATURES])

    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"      Scaler saved → {scaler_path}")

    # ------------------------------------------------------------------
    # 6. Build LSTM sequences
    # ------------------------------------------------------------------
    print("[6/6] Building sequences (length={}) …".format(SEQUENCE_LENGTH))

    X_train, y_train = build_sequences(train_df, ALL_FEATURES, SEQUENCE_LENGTH)
    X_val,   y_val   = build_sequences(val_df,   ALL_FEATURES, SEQUENCE_LENGTH)
    X_test,  y_test  = build_sequences(test_df,  ALL_FEATURES, SEQUENCE_LENGTH)

    # ------------------------------------------------------------------
    # Save sequences
    # ------------------------------------------------------------------
    np.savez_compressed(os.path.join(PROCESSED, "train_sequences.npz"), X=X_train, y=y_train)
    np.savez_compressed(os.path.join(PROCESSED, "val_sequences.npz"),   X=X_val,   y=y_val)
    np.savez_compressed(os.path.join(PROCESSED, "test_sequences.npz"),  X=X_test,  y=y_test)

    # ------------------------------------------------------------------
    # Save feature config
    # ------------------------------------------------------------------
    feature_config = {
        "feature_names":   ALL_FEATURES,
        "sequence_length": SEQUENCE_LENGTH,
        "n_features":      len(ALL_FEATURES),
    }
    config_path = os.path.join(MODELS_DIR, "feature_config.json")
    with open(config_path, "w") as f:
        json.dump(feature_config, f, indent=2)
    print(f"      Feature config saved → {config_path}")

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    print("\n" + "─" * 55)
    print("SEQUENCE SHAPES & CLASS DISTRIBUTION")
    print("─" * 55)
    for split_name, X, y in [("Train", X_train, y_train),
                               ("Val  ", X_val,   y_val),
                               ("Test ", X_test,  y_test)]:
        n0 = int((y == 0).sum())
        n1 = int((y == 1).sum())
        print(f"  {split_name}: X={X.shape}  y={y.shape}  "
              f"[0={n0}, 1={n1}, ratio={n0/(n1+1e-9):.2f}:1]")

    print("\n✅ Preprocessing complete.")
    print("⚠️  Reminder: ALL DATA IS SYNTHETIC - NOT FOR CLINICAL USE\n")


if __name__ == "__main__":
    main()
