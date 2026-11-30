# =============================================================================
# generate_synthetic_data.py
# AI-Based Early Warning System - Synthetic Patient Data Generator
#
# ⚠️  WARNING: ALL DATA IS SYNTHETIC - FOR EDUCATIONAL/DEVELOPMENT USE ONLY ⚠️
# This script generates entirely artificial patient data. It does NOT represent
# real patients, clinical outcomes, or validated medical trajectories.
# DO NOT use for clinical decision-making.
# =============================================================================

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

# ---------------------------------------------------------------------------
# Output path
# ---------------------------------------------------------------------------
OUTPUT_DIR = r"c:\healthcare\ml\data\synthetic"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "synthetic_patients.csv")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N_STABLE = 140
N_DETERIORATING = 60
N_HOURS = 12          # observations per patient
START_TIME = datetime(2024, 1, 1, 0, 0, 0)


# ---------------------------------------------------------------------------
# Helper: add Gaussian noise clipped to a range
# ---------------------------------------------------------------------------
def noisy(value: float, std: float, low: float, high: float) -> float:
    """Return value perturbed by Gaussian noise, clipped to [low, high]."""
    return float(np.clip(value + rng.normal(0, std), low, high))


# ---------------------------------------------------------------------------
# Stable patient generator
# ---------------------------------------------------------------------------
def generate_stable_patient(patient_id: int) -> list[dict]:
    """
    Generate 12 hourly observations for a clinically stable patient.
    Vital signs stay within normal physiological ranges with small random
    variation around a baseline drawn once per patient.
    """
    # Draw patient-level baseline (fixed for the whole 12-h window)
    baseline = {
        "heart_rate":       rng.uniform(62, 98),
        "temperature":      rng.uniform(36.5, 37.5),
        "respiratory_rate": rng.uniform(12, 20),
        "spo2":             rng.uniform(96, 100),
        "systolic_bp":      rng.uniform(110, 130),
        "diastolic_bp":     rng.uniform(70, 85),
        "lactate":          rng.uniform(0.5, 2.0),
        "wbc":              rng.uniform(4.0, 11.0),
        "creatinine":       rng.uniform(0.6, 1.2),
        "platelets":        rng.uniform(150, 400),
    }

    records = []
    for hour in range(N_HOURS):
        ts = START_TIME + timedelta(hours=hour)
        records.append({
            "patient_id":        patient_id,
            "timestamp":         ts.isoformat(),
            "heart_rate":        noisy(baseline["heart_rate"],        3,   50, 110),
            "temperature":       noisy(baseline["temperature"],       0.15, 36.0, 38.0),
            "respiratory_rate":  noisy(baseline["respiratory_rate"],  1,   10,  22),
            "spo2":              noisy(baseline["spo2"],               0.5, 93, 100),
            "systolic_bp":       noisy(baseline["systolic_bp"],       5,   100, 145),
            "diastolic_bp":      noisy(baseline["diastolic_bp"],      3,   60,  95),
            "lactate":           noisy(baseline["lactate"],           0.15, 0.4, 2.5),
            "wbc":               noisy(baseline["wbc"],               0.5,  3.0, 12.0),
            "creatinine":        noisy(baseline["creatinine"],        0.05, 0.5, 1.4),
            "platelets":         noisy(baseline["platelets"],         10,  130, 430),
            "label":             0,
        })
    return records


# ---------------------------------------------------------------------------
# Deteriorating patient generator
# ---------------------------------------------------------------------------
def generate_deteriorating_patient(patient_id: int) -> list[dict]:
    """
    Generate 12 hourly observations for a deteriorating/septic patient.
    Vital signs start near normal then progressively worsen according to
    physiologically plausible sepsis trajectories.

    Trajectory targets (hour 0 → hour 11):
        heart_rate       : ~90  → ~130
        temperature      : ~37.5 → ~39.5
        respiratory_rate : ~20  → ~32
        spo2             : ~96  → ~88
        systolic_bp      : ~115 → ~90
        diastolic_bp     : ~78  → ~58
        lactate          : ~1.5 → ~4.0
        wbc              : ~10  → ~18
        creatinine       : ~1.0 → ~2.5
        platelets        : ~200 → ~120
    """
    # Define (start_mean, end_mean) for each vital
    trajectories = {
        "heart_rate":       (90.0,  130.0),
        "temperature":      (37.5,   39.5),
        "respiratory_rate": (20.0,   32.0),
        "spo2":             (96.0,   88.0),
        "systolic_bp":      (115.0,  90.0),
        "diastolic_bp":     (78.0,   58.0),
        "lactate":          (1.5,     4.0),
        "wbc":              (10.0,   18.0),
        "creatinine":       (1.0,     2.5),
        "platelets":        (200.0,  120.0),
    }

    # Noise scales per vital
    noise_scales = {
        "heart_rate": 4, "temperature": 0.2, "respiratory_rate": 1.5,
        "spo2": 0.6, "systolic_bp": 5, "diastolic_bp": 3,
        "lactate": 0.2, "wbc": 0.7, "creatinine": 0.08, "platelets": 8,
    }

    # Physiological clip ranges (deteriorating, so wider on the bad end)
    clips = {
        "heart_rate":       (50,  160),
        "temperature":      (36.5, 41.0),
        "respiratory_rate": (12,   40),
        "spo2":             (80,  100),
        "systolic_bp":      (70,  145),
        "diastolic_bp":     (40,   95),
        "lactate":          (0.4,   8.0),
        "wbc":              (3.0,  30.0),
        "creatinine":       (0.5,   6.0),
        "platelets":        (40,  430),
    }

    records = []
    for hour in range(N_HOURS):
        t = hour / (N_HOURS - 1)          # 0.0 … 1.0
        ts = START_TIME + timedelta(hours=hour)
        row = {"patient_id": patient_id, "timestamp": ts.isoformat(), "label": 1}

        for vital, (v_start, v_end) in trajectories.items():
            # Non-linear (quadratic) deterioration - slow at first, faster later
            mean_val = v_start + (v_end - v_start) * (t ** 1.5)
            row[vital] = noisy(mean_val, noise_scales[vital], *clips[vital])

        records.append(row)
    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 65)
    print("  ⚠️  SYNTHETIC DATA GENERATOR - FOR EDUCATIONAL USE ONLY  ⚠️")
    print("=" * 65)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_records: list[dict] = []
    patient_id = 1

    # --- Stable patients ---
    print(f"\nGenerating {N_STABLE} stable patients …")
    for _ in range(N_STABLE):
        all_records.extend(generate_stable_patient(patient_id))
        patient_id += 1

    # --- Deteriorating patients ---
    print(f"Generating {N_DETERIORATING} deteriorating patients …")
    for _ in range(N_DETERIORATING):
        all_records.extend(generate_deteriorating_patient(patient_id))
        patient_id += 1

    # --- Build DataFrame ---
    df = pd.DataFrame(all_records)

    # Enforce column order
    col_order = [
        "patient_id", "timestamp",
        "heart_rate", "temperature", "respiratory_rate", "spo2",
        "systolic_bp", "diastolic_bp", "lactate", "wbc",
        "creatinine", "platelets", "label",
    ]
    df = df[col_order]
    df = df.sort_values(["patient_id", "timestamp"]).reset_index(drop=True)

    # --- Save ---
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved → {OUTPUT_FILE}")

    # --- Summary statistics ---
    print("\n" + "─" * 55)
    print("DATASET SUMMARY")
    print("─" * 55)
    print(f"  Total rows        : {len(df):,}")
    print(f"  Total patients    : {df['patient_id'].nunique()}")
    print(f"  Observations/pt   : {N_HOURS}")
    print(f"  Stable (label=0)  : {N_STABLE}  patients")
    print(f"  Deteriorating (1) : {N_DETERIORATING}  patients")
    print(f"  Class ratio (0:1) : {N_STABLE/N_DETERIORATING:.2f}:1")

    print("\nVital sign statistics (all rows):")
    vitals = [
        "heart_rate", "temperature", "respiratory_rate", "spo2",
        "systolic_bp", "diastolic_bp", "lactate", "wbc",
        "creatinine", "platelets",
    ]
    stats = df[vitals].describe().T[["mean", "std", "min", "max"]]
    print(stats.round(3).to_string())

    print("\nVital sign statistics by label:")
    print(df.groupby("label")[vitals].mean().round(3).T.to_string())
    print("\n✅ Synthetic data generation complete.")
    print("⚠️  Reminder: ALL DATA IS SYNTHETIC - NOT FOR CLINICAL USE\n")


if __name__ == "__main__":
    main()
