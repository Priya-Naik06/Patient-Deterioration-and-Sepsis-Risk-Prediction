# =============================================================================
# train_baselines.py
# AI-Based Early Warning System - Baseline Model Training
#
# ⚠️  SYNTHETIC DATA ONLY - FOR EDUCATIONAL/DEVELOPMENT USE ONLY ⚠️
# =============================================================================

import os
import json
import joblib
import numpy as np
from datetime import datetime

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score,
)
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROCESSED  = r"c:\healthcare\ml\data\processed"
MODELS_DIR = r"c:\healthcare\ml\models"
RESULTS    = r"c:\healthcare\ml\results"

RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_sequences(split: str):
    path = os.path.join(PROCESSED, f"{split}_sequences.npz")
    data = np.load(path)
    return data["X"], data["y"]


def flatten(X: np.ndarray) -> np.ndarray:
    """Reshape (n_samples, seq_len, n_features) → (n_samples, seq_len * n_features)."""
    n = X.shape[0]
    return X.reshape(n, -1)


# ---------------------------------------------------------------------------
# Metric helper
# ---------------------------------------------------------------------------
def evaluate(model, X: np.ndarray, y: np.ndarray, model_name: str) -> dict:
    """Compute classification metrics for a fitted sklearn-compatible model."""
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X)[:, 1]
    else:
        y_prob = model.decision_function(X)

    y_pred = model.predict(X)

    metrics = {
        "model":     model_name,
        "accuracy":  float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall":    float(recall_score(y, y_pred, zero_division=0)),
        "f1":        float(f1_score(y, y_pred, zero_division=0)),
        "roc_auc":   float(roc_auc_score(y, y_prob)),
    }
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 65)
    print("  ⚠️  BASELINE TRAINING - SYNTHETIC DATA - EDUCATIONAL USE ONLY ⚠️")
    print("=" * 65)

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS,    exist_ok=True)

    # ------------------------------------------------------------------
    # Load and flatten sequences
    # ------------------------------------------------------------------
    print("\n[1/3] Loading sequences …")
    X_train, y_train = load_sequences("train")
    X_val,   y_val   = load_sequences("val")
    X_test,  y_test  = load_sequences("test")

    # Combine train + val for baseline fitting (no tuning needed)
    X_trainval = np.concatenate([X_train, X_val], axis=0)
    y_trainval = np.concatenate([y_train, y_val], axis=0)

    X_train_flat    = flatten(X_train)
    X_trainval_flat = flatten(X_trainval)
    X_test_flat     = flatten(X_test)

    print(f"  Train+Val flattened : {X_trainval_flat.shape}")
    print(f"  Test      flattened : {X_test_flat.shape}")

    # ------------------------------------------------------------------
    # Define baseline models
    # ------------------------------------------------------------------
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_SEED,
            class_weight="balanced",
            solver="lbfgs",
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_SEED,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            random_state=RANDOM_SEED,
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
            verbosity=0,
            scale_pos_weight=float((y_trainval == 0).sum() / (y_trainval == 1).sum()),
        ),
    }

    # ------------------------------------------------------------------
    # Train, evaluate, and save each model
    # ------------------------------------------------------------------
    print("[2/3] Training and evaluating baseline models …\n")
    results_list = []

    for model_name, model in models.items():
        print(f"  ── {model_name} ──")

        # Fit
        if model_name == "XGBoost":
            # XGBoost can use eval_set for early stopping; keep it simple here
            model.fit(
                X_trainval_flat, y_trainval,
                eval_set=[(X_test_flat, y_test)],
                verbose=False,
            )
        else:
            model.fit(X_trainval_flat, y_trainval)

        # Evaluate on test set
        metrics = evaluate(model, X_test_flat, y_test, model_name)
        results_list.append(metrics)

        # Save model
        safe_name = model_name.lower().replace(" ", "_")
        model_file = os.path.join(MODELS_DIR, f"{safe_name}.pkl")
        joblib.dump(model, model_file)

        print(f"  Accuracy : {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall   : {metrics['recall']:.4f}")
        print(f"  F1       : {metrics['f1']:.4f}")
        print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
        print(f"  Saved    → {model_file}\n")

    # ------------------------------------------------------------------
    # Save comparison JSON
    # ------------------------------------------------------------------
    print("[3/3] Saving comparison results …")
    comparison = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "dataset":      "SYNTHETIC — FOR EDUCATIONAL/DEVELOPMENT USE ONLY",
        "disclaimer":   "⚠️ Results are on SYNTHETIC data only. Not clinically validated.",
        "test_set_results": results_list,
    }

    results_path = os.path.join(RESULTS, "baseline_comparison.json")
    with open(results_path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"  Comparison saved → {results_path}")

    # ------------------------------------------------------------------
    # Print summary table
    # ------------------------------------------------------------------
    print("\n" + "─" * 70)
    print(f"  {'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} "
          f"{'F1':>8} {'ROC-AUC':>9}")
    print("─" * 70)
    for r in results_list:
        print(f"  {r['model']:<22} {r['accuracy']:>9.4f} {r['precision']:>10.4f} "
              f"{r['recall']:>8.4f} {r['f1']:>8.4f} {r['roc_auc']:>9.4f}")
    print("─" * 70)

    print("\n✅ Baseline training complete.")
    print("⚠️  Reminder: ALL DATA IS SYNTHETIC - NOT FOR CLINICAL USE\n")


if __name__ == "__main__":
    main()
