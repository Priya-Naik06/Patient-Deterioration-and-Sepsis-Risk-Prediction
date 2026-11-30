# =============================================================================
# evaluate_models.py
# AI-Based Early Warning System - LSTM Evaluation & Plot Generation
#
# ⚠️  SYNTHETIC DATA ONLY - FOR EDUCATIONAL/DEVELOPMENT USE ONLY ⚠️
# =============================================================================

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, roc_curve, precision_recall_curve,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROCESSED  = r"c:\healthcare\ml\data\processed"
MODELS_DIR = r"c:\healthcare\ml\models"
RESULTS    = r"c:\healthcare\ml\results"

DISCLAIMER = "⚠ SYNTHETIC DATA — EDUCATIONAL USE ONLY"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_sequences(split: str):
    path = os.path.join(PROCESSED, f"{split}_sequences.npz")
    data = np.load(path)
    return data["X"].astype(np.float32), data["y"].astype(np.int32)


# ---------------------------------------------------------------------------
# Confusion Matrix plot
# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm: np.ndarray, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["Stable (0)", "Deteriorating (1)"],
        yticklabels=["Stable (0)", "Deteriorating (1)"],
        linewidths=0.5, linecolor="gray",
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(f"Confusion Matrix — LSTM\n{DISCLAIMER}", fontsize=11)

    # Annotate TP / TN / FP / FN
    tn, fp, fn, tp = cm.ravel()
    stats_text = f"TN={tn}  FP={fp}  FN={fn}  TP={tp}"
    fig.text(0.5, -0.01, stats_text, ha="center", fontsize=9, color="gray")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Confusion matrix saved → {save_path}")


# ---------------------------------------------------------------------------
# ROC Curve plot
# ---------------------------------------------------------------------------
def plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, roc_auc: float,
                   save_path: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="steelblue", linewidth=2,
            label=f"LSTM  (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1,
            label="Random classifier")
    ax.fill_between(fpr, tpr, alpha=0.12, color="steelblue")

    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate",  fontsize=11)
    ax.set_title(f"ROC Curve — LSTM\n{DISCLAIMER}", fontsize=11)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.35)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ROC curve saved → {save_path}")


# ---------------------------------------------------------------------------
# Precision–Recall Curve plot
# ---------------------------------------------------------------------------
def plot_pr_curve(y_true: np.ndarray, y_prob: np.ndarray, pr_auc: float,
                  save_path: str) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    baseline = float(y_true.mean())

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color="darkorange", linewidth=2,
            label=f"LSTM  (AP = {pr_auc:.3f})")
    ax.axhline(y=baseline, color="gray", linestyle="--", linewidth=1,
               label=f"No skill  (AP = {baseline:.3f})")
    ax.fill_between(recall, precision, alpha=0.12, color="darkorange")

    ax.set_xlabel("Recall",    fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title(f"Precision–Recall Curve — LSTM\n{DISCLAIMER}", fontsize=11)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.35)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  PR curve saved → {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 65)
    print("  ⚠️  MODEL EVALUATION - SYNTHETIC DATA - EDUCATIONAL USE ONLY ⚠️")
    print("=" * 65)

    os.makedirs(RESULTS, exist_ok=True)

    # ------------------------------------------------------------------
    # Load model and test data
    # ------------------------------------------------------------------
    print("\n[1/4] Loading LSTM model and test sequences …")
    model_path = os.path.join(MODELS_DIR, "lstm_model.keras")
    model = tf.keras.models.load_model(model_path)
    print(f"      Model loaded from {model_path}")

    X_test, y_test = load_sequences("test")
    print(f"      Test set: X={X_test.shape}  y={y_test.shape}")

    # ------------------------------------------------------------------
    # Generate predictions
    # ------------------------------------------------------------------
    print("[2/4] Generating predictions …")
    y_prob = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_prob >= 0.5).astype(int)

    # ------------------------------------------------------------------
    # Compute metrics
    # ------------------------------------------------------------------
    print("[3/4] Computing evaluation metrics …")

    cm           = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity  = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    metrics = {
        "accuracy":    float(accuracy_score(y_test, y_pred)),
        "precision":   float(precision_score(y_test, y_pred, zero_division=0)),
        "recall":      float(recall_score(y_test, y_pred, zero_division=0)),
        "specificity": specificity,
        "f1":          float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc":     float(roc_auc_score(y_test, y_prob)),
        "pr_auc":      float(average_precision_score(y_test, y_prob)),
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp),
            "fn": int(fn), "tp": int(tp),
        },
    }

    # ------------------------------------------------------------------
    # Generate and save plots
    # ------------------------------------------------------------------
    print("[4/4] Generating evaluation plots …")

    plot_confusion_matrix(cm, os.path.join(RESULTS, "confusion_matrix.png"))
    plot_roc_curve(y_test, y_prob, metrics["roc_auc"], os.path.join(RESULTS, "roc_curve.png"))
    plot_pr_curve(y_test,  y_prob, metrics["pr_auc"],  os.path.join(RESULTS, "precision_recall_curve.png"))

    # ------------------------------------------------------------------
    # Update model_metadata.json
    # ------------------------------------------------------------------
    metadata_path = os.path.join(MODELS_DIR, "model_metadata.json")
    if os.path.exists(metadata_path):
        with open(metadata_path) as f:
            metadata = json.load(f)
        metadata["evaluation_metrics"] = metrics
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"\n  model_metadata.json updated → {metadata_path}")
    else:
        print(f"\n  ⚠ model_metadata.json not found; skipping update.")

    # ------------------------------------------------------------------
    # Print full evaluation report
    # ------------------------------------------------------------------
    print("\n" + "═" * 55)
    print("  FULL EVALUATION REPORT — LSTM (Test Set)")
    print("═" * 55)
    print(f"  ⚠️  {DISCLAIMER}")
    print("─" * 55)
    print(f"  Accuracy   : {metrics['accuracy']:.4f}")
    print(f"  Precision  : {metrics['precision']:.4f}")
    print(f"  Recall     : {metrics['recall']:.4f}")
    print(f"  Specificity: {metrics['specificity']:.4f}")
    print(f"  F1 Score   : {metrics['f1']:.4f}")
    print(f"  ROC-AUC    : {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC     : {metrics['pr_auc']:.4f}")
    print("─" * 55)
    cm_d = metrics["confusion_matrix"]
    print(f"  Confusion Matrix:")
    print(f"    TN={cm_d['tn']}  FP={cm_d['fp']}")
    print(f"    FN={cm_d['fn']}  TP={cm_d['tp']}")
    print("═" * 55)

    print("\nPlots saved to:", RESULTS)
    print("  • confusion_matrix.png")
    print("  • roc_curve.png")
    print("  • precision_recall_curve.png")

    print("\n✅ Evaluation complete.")
    print("⚠️  Reminder: ALL DATA IS SYNTHETIC - NOT FOR CLINICAL USE\n")


if __name__ == "__main__":
    main()
