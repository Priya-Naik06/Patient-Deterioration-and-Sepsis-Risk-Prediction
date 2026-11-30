# =============================================================================
# train_lstm.py
# AI-Based Early Warning System - LSTM Model Training
#
# ⚠️  SYNTHETIC DATA ONLY - FOR EDUCATIONAL/DEVELOPMENT USE ONLY ⚠️
# =============================================================================

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for server/script use
import matplotlib.pyplot as plt
from datetime import datetime

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROCESSED  = r"c:\healthcare\ml\data\processed"
MODELS_DIR = r"c:\healthcare\ml\models"
RESULTS    = r"c:\healthcare\ml\results"

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
BATCH_SIZE  = 32
MAX_EPOCHS  = 100
LR          = 1e-3
PATIENCE    = 10
RANDOM_SEED = 42

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_sequences(split: str):
    path = os.path.join(PROCESSED, f"{split}_sequences.npz")
    data = np.load(path)
    return data["X"].astype(np.float32), data["y"].astype(np.float32)


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------
def build_lstm_model(seq_len: int, n_features: int) -> keras.Model:
    """
    Stacked LSTM with dropout regularisation.

    Architecture
    ─────────────────────────────────────────────────
    Input  : (seq_len, n_features)
    LSTM   : 64 units, return_sequences=True
    Dropout: 0.2
    LSTM   : 32 units, return_sequences=False
    Dropout: 0.2
    Dense  : 16, relu
    Dropout: 0.2
    Dense  : 1,  sigmoid  →  P(deterioration)
    """
    inputs = keras.Input(shape=(seq_len, n_features), name="vitals_sequence")

    x = layers.LSTM(64, return_sequences=True, name="lstm_1")(inputs)
    x = layers.Dropout(0.2, name="drop_1")(x)

    x = layers.LSTM(32, return_sequences=False, name="lstm_2")(x)
    x = layers.Dropout(0.2, name="drop_2")(x)

    x = layers.Dense(16, activation="relu", name="dense_hidden")(x)
    x = layers.Dropout(0.2, name="drop_3")(x)

    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="sepsis_lstm")
    return model


# ---------------------------------------------------------------------------
# Plot training history
# ---------------------------------------------------------------------------
def plot_training_history(history: keras.callbacks.History, save_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(
        "LSTM Training History\n⚠ SYNTHETIC DATA — EDUCATIONAL USE ONLY",
        fontsize=11, fontweight="bold",
    )

    # — Loss —
    axes[0].plot(history.history["loss"],     label="Train Loss",  linewidth=2)
    axes[0].plot(history.history["val_loss"], label="Val Loss",    linewidth=2, linestyle="--")
    axes[0].set_title("Binary Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.4)

    # — AUC —
    auc_key     = [k for k in history.history if k.startswith("auc") and not k.startswith("val_")][0]
    val_auc_key = "val_" + auc_key

    axes[1].plot(history.history[auc_key],     label="Train AUC", linewidth=2)
    axes[1].plot(history.history[val_auc_key], label="Val AUC",   linewidth=2, linestyle="--")
    axes[1].set_title("ROC-AUC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUC")
    axes[1].legend()
    axes[1].grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Training history plot saved → {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 65)
    print("  ⚠️  LSTM TRAINING - SYNTHETIC DATA - EDUCATIONAL USE ONLY  ⚠️")
    print("=" * 65)

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS,    exist_ok=True)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    print("\n[1/5] Loading sequences …")
    X_train, y_train = load_sequences("train")
    X_val,   y_val   = load_sequences("val")

    seq_len    = X_train.shape[1]
    n_features = X_train.shape[2]
    print(f"      X_train: {X_train.shape}  y_train: {y_train.shape}")
    print(f"      X_val  : {X_val.shape}    y_val  : {y_val.shape}")

    # Load feature config
    with open(os.path.join(MODELS_DIR, "feature_config.json")) as f:
        feature_config = json.load(f)

    # ------------------------------------------------------------------
    # Class weights (handle imbalance)
    # ------------------------------------------------------------------
    print("[2/5] Computing class weights …")
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight_dict = {int(cls): float(w) for cls, w in zip(classes, weights)}
    print(f"      class_weight = {class_weight_dict}")

    # ------------------------------------------------------------------
    # Build and compile model
    # ------------------------------------------------------------------
    print("[3/5] Building LSTM model …")
    model = build_lstm_model(seq_len, n_features)
    model.summary(print_fn=print)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LR),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    model_path = os.path.join(MODELS_DIR, "lstm_model.keras")

    callbacks = [
        EarlyStopping(
            monitor="val_auc",
            patience=PATIENCE,
            mode="max",
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=model_path,
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    print(f"[4/5] Training (max {MAX_EPOCHS} epochs, patience={PATIENCE}) …")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
    )

    # ------------------------------------------------------------------
    # Save training history plot
    # ------------------------------------------------------------------
    history_plot = os.path.join(RESULTS, "training_history.png")
    plot_training_history(history, history_plot)

    # ------------------------------------------------------------------
    # Final validation metrics
    # ------------------------------------------------------------------
    print("[5/5] Evaluating on validation set …")
    val_results = model.evaluate(X_val, y_val, verbose=0)
    metric_names = model.metrics_names
    val_metrics  = {name: float(val) for name, val in zip(metric_names, val_results)}
    print("      Validation metrics:")
    for k, v in val_metrics.items():
        print(f"        {k:20s}: {v:.4f}")

    # ------------------------------------------------------------------
    # Save model metadata
    # ------------------------------------------------------------------
    metadata = {
        "model_name":       "SepsisLSTM",
        "model_version":    "1.0.0",
        "training_date":    datetime.utcnow().isoformat() + "Z",
        "sequence_length":  int(seq_len),
        "feature_names":    feature_config["feature_names"],
        "n_features":       int(n_features),
        "training_dataset": "SYNTHETIC — FOR EDUCATIONAL/DEVELOPMENT USE ONLY",
        "description":      (
            "Stacked LSTM model for early warning of patient deterioration "
            "and sepsis risk. Trained on synthetic data only. "
            "NOT validated for clinical use."
        ),
        "architecture": {
            "lstm_units":    [64, 32],
            "dense_units":   [16, 1],
            "dropout_rate":  0.2,
            "optimizer":     "Adam",
            "learning_rate": LR,
            "batch_size":    BATCH_SIZE,
        },
        "training_config": {
            "max_epochs":    MAX_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "class_weight":  class_weight_dict,
            "actual_epochs": len(history.history["loss"]),
        },
        "validation_metrics": val_metrics,
        "thresholds": {
            "default":     0.5,
            "high_recall": 0.3,
            "description": "Use high_recall threshold for clinical triage (reduces false negatives)"
        },
        "evaluation_metrics": {},   # populated by evaluate_models.py
        "disclaimer": (
            "⚠️ SYNTHETIC DATA ONLY. This model was trained on artificially "
            "generated data and has NOT been validated on real patient data. "
            "DO NOT use for actual clinical decisions."
        ),
    }

    metadata_path = os.path.join(MODELS_DIR, "model_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\n  Metadata saved → {metadata_path}")
    print(f"  Model   saved → {model_path}")

    print("\n✅ LSTM training complete.")
    print("⚠️  Reminder: ALL DATA IS SYNTHETIC - NOT FOR CLINICAL USE\n")


if __name__ == "__main__":
    main()
