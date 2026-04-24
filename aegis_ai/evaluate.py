"""
evaluate.py — Aegis AI Phase I: Model Evaluation & Visualisation

Loads the saved model and runs a comprehensive evaluation on the held-out
test set, producing:

  1. Classification report (precision, recall, F1, support per class)
  2. Overall accuracy
  3. Macro AUC-ROC (one-vs-rest, sklearn)
  4. Confusion matrix heatmap (PNG)
  5. Training/validation accuracy + loss curves from CSVLogger output (PNGs)

All plots are saved to ``config.RESULTS_DIR``.

Usage:
    python evaluate.py
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from config import Config
from data_loader import load_datasets
from preprocessing import build_preprocessed_datasets
from utils import configure_logging, save_confusion_matrix, set_seed

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Inference Helper
# ─────────────────────────────────────────────────────────────────────────────

def _collect_predictions(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
) -> tuple:
    """Run inference on a dataset and collect ground-truth vs predicted labels.

    Args:
        model (tf.keras.Model): The loaded Keras model.
        dataset (tf.data.Dataset): Preprocessed test dataset yielding
            ``(image_batch, one_hot_label_batch)`` tuples.

    Returns:
        tuple:
            - y_true (np.ndarray): Integer ground-truth labels, shape (N,).
            - y_pred (np.ndarray): Integer predicted class indices, shape (N,).
            - y_proba (np.ndarray): Softmax probability matrix, shape (N, C).
    """
    all_true: list = []
    all_proba: list = []

    logger.info("Running inference on test set …")
    for batch_images, batch_labels in dataset:
        probas = model.predict_on_batch(batch_images)
        all_proba.append(probas)
        all_true.append(batch_labels.numpy())

    y_proba = np.vstack(all_proba)          # (N, C)
    y_true_oh = np.vstack(all_true)         # (N, C) one-hot
    y_true = np.argmax(y_true_oh, axis=1)   # (N,) integer labels
    y_pred = np.argmax(y_proba, axis=1)     # (N,) predicted labels

    logger.info("Inference complete — %d samples processed.", len(y_true))
    return y_true, y_pred, y_proba


# ─────────────────────────────────────────────────────────────────────────────
# Training Curve Plotting
# ─────────────────────────────────────────────────────────────────────────────

def _plot_training_curves(
    csv_path: Path,
    results_dir: Path,
    phase_name: str = "phase1",
) -> None:
    """Parse a CSVLogger output file and plot accuracy + loss curves.

    Generates two PNG files saved to ``results_dir``:
      - ``{phase_name}_accuracy_curve.png``
      - ``{phase_name}_loss_curve.png``

    Args:
        csv_path (Path): Path to the CSVLogger output CSV file.
        results_dir (Path): Directory where plot PNGs will be saved.
        phase_name (str): Short label for the training phase (used in filenames).
    """
    if not csv_path.exists():
        logger.warning("CSV log not found at '%s'. Skipping curve plots.", csv_path)
        return

    df = pd.read_csv(csv_path)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    epochs = df["epoch"].values + 1  # 0-indexed → 1-indexed

    # ── Accuracy Curve ────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, df["accuracy"], label="Train Accuracy", linewidth=2, color="#4C72B0")
    ax.plot(epochs, df["val_accuracy"], label="Val Accuracy", linewidth=2,
            color="#DD8452", linestyle="--")
    ax.set_title(f"Accuracy Curves — {phase_name.upper()}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    acc_path = results_dir / f"{phase_name}_accuracy_curve.png"
    fig.savefig(acc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Accuracy curve saved to '%s'.", acc_path)

    # ── Loss Curve ────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, df["loss"], label="Train Loss", linewidth=2, color="#4C72B0")
    ax.plot(epochs, df["val_loss"], label="Val Loss", linewidth=2,
            color="#DD8452", linestyle="--")
    ax.set_title(f"Loss Curves — {phase_name.upper()}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    loss_path = results_dir / f"{phase_name}_loss_curve.png"
    fig.savefig(loss_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Loss curve saved to '%s'.", loss_path)


def _plot_roc_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: list,
    results_dir: Path,
) -> None:
    """Plot per-class OvR ROC curves and save as PNG.

    Args:
        y_true (np.ndarray): Integer ground-truth labels, shape (N,).
        y_proba (np.ndarray): Softmax probability matrix, shape (N, C).
        class_names (list): Human-readable class names.
        results_dir (Path): Directory for saving the plot.
    """
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))

    colors = ["#4C72B0", "#DD8452", "#55A868"]
    fig, ax = plt.subplots(figsize=(9, 7))

    for i, (name, color) in enumerate(zip(class_names, colors)):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{name}  (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves (One-vs-Rest)", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    roc_path = results_dir / "roc_curves.png"
    fig.savefig(roc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("ROC curves saved to '%s'.", roc_path)


# ─────────────────────────────────────────────────────────────────────────────
# Main Evaluation Function
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation(config: Config = Config) -> dict:
    """Run the full evaluation suite on the test set.

    Loads the saved model, collects predictions, and computes / saves:
      - Classification report
      - Accuracy
      - Macro AUC-ROC
      - Confusion matrix (PNG)
      - Training curves (PNG)
      - ROC curves (PNG)

    Args:
        config (Config): Configuration class.

    Returns:
        dict: Dictionary with keys ``accuracy``, ``auc_roc``,
              and ``report`` (the classification report string).
    """
    set_seed(config.RANDOM_SEED)
    config.ensure_dirs()

    # ── Load Model ────────────────────────────────────────────────────────────
    model_path = Path(config.MODEL_SAVE_PATH)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at '{model_path}'. "
            "Run train.py first to generate the model."
        )

    logger.info("Loading model from '%s' …", model_path)
    model = tf.keras.models.load_model(str(model_path))
    logger.info("Model loaded successfully.")

    # ── Load & Preprocess Test Data ───────────────────────────────────────────
    logger.info("Loading test dataset …")
    raw_train_ds, raw_val_ds, raw_test_ds, _ = load_datasets(config)
    _, _, test_ds = build_preprocessed_datasets(raw_train_ds, raw_val_ds, raw_test_ds, config)

    # ── Collect Predictions ───────────────────────────────────────────────────
    y_true, y_pred, y_proba = _collect_predictions(model, test_ds)

    # ── Classification Report ─────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("CLASSIFICATION REPORT")
    logger.info("=" * 60)
    report = classification_report(
        y_true, y_pred,
        target_names=config.CLASS_NAMES,
        digits=4,
    )
    logger.info("\n%s", report)

    # ── Accuracy ──────────────────────────────────────────────────────────────
    accuracy = float(np.mean(y_true == y_pred))
    logger.info("Overall Test Accuracy: %.4f  (%.2f%%)", accuracy, accuracy * 100)

    # ── Macro AUC-ROC ─────────────────────────────────────────────────────────
    from sklearn.preprocessing import label_binarize

    n_classes = config.NUM_CLASSES
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
    macro_auc = roc_auc_score(y_true_bin, y_proba, multi_class="ovr", average="macro")
    logger.info("Macro AUC-ROC (OvR): %.4f", macro_auc)

    # ── Confusion Matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)
    cm_save_path = Path(config.RESULTS_DIR) / "confusion_matrix.png"
    save_confusion_matrix(cm, config.CLASS_NAMES, cm_save_path, title="Test Set Confusion Matrix")
    logger.info("Confusion matrix saved to '%s'.", cm_save_path)

    # ── Training Curves ───────────────────────────────────────────────────────
    _plot_training_curves(
        csv_path=Path(config.LOG_DIR) / "training_log.csv",
        results_dir=Path(config.RESULTS_DIR),
        phase_name="phase1",
    )
    _plot_training_curves(
        csv_path=Path(config.LOG_DIR) / "training_log_finetune.csv",
        results_dir=Path(config.RESULTS_DIR),
        phase_name="phase2_finetune",
    )

    # ── ROC Curves ────────────────────────────────────────────────────────────
    _plot_roc_curves(y_true, y_proba, config.CLASS_NAMES, Path(config.RESULTS_DIR))

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("EVALUATION SUMMARY")
    logger.info("=" * 60)
    logger.info("  Accuracy     : %.4f  (%.2f%%)", accuracy, accuracy * 100)
    logger.info("  Macro AUC    : %.4f", macro_auc)
    logger.info("  Results saved to '%s'", config.RESULTS_DIR)

    return {
        "accuracy": accuracy,
        "auc_roc": macro_auc,
        "report": report,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    configure_logging()
    results = run_evaluation(Config)
