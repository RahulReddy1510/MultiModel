"""
train.py — Aegis AI Phase I: Two-Phase Training Loop

Orchestrates the full training pipeline:

  Phase 1 — Feature Extraction
      Base model is frozen; only the custom dense head is trained.
      Uses Adam(lr=1e-4) + CategoricalCrossentropy.
      EarlyStopping on val_auc, ReduceLROnPlateau on val_loss.

  Phase 2 — Fine-Tuning
      Top 30 layers of the base model are unfrozen.
      Recompile with Adam(lr=1e-5) and continue training.

Class imbalance is handled via sklearn class_weight — the computed weights
are passed directly to model.fit(class_weight=...).

Usage:
    python train.py
"""

import logging
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from config import Config
from data_loader import load_datasets
from model import build_model, unfreeze_top_layers
from preprocessing import build_preprocessed_datasets
from utils import configure_logging, get_gpu_info, set_seed

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Callback Factory
# ─────────────────────────────────────────────────────────────────────────────

def _build_callbacks(config: Config = Config) -> list:
    """Construct the full list of Keras training callbacks.

    Callbacks:
        - EarlyStopping: monitors ``val_auc``, patience=7, restores best weights.
        - ReduceLROnPlateau: halves LR when ``val_loss`` plateaus for 3 epochs.
        - ModelCheckpoint: saves the best model to ``config.MODEL_SAVE_PATH``.
        - CSVLogger: appends per-epoch metrics to ``logs/training_log.csv``.

    Args:
        config (Config): Configuration class.

    Returns:
        list: List of configured tf.keras.callbacks.Callback instances.
    """
    log_csv_path = Path(config.LOG_DIR) / "training_log.csv"

    # TF 2.13 workaround: ModelCheckpoint with .keras native format passes an
    # unsupported 'options' kwarg when save_weights_only=False.
    # We use save_weights_only=True + .weights.h5, then save the full model
    # explicitly at the end of training.
    weights_ckpt_path = str(
        Path(config.MODEL_SAVE_PATH).parent / "best_weights.weights.h5"
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            patience=config.EARLY_STOP_PATIENCE,
            restore_best_weights=True,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=config.LR_REDUCE_FACTOR,
            patience=config.LR_REDUCE_PATIENCE,
            min_lr=1e-8,
            verbose=1,
            mode="min",
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=weights_ckpt_path,
            monitor="val_auc",
            save_best_only=True,
            save_weights_only=True,   # avoids TF 2.13 'options' bug
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            filename=str(log_csv_path),
            separator=",",
            append=False,   # overwrite on each training run
        ),
    ]
    logger.info("Callbacks configured: EarlyStopping | ReduceLROnPlateau | ModelCheckpoint | CSVLogger")
    logger.info("  CSV log path    : %s", log_csv_path)
    logger.info("  Model save path : %s", config.MODEL_SAVE_PATH)
    return callbacks


# ─────────────────────────────────────────────────────────────────────────────
# Class Weight Computation
# ─────────────────────────────────────────────────────────────────────────────

def _compute_class_weights(train_labels: list, config: Config = Config) -> dict:
    """Compute inverse-frequency class weights to counteract class imbalance.

    Uses sklearn's ``compute_class_weight('balanced', ...)`` which assigns
    weight = n_samples / (n_classes * n_class_samples) per class.

    Args:
        train_labels (list): Integer class indices for the training split.
        config (Config): Configuration class.

    Returns:
        dict: Mapping from integer class index to float weight value,
              compatible with the ``class_weight`` argument of ``model.fit()``.

    Example:
        >>> weights = _compute_class_weights([0, 0, 1, 2], Config)
        >>> # {0: 1.33, 1: 2.67, 2: 2.67}
    """
    classes = np.arange(config.NUM_CLASSES)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=np.array(train_labels),
    )
    class_weight_dict = {int(i): float(w) for i, w in enumerate(weights)}

    logger.info("Class weights (balanced):")
    for idx, name in enumerate(config.CLASS_NAMES):
        logger.info("  Class %d (%s): %.4f", idx, name, class_weight_dict[idx])

    return class_weight_dict


# ─────────────────────────────────────────────────────────────────────────────
# Compilation Helper
# ─────────────────────────────────────────────────────────────────────────────

def _compile_model(model: tf.keras.Model, learning_rate: float) -> tf.keras.Model:
    """Compile the model with Adam, CategoricalCrossentropy, and key metrics.

    Metrics tracked per epoch:
        - accuracy (categorical)
        - AUC (area under ROC curve, one-vs-rest)
        - Precision (macro, threshold=0.5)
        - Recall (macro, threshold=0.5)

    Args:
        model (tf.keras.Model): The Keras model to compile.
        learning_rate (float): Adam optimizer learning rate.

    Returns:
        tf.keras.Model: The compiled model (same object, modified in-place).
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc", multi_label=False),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    logger.info("Model compiled with Adam(lr=%.2e) and label_smoothing=0.05.", learning_rate)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Main Training Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_training(config: Config = Config) -> tf.keras.Model:
    """Execute the complete two-phase training pipeline.

    Phase 1 (Feature Extraction):
        - All base model layers frozen.
        - Trains only the classification head for up to ``config.EPOCHS`` epochs.
        - Early stopping monitors ``val_auc``.

    Phase 2 (Fine-Tuning):
        - Top ``config.UNFREEZE_LAYERS`` layers of the base model are unfrozen.
        - Lower learning rate (1e-5) to avoid destroying pretrained features.
        - Trains for up to ``config.FINE_TUNE_EPOCHS`` additional epochs.

    The function saves the best model automatically via ModelCheckpoint.

    Args:
        config (Config): Configuration class with all training hyperparameters.

    Returns:
        tf.keras.Model: The fully trained model (best weights restored).
    """
    # ── Setup ─────────────────────────────────────────────────────────────────
    set_seed(config.RANDOM_SEED)
    config.ensure_dirs()
    get_gpu_info()

    logger.info(config.summary())

    # ── Data Loading ──────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 1/5: Loading datasets …")
    raw_train_ds, raw_val_ds, raw_test_ds, train_labels = load_datasets(config)

    # ── Preprocessing ─────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 2/5: Applying preprocessing pipelines …")
    train_ds, val_ds, _ = build_preprocessed_datasets(
        raw_train_ds, raw_val_ds, raw_test_ds, config
    )

    # ── Class Weights ─────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 3/5: Computing class weights …")
    class_weights = _compute_class_weights(train_labels, config)

    # ── Model Construction ────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 4/5: Building model …")
    model = build_model(config)

    # ── Phase 1: Feature Extraction ───────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 5/5: Training — Phase 1 (Feature Extraction) …")
    logger.info("  Base model: FROZEN  |  LR: %.2e  |  Max epochs: %d",
                config.LEARNING_RATE, config.EPOCHS)

    model = _compile_model(model, learning_rate=config.LEARNING_RATE)
    callbacks = _build_callbacks(config)

    history_phase1 = model.fit(
        train_ds,
        epochs=config.EPOCHS,
        validation_data=val_ds,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    best_val_auc_p1 = max(history_phase1.history.get("val_auc", [0]))
    logger.info(
        "Phase 1 complete. Best val_auc = %.4f (epoch %d).",
        best_val_auc_p1,
        np.argmax(history_phase1.history.get("val_auc", [0])) + 1,
    )

    # ── Phase 2: Fine-Tuning ──────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Phase 2 — Fine-Tuning top %d layers …", config.UNFREEZE_LAYERS)
    logger.info("  Base model: PARTIAL UNFREEZE  |  LR: %.2e  |  Max epochs: %d",
                config.FINE_TUNE_LR, config.FINE_TUNE_EPOCHS)

    model = unfreeze_top_layers(model, num_layers=config.UNFREEZE_LAYERS)
    model = _compile_model(model, learning_rate=config.FINE_TUNE_LR)

    # Append to the CSV logger instead of overwriting
    fine_tune_csv = Path(config.LOG_DIR) / "training_log_finetune.csv"
    fine_tune_callbacks = [
        cb for cb in callbacks
        if not isinstance(cb, tf.keras.callbacks.CSVLogger)
    ] + [
        tf.keras.callbacks.CSVLogger(
            filename=str(fine_tune_csv),
            separator=",",
            append=False,
        )
    ]

    history_phase2 = model.fit(
        train_ds,
        epochs=config.FINE_TUNE_EPOCHS,
        validation_data=val_ds,
        class_weight=class_weights,
        callbacks=fine_tune_callbacks,
        verbose=1,
    )

    best_val_auc_p2 = max(history_phase2.history.get("val_auc", [0]))
    logger.info(
        "Phase 2 complete. Best val_auc = %.4f.",
        best_val_auc_p2,
    )

    # ── Save Final Model ──────────────────────────────────────────────────────
    final_save_path = Path(config.MODEL_SAVE_PATH)
    model.save(str(final_save_path))
    logger.info("Final model saved to '%s'.", final_save_path)

    return model


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    configure_logging()
    trained_model = run_training(Config)
    logger.info("Training complete. Model ready for evaluation (evaluate.py).")
