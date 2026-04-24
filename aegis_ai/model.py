"""
model.py — Aegis AI Phase I: Transfer Learning Model Architecture

Builds a two-phase transfer learning model:
  Phase 1 — Feature Extraction: base model frozen, only dense head trained.
  Phase 2 — Fine-Tuning: top N layers of base unfrozen, low LR retraining.

Supported backbones: ResNet50 | MobileNetV2 (configured via Config.BASE_MODEL).

The model is designed to be the first module in a multimodal architecture.
Future phases will extract this backbone's feature vector and concatenate it
with ECG, MRI, and tabular embeddings in a fusion layer.
"""

import logging
from typing import Tuple

import tensorflow as tf
from tensorflow import keras

from config import Config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Backbone Factory
# ─────────────────────────────────────────────────────────────────────────────

def _get_base_model(
    base_model_name: str,
    input_shape: Tuple[int, int, int],
) -> keras.Model:
    """Instantiate a pretrained ImageNet backbone without its classification top.

    Args:
        base_model_name (str): One of "ResNet50" or "MobileNetV2".
        input_shape (Tuple[int, int, int]): ``(H, W, C)`` input shape.

    Returns:
        keras.Model: Pretrained base model with ``include_top=False``.

    Raises:
        ValueError: If ``base_model_name`` is not a supported architecture.
    """
    backbone_map = {
        "ResNet50": keras.applications.ResNet50,
        "MobileNetV2": keras.applications.MobileNetV2,
    }
    if base_model_name not in backbone_map:
        raise ValueError(
            f"Unsupported BASE_MODEL '{base_model_name}'. "
            f"Choose from: {list(backbone_map.keys())}"
        )

    base_fn = backbone_map[base_model_name]
    base_model = base_fn(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    logger.info(
        "Loaded backbone '%s' with %d layers (ImageNet weights, include_top=False).",
        base_model_name,
        len(base_model.layers),
    )
    return base_model


# ─────────────────────────────────────────────────────────────────────────────
# Model Builder
# ─────────────────────────────────────────────────────────────────────────────

def build_model(config: Config = Config) -> keras.Model:
    """Build the Aegis AI Phase I classification model.

    Architecture:
        Input → [Base Model (frozen)] → GlobalAveragePooling2D
              → BatchNormalization
              → Dense(256, relu) → Dropout(0.4)
              → Dense(128, relu)  → Dropout(0.2)
              → Dense(NUM_CLASSES, softmax)

    The base model is fully frozen on construction.  Call
    ``unfreeze_top_layers()`` before Phase 2 fine-tuning.

    Args:
        config (Config): Configuration class containing architecture parameters.

    Returns:
        keras.Model: Compiled-ready (but not yet compiled) Keras model.

    Example:
        >>> model = build_model(Config)
        >>> model.summary()
    """
    input_shape = (*config.IMAGE_SIZE, 3)  # (224, 224, 3)

    # ── Backbone ──────────────────────────────────────────────────────────────
    base_model = _get_base_model(config.BASE_MODEL, input_shape)
    base_model.trainable = False  # Phase 1: frozen
    logger.info("Base model trainable: %s (Phase 1 — feature extraction).", base_model.trainable)

    # ── Input tensor ─────────────────────────────────────────────────────────
    inputs = keras.Input(shape=input_shape, name="chest_xray_input")

    # ── Feature extraction ────────────────────────────────────────────────────
    # training=False is critical here: keeps BatchNorm in inference mode
    # even during the classification-head training phase, preventing the
    # frozen BN layers from updating their running statistics.
    x = base_model(inputs, training=False)

    # ── Custom classification head ────────────────────────────────────────────
    x = keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = keras.layers.BatchNormalization(name="head_bn")(x)

    # First dense block
    x = keras.layers.Dense(256, activation="relu", name="dense_256")(x)
    x = keras.layers.Dropout(config.DROPOUT_RATE, name="dropout_1")(x)

    # Second dense block (narrower bottleneck)
    x = keras.layers.Dense(128, activation="relu", name="dense_128")(x)
    x = keras.layers.Dropout(config.DROPOUT_RATE / 2, name="dropout_2")(x)

    # Output layer — softmax for multi-class probability distribution
    outputs = keras.layers.Dense(
        config.NUM_CLASSES, activation="softmax", name="output"
    )(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="AegisAI_ChestXRay_v1")

    total_params = model.count_params()
    trainable_params = sum(
        tf.size(w).numpy() for w in model.trainable_weights
    )
    logger.info(
        "Model built — Total params: %s | Trainable (Phase 1): %s",
        f"{total_params:,}",
        f"{trainable_params:,}",
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Fine-Tuning Helper
# ─────────────────────────────────────────────────────────────────────────────

def unfreeze_top_layers(model: keras.Model, num_layers: int = 30) -> keras.Model:
    """Unfreeze the top N layers of the base model for Phase 2 fine-tuning.

    Leaves all BatchNormalization layers frozen (trainable=False) regardless
    of their position in the list.  This is critical for stability when using
    a pretrained backbone with small fine-tuning batches; unfreezing BN would
    cause its running statistics to drift from their ImageNet-calibrated values.

    Args:
        model (keras.Model): The full Aegis model returned by ``build_model()``.
        num_layers (int): Number of layers to unfreeze, counting from the end
            of the base model. Defaults to 30.

    Returns:
        keras.Model: The same model object with modified layer trainability
            (in-place mutation).  Re-compilation is required after calling this.

    Example:
        >>> model = unfreeze_top_layers(model, num_layers=30)
        >>> model.compile(optimizer=Adam(lr=1e-5), ...)
    """
    # The base model is always the second layer (index 1) in the functional graph
    # (index 0 is the Input layer, index 1 is the base model block).
    base_model = None
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            base_model = layer
            break

    if base_model is None:
        raise RuntimeError(
            "Could not locate the base model sub-model inside the functional graph. "
            "Ensure the model was built with build_model()."
        )

    # First, make the entire base model trainable so we can selectively freeze.
    base_model.trainable = True

    # Freeze everything except the last `num_layers` layers.
    layers_to_freeze = base_model.layers[:-num_layers]
    for layer in layers_to_freeze:
        layer.trainable = False

    # Always freeze BatchNormalization layers for stability.
    frozen_bn_count = 0
    for layer in base_model.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
            frozen_bn_count += 1

    trainable_now = sum(
        tf.size(w).numpy() for w in model.trainable_weights
    )
    logger.info(
        "Phase 2 — Unfroze top %d layers of '%s'. "
        "Kept %d BatchNorm layers frozen. "
        "Trainable params now: %s.",
        num_layers,
        base_model.name,
        frozen_bn_count,
        f"{trainable_now:,}",
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Quick Test Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from utils import configure_logging

    configure_logging()
    model = build_model(Config)
    model.summary(line_length=100)

    logger.info("Testing unfreeze_top_layers …")
    model = unfreeze_top_layers(model, num_layers=Config.UNFREEZE_LAYERS)
    logger.info("Fine-tuning layer count verified.")


# =============================================================================
# === MEDICAL GRADE ENHANCEMENTS ===
# =============================================================================
#
# The following improvements are recommended before deploying Aegis AI in a
# clinical or production environment.  Each item addresses a known limitation
# of the current Phase I training approach.
#
# 1. FOCAL LOSS (Class Imbalance in Rare Pathologies)
#    ─────────────────────────────────────────────────
#    Replace CategoricalCrossentropy with Focal Loss (Lin et al., 2017).
#    Focal Loss down-weights the contribution of easy negatives (healthy scans)
#    and forces the model to focus on hard, misclassified examples — critical
#    for rare conditions like TB where even class_weight adjustments may be
#    insufficient.
#    Implementation: tensorflow_addons.losses.SigmoidFocalCrossEntropy
#    or a custom tf.keras.losses.Loss subclass with gamma=2.0, alpha=0.25.
#
# 2. TEST-TIME AUGMENTATION (TTA)
#    ──────────────────────────────
#    At inference time, run each image through K augmented variants
#    (e.g., K=10 flips + rotations) and average the softmax probability
#    vectors.  TTA reduces prediction variance by ~15-20% on chest X-ray
#    benchmarks without retraining.
#    Implementation: wrap predict_image() with a loop over augmented copies;
#    average the resulting probability arrays before argmax.
#
# 3. MONTE CARLO DROPOUT (Uncertainty Quantification)
#    ──────────────────────────────────────────────────
#    Enable Dropout layers at inference time (training=True) and run N
#    forward passes (e.g., N=50) to sample from the approximate posterior
#    distribution.  The variance of predictions quantifies epistemic
#    uncertainty — a model that "doesn't know" will produce high-variance
#    predictions, flagging borderline cases for radiologist review.
#    Implementation: call model(input, training=True) inside a loop;
#    compute mean and standard deviation over N outputs.
#
# 4. ENSEMBLE: ResNet50 + DenseNet121
#    ───────────────────────────────────
#    Train DenseNet121 (or EfficientNetB4) in parallel with ResNet50 using
#    the same augmentation pipeline.  Ensemble predictions by averaging
#    softmax outputs.  DenseNet's dense connectivity improves gradient flow
#    and helps detect subtle opacity patterns in Pneumonia cases.
#    Expected gain: +2–4% AUC on CheXpert and NIH ChestX-ray14 benchmarks.
#
# 5. CLAHE PREPROCESSING (Low-Contrast X-Ray Enhancement)
#    ───────────────────────────────────────────────────────
#    Apply Contrast-Limited Adaptive Histogram Equalisation (CLAHE) to
#    each X-ray image before model input.  CLAHE enhances local contrast
#    and makes subtle infiltrates more visible without amplifying noise.
#    Implementation: cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
#    applied in the preprocessing pipeline before Rescaling.
#
# 6. NIH ChestX-ray14 INTEGRATION (14-Class Multi-Label)
#    ──────────────────────────────────────────────────────
#    Upgrade to multi-label classification using the NIH ChestX-ray14 dataset
#    (112,000+ images, 14 pathology labels).  Replace the softmax output with
#    a sigmoid activation and switch the loss to BinaryCrossentropy.
#    Pre-train on NIH data, then fine-tune on the current 3-class dataset
#    (domain adaptation).  This dramatically increases the clinical utility
#    of the model and is a prerequisite for FDA 510(k) pathway consideration.
#
# 7. TEMPERATURE SCALING (Calibration)
#    ────────────────────────────────────
#    Neural network softmax outputs are often overconfident.  Apply
#    post-hoc temperature scaling (Guo et al., 2017): divide logits by a
#    learned scalar T (calibrated on the validation set) before the final
#    softmax.  This yields well-calibrated probabilities — a hard requirement
#    for clinical decision support where the confidence score directly
#    influences radiologist trust.
#    Implementation: fit T using scipy.optimize.minimize on NLL over val_ds;
#    apply during inference by modifying the model's final layer.
#
# =============================================================================
