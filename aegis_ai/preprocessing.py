"""
preprocessing.py — Aegis AI Phase I: Augmentation & Normalisation Pipeline

Builds train and val/test preprocessing pipelines using tf.keras.layers
(not deprecated ImageDataGenerator).  All transforms are applied via
tf.data.Dataset.map() calls for maximum throughput.

Design decisions:
  - Augmentation layers are wrapped in a sequential Keras model so they can
    be serialised inside the saved .keras file for end-to-end deployment.
  - Rescaling (1./255) is always applied LAST so augmentation operates on
    uint8 pixel values (0–255) for numerical stability.
  - AUTOTUNE prefetch is applied by the caller (data_loader.py already sets
    prefetch); apply_preprocessing() replaces the map call with augmented ops.

Future phases (ECG, MRI) will add their own preprocessing modules that follow
this same contract: accept a raw dataset, return a preprocessed dataset.
"""

import logging
from typing import Tuple

import tensorflow as tf
from tensorflow import keras

from config import Config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Augmentation Layer Factories
# ─────────────────────────────────────────────────────────────────────────────

def build_train_augmentation(config: Config = Config) -> keras.Sequential:
    """Build a Keras Sequential augmentation pipeline for the training set.

    The pipeline applies stochastic spatial and photometric transforms that
    simulate common X-ray acquisition variability without introducing
    clinically unrealistic artifacts.

    Pipeline (in order):
        1. RandomFlip (horizontal) — mirrors left/right lung orientation.
        2. RandomRotation (±10°)   — compensates for patient positioning.
        3. RandomZoom (±10%)       — accounts for variable detector distances.
        4. RandomContrast (0.1)    — simulates different exposure levels.
        5. Rescaling (1./255)      — normalise to [0, 1].

    Args:
        config (Config): Configuration class with augmentation hyperparameters.

    Returns:
        keras.Sequential: A non-trainable Keras model acting as a preprocessing
            layer that can be inserted into the full model graph.

    Example:
        >>> aug = build_train_augmentation()
        >>> aug(batch_of_images, training=True)
    """
    augmentation = keras.Sequential(
        [
            # ── Spatial augmentations ─────────────────────────────────────────
            keras.layers.RandomFlip(
                mode=config.RANDOM_FLIP,
                name="random_flip",
            ),
            keras.layers.RandomRotation(
                factor=config.RANDOM_ROTATION,     # fraction of 2π
                fill_mode="reflect",
                name="random_rotation",
            ),
            keras.layers.RandomZoom(
                height_factor=(-config.RANDOM_ZOOM, config.RANDOM_ZOOM),
                width_factor=(-config.RANDOM_ZOOM, config.RANDOM_ZOOM),
                fill_mode="reflect",
                name="random_zoom",
            ),
            # ── Photometric augmentations ─────────────────────────────────────
            keras.layers.RandomContrast(
                factor=config.RANDOM_CONTRAST,
                name="random_contrast",
            ),
            # ── Normalisation (always last) ───────────────────────────────────
            keras.layers.Rescaling(scale=1.0 / 255.0, name="rescaling"),
        ],
        name="train_augmentation",
    )
    logger.debug("Training augmentation pipeline built.")
    return augmentation


def build_inference_preprocessing() -> keras.Sequential:
    """Build a minimal preprocessing pipeline for validation and test sets.

    Only rescaling is applied — no stochastic transforms — to ensure
    deterministic, reproducible evaluation metrics.

    Returns:
        keras.Sequential: A Keras Sequential model containing only Rescaling.

    Example:
        >>> preproc = build_inference_preprocessing()
        >>> preproc(batch_of_images, training=False)
    """
    inference_preproc = keras.Sequential(
        [
            keras.layers.Rescaling(scale=1.0 / 255.0, name="rescaling"),
        ],
        name="inference_preprocessing",
    )
    logger.debug("Inference preprocessing pipeline built.")
    return inference_preproc


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Pipeline Application
# ─────────────────────────────────────────────────────────────────────────────

def apply_preprocessing(
    dataset: tf.data.Dataset,
    augmentation_layer: keras.Sequential,
    is_training: bool,
    cache: bool = True,
) -> tf.data.Dataset:
    """Apply a Keras preprocessing/augmentation layer to a tf.data.Dataset.

    Uses tf.data.Dataset.map() for parallel preprocessing and prefetch()
    with AUTOTUNE for maximum pipeline throughput.

    Processing order:
        1. (Optional) cache() — caches decoded images in RAM after epoch 1.
        2. map(augmentation) — applies transforms (training=True/False aware).
        3. prefetch(AUTOTUNE) — overlaps data loading with GPU computation.

    Args:
        dataset (tf.data.Dataset): Raw (un-normalised) batched dataset from
            data_loader.py.  Each element must be ``(image_batch, label_batch)``.
        augmentation_layer (keras.Sequential): The preprocessing/augmentation
            pipeline to apply.
        is_training (bool): If True, stochastic augmentations are active.
            Pass False for validation/test datasets.
        cache (bool): Whether to cache the dataset after the first epoch.
            Disable for very large datasets that do not fit in RAM.

    Returns:
        tf.data.Dataset: Preprocessed, prefetched dataset ready for model.fit().

    Example:
        >>> aug = build_train_augmentation()
        >>> train_ds = apply_preprocessing(raw_train_ds, aug, is_training=True)
    """
    # Cache raw decoded images (before augmentation) for training efficiency.
    # For val/test, caching post-rescaling is fine and saves CPU cycles.
    if cache:
        dataset = dataset.cache()
        logger.debug(
            "Dataset caching enabled (%s).",
            "training" if is_training else "inference",
        )

    def _apply_aug(images: tf.Tensor, labels: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """Map function wrapper — passes training flag to augmentation layer."""
        # Cast to float32 before augmentation; Rescaling will normalise values.
        images = tf.cast(images, tf.float32)
        images = augmentation_layer(images, training=is_training)
        return images, labels

    dataset = dataset.map(_apply_aug, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)

    logger.info(
        "Preprocessing applied (training=%s, cache=%s).",
        is_training, cache,
    )
    return dataset


def build_preprocessed_datasets(
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    test_ds: tf.data.Dataset,
    config: Config = Config,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Build fully preprocessed train, val, and test datasets in one call.

    Convenience wrapper that constructs the correct augmentation layer for
    each split and returns ready-to-train datasets.

    Args:
        train_ds (tf.data.Dataset): Raw training dataset from data_loader.py.
        val_ds (tf.data.Dataset): Raw validation dataset from data_loader.py.
        test_ds (tf.data.Dataset): Raw test dataset from data_loader.py.
        config (Config): Configuration class.

    Returns:
        Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
            Preprocessed (train_ds, val_ds, test_ds).

    Example:
        >>> from data_loader import load_datasets
        >>> raw_train, raw_val, raw_test, _ = load_datasets()
        >>> train, val, test = build_preprocessed_datasets(raw_train, raw_val, raw_test)
    """
    train_aug = build_train_augmentation(config)
    val_preproc = build_inference_preprocessing()
    test_preproc = build_inference_preprocessing()

    train_ds_proc = apply_preprocessing(
        train_ds, train_aug, is_training=True, cache=config.CACHE_DATASET
    )
    val_ds_proc = apply_preprocessing(
        val_ds, val_preproc, is_training=False, cache=config.CACHE_DATASET
    )
    test_ds_proc = apply_preprocessing(
        test_ds, test_preproc, is_training=False, cache=config.CACHE_DATASET
    )

    logger.info("All three dataset splits are preprocessed and ready.")
    return train_ds_proc, val_ds_proc, test_ds_proc


if __name__ == "__main__":
    from utils import configure_logging

    configure_logging()
    # Demonstrate pipeline construction (no data required)
    aug = build_train_augmentation()
    infer = build_inference_preprocessing()
    logger.info("Train augmentation layers: %s", [l.name for l in aug.layers])
    logger.info("Inference preproc layers: %s", [l.name for l in infer.layers])
