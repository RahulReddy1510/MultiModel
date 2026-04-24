"""
data_loader.py — Aegis AI Phase I: Dataset Loading & Splitting

Loads chest X-ray images from a per-class directory layout and produces
three stratified tf.data.Dataset objects (train / val / test) using a
reproducible 70/15/15 split implemented with scikit-learn's StratifiedShuffleSplit.

Expected directory layout:
    data/chest_xray/
    ├── Normal/        ← class 0
    ├── Pneumonia/     ← class 1
    └── TB/            ← class 2

No images are decoded in this module — only file paths and integer labels
are gathered.  Preprocessing and augmentation are applied downstream by
preprocessing.py using .map() calls on the returned datasets.
"""

import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedShuffleSplit

from config import Config

logger = logging.getLogger(__name__)

# Supported image extensions (case-insensitive)
_SUPPORTED_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")


# ─────────────────────────────────────────────────────────────────────────────
# Internal Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _collect_image_paths_and_labels(
    data_dir: Path, class_names: List[str]
) -> Tuple[List[str], List[int]]:
    """Recursively collect image file paths and integer class labels.

    Args:
        data_dir (Path): Root directory containing one sub-folder per class.
        class_names (List[str]): Ordered list of class names; their index
            becomes the integer label.

    Returns:
        Tuple[List[str], List[int]]:
            - all_paths: List of absolute image file path strings.
            - all_labels: Corresponding integer class indices.

    Raises:
        FileNotFoundError: If ``data_dir`` does not exist.
        ValueError: If a class sub-directory listed in ``class_names`` is
            missing from ``data_dir``.
    """
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory not found: '{data_dir}'. "
            "Please create it and populate with class sub-folders."
        )

    all_paths: List[str] = []
    all_labels: List[int] = []

    for class_idx, class_name in enumerate(class_names):
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            raise ValueError(
                f"Expected class sub-directory missing: '{class_dir}'. "
                f"Available entries: {[p.name for p in data_dir.iterdir()]}"
            )

        image_files = [
            p for p in class_dir.rglob("*")
            if p.suffix.lower() in _SUPPORTED_EXTENSIONS
        ]

        if len(image_files) == 0:
            logger.warning(
                "No images found in class directory '%s'. "
                "Verify image extensions (%s).",
                class_dir,
                _SUPPORTED_EXTENSIONS,
            )

        all_paths.extend([str(p) for p in image_files])
        all_labels.extend([class_idx] * len(image_files))
        logger.info("  Class '%s' (idx=%d): %d images.", class_name, class_idx, len(image_files))

    logger.info("Total images collected: %d", len(all_paths))
    return all_paths, all_labels


def _make_tf_dataset(
    paths: List[str],
    labels: List[int],
    num_classes: int,
    image_size: Tuple[int, int],
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> tf.data.Dataset:
    """Build a raw (un-augmented) tf.data.Dataset from file paths and labels.

    Each element is a tuple ``(image_tensor, one_hot_label)`` where:
      - ``image_tensor`` has shape ``(H, W, 3)`` and dtype ``uint8`` (raw).
      - ``one_hot_label`` has shape ``(num_classes,)`` and dtype ``float32``.

    Augmentation and normalisation are applied later via preprocessing.py.

    Args:
        paths (List[str]): Absolute file path strings.
        labels (List[int]): Integer class indices aligned with ``paths``.
        num_classes (int): Total number of classes for one-hot encoding.
        image_size (Tuple[int, int]): ``(height, width)`` resize target.
        batch_size (int): Number of samples per batch.
        shuffle (bool): Whether to shuffle the dataset (training only).
        seed (int): Shuffle seed for reproducibility.

    Returns:
        tf.data.Dataset: Batched, prefetched dataset ready for pipeline mapping.
    """

    def _load_and_decode(path: tf.Tensor, label: tf.Tensor):
        """Load JPEG/PNG from disk and resize to target dimensions."""
        raw = tf.io.read_file(path)
        # decode_image handles JPEG, PNG, BMP, GIF automatically
        image = tf.image.decode_image(raw, channels=3, expand_animations=False)
        image = tf.image.resize(image, image_size)
        image = tf.cast(image, tf.uint8)  # keep uint8 — rescaling done later
        one_hot = tf.one_hot(label, depth=num_classes)
        return image, one_hot

    paths_tensor = tf.constant(paths, dtype=tf.string)
    labels_tensor = tf.constant(labels, dtype=tf.int32)

    ds = tf.data.Dataset.from_tensor_slices((paths_tensor, labels_tensor))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(_load_and_decode, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(buffer_size=tf.data.AUTOTUNE)

    return ds


def _print_split_distribution(
    labels: List[int], class_names: List[str], split_name: str
) -> None:
    """Log the per-class sample count for a given data split.

    Args:
        labels (List[int]): Integer labels in this split.
        class_names (List[str]): Human-readable class names.
        split_name (str): Display name (e.g., "Train", "Validation").
    """
    arr = np.array(labels)
    logger.info("── %s split (%d samples) ──", split_name, len(arr))
    for idx, name in enumerate(class_names):
        count = int(np.sum(arr == idx))
        pct = 100.0 * count / max(len(arr), 1)
        logger.info("     %-12s : %4d  (%.1f%%)", name, count, pct)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def load_datasets(
    config: Config = Config,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, List[int]]:
    """Load images and produce stratified train / val / test tf.data.Datasets.

    Performs a two-step StratifiedShuffleSplit:
      1. (70%) train  vs  (30%) temp
      2. (50%) val    vs  (50%) test  — so val = 15%, test = 15%

    Args:
        config (Config): Configuration class (defaults to global Config).

    Returns:
        Tuple containing:
            - train_ds (tf.data.Dataset): Training set with shuffling enabled.
            - val_ds (tf.data.Dataset): Validation set (no shuffle).
            - test_ds (tf.data.Dataset): Test set (no shuffle).
            - train_labels (List[int]): Integer labels of the training split,
              needed for class_weight computation in train.py.

    Raises:
        FileNotFoundError: If the data directory does not exist.
        ValueError: If class sub-directories are missing or contain no images.
    """
    logger.info("Loading dataset from '%s' …", config.DATA_DIR)
    logger.info("Classes: %s", config.CLASS_NAMES)

    all_paths, all_labels = _collect_image_paths_and_labels(
        Path(config.DATA_DIR), config.CLASS_NAMES
    )

    all_paths_arr = np.array(all_paths)
    all_labels_arr = np.array(all_labels, dtype=np.int32)

    # ── Split 1: train vs (val + test) ───────────────────────────────────────
    splitter1 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=config.VAL_SPLIT + config.TEST_SPLIT,
        random_state=config.RANDOM_SEED,
    )
    train_idx, temp_idx = next(splitter1.split(all_paths_arr, all_labels_arr))

    train_paths = all_paths_arr[train_idx].tolist()
    train_labels = all_labels_arr[train_idx].tolist()
    temp_paths = all_paths_arr[temp_idx]
    temp_labels = all_labels_arr[temp_idx]

    # ── Split 2: val vs test (50/50 of the 30% temp) ─────────────────────────
    val_frac_of_temp = config.VAL_SPLIT / (config.VAL_SPLIT + config.TEST_SPLIT)
    splitter2 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=1.0 - val_frac_of_temp,
        random_state=config.RANDOM_SEED,
    )
    val_idx, test_idx = next(splitter2.split(temp_paths, temp_labels))

    val_paths = temp_paths[val_idx].tolist()
    val_labels = temp_labels[val_idx].tolist()
    test_paths = temp_paths[test_idx].tolist()
    test_labels = temp_labels[test_idx].tolist()

    # ── Print class distributions ─────────────────────────────────────────────
    logger.info("Dataset split summary (seed=%d):", config.RANDOM_SEED)
    _print_split_distribution(train_labels, config.CLASS_NAMES, "Train")
    _print_split_distribution(val_labels, config.CLASS_NAMES, "Validation")
    _print_split_distribution(test_labels, config.CLASS_NAMES, "Test")

    # ── Build tf.data.Dataset objects ────────────────────────────────────────
    train_ds = _make_tf_dataset(
        train_paths, train_labels,
        config.NUM_CLASSES, config.IMAGE_SIZE,
        config.BATCH_SIZE, shuffle=True, seed=config.RANDOM_SEED,
    )
    val_ds = _make_tf_dataset(
        val_paths, val_labels,
        config.NUM_CLASSES, config.IMAGE_SIZE,
        config.BATCH_SIZE, shuffle=False, seed=config.RANDOM_SEED,
    )
    test_ds = _make_tf_dataset(
        test_paths, test_labels,
        config.NUM_CLASSES, config.IMAGE_SIZE,
        config.BATCH_SIZE, shuffle=False, seed=config.RANDOM_SEED,
    )

    logger.info(
        "Datasets ready — Train: %d | Val: %d | Test: %d samples.",
        len(train_labels), len(val_labels), len(test_labels),
    )

    return train_ds, val_ds, test_ds, train_labels


if __name__ == "__main__":
    from utils import configure_logging

    configure_logging()
    train_ds, val_ds, test_ds, train_labels = load_datasets()
    # Quick sanity check: inspect one batch
    for images, labels in train_ds.take(1):
        logger.info("Sample batch — images: %s  labels: %s", images.shape, labels.shape)
