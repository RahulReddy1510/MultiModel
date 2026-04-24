"""
utils.py — Aegis AI Phase I: Shared Utility Functions

Provides cross-cutting utilities used by multiple pipeline modules:
  - Reproducibility seed setting
  - Class distribution visualisation
  - Confusion matrix saving
  - Macro F1 computation
  - GPU / TPU hardware inspection

All functions are pure utilities — no global side-effects at import time.
"""

import logging
import os
import random
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# ── Module-level logger ───────────────────────────────────────────────────────
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Set global random seeds for Python, NumPy, and TensorFlow.

    Ensures reproducible dataset shuffling, weight initialisation, and
    dropout masks across multiple runs.  Must be called before any
    TensorFlow graph construction or dataset creation.

    Args:
        seed (int): Integer seed value. Defaults to 42.

    Example:
        >>> from utils import set_seed
        >>> set_seed(42)
    """
    # Python built-in random
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # Environment variable for hash-based randomisation
    os.environ["PYTHONHASHSEED"] = str(seed)

    # TensorFlow — imported here to avoid mandatory TF import at module level
    try:
        import tensorflow as tf  # noqa: PLC0415

        tf.random.set_seed(seed)
        logger.info("Global seed set to %d (Python / NumPy / TensorFlow).", seed)
    except ImportError:
        logger.warning(
            "TensorFlow not available; only Python and NumPy seeds were set."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation Helpers
# ─────────────────────────────────────────────────────────────────────────────

def plot_class_distribution(
    labels: List[int],
    class_names: List[str],
    title: str = "Class Distribution",
    save_path: Optional[Path] = None,
) -> None:
    """Plot and optionally save a bar chart showing per-class sample counts.

    Args:
        labels (List[int]): Integer class indices (e.g., [0, 1, 2, 0, 1, ...]).
        class_names (List[str]): Human-readable name for each class index.
        title (str): Chart title. Defaults to "Class Distribution".
        save_path (Optional[Path]): If provided, saves the figure to this path.
            Creates parent directories if they do not exist.

    Example:
        >>> plot_class_distribution([0, 0, 1, 2, 2], ["Normal", "Pneumonia", "TB"])
    """
    labels_arr = np.array(labels)
    counts = [int(np.sum(labels_arr == i)) for i in range(len(class_names))]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(class_names, counts, color=["#4C72B0", "#DD8452", "#55A868"],
                  edgecolor="white", linewidth=1.2)

    # Annotate bar heights
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(counts) * 0.01,
            str(count),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Number of Samples", fontsize=12)
    ax.set_ylim(0, max(counts) * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Class distribution chart saved to '%s'.", save_path)

    plt.show()
    plt.close(fig)


def save_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    path: Path,
    title: str = "Confusion Matrix",
) -> None:
    """Render and save a styled seaborn confusion matrix heatmap as a PNG.

    Args:
        cm (np.ndarray): Square confusion matrix of shape (N, N).
        class_names (List[str]): Ordered list of class labels for axes.
        path (Path): Destination file path for the saved PNG image.
        title (str): Plot title. Defaults to "Confusion Matrix".

    Example:
        >>> import numpy as np
        >>> cm = np.array([[50, 3, 2], [5, 48, 1], [0, 4, 45]])
        >>> save_confusion_matrix(cm, ["Normal", "Pneumonia", "TB"], Path("results/cm.png"))
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        linecolor="white",
        ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()

    fig.savefig(path, dpi=150, bbox_inches="tight")
    logger.info("Confusion matrix saved to '%s'.", path)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Metric Helpers
# ─────────────────────────────────────────────────────────────────────────────

def compute_f1(precision: float, recall: float) -> float:
    """Compute the harmonic mean (F1 score) of precision and recall.

    Handles the zero-division edge case gracefully by returning 0.0
    when both precision and recall are zero.

    Args:
        precision (float): Precision value in [0, 1].
        recall (float): Recall value in [0, 1].

    Returns:
        float: F1 score in [0, 1].

    Example:
        >>> compute_f1(0.9, 0.8)
        0.8470588235294118
    """
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * (precision * recall) / (precision + recall)


# ─────────────────────────────────────────────────────────────────────────────
# Hardware Inspection
# ─────────────────────────────────────────────────────────────────────────────

def get_gpu_info() -> None:
    """Print available GPU and TPU device information via TensorFlow.

    Lists all physical GPUs with their memory limits, and checks for
    TPU availability.  Useful for confirming hardware acceleration before
    starting a long training run.

    Example:
        >>> from utils import get_gpu_info
        >>> get_gpu_info()
    """
    try:
        import tensorflow as tf  # noqa: PLC0415

        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            logger.info("Found %d GPU(s):", len(gpus))
            for gpu in gpus:
                details = tf.config.experimental.get_device_details(gpu)
                logger.info(
                    "  GPU: %s | Name: %s",
                    gpu.name,
                    details.get("device_name", "Unknown"),
                )
        else:
            logger.warning("No GPUs detected — training will use CPU only.")

        tpus = tf.config.list_logical_devices("TPU")
        if tpus:
            logger.info("Found %d TPU logical device(s).", len(tpus))
        else:
            logger.info("No TPU devices detected.")

    except ImportError:
        logger.error("TensorFlow is not installed; cannot query device info.")


def configure_logging(level: int = logging.INFO) -> None:
    """Configure the root logger with a timestamped console handler.

    Should be called once at the entry point of each runnable script
    (train.py, evaluate.py, predict.py).  Individual modules use
    ``logging.getLogger(__name__)`` and inherit this configuration.

    Args:
        level (int): Logging level (e.g., logging.INFO, logging.DEBUG).
            Defaults to logging.INFO.

    Example:
        >>> from utils import configure_logging
        >>> configure_logging()
    """
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    logging.basicConfig(level=level, format=fmt, datefmt=datefmt)
