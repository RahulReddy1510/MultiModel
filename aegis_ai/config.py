"""
config.py — Aegis AI Phase I: Central Configuration

Defines all hyperparameters, paths, and settings used across the pipeline.
Designed to be imported by every module in the system.
Future phases (ECG, MRI, tabular) will extend or subclass this Config.
"""

from pathlib import Path


class Config:
    """Central configuration class for Aegis AI Phase I: Chest X-Ray Classification.

    All pipeline modules import from this class. No argparse is used so that
    the configuration remains serializable and importable as a module.

    Attributes:
        IMAGE_SIZE (tuple): Target (height, width) for input images.
        BATCH_SIZE (int): Number of samples per training batch.
        EPOCHS (int): Maximum training epochs for Phase 1 (feature extraction).
        FINE_TUNE_EPOCHS (int): Additional epochs for Phase 2 (fine-tuning).
        LEARNING_RATE (float): Initial Adam learning rate for Phase 1.
        FINE_TUNE_LR (float): Reduced Adam learning rate for Phase 2.
        DROPOUT_RATE (float): Dropout rate applied to the dense head.
        BASE_MODEL (str): Backbone architecture — "ResNet50" or "MobileNetV2".
        NUM_CLASSES (int): Number of output classes.
        CLASS_NAMES (list): Human-readable class labels.
        DATA_DIR (Path): Root directory containing per-class image subdirectories.
        MODEL_SAVE_PATH (Path): Destination path for the saved .keras model file.
        LOG_DIR (Path): Directory for CSV training logs.
        RESULTS_DIR (Path): Directory for evaluation plots and outputs.
        GRADCAM_DIR (Path): Sub-directory for Grad-CAM overlay images.
        TRAIN_SPLIT (float): Fraction of data used for training.
        VAL_SPLIT (float): Fraction of data used for validation.
        TEST_SPLIT (float): Fraction of data used for testing.
        RANDOM_SEED (int): Global seed for reproducibility.
        UNFREEZE_LAYERS (int): Number of top layers to unfreeze in Phase 2.
        EARLY_STOP_PATIENCE (int): EarlyStopping patience (epochs).
        LR_REDUCE_PATIENCE (int): ReduceLROnPlateau patience (epochs).
        LR_REDUCE_FACTOR (float): Multiplicative factor for LR reduction.
        PREFETCH_BUFFER (int): tf.data AUTOTUNE buffer size constant.
        CACHE_DATASET (bool): Whether to cache datasets in memory after first epoch.
    """

    # ── Image & Training Hyperparameters ──────────────────────────────────────
    IMAGE_SIZE: tuple = (224, 224)
    BATCH_SIZE: int = 32
    EPOCHS: int = 50                  # Phase 1: feature extraction ceiling
    FINE_TUNE_EPOCHS: int = 20        # Phase 2: fine-tuning additional epochs
    LEARNING_RATE: float = 1e-4       # Phase 1 Adam LR
    FINE_TUNE_LR: float = 1e-5        # Phase 2 Adam LR (10× smaller)
    DROPOUT_RATE: float = 0.4

    # ── Model Architecture ────────────────────────────────────────────────────
    BASE_MODEL: str = "ResNet50"      # Swap to "MobileNetV2" for lighter runs
    NUM_CLASSES: int = 3
    CLASS_NAMES: list = ["Normal", "Pneumonia", "TB"]
    UNFREEZE_LAYERS: int = 30         # Top-N layers to unfreeze in fine-tuning

    # ── Paths (all as pathlib.Path) ───────────────────────────────────────────
    DATA_DIR: Path = Path("data/chest_xray")
    MODEL_SAVE_PATH: Path = Path("saved_models/aegis_chest_model.keras")
    LOG_DIR: Path = Path("logs")
    RESULTS_DIR: Path = Path("results")
    GRADCAM_DIR: Path = Path("results/gradcam")

    # ── Dataset Split Ratios (must sum to 1.0) ────────────────────────────────
    TRAIN_SPLIT: float = 0.70
    VAL_SPLIT: float = 0.15
    TEST_SPLIT: float = 0.15

    # ── Reproducibility ───────────────────────────────────────────────────────
    RANDOM_SEED: int = 42

    # ── Callback Hyperparameters ──────────────────────────────────────────────
    EARLY_STOP_PATIENCE: int = 7
    LR_REDUCE_PATIENCE: int = 3
    LR_REDUCE_FACTOR: float = 0.3

    # ── tf.data Pipeline ──────────────────────────────────────────────────────
    # tf.data.AUTOTUNE is -1; stored as a symbolic constant here so modules
    # can reference it without importing TensorFlow at config import time.
    PREFETCH_BUFFER: int = -1         # -1 == tf.data.AUTOTUNE
    CACHE_DATASET: bool = True        # Cache after first epoch for speed

    # ── Augmentation Parameters ───────────────────────────────────────────────
    RANDOM_FLIP: str = "horizontal"
    RANDOM_ROTATION: float = 0.10     # ±10% of 2π ≈ ±36° — adjust if needed
    RANDOM_ZOOM: float = 0.10         # ±10%
    RANDOM_CONTRAST: float = 0.10     # contrast factor range

    # ── Grad-CAM Layer Names ──────────────────────────────────────────────────
    # These are the correct last convolutional layer names for each backbone.
    GRADCAM_LAYERS: dict = {
        "ResNet50": "conv5_block3_out",
        "MobileNetV2": "Conv_1",
    }

    @classmethod
    def gradcam_layer(cls) -> str:
        """Return the correct Grad-CAM target layer for the configured backbone.

        Returns:
            str: Name of the last convolutional layer in the base model.

        Raises:
            ValueError: If BASE_MODEL is not a recognized architecture.
        """
        if cls.BASE_MODEL not in cls.GRADCAM_LAYERS:
            raise ValueError(
                f"Unknown BASE_MODEL '{cls.BASE_MODEL}'. "
                f"Supported: {list(cls.GRADCAM_LAYERS.keys())}"
            )
        return cls.GRADCAM_LAYERS[cls.BASE_MODEL]

    @classmethod
    def ensure_dirs(cls) -> None:
        """Create all required output directories if they do not already exist.

        This must be called once at the start of training or evaluation to
        prevent FileNotFoundError when saving models, logs, and plots.
        """
        for directory in [
            cls.LOG_DIR,
            cls.RESULTS_DIR,
            cls.GRADCAM_DIR,
            cls.MODEL_SAVE_PATH.parent,
        ]:
            Path(directory).mkdir(parents=True, exist_ok=True)

    @classmethod
    def summary(cls) -> str:
        """Return a human-readable summary of key configuration values.

        Returns:
            str: Multi-line configuration summary string.
        """
        lines = [
            "=" * 60,
            "  Aegis AI — Phase I Configuration Summary",
            "=" * 60,
            f"  Base Model    : {cls.BASE_MODEL}",
            f"  Image Size    : {cls.IMAGE_SIZE}",
            f"  Num Classes   : {cls.NUM_CLASSES}  {cls.CLASS_NAMES}",
            f"  Batch Size    : {cls.BATCH_SIZE}",
            f"  Epochs P1/P2  : {cls.EPOCHS} / {cls.FINE_TUNE_EPOCHS}",
            f"  LR  P1/P2     : {cls.LEARNING_RATE} / {cls.FINE_TUNE_LR}",
            f"  Dropout Rate  : {cls.DROPOUT_RATE}",
            f"  Data Dir      : {cls.DATA_DIR}",
            f"  Model Path    : {cls.MODEL_SAVE_PATH}",
            f"  Random Seed   : {cls.RANDOM_SEED}",
            "=" * 60,
        ]
        return "\n".join(lines)
