"""
predict.py — Aegis AI Phase I: Single-Image Inference

Provides a clean, formatted inference interface for individual chest X-ray
images.  Calls the Grad-CAM explainability pipeline automatically.

Usage:
    python predict.py --image path/to/xray.jpg

    Or import and call programmatically:
        from predict import predict_image
        result = predict_image(model, "xray.jpg", Config)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import Config
from gradcam import explain_prediction


# ─────────────────────────────────────────────────────────────────────────────
# Core Prediction Function
# ─────────────────────────────────────────────────────────────────────────────

def predict_image(
    model: tf.keras.Model,
    img_path: str,
    config: Config = Config,
) -> dict:
    """Run inference on a single chest X-ray image and generate Grad-CAM.

    Loads the image, preprocesses it, runs the model, formats human-readable
    output, and calls ``explain_prediction()`` to produce a Grad-CAM overlay.

    Args:
        model (tf.keras.Model): Loaded and compiled Aegis model.
        img_path (str): Path to the chest X-ray image file.
            Supports JPEG, PNG, BMP formats.
        config (Config): Configuration class with class names and paths.

    Returns:
        dict: Result dictionary with keys:
            - ``predicted_class`` (str): Human-readable predicted class.
            - ``confidence`` (float): Confidence score as a percentage (0–100).
            - ``probabilities`` (dict): Class-name → probability% mapping.
            - ``gradcam_path`` (Path): Path to the saved Grad-CAM figure.

    Raises:
        FileNotFoundError: If the image file does not exist.
        ValueError: If the model output dimensions do not match NUM_CLASSES.

    Example:
        >>> model = tf.keras.models.load_model("saved_models/aegis_chest_model.keras")
        >>> result = predict_image(model, "samples/xray.jpg", Config)
        >>> print(result["predicted_class"])
    """
    img_path = Path(img_path)
    if not img_path.exists():
        raise FileNotFoundError(
            f"Image not found: '{img_path}'. "
            "Please provide a valid path to a chest X-ray image."
        )

    # ── Load & Preprocess ─────────────────────────────────────────────────────
    raw = tf.io.read_file(str(img_path))
    image = tf.image.decode_image(raw, channels=3, expand_animations=False)
    image = tf.image.resize(image, config.IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0          # normalise to [0, 1]
    image_batch = tf.expand_dims(image, axis=0)          # (1, H, W, 3)

    # ── Inference ─────────────────────────────────────────────────────────────
    predictions = model.predict(image_batch, verbose=0)  # (1, NUM_CLASSES)

    if predictions.shape[1] != config.NUM_CLASSES:
        raise ValueError(
            f"Model output has {predictions.shape[1]} classes, "
            f"but config.NUM_CLASSES = {config.NUM_CLASSES}. "
            "Ensure the correct model is loaded."
        )

    proba_vector = predictions[0]                         # (NUM_CLASSES,)
    predicted_idx = int(np.argmax(proba_vector))
    predicted_class = config.CLASS_NAMES[predicted_idx]
    confidence_pct = float(proba_vector[predicted_idx]) * 100.0

    # ── Format Probabilities ──────────────────────────────────────────────────
    prob_dict = {
        name: round(float(proba_vector[i]) * 100, 1)
        for i, name in enumerate(config.CLASS_NAMES)
    }

    # ── Grad-CAM Explanation ──────────────────────────────────────────────────
    _, _, _, gradcam_path = explain_prediction(
        model=model,
        img_path=str(img_path),
        config=config,
        save_filename=f"{img_path.stem}_gradcam.png",
    )

    # ── Formatted Console Output ──────────────────────────────────────────────
    prob_str = " | ".join(
        f"{name}: {pct}%" for name, pct in prob_dict.items()
    )

    print()
    print("=" * 65)
    print("  Aegis AI — Chest X-Ray Analysis Report")
    print("=" * 65)
    print(f"  Image          : {img_path.name}")
    print()
    print(
        f"  Aegis AI Diagnosis: {predicted_class.upper()} "
        f"({confidence_pct:.1f}% confidence)"
    )
    print()
    print(f"  Class Probabilities: {prob_str}")
    print()
    print(f"  Grad-CAM saved to {gradcam_path}")
    print("=" * 65)
    print()

    return {
        "predicted_class": predicted_class,
        "confidence": confidence_pct,
        "probabilities": prob_dict,
        "gradcam_path": gradcam_path,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Batch Prediction Helper
# ─────────────────────────────────────────────────────────────────────────────

def predict_batch(
    model: tf.keras.Model,
    image_paths: list,
    config: Config = Config,
) -> list:
    """Run inference on multiple images and return a list of result dicts.

    Args:
        model (tf.keras.Model): Loaded Aegis model.
        image_paths (list): List of image path strings or Path objects.
        config (Config): Configuration class.

    Returns:
        list: List of result dictionaries (same structure as ``predict_image``).
              Failed predictions are represented as ``None`` entries.

    Example:
        >>> paths = ["xray1.jpg", "xray2.jpg"]
        >>> results = predict_batch(model, paths, Config)
    """
    results = []
    for idx, path in enumerate(image_paths, start=1):
        print(f"\n[{idx}/{len(image_paths)}] Processing: {Path(path).name}")
        try:
            result = predict_image(model, str(path), config)
            results.append(result)
        except (FileNotFoundError, ValueError) as exc:
            print(f"  [ERROR] {exc}")
            results.append(None)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Aegis AI — Chest X-Ray Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python predict.py --image data/chest_xray/Normal/sample_001.jpg\n"
            "  python predict.py --image xray.png --model saved_models/aegis_chest_model.keras\n"
        ),
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input chest X-ray image.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(Config.MODEL_SAVE_PATH),
        help=f"Path to the saved .keras model file. Default: {Config.MODEL_SAVE_PATH}",
    )

    args = parser.parse_args()

    # Validate model path
    model_path = Path(args.model)
    if not model_path.exists():
        print(
            f"[ERROR] Model not found at '{model_path}'.\n"
            "        Run 'python train.py' first to generate the model.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Loading model from '{model_path}' …")
    loaded_model = tf.keras.models.load_model(str(model_path))
    print("Model loaded.\n")

    predict_image(loaded_model, args.image, Config)
