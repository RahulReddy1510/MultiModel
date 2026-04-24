"""
gradcam.py — Aegis AI Phase I: Grad-CAM Explainability

Implements Gradient-weighted Class Activation Mapping (Selvaraju et al., 2017)
for visualising which regions of a chest X-ray drive the model's prediction.

Three public functions:
  1. generate_gradcam     — computes the normalised heatmap.
  2. overlay_gradcam      — blends the heatmap over the original image.
  3. explain_prediction   — end-to-end: load → predict → heatmap → save.

All output images are saved to ``config.GRADCAM_DIR``.

The Grad-CAM implementation uses tf.GradientTape to differentiate
the predicted class score with respect to the activations of the last
convolutional layer, providing spatially-resolved importance weights.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from config import Config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Core Grad-CAM Algorithm
# ─────────────────────────────────────────────────────────────────────────────

def generate_gradcam(
    model: tf.keras.Model,
    img_array: np.ndarray,
    class_index: int,
    last_conv_layer_name: str,
) -> np.ndarray:
    """Compute a Grad-CAM saliency heatmap for a given class and image.

    Algorithm:
      1. Build a sub-model that outputs (conv_feature_maps, final_predictions).
      2. Use tf.GradientTape to record the forward pass.
      3. Differentiate the target class score w.r.t. the feature maps.
      4. Pool the gradients spatially (global average) to get channel weights.
      5. Linearly combine feature map channels using those weights.
      6. Apply ReLU to keep only positive activations.
      7. Normalise the resulting map to [0, 1].

    Args:
        model (tf.keras.Model): Trained Aegis classification model.
        img_array (np.ndarray): Preprocessed image array of shape
            ``(1, H, W, 3)`` with pixel values in [0, 1].
        class_index (int): Index of the target class to explain
            (e.g., 1 for Pneumonia).
        last_conv_layer_name (str): Name of the last convolutional layer
            in the model.  For ResNet50 use ``'conv5_block3_out'``;
            for MobileNetV2 use ``'Conv_1'``.

    Returns:
        np.ndarray: 2D heatmap of shape ``(h, w)`` normalised to [0, 1],
            where higher values indicate higher importance for the prediction.

    Raises:
        ValueError: If ``last_conv_layer_name`` is not found in the model.

    Example:
        >>> heatmap = generate_gradcam(model, img_arr, class_index=1,
        ...                            last_conv_layer_name='conv5_block3_out')
    """
    # Locate the target convolutional layer
    try:
        last_conv_layer = model.get_layer(last_conv_layer_name)
    except ValueError:
        # The layer might be nested inside a sub-model (e.g., the base backbone)
        last_conv_layer = None
        for layer in model.layers:
            if isinstance(layer, tf.keras.Model):
                try:
                    last_conv_layer = layer.get_layer(last_conv_layer_name)
                    break
                except ValueError:
                    continue

    if last_conv_layer is None:
        available = [l.name for l in model.layers]
        raise ValueError(
            f"Layer '{last_conv_layer_name}' not found in model. "
            f"Available top-level layers: {available}"
        )

    # Build Grad-CAM using tf.GradientTape on the full model.
    # Strategy: run a forward pass through the full model, intercept the
    # conv layer output as a watched variable, and differentiate the class
    # score w.r.t. that intermediate tensor.
    #
    # We find the backbone sub-model (if nested) and build a mini-model from
    # the backbone inputs to the conv layer output.  Then we chain it with the
    # rest of the model in a single tape.

    img_tensor = tf.cast(img_array, tf.float32)

    # Check if the conv layer is nested inside a sub-model
    backbone_submodel = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            try:
                layer.get_layer(last_conv_layer_name)
                backbone_submodel = layer
                break
            except ValueError:
                continue

    if backbone_submodel is not None:
        # Build a mini-model: backbone_input → conv_layer_output
        conv_mini_model = tf.keras.models.Model(
            inputs=backbone_submodel.inputs,
            outputs=backbone_submodel.get_layer(last_conv_layer_name).output,
            name="conv_extractor",
        )

        with tf.GradientTape() as tape:
            # Run backbone up to the conv layer; mark output as watched
            conv_outputs = conv_mini_model(img_tensor, training=False)
            tape.watch(conv_outputs)
            # Run full model to get final predictions
            predictions = model(img_tensor, training=False)
            class_score = predictions[:, class_index]

        grads = tape.gradient(class_score, conv_outputs)
    else:
        # Flat model: the conv layer is at the top level
        conv_mini_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=last_conv_layer.output,
            name="conv_extractor",
        )
        with tf.GradientTape() as tape:
            conv_outputs = conv_mini_model(img_tensor, training=False)
            tape.watch(conv_outputs)
            predictions = model(img_tensor, training=False)
            class_score = predictions[:, class_index]

        grads = tape.gradient(class_score, conv_outputs)

    if grads is None:
        logger.warning(
            "GradientTape returned None gradients for class %d. "
            "Returning zero heatmap.", class_index
        )
        # Return a zero heatmap so the pipeline doesn't crash
        return np.zeros(conv_outputs.shape[1:3], dtype=np.float32)

    # Pool gradients across spatial dimensions -> (C,) importance per channel
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight feature maps by channel importance -> (h, w, C)
    conv_outputs_np = conv_outputs[0].numpy()    # (h, w, C)
    pooled_grads_np = pooled_grads.numpy()        # (C,)

    # Vectorised channel weighting
    cam = np.dot(conv_outputs_np, pooled_grads_np)  # (h, w)

    # Apply ReLU: only positive activations matter for the target class
    cam = np.maximum(cam, 0)

    # Normalise to [0, 1]
    cam_max = np.max(cam)
    if cam_max > 0:
        cam = cam / cam_max
    else:
        logger.warning(
            "Grad-CAM produced an all-zero heatmap for class %d. "
            "The model may be predicting with near-zero gradient.",
            class_index,
        )

    return cam  # shape: (h, w)


# ─────────────────────────────────────────────────────────────────────────────
# Overlay Helper
# ─────────────────────────────────────────────────────────────────────────────

def overlay_gradcam(
    original_img: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """Resize the Grad-CAM heatmap and overlay it on the original image.

    Steps:
      1. Resize heatmap to match image spatial dimensions (bilinear interpolation).
      2. Apply jet colormap (blue=low, red=high importance).
      3. Alpha-blend colormap with original image.

    Args:
        original_img (np.ndarray): Original image as uint8 or float32 array
            of shape ``(H, W, 3)``.  Values can be in [0, 255] or [0, 1];
            the function normalises automatically.
        heatmap (np.ndarray): 2D Grad-CAM heatmap of shape ``(h, w)``
            normalised to [0, 1].
        alpha (float): Blend weight for the heatmap overlay.  0 = original
            image only, 1 = heatmap only.  Defaults to 0.4.

    Returns:
        np.ndarray: Blended image as uint8 array of shape ``(H, W, 3)``.

    Example:
        >>> overlay = overlay_gradcam(original_img, heatmap, alpha=0.4)
    """
    # Normalise original image to uint8 [0, 255]
    img = original_img.copy()
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)

    h, w = img.shape[:2]

    # Resize heatmap to match image dimensions
    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)

    # Convert to 0-255 and apply jet colormap → (H, W, 3) BGR
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    # cv2 works in BGR; convert to RGB for matplotlib consistency
    heatmap_colored_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Alpha blend: overlay = alpha * heatmap + (1 - alpha) * image
    overlay = cv2.addWeighted(
        heatmap_colored_rgb, alpha,
        img, 1.0 - alpha,
        0,
    )
    return overlay  # uint8 (H, W, 3)


# ─────────────────────────────────────────────────────────────────────────────
# End-to-End Explanation Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def explain_prediction(
    model: tf.keras.Model,
    img_path: str,
    config: Config = Config,
    save_filename: Optional[str] = None,
) -> Tuple[str, float, np.ndarray, Path]:
    """Generate a full Grad-CAM explanation for a single chest X-ray image.

    Pipeline:
      1. Load and preprocess the image from disk.
      2. Run model inference to get predicted class and confidence.
      3. Generate Grad-CAM heatmap for the predicted class.
      4. Create overlay image.
      5. Save a 3-panel figure: [Original | Heatmap | Overlay].

    Args:
        model (tf.keras.Model): Trained Aegis model.
        img_path (str): Absolute or relative path to the input X-ray image.
        config (Config): Configuration class.
        save_filename (Optional[str]): Custom filename for the saved PNG.
            If None, uses the source image's stem name.

    Returns:
        Tuple:
            - predicted_class (str): Human-readable class label.
            - confidence (float): Confidence score in [0, 1].
            - heatmap (np.ndarray): Raw Grad-CAM heatmap array.
            - output_path (Path): Path where the Grad-CAM figure was saved.

    Raises:
        FileNotFoundError: If ``img_path`` does not exist.

    Example:
        >>> label, conf, hmap, path = explain_prediction(model, "xray.jpg", Config)
        >>> print(f"Predicted: {label} ({conf:.1%})")
    """
    img_path = Path(img_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: '{img_path}'")

    # ── Load & Preprocess ─────────────────────────────────────────────────────
    raw = tf.io.read_file(str(img_path))
    original_img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    original_img = tf.image.resize(original_img, config.IMAGE_SIZE)
    original_img_np = original_img.numpy().astype(np.uint8)  # (H, W, 3) uint8

    # Normalise for model input
    img_normalised = tf.cast(original_img, tf.float32) / 255.0
    img_batch = tf.expand_dims(img_normalised, axis=0)  # (1, H, W, 3)

    # ── Inference ─────────────────────────────────────────────────────────────
    predictions = model.predict(img_batch, verbose=0)  # (1, NUM_CLASSES)
    predicted_idx = int(np.argmax(predictions[0]))
    confidence = float(predictions[0][predicted_idx])
    predicted_class = config.CLASS_NAMES[predicted_idx]

    logger.info(
        "Grad-CAM target: class '%s' (idx=%d, confidence=%.2f%%)",
        predicted_class, predicted_idx, confidence * 100,
    )

    # ── Generate Grad-CAM ─────────────────────────────────────────────────────
    last_conv_name = config.gradcam_layer()
    heatmap = generate_gradcam(
        model=model,
        img_array=img_batch.numpy(),
        class_index=predicted_idx,
        last_conv_layer_name=last_conv_name,
    )

    # ── Create Overlay ────────────────────────────────────────────────────────
    overlay = overlay_gradcam(original_img_np, heatmap, alpha=0.4)

    # ── Save 3-Panel Figure ───────────────────────────────────────────────────
    gradcam_dir = Path(config.GRADCAM_DIR)
    gradcam_dir.mkdir(parents=True, exist_ok=True)

    fname = save_filename or f"{img_path.stem}_gradcam.png"
    output_path = gradcam_dir / fname

    # Create a colourmap representation of the raw heatmap for the middle panel
    heatmap_resized = cv2.resize(heatmap, tuple(reversed(config.IMAGE_SIZE)))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_colored_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f"Aegis AI — {predicted_class} ({confidence:.1%} confidence) | Grad-CAM Explanation",
        fontsize=13, fontweight="bold",
    )

    axes[0].imshow(original_img_np)
    axes[0].set_title("Original X-Ray", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(heatmap_colored_rgb)
    axes[1].set_title("Grad-CAM Heatmap", fontsize=11)
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay", fontsize=11)
    axes[2].axis("off")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info("Grad-CAM figure saved to '%s'.", output_path)
    return predicted_class, confidence, heatmap, output_path


if __name__ == "__main__":
    from utils import configure_logging

    configure_logging()
    logger.info(
        "gradcam.py loaded. Call explain_prediction(model, img_path, Config) "
        "to generate Grad-CAM explanations."
    )
