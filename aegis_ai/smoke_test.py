"""
smoke_test.py -- Aegis AI Phase I: End-to-End Pipeline Verification

Runs the complete pipeline (data -> preprocess -> model -> train -> evaluate ->
predict -> Grad-CAM) using a temporary 3-epoch, small-batch configuration.

This script is ONLY for verification. It temporarily overrides Config to
use fast settings so the full test completes in 1-3 minutes on CPU.

Prerequisites:
    1. pip install -r requirements.txt
    2. python create_dummy_data.py   <- generates dummy images

Usage:
    python smoke_test.py
"""

import logging
import sys
import traceback
from pathlib import Path

# -- Patch Config before any module imports it --------------------------------
# We monkey-patch class attributes so all modules pick up fast settings.
from config import Config

Config.EPOCHS = 3
Config.FINE_TUNE_EPOCHS = 2
Config.BATCH_SIZE = 8
Config.EARLY_STOP_PATIENCE = 3
Config.UNFREEZE_LAYERS = 10
Config.CACHE_DATASET = False  # Don't cache during smoke test

from utils import configure_logging, set_seed

configure_logging(logging.INFO)
logger = logging.getLogger("smoke_test")

PASS = "[PASS]"
FAIL = "[FAIL]"


def section(title):
    """Print a section header."""
    print("\n" + "=" * 65)
    print("  " + title)
    print("=" * 65)


def check_dummy_data():
    """Verify that dummy data exists (run create_dummy_data.py first)."""
    section("STEP 0 -- Checking dummy data")
    data_dir = Path(Config.DATA_DIR)
    missing = []
    for cls in Config.CLASS_NAMES:
        cls_dir = data_dir / cls
        images = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.png"))
        if not cls_dir.exists() or len(images) == 0:
            missing.append(cls)
        else:
            print(f"  {cls:12s} : {len(images)} images found  OK")

    if missing:
        print(f"\n  {FAIL} -- Missing class directories: {missing}")
        print("  -> Run:  python create_dummy_data.py\n")
        return False

    print(f"\n  {PASS} -- All class directories found.")
    return True


def test_data_loader():
    """Test that data_loader produces correctly shaped datasets."""
    section("STEP 1 -- data_loader.py")
    from data_loader import load_datasets

    train_ds, val_ds, test_ds, train_labels = load_datasets(Config)

    # Inspect one batch
    for images, labels in train_ds.take(1):
        img_shape = images.shape
        lbl_shape = labels.shape

    print(f"  Image batch shape : {img_shape}")
    print(f"  Label batch shape : {lbl_shape}")

    expected_img_h = Config.IMAGE_SIZE[0]
    expected_img_w = Config.IMAGE_SIZE[1]
    expected_classes = Config.NUM_CLASSES

    assert img_shape[1] == expected_img_h, f"Expected H={expected_img_h}, got {img_shape[1]}"
    assert img_shape[2] == expected_img_w, f"Expected W={expected_img_w}, got {img_shape[2]}"
    assert img_shape[3] == 3, "Expected 3 channels"
    assert lbl_shape[1] == expected_classes, f"Expected {expected_classes} classes"

    print(f"\n  {PASS} -- Datasets loaded and shapes verified.")
    return train_ds, val_ds, test_ds, train_labels


def test_preprocessing(train_ds, val_ds, test_ds):
    """Test that preprocessing produces normalised float values in [0,1]."""
    section("STEP 2 -- preprocessing.py")
    from preprocessing import build_preprocessed_datasets

    proc_train, proc_val, proc_test = build_preprocessed_datasets(
        train_ds, val_ds, test_ds, Config
    )

    for images, _ in proc_train.take(1):
        mn = float(images.numpy().min())
        mx = float(images.numpy().max())
        dtype = images.dtype

    print(f"  Pixel range after rescaling : [{mn:.4f}, {mx:.4f}]")
    print(f"  Dtype : {dtype}")

    assert mn >= 0.0, f"Min value {mn} < 0"
    assert mx <= 1.0 + 1e-5, f"Max value {mx} > 1.0"
    assert "float32" in str(dtype), f"Expected float32, got {dtype}"

    print(f"\n  {PASS} -- Preprocessing verified (values in [0,1], dtype float32).")
    return proc_train, proc_val, proc_test


def test_model_build():
    """Test that the model builds with correct output shape."""
    section("STEP 3 -- model.py")
    import tensorflow as tf
    import numpy as np
    from model import build_model

    model = build_model(Config)

    output_shape = model.output_shape  # (None, NUM_CLASSES)
    print(f"  Output shape : {output_shape}")
    print(f"  Total params : {model.count_params():,}")

    assert output_shape == (None, Config.NUM_CLASSES), \
        f"Expected (None, {Config.NUM_CLASSES}), got {output_shape}"

    # Quick forward pass test
    dummy_input = tf.random.uniform((1, *Config.IMAGE_SIZE, 3))
    pred = model(dummy_input, training=False)
    assert pred.shape == (1, Config.NUM_CLASSES)
    assert abs(float(tf.reduce_sum(pred)) - 1.0) < 1e-5, "Softmax probs don't sum to 1!"

    print(f"\n  {PASS} -- Model builds correctly. Softmax sums to 1.0")
    return model


def test_training(proc_train, proc_val, train_labels):
    """Test Phase 1 training (3 epochs) and Phase 2 fine-tuning (2 epochs)."""
    section("STEP 4 -- train.py (mini run: 3 + 2 epochs)")
    from train import _build_callbacks, _compile_model, _compute_class_weights
    from model import build_model, unfreeze_top_layers

    Config.ensure_dirs()
    model = build_model(Config)
    class_weights = _compute_class_weights(train_labels, Config)
    model = _compile_model(model, Config.LEARNING_RATE)
    callbacks = _build_callbacks(Config)

    print(f"\n  Phase 1 training ({Config.EPOCHS} epochs) ...")
    h1 = model.fit(
        proc_train,
        epochs=Config.EPOCHS,
        validation_data=proc_val,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    assert "accuracy" in h1.history, "No accuracy metric in training history"
    assert "val_loss" in h1.history, "No val_loss in training history"

    # Phase 2
    print(f"\n  Phase 2 fine-tuning ({Config.FINE_TUNE_EPOCHS} epochs) ...")
    model = unfreeze_top_layers(model, num_layers=Config.UNFREEZE_LAYERS)
    model = _compile_model(model, Config.FINE_TUNE_LR)

    model.fit(
        proc_train,
        epochs=Config.FINE_TUNE_EPOCHS,
        validation_data=proc_val,
        class_weight=class_weights,
        verbose=1,
    )

    # Save model for downstream tests
    model.save(str(Config.MODEL_SAVE_PATH))
    print(f"\n  Model saved -> {Config.MODEL_SAVE_PATH}")
    print(f"\n  {PASS} -- Training completed (P1 + P2). Model saved.")
    return model


def test_evaluation(model):
    """Test evaluation metrics and plot generation."""
    section("STEP 5 -- evaluate.py")
    from evaluate import run_evaluation

    results = run_evaluation(Config)

    acc = results["accuracy"]
    auc = results["auc_roc"]
    print(f"\n  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  AUC-ROC   : {auc:.4f}")

    # Check output files exist
    cm_path = Path(Config.RESULTS_DIR) / "confusion_matrix.png"
    assert cm_path.exists(), f"Confusion matrix not saved at {cm_path}"
    print(f"  confusion_matrix.png : {PASS}")

    roc_path = Path(Config.RESULTS_DIR) / "roc_curves.png"
    assert roc_path.exists(), f"ROC curves not saved at {roc_path}"
    print(f"  roc_curves.png       : {PASS}")

    print(f"\n  {PASS} -- Evaluation complete. All metric plots saved.")


def test_prediction_and_gradcam():
    """Test single-image prediction and Grad-CAM generation."""
    section("STEP 6 -- predict.py + gradcam.py")
    import tensorflow as tf
    from predict import predict_image

    # Load the saved model
    model = tf.keras.models.load_model(str(Config.MODEL_SAVE_PATH))

    # Pick the first Normal image as our test sample
    test_image_dir = Path(Config.DATA_DIR) / Config.CLASS_NAMES[0]
    sample_images = list(test_image_dir.glob("*.jpg"))
    if not sample_images:
        sample_images = list(test_image_dir.glob("*.png"))

    assert len(sample_images) > 0, f"No test images found in {test_image_dir}"
    sample_path = sample_images[0]

    print(f"  Running prediction on: {sample_path.name}")
    result = predict_image(model, str(sample_path), Config)

    assert "predicted_class" in result
    assert result["predicted_class"] in Config.CLASS_NAMES
    assert 0.0 <= result["confidence"] <= 100.0
    assert len(result["probabilities"]) == Config.NUM_CLASSES

    probs_sum = sum(result["probabilities"].values())
    assert abs(probs_sum - 100.0) < 0.5, f"Probs sum to {probs_sum}, expected ~100"

    gradcam_file = result["gradcam_path"]
    assert Path(gradcam_file).exists(), f"Grad-CAM file not saved: {gradcam_file}"

    print(f"\n  Predicted class  : {result['predicted_class']}")
    print(f"  Confidence       : {result['confidence']:.1f}%")
    print(f"  Probs sum        : {probs_sum:.1f}% (approx 100%)")
    print(f"  Grad-CAM file    : {Path(gradcam_file).name}  OK")
    print(f"\n  {PASS} -- Prediction + Grad-CAM verified.")


def print_final_summary(results):
    """Print the final pass/fail summary for all tests."""
    section("SMOKE TEST SUMMARY")
    total = len(results)
    passed = sum(1 for v in results.values() if v)
    for test_name, ok in results.items():
        status = PASS if ok else FAIL
        print(f"  {status}  {test_name}")

    print(f"\n  Result: {passed}/{total} checks passed.")
    if passed == total:
        print("\n  *** ALL CHECKS PASSED! Aegis AI pipeline is fully operational. ***")
        print("  -> Replace dummy data with real chest X-ray images and run train.py")
    else:
        print("\n  [WARNING] Some checks failed. Review the errors above.")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    set_seed(Config.RANDOM_SEED)
    Config.ensure_dirs()

    outcomes = {}

    # Step 0: data check
    if not check_dummy_data():
        sys.exit(1)
    outcomes["Dummy data present"] = True

    # Step 1: data loader
    try:
        train_ds, val_ds, test_ds, train_labels = test_data_loader()
        outcomes["data_loader.py"] = True
    except Exception:
        traceback.print_exc()
        outcomes["data_loader.py"] = False
        sys.exit(1)

    # Step 2: preprocessing
    try:
        proc_train, proc_val, proc_test = test_preprocessing(train_ds, val_ds, test_ds)
        outcomes["preprocessing.py"] = True
    except Exception:
        traceback.print_exc()
        outcomes["preprocessing.py"] = False
        sys.exit(1)

    # Step 3: model build
    try:
        model = test_model_build()
        outcomes["model.py"] = True
    except Exception:
        traceback.print_exc()
        outcomes["model.py"] = False
        sys.exit(1)

    # Step 4: training
    try:
        model = test_training(proc_train, proc_val, train_labels)
        outcomes["train.py (3+2 epochs)"] = True
    except Exception:
        traceback.print_exc()
        outcomes["train.py (3+2 epochs)"] = False

    # Step 5: evaluation
    try:
        test_evaluation(model)
        outcomes["evaluate.py"] = True
    except Exception:
        traceback.print_exc()
        outcomes["evaluate.py"] = False

    # Step 6: predict + gradcam
    try:
        test_prediction_and_gradcam()
        outcomes["predict.py + gradcam.py"] = True
    except Exception:
        traceback.print_exc()
        outcomes["predict.py + gradcam.py"] = False

    print_final_summary(outcomes)
