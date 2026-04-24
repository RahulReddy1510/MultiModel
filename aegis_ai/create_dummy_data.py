"""
create_dummy_data.py — Aegis AI Phase I: Synthetic Data Generator

Creates 90 dummy grayscale images (30 per class) so you can verify the full
training + evaluation + prediction pipeline without real chest X-ray data.

Images are saved as JPEG files inside data/chest_xray/{Normal,Pneumonia,TB}/

Usage:
    python create_dummy_data.py
"""

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def generate_xray_like_image(
    seed: int,
    class_name: str,
    size: tuple = (224, 224),
) -> Image.Image:
    """Generate a grayscale image that loosely mimics chest X-ray appearance.

    Different classes get different visual patterns to give the model
    a meaningful (if fake) signal to learn from:
      - Normal    : uniform dark background + faint rib-like lines
      - Pneumonia : bright circular blobs (simulate consolidation)
      - TB        : small bright clusters (simulate nodules)

    Args:
        seed (int): Random seed for this image.
        class_name (str): One of 'Normal', 'Pneumonia', 'TB'.
        size (tuple): Image (width, height).

    Returns:
        PIL.Image: RGB image (converted from grayscale).
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    w, h = size

    # Base: dark noisy background
    noise = np_rng.integers(20, 60, size=(h, w), dtype=np.uint8)
    arr = noise.astype(np.float32)

    if class_name == "Normal":
        # Add faint horizontal rib-like bands
        for y_pos in np_rng.integers(20, h - 20, size=8):
            arr[y_pos : y_pos + 3, :] += np_rng.uniform(15, 35)

    elif class_name == "Pneumonia":
        # Add 2-4 large bright blobs (consolidation pattern)
        n_blobs = rng.randint(2, 4)
        for _ in range(n_blobs):
            cx = rng.randint(w // 4, 3 * w // 4)
            cy = rng.randint(h // 4, 3 * h // 4)
            radius = rng.randint(20, 45)
            yy, xx = np.ogrid[:h, :w]
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
            arr[mask] += np_rng.uniform(80, 140)

    elif class_name == "TB":
        # Add many small bright clusters (nodule pattern)
        n_clusters = rng.randint(5, 12)
        for _ in range(n_clusters):
            cx = rng.randint(10, w - 10)
            cy = rng.randint(10, h - 10)
            radius = rng.randint(4, 10)
            yy, xx = np.ogrid[:h, :w]
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
            arr[mask] += np_rng.uniform(60, 120)

    # Clip to uint8 range
    arr = np.clip(arr, 0, 255).astype(np.uint8)

    # Convert grayscale → RGB (chest X-rays are grayscale but stored as RGB)
    pil_img = Image.fromarray(arr, mode="L").convert("RGB")

    # Slight blur for realism
    pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=1))

    return pil_img


def create_dummy_dataset(
    base_dir: Path = Path("data/chest_xray"),
    class_names: list = None,
    images_per_class: int = 30,
) -> None:
    """Generate and save dummy X-ray images for all classes.

    Args:
        base_dir (Path): Root directory where class subdirs will be created.
        class_names (list): Class names. Defaults to ['Normal', 'Pneumonia', 'TB'].
        images_per_class (int): Number of images per class. Default 30.
    """
    if class_names is None:
        class_names = ["Normal", "Pneumonia", "TB"]

    print(f"\nCreating dummy dataset at '{base_dir}' ...")
    print(f"  Classes : {class_names}")
    print(f"  Images  : {images_per_class} per class ({images_per_class * len(class_names)} total)")
    print()

    for cls_idx, class_name in enumerate(class_names):
        class_dir = base_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        for i in range(images_per_class):
            seed = cls_idx * 1000 + i
            img = generate_xray_like_image(seed=seed, class_name=class_name)
            save_path = class_dir / f"{class_name.lower()}_{i:04d}.jpg"
            img.save(save_path, format="JPEG", quality=90)

        print(f"  [OK] {class_name:12s} - {images_per_class} images -> {class_dir}")

    print(f"\nDummy dataset ready. Total: {images_per_class * len(class_names)} images.")
    print("You can now run: python smoke_test.py\n")


if __name__ == "__main__":
    create_dummy_dataset()
