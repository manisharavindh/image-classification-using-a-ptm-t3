"""Beginner-friendly image classification using a small pretrained PyTorch model.

This script loads MobileNetV3-Small (pretrained on ImageNet-1K), runs it on the
sample images in `sample_images/`, prints the top-3 predicted labels for each
image, and saves a labeled summary grid to `predictions.png`.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Use a non-interactive backend so saving images works anywhere
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

# Folders and files relative to this script
PROJECT_DIR = Path(__file__).resolve().parent
IMAGE_DIR = PROJECT_DIR / "sample_images"
OUTPUT_GRID = PROJECT_DIR / "predictions.png"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
TOP_K = 3


def load_model():
    """Load the pretrained MobileNetV3-Small model, transforms, and class labels."""
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)
    model.eval()  # Switch off training-only behaviors (like dropout)

    preprocess = weights.transforms()
    labels = weights.meta["categories"]
    return model, preprocess, labels


def classify_image(image_path, model, preprocess, labels, top_k=TOP_K):
    """Run the model on one image and return its top-k (label, confidence) pairs."""
    image = Image.open(image_path).convert("RGB")

    # Apply the exact preprocessing used during training, then add a batch dimension
    input_tensor = preprocess(image).unsqueeze(0)

    # Disable gradient tracking since we are only making predictions, not training
    with torch.inference_mode():
        logits = model(input_tensor)[0]
        probabilities = torch.nn.functional.softmax(logits, dim=0)

    top_probs, top_indices = torch.topk(probabilities, k=top_k)
    predictions = [
        (labels[idx.item()], prob.item() * 100.0)
        for prob, idx in zip(top_probs, top_indices)
    ]
    return image, predictions


def save_prediction_grid(results, output_path):
    """Save a side-by-side grid showing each image with its top predicted label."""
    count = len(results)
    cols = min(count, 5)
    rows = (count + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.8 * rows))
    axes = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for ax, (image_path, image, predictions) in zip(axes, results):
        top_label, top_conf = predictions[0]
        ax.imshow(image)
        ax.set_title(
            f"{top_label}\n({top_conf:.1f}% confidence)",
            fontsize=11,
            fontweight="bold",
            pad=8,
        )
        ax.set_xlabel(image_path.name, fontsize=9, color="#555555", labelpad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#cccccc")

    # Hide any unused subplot cells
    for ax in axes[count:]:
        ax.axis("off")

    fig.suptitle(
        "Image Classification with Pretrained MobileNetV3-Small (ImageNet-1K)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    image_paths = sorted(
        path
        for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No sample images found in {IMAGE_DIR}")

    print("Loading pretrained MobileNetV3-Small model...")
    model, preprocess, labels = load_model()
    print(f"Ready! Recognizing {len(labels):,} ImageNet categories.\n")

    results = []
    for image_path in image_paths:
        image, predictions = classify_image(image_path, model, preprocess, labels)
        results.append((image_path, image, predictions))

        print(f"Image: {image_path.name}")
        for rank, (label, confidence) in enumerate(predictions, start=1):
            print(f"  {rank}. {label:<24} {confidence:5.1f}%")
        print()

    save_prediction_grid(results, OUTPUT_GRID)
    print(f"Saved visual prediction summary to: {OUTPUT_GRID.name}")


if __name__ == "__main__":
    main()
