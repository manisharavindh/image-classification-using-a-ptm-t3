# Image Classification Using a Pretrained Model

A beginner-friendly Python project that classifies a small set of sample images using **MobileNetV3-Small**, a lightweight pretrained neural network from PyTorch (`torchvision`).

![Sample image predictions](predictions.png)

## What's Inside

- `classify_images.py` — Loads the pretrained model, classifies each image in `sample_images/`, prints the top-3 predicted labels in the terminal, and saves `predictions.png`.
- `sample_images/` — A small dataset of 5 sample photographs (`banana.jpg`, `coffee_mug.jpg`, `golden_retriever.jpg`, `sports_car.jpg`, `tabby_cat.jpg`).
- `predictions.png` — Visual summary grid showing each image alongside its top predicted label and confidence score.
- `requirements.txt` — Minimal Python dependencies (`torch`, `torchvision`, `pillow`, `matplotlib`).

## How to Run

1. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Run the classification script:

   ```bash
   python3 classify_images.py
   ```

The first run automatically downloads the pretrained MobileNetV3-Small weights (~9.8 MB) and caches them locally.

> To try your own images, drop `.jpg`, `.jpeg`, `.png`, or `.webp` files into `sample_images/` and run the script again.

## Sample Results

| Image | Top Prediction | Confidence | Runner-Up Predictions |
| :--- | :--- | ---: | :--- |
| `banana.jpg` | `banana` | 99.9% | `butternut squash` (0.1%), `spaghetti squash` (0.0%) |
| `coffee_mug.jpg` | `coffee mug` | 74.2% | `cup` (14.3%), `espresso` (10.1%) |
| `golden_retriever.jpg` | `golden retriever` | 99.3% | `Labrador retriever` (0.3%), `redbone` (0.2%) |
| `sports_car.jpg` | `sports car` | 72.5% | `racer` (13.7%), `convertible` (10.4%) |
| `tabby_cat.jpg` | `tabby` | 51.1% | `tiger cat` (28.3%), `Egyptian cat` (18.7%) |

## How the Pretrained Model Works (In Plain English)

Instead of teaching a computer to recognize objects from scratch, **MobileNetV3-Small** already learned how to do that by studying over a million labeled photos from the **ImageNet-1K** dataset (covering 1,000 everyday categories like animals, food, vehicles, and household items). Because it only has about **2.5 million parameters**, it is small and fast enough to run easily on a regular laptop CPU.

When we pass a new photo into the script, four things happen:

1. **Preprocessing (`weights.transforms()`):** The image is resized, cropped, and its pixel colors are scaled to match the exact format the model saw during training.
2. **Feature extraction (convolutional layers):** Early layers act like simple pattern detectors, spotting edges, colors, and textures. Deeper layers combine those simple patterns into bigger visual clues—like fur, wheels, mug handles, or curved yellow shapes.
3. **Scoring (raw logits):** A final classification layer weighs all the detected visual clues and assigns a score to each of the 1,000 ImageNet categories.
4. **Probabilities (`softmax`):** `softmax` turns those raw scores into percentages that add up to 100%, so the script can simply pick and display the top-3 highest-scoring labels.
