from pathlib import Path
import random

import cv2
import numpy as np
import tensorflow as tf

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = PROJECT_DIR / "Dataset" / "DeepGlobe" / "train"

MODEL_PATH = (
    PROJECT_DIR / "models" /
   "segmafusion_unet_focal_final.keras"
)

IMAGE_SIZE = 256
NUM_CLASSES = 7

CLASS_NAMES = [
    "Urban land",
    "Agriculture land",
    "Rangeland",
    "Forest land",
    "Water",
    "Barren land",
    "Unknown"
]

COLOR_TO_CLASS = {
    (0, 255, 255): 0,
    (255, 255, 0): 1,
    (255, 0, 255): 2,
    (0, 255, 0): 3,
    (0, 0, 255): 4,
    (255, 255, 255): 5,
    (0, 0, 0): 6
}

# Reproduce the same validation split used during training
image_paths = sorted(TRAIN_DIR.glob("*_sat.jpg"))

valid_pairs = [
    path for path in image_paths
    if (
        TRAIN_DIR /
        f"{path.stem.replace('_sat', '')}_mask.png"
    ).exists()
]

random.Random(42).shuffle(valid_pairs)

split_index = int(len(valid_pairs) * 0.8)
val_paths = valid_pairs[split_index:]

print("Validation images:", len(val_paths))

# Load weighted U-Net model
model = tf.keras.models.load_model(MODEL_PATH)

confusion_matrix = np.zeros(
    (NUM_CLASSES, NUM_CLASSES),
    dtype=np.int64
)

print("\nEvaluating model...")

for index, image_path in enumerate(val_paths):

    mask_path = TRAIN_DIR / (
        image_path.stem.replace("_sat", "") + "_mask.png"
    )

    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path))

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)

    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    mask = cv2.resize(
        mask,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    image = image.astype(np.float32) / 255.0

    ground_truth = np.full(
        (IMAGE_SIZE, IMAGE_SIZE),
        6,
        dtype=np.uint8
    )

    for color, class_id in COLOR_TO_CLASS.items():
        ground_truth[np.all(mask == color, axis=-1)] = class_id

    prediction = model.predict(
        np.expand_dims(image, axis=0),
        verbose=0
    )

    predicted_labels = np.argmax(
        prediction[0],
        axis=-1
    )

    confusion_matrix += np.bincount(
        NUM_CLASSES * ground_truth.ravel()
        + predicted_labels.ravel(),
        minlength=NUM_CLASSES ** 2
    ).reshape(NUM_CLASSES, NUM_CLASSES)

    if (index + 1) % 20 == 0:
        print(f"Processed {index + 1}/{len(val_paths)} images")

print("\nCLASS-WISE IoU RESULTS")

ious = []

for class_id, class_name in enumerate(CLASS_NAMES):

    true_positive = confusion_matrix[class_id, class_id]

    false_positive = (
        confusion_matrix[:, class_id].sum() - true_positive
    )

    false_negative = (
        confusion_matrix[class_id, :].sum() - true_positive
    )

    union = true_positive + false_positive + false_negative

    iou = true_positive / union if union > 0 else np.nan

    ious.append(iou)

    print(f"{class_name}: {iou * 100:.2f}%")

mean_iou = np.nanmean(ious)

pixel_accuracy = (
    np.trace(confusion_matrix) /
    confusion_matrix.sum()
) * 100

print(f"\nMean IoU: {mean_iou * 100:.2f}%")
print(f"Pixel Accuracy: {pixel_accuracy:.2f}%")