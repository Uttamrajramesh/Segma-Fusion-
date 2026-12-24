from pathlib import Path
import sys
import math
import random

import cv2
import numpy as np
import tensorflow as tf

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "Dataset" / "DeepGlobe"
TRAIN_DIR = DATASET_DIR / "train"
MODEL_DIR = PROJECT_DIR / "models"

filepath=str(
    MODEL_DIR / "segmafusion_unet_focal.keras"
),

# Training settings
IMAGE_SIZE = 256
NUM_CLASSES = 7
BATCH_SIZE = 2
EPOCHS = 15

# Import U-Net model
sys.path.insert(0, str(Path(__file__).resolve().parent))
from unet_model import build_unet

# DeepGlobe class colours
COLOR_TO_CLASS = {
    (0, 255, 255): 0,
    (255, 255, 0): 1,
    (255, 0, 255): 2,
    (0, 255, 0): 3,
    (0, 0, 255): 4,
    (255, 255, 255): 5,
    (0, 0, 0): 6
}

# Class pixel counts from all 803 training masks
CLASS_COUNTS = np.array([
    5683728,
    30386441,
    4465114,
    5872809,
    1743283,
    4447213,
    26820
], dtype=np.float64)

# Calculate capped class weights
class_weights = np.sqrt(
    CLASS_COUNTS.sum() / (NUM_CLASSES * CLASS_COUNTS)
)

CLASS_WEIGHTS = np.clip(class_weights, 0.5, 5.0).astype(np.float32)

print("Class weights:", CLASS_WEIGHTS)


def load_image_and_mask(image_path):
    image_path = Path(image_path)

    mask_path = TRAIN_DIR / (
        image_path.stem.replace("_sat", "") + "_mask.png"
    )

    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path))

    if image is None or mask is None:
        raise ValueError(f"Unable to load: {image_path.name}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)

    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    mask = cv2.resize(
        mask,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    image = image.astype(np.float32) / 255.0

    labels = np.full(
        mask.shape[:2],
        6,
        dtype=np.uint8
    )

    for color, class_id in COLOR_TO_CLASS.items():
        matches = np.all(mask == color, axis=-1)
        labels[matches] = class_id

    # Assign a weight to every pixel
    pixel_weights = CLASS_WEIGHTS[labels]

    return image, labels, pixel_weights


def data_generator(image_paths):
    for image_path in image_paths:
        yield load_image_and_mask(image_path)


@tf.keras.utils.register_keras_serializable()
def sparse_focal_loss(y_true, y_pred):

    y_true = tf.cast(y_true, tf.int32)

    cross_entropy = tf.keras.losses.sparse_categorical_crossentropy(
        y_true, y_pred
    )

    one_hot_labels = tf.one_hot(
        y_true, depth=NUM_CLASSES
    )

    true_class_probability = tf.reduce_sum(
        y_pred * one_hot_labels, axis=-1
    )

    gamma = 2.0

    focal_factor = tf.pow(
        1.0 - true_class_probability, gamma
    )

    return focal_factor * cross_entropy

    one_hot_labels = tf.one_hot(
        y_true, depth=NUM_CLASSES
    )

    true_class_probability = tf.reduce_sum(
        y_pred * one_hot_labels, axis=-1
    )

    gamma = 2.0

    focal_factor = tf.pow(
        1.0 - true_class_probability, gamma
    )

    return focal_factor * cross_entropy


def main():

    print("\nPreparing all DeepGlobe training images...")

    image_paths = sorted(TRAIN_DIR.glob("*_sat.jpg"))

    valid_pairs = [
        path for path in image_paths
        if (
            TRAIN_DIR /
            f"{path.stem.replace('_sat', '')}_mask.png"
        ).exists()
    ]

    if len(valid_pairs) < 2:
        raise ValueError("Not enough image-mask pairs.")

    random.Random(42).shuffle(valid_pairs)

    print("Total image-mask pairs:", len(valid_pairs))

    split_index = int(len(valid_pairs) * 0.8)

    train_paths = valid_pairs[:split_index]
    val_paths = valid_pairs[split_index:]

    print("Training images:", len(train_paths))
    print("Validation images:", len(val_paths))

    output_signature = (
        tf.TensorSpec(
            shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
            dtype=tf.float32
        ),
        tf.TensorSpec(
            shape=(IMAGE_SIZE, IMAGE_SIZE),
            dtype=tf.uint8
        ),
        tf.TensorSpec(
            shape=(IMAGE_SIZE, IMAGE_SIZE),
            dtype=tf.float32
        )
    )

    train_dataset = tf.data.Dataset.from_generator(
        lambda: data_generator(train_paths),
        output_signature=output_signature
    )

    val_dataset = tf.data.Dataset.from_generator(
        lambda: data_generator(val_paths),
        output_signature=output_signature
    )

    train_dataset = (
        train_dataset
        .shuffle(len(train_paths), seed=42)
        .batch(BATCH_SIZE)
        .repeat()
        .prefetch(tf.data.AUTOTUNE)
    )

    val_dataset = (
        val_dataset
        .batch(BATCH_SIZE)
        .repeat()
        .prefetch(tf.data.AUTOTUNE)
    )

    steps_per_epoch = math.ceil(
        len(train_paths) / BATCH_SIZE
    )

    validation_steps = math.ceil(
        len(val_paths) / BATCH_SIZE
    )

    print("\nBuilding U-Net model...")

    model = build_unet(
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        num_classes=NUM_CLASSES
    )
    model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss=sparse_focal_loss,
    metrics=["sparse_categorical_accuracy"]
)

    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(
                MODEL_DIR / "segmafusion_unet_weighted.keras"
            ),
            monitor="val_loss",
            save_best_only=True
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        )
    ]

    print("\nStarting improved U-Net training...")

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks
    )

    final_path = (
    MODEL_DIR / "segmafusion_unet_focal_final.keras"
)

    model.save(final_path)

    print("\nTraining completed!")
    print("Final model saved:", final_path)


if __name__ == "__main__":
    main()