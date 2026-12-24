import tensorflow as tf
from tensorflow.keras import layers, Model


def conv_block(inputs, filters):
    """Two convolution layers with ReLU activation."""
    x = layers.Conv2D(
        filters, 3, padding="same", activation="relu"
    )(inputs)

    x = layers.Conv2D(
        filters, 3, padding="same", activation="relu"
    )(x)

    return x


def build_unet(input_shape=(256, 256, 3), num_classes=7):
    """Build a U-Net model for satellite image segmentation."""

    inputs = layers.Input(shape=input_shape)

    # Encoder
    c1 = conv_block(inputs, 32)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = conv_block(p1, 64)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = conv_block(p2, 128)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    c4 = conv_block(p3, 256)
    p4 = layers.MaxPooling2D((2, 2))(c4)

    # Bottleneck
    bottleneck = conv_block(p4, 512)

    # Decoder
    u4 = layers.Conv2DTranspose(
        256, 2, strides=2, padding="same"
    )(bottleneck)
    u4 = layers.Concatenate()([u4, c4])
    c5 = conv_block(u4, 256)

    u3 = layers.Conv2DTranspose(
        128, 2, strides=2, padding="same"
    )(c5)
    u3 = layers.Concatenate()([u3, c3])
    c6 = conv_block(u3, 128)

    u2 = layers.Conv2DTranspose(
        64, 2, strides=2, padding="same"
    )(c6)
    u2 = layers.Concatenate()([u2, c2])
    c7 = conv_block(u2, 64)

    u1 = layers.Conv2DTranspose(
        32, 2, strides=2, padding="same"
    )(c7)
    u1 = layers.Concatenate()([u1, c1])
    c8 = conv_block(u1, 32)

    # Pixel-wise class prediction
    outputs = layers.Conv2D(
        num_classes, 1, activation="softmax"
    )(c8)

    return Model(inputs, outputs, name="SegmaFusion_UNet")


if __name__ == "__main__":
    model = build_unet()

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

