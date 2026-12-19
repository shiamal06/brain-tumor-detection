"""
Brain Tumor Detection Model Architecture (VGG16 Transfer Learning)

- Base network: VGG16 pre-trained on ImageNet (frozen, include_top=False)
- Classification head:
    * Flatten() -> (7, 7, 512) = 25,088 features
    * Dense(256, activation="relu")
    * Dropout(0.5)
    * Dense(1, activation="sigmoid")
- Optimizer: Adam (learning_rate=1e-4)
- Loss: Binary Cross-Entropy
"""

import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Dense, Dropout, Flatten, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam


def build_brain_tumor_vgg16_model(input_shape=(224, 224, 3), learning_rate=1e-4):
    """Builds and compiles the VGG16 transfer learning binary classifier."""
    base_model = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base_model.trainable = False

    inputs = Input(shape=input_shape, name="mri_input")
    x = base_model(inputs, training=False)
    x = Flatten(name="custom_flatten")(x)
    x = Dense(256, activation="relu", name="custom_dense_256")(x)
    x = Dropout(0.5, name="custom_dropout_0.5")(x)
    outputs = Dense(1, activation="sigmoid", name="tumor_output_sigmoid")(x)

    model = Model(inputs=inputs, outputs=outputs, name="VGG16_Brain_Tumor_Classifier")

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model, base_model


if __name__ == "__main__":
    model, _ = build_brain_tumor_vgg16_model()
    model.summary()
