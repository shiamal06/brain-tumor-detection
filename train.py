"""
Training Script for the VGG16 Brain Tumor Detection Model

Expected dataset layout:
    dataset/
      yes/   (tumor-positive MRI images)
      no/    (tumor-negative MRI images)

Usage:
    python train.py --data_dir dataset --epochs 30 --batch_size 32
"""

import argparse
import os
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model import build_brain_tumor_vgg16_model


def train_model(
    dataset_dir="dataset",
    output_model_path="best_brain_tumor_vgg16.h5",
    epochs=30,
    batch_size=32,
):
    print("=" * 64)
    print("NeuroScan AI - VGG16 Brain Tumor Model Training")
    print("=" * 64)
    print(f"Dataset directory : {dataset_dir}")
    print(f"Output model path : {output_model_path}")
    print("Image resolution  : 224 x 224 x 3")

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=15,
        horizontal_flip=True,
        zoom_range=0.10,
        validation_split=0.20,
    )
    # Keep validation images unaugmented for fair evaluation.
    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=0.20,
    )

    train_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode="binary",
        subset="training",
        seed=42,
        shuffle=True,
    )

    validation_generator = val_datagen.flow_from_directory(
        dataset_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode="binary",
        subset="validation",
        seed=42,
        shuffle=False,
    )

    print(
        f"\n[INFO] Loaded {train_generator.samples} training images and "
        f"{validation_generator.samples} validation images."
    )
    print(f"[INFO] Class indices: {train_generator.class_indices}")

    model, _ = build_brain_tumor_vgg16_model(input_shape=(224, 224, 3), learning_rate=1e-4)

    callbacks = [
        ModelCheckpoint(
            filepath=output_model_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=validation_generator,
        callbacks=callbacks,
        verbose=1,
    )

    best_val_acc = max(history.history.get("val_accuracy", [0.0])) * 100.0
    print(f"\n[SUCCESS] Training finished. Best validation accuracy: {best_val_acc:.2f}%")
    print(f"[SUCCESS] Model saved to: {output_model_path}")
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VGG16 Brain Tumor Detection Model")
    parser.add_argument("--data_dir", type=str, default="dataset", help="Directory containing 'yes/' and 'no/' folders")
    parser.add_argument("--epochs", type=int, default=30, help="Maximum epochs (default: 30)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--output", type=str, default="best_brain_tumor_vgg16.h5", help="Output .h5 model file")
    args = parser.parse_args()

    yes_dir = os.path.join(args.data_dir, "yes")
    no_dir = os.path.join(args.data_dir, "no")
    if os.path.isdir(yes_dir) and os.path.isdir(no_dir):
        train_model(
            dataset_dir=args.data_dir,
            output_model_path=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
    else:
        print(f"[NOTICE] Expected folders '{yes_dir}' and '{no_dir}' were not found.")
        print("Place MRI images in dataset/yes/ and dataset/no/, then run:")
        print("  python train.py --data_dir dataset")
