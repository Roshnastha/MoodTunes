"""
Train the Facial Emotion CNN on the FER2013 dataset.

Usage
-----
1. Download FER2013 from Kaggle:
       https://www.kaggle.com/datasets/msambare/fer2013
   Place the extracted CSV at:  data/fer2013.csv

2. Run:
       python train_facial_model.py

3. The trained weights are saved to:
       data/facial_emotion_model.h5

FER2013 CSV format
------------------
    emotion  |  pixels                      | Usage
    ---------|------------------------------|-------
    0-6      | space-separated pixel vals   | Training / PublicTest / PrivateTest

Emotion label mapping (FER2013)
--------------------------------
    0: Angry  1: Disgust  2: Fear  3: Happy
    4: Sad    5: Surprise 6: Neutral
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR, EMOTIONS, FACIAL_MODEL_PATH, IMG_CHANNELS, IMG_SIZE
from models.facial_emotion import build_model

# ─── FER2013 label → our EMOTIONS index ──────────────────────────────────
FER_TO_EMOTION = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral",
}

EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}

# ─── Hyperparameters ─────────────────────────────────────────────────────
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 1e-3
AUGMENT = True


def load_fer2013(csv_path: str):
    """Load FER2013 CSV and return (X_train, y_train, X_val, y_val)."""
    print(f"[Train] Loading FER2013 from {csv_path} …")
    df = pd.read_csv(csv_path)

    X, y = [], []
    for _, row in df.iterrows():
        pixels = np.array(row["pixels"].split(), dtype="float32")
        pixels = pixels.reshape(IMG_SIZE, IMG_SIZE, IMG_CHANNELS) / 255.0

        fer_label = int(row["emotion"])
        emotion_name = FER_TO_EMOTION[fer_label]
        label_idx = EMOTION_TO_IDX[emotion_name]

        X.append(pixels)
        y.append(label_idx)

    X = np.array(X, dtype="float32")
    y = np.array(y, dtype="int32")

    # One-hot encode
    from tensorflow.keras.utils import to_categorical
    y_cat = to_categorical(y, num_classes=len(EMOTIONS))

    X_train, X_val, y_train, y_val = train_test_split(
        X, y_cat, test_size=0.15, random_state=42, stratify=y
    )
    print(f"[Train] Train: {len(X_train)}, Val: {len(X_val)}")
    return X_train, y_train, X_val, y_val


def make_data_generators(X_train, y_train, X_val, y_val):
    """Wrap numpy arrays in Keras data generators."""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    if AUGMENT:
        train_gen = ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
        )
    else:
        train_gen = ImageDataGenerator()

    val_gen = ImageDataGenerator()

    train_it = train_gen.flow(X_train, y_train, batch_size=BATCH_SIZE)
    val_it = val_gen.flow(X_val, y_val, batch_size=BATCH_SIZE, shuffle=False)
    return train_it, val_it


def train():
    import tensorflow as tf
    from tensorflow.keras.callbacks import (
        EarlyStopping,
        ModelCheckpoint,
        ReduceLROnPlateau,
    )

    csv_path = os.path.join(DATA_DIR, "fer2013.csv")
    if not os.path.exists(csv_path):
        print(
            f"[Train] ERROR: FER2013 CSV not found at {csv_path}.\n"
            "Download from https://www.kaggle.com/datasets/msambare/fer2013"
        )
        sys.exit(1)

    X_train, y_train, X_val, y_val = load_fer2013(csv_path)
    train_it, val_it = make_data_generators(X_train, y_train, X_val, y_val)

    model = build_model()
    model.summary()

    # Update optimizer learning rate
    tf.keras.backend.set_value(model.optimizer.learning_rate, LEARNING_RATE)

    callbacks = [
        ModelCheckpoint(
            FACIAL_MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
    ]

    print(f"\n[Train] Starting training for {EPOCHS} epochs …")
    history = model.fit(
        train_it,
        validation_data=val_it,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    # Evaluation
    loss, acc = model.evaluate(val_it, verbose=0)
    print(f"\n[Train] Final validation accuracy: {acc * 100:.2f}%")
    print(f"[Train] Model saved to: {FACIAL_MODEL_PATH}")
    return history


if __name__ == "__main__":
    train()
