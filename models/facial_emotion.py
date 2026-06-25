"""
Facial emotion detector.

Pipeline
--------
1. Decode base64 image  →  NumPy BGR array
2. OpenCV Haar Cascade  →  detect face bounding box
3. Crop + resize to 48×48 + grayscale + normalise  →  CNN input
4. CNN (3 Conv+MaxPool+ReLU → 2 Dense → Softmax)  →  7-class probs

The CNN weights are loaded from FACIAL_MODEL_PATH if present.
If the weights file is missing the network still runs (random weights);
a helper function build_and_save_model() creates the architecture for training.
"""

import base64
import io
import os
import urllib.request
from typing import Dict, Tuple

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:
    _CV2_AVAILABLE = False

import numpy as np
from PIL import Image

from config import (
    EMOTIONS,
    FACIAL_MODEL_PATH,
    HAAR_CASCADE_PATH,
    IMG_CHANNELS,
    IMG_SIZE,
)

# ---------------------------------------------------------------------------
# Download Haar Cascade if absent
# ---------------------------------------------------------------------------
HAAR_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/"
    "data/haarcascades/haarcascade_frontalface_default.xml"
)


def _ensure_haar_cascade():
    if os.path.exists(HAAR_CASCADE_PATH):
        return
    os.makedirs(os.path.dirname(HAAR_CASCADE_PATH), exist_ok=True)
    print("[FacialEmotion] Downloading Haar Cascade …")
    try:
        urllib.request.urlretrieve(HAAR_URL, HAAR_CASCADE_PATH)
        print("[FacialEmotion] Haar Cascade downloaded.")
    except Exception as exc:
        print(f"[FacialEmotion] Failed to download Haar Cascade: {exc}")


# ---------------------------------------------------------------------------
# CNN architecture
# ---------------------------------------------------------------------------

def build_model():
    """
    Build the CNN for 48×48 grayscale input → 7-class Softmax output.

    Architecture
    ------------
    Conv2D(32, 3×3, ReLU) → MaxPool(2×2) → Dropout(0.25)
    Conv2D(64, 3×3, ReLU) → MaxPool(2×2) → Dropout(0.25)
    Conv2D(128, 3×3, ReLU) → MaxPool(2×2) → Dropout(0.25)
    Flatten
    Dense(512, ReLU) → Dropout(0.5)
    Dense(256, ReLU) → Dropout(0.5)
    Dense(7, Softmax)
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential(
        [
            keras.Input(shape=(IMG_SIZE, IMG_SIZE, IMG_CHANNELS)),
            # Block 1
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            # Block 2
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            # Block 3
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            # Classifier head
            layers.Flatten(),
            layers.Dense(512, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(len(EMOTIONS), activation="softmax"),
        ],
        name="facial_emotion_cnn",
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------------------
# Lazy-load model weights
# ---------------------------------------------------------------------------
_model = None
_model_loaded = False


def _load_model():
    global _model, _model_loaded
    if _model_loaded:
        return _model
    try:
        _model = build_model()
        if os.path.exists(FACIAL_MODEL_PATH):
            try:
                _model.load_weights(FACIAL_MODEL_PATH)
                print("[FacialEmotion] CNN weights loaded from disk.")
            except Exception as exc:
                print(f"[FacialEmotion] Could not load weights: {exc}. Using random init.")
        else:
            print(
                "[FacialEmotion] No pre-trained weights found at "
                f"{FACIAL_MODEL_PATH}. Using random init (predictions unreliable)."
            )
    except Exception as exc:
        print(f"[FacialEmotion] TensorFlow not available: {exc}. Facial analysis disabled.")
        _model = None
    _model_loaded = True
    return _model


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------

def _decode_base64_image(b64_string: str) -> np.ndarray:
    """Decode a base64 data-URI or raw base64 string to a BGR NumPy array."""
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_string)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return bgr


def _detect_face(bgr_img: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Detect the largest face in the image.

    Returns
    -------
    (face_crop_48x48_gray_normalised, detection_confidence)
    detection_confidence = 0.0 if no face found.
    """
    _ensure_haar_cascade()
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )

    if len(faces) == 0:
        return None, 0.0

    # Use the largest detected face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face_roi = gray[y : y + h, x : x + w]
    face_resized = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
    face_norm = face_resized.astype("float32") / 255.0
    face_input = face_norm.reshape(1, IMG_SIZE, IMG_SIZE, IMG_CHANNELS)

    # Simple brightness-based confidence proxy
    mean_brightness = float(np.mean(face_resized))
    confidence = min(1.0, max(0.0, mean_brightness / 128.0))

    return face_input, confidence


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze(b64_image: str) -> Dict:
    """
    Analyse a base64-encoded image and return emotion probabilities.

    Returns
    -------
    {
        "scores": {"happy": 0.XX, ...},   # 7 emotion probabilities
        "primary_emotion": "happy",
        "confidence": 0.XX,               # face detection confidence
        "face_detected": True/False
    }
    """
    if not _CV2_AVAILABLE:
        return _no_face_result("OpenCV not available in this environment.")

    try:
        bgr = _decode_base64_image(b64_image)
    except Exception as exc:
        return _no_face_result(f"Image decode error: {exc}")

    face_input, confidence = _detect_face(bgr)

    if face_input is None:
        return _no_face_result("No face detected in the image.")

    model = _load_model()
    if model is None:
        return _no_face_result("Facial emotion model not available (TensorFlow not installed).")
    try:
        probs = model.predict(face_input, verbose=0)[0]
    except Exception as exc:
        return _no_face_result(f"Model inference error: {exc}")

    scores = {EMOTIONS[i]: round(float(probs[i]), 4) for i in range(len(EMOTIONS))}
    primary = max(scores, key=scores.get)

    return {
        "scores": scores,
        "primary_emotion": primary,
        "confidence": round(confidence, 4),
        "face_detected": True,
    }


def _no_face_result(reason: str) -> Dict:
    base = 1.0 / len(EMOTIONS)
    return {
        "scores": {e: round(base, 4) for e in EMOTIONS},
        "primary_emotion": "neutral",
        "confidence": 0.0,
        "face_detected": False,
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Training entry-point (called from train_facial_model.py)
# ---------------------------------------------------------------------------

def build_and_save_model(save_path: str = FACIAL_MODEL_PATH):
    """Build architecture and save an untrained model skeleton."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    m = build_model()
    m.save(save_path)
    print(f"[FacialEmotion] Model skeleton saved to {save_path}")
    return m
