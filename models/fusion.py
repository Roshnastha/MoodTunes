"""
Emotion Fusion Layer.

Combines text-model scores and facial-model scores using a weighted sum:

    Combined[e] = w1 * text_scores[e] + w2 * facial_scores[e]

Dynamic weight adjustment
--------------------------
If the facial model's detection confidence < FACIAL_CONFIDENCE_THRESHOLD,
the system lowers w2 and raises w1 so text becomes the primary signal.
"""

from typing import Dict, Tuple

from config import (
    DEFAULT_W1,
    DEFAULT_W2,
    EMOTIONS,
    FACIAL_CONFIDENCE_THRESHOLD,
    LOW_CONFIDENCE_W1,
    LOW_CONFIDENCE_W2,
)


def fuse(
    text_scores: Dict[str, float],
    facial_scores: Dict[str, float],
    facial_confidence: float,
    use_facial: bool = True,
) -> Dict:
    """
    Merge text and facial emotion scores into a single emotion vector.

    Parameters
    ----------
    text_scores       : probability dict from text_emotion.analyze()
    facial_scores     : probability dict from facial_emotion.analyze()["scores"]
    facial_confidence : float 0–1 from facial_emotion.analyze()["confidence"]
    use_facial        : if False, ignore facial input entirely (webcam off)

    Returns
    -------
    {
        "scores"          : {"happy": 0.XX, ...},
        "primary_emotion" : "happy",
        "weights"         : {"w1": 0.55, "w2": 0.45},
        "method"          : "fusion" | "text_only"
    }
    """
    text_scores = _ensure_all_emotions(text_scores)
    facial_scores = _ensure_all_emotions(facial_scores)

    if not use_facial or facial_confidence == 0.0:
        return {
            "scores": text_scores,
            "primary_emotion": max(text_scores, key=text_scores.get),
            "weights": {"w1": 1.0, "w2": 0.0},
            "method": "text_only",
        }

    # Choose weights based on facial confidence
    if facial_confidence < FACIAL_CONFIDENCE_THRESHOLD:
        w1, w2 = LOW_CONFIDENCE_W1, LOW_CONFIDENCE_W2
    else:
        w1, w2 = DEFAULT_W1, DEFAULT_W2

    combined: Dict[str, float] = {}
    for emotion in EMOTIONS:
        raw = w1 * text_scores[emotion] + w2 * facial_scores[emotion]
        combined[emotion] = round(raw, 4)

    combined = _normalise(combined)
    primary = max(combined, key=combined.get)

    return {
        "scores": combined,
        "primary_emotion": primary,
        "weights": {"w1": round(w1, 2), "w2": round(w2, 2)},
        "method": "fusion",
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_all_emotions(scores: Dict[str, float]) -> Dict[str, float]:
    """Fill in any missing emotion keys with 0.0 and re-normalise."""
    base = {e: scores.get(e, 0.0) for e in EMOTIONS}
    total = sum(base.values())
    if total == 0:
        uniform = 1.0 / len(EMOTIONS)
        return {e: round(uniform, 4) for e in EMOTIONS}
    return {e: round(v / total, 4) for e, v in base.items()}


def _normalise(scores: Dict[str, float]) -> Dict[str, float]:
    total = sum(scores.values())
    if total == 0:
        uniform = 1.0 / len(EMOTIONS)
        return {e: round(uniform, 4) for e in EMOTIONS}
    return {e: round(v / total, 4) for e, v in scores.items()}
