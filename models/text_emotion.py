"""
Text-based emotion classifier.

Primary path  : HuggingFace DistilRoBERTa pipeline
                (j-hartmann/emotion-english-distilroberta-base)
Fallback path : Keyword-matching heuristic (works offline, no GPU needed)
"""

import re
from typing import Dict

from config import EMOTIONS, HF_LABEL_MAP

# ---------------------------------------------------------------------------
# Keyword lexicon for the offline fallback
# ---------------------------------------------------------------------------
_KEYWORD_LEXICON: Dict[str, list] = {
    "happy": [
        "happy", "joy", "joyful", "great", "excited", "amazing", "wonderful",
        "fantastic", "awesome", "good", "love", "cheerful", "glad", "elated",
        "thrilled", "delighted", "blessed", "grateful", "smile", "laugh",
        "fun", "pleasure", "celebrate", "bright", "sunny", "positive",
    ],
    "sad": [
        "sad", "unhappy", "depressed", "down", "blue", "miserable", "cry",
        "tears", "grief", "loss", "lonely", "heartbroken", "hopeless",
        "gloomy", "melancholy", "sorrow", "pain", "hurt", "disappointed",
        "upset", "broken", "empty", "tired", "exhausted", "numb",
    ],
    "angry": [
        "angry", "anger", "furious", "mad", "rage", "frustrated", "annoyed",
        "irritated", "hate", "livid", "outraged", "infuriated", "bitter",
        "resentful", "hostile", "aggressive", "violent", "enraged", "pissed",
    ],
    "fear": [
        "scared", "afraid", "fear", "fearful", "terrified", "anxious",
        "nervous", "worried", "dread", "panic", "horror", "frightened",
        "uneasy", "tense", "stressed", "overwhelmed", "apprehensive",
    ],
    "surprise": [
        "surprised", "shocked", "amazed", "astonished", "unexpected",
        "wow", "unbelievable", "incredible", "sudden", "startled",
        "stunned", "astounded", "speechless",
    ],
    "disgust": [
        "disgusted", "gross", "disgusting", "revolting", "sick", "nausea",
        "awful", "terrible", "horrible", "yuck", "repulsed", "loathe",
    ],
    "neutral": [
        "okay", "fine", "alright", "normal", "meh", "so-so", "average",
        "nothing", "whatever", "indifferent", "calm", "steady", "balanced",
    ],
}

# ---------------------------------------------------------------------------
# Lazy-load the HuggingFace pipeline once
# ---------------------------------------------------------------------------
_pipeline = None
_pipeline_loaded = False


def _load_pipeline():
    global _pipeline, _pipeline_loaded
    if _pipeline_loaded:
        return _pipeline
    try:
        from transformers import pipeline as hf_pipeline
        _pipeline = hf_pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,
            device=-1,       # CPU only
        )
        print("[TextEmotion] HuggingFace pipeline loaded successfully.")
    except Exception as exc:
        print(f"[TextEmotion] Could not load HuggingFace model: {exc}")
        print("[TextEmotion] Falling back to keyword heuristic.")
        _pipeline = None
    _pipeline_loaded = True
    return _pipeline


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze(text: str) -> Dict[str, float]:
    """
    Analyse *text* and return a probability dict over the 7 emotion classes.

    Returns
    -------
    dict  e.g. {"happy": 0.72, "sad": 0.05, ...}  (values sum ≈ 1.0)
    """
    if not text or not text.strip():
        return _uniform_scores()

    pipeline = _load_pipeline()
    if pipeline is not None:
        return _hf_scores(text, pipeline)
    return _keyword_scores(text)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _hf_scores(text: str, pipeline) -> Dict[str, float]:
    """Run the HuggingFace pipeline and remap labels to our 7 classes."""
    try:
        raw = pipeline(text[:512])[0]  # list of {label, score}
        scores: Dict[str, float] = {e: 0.0 for e in EMOTIONS}
        for item in raw:
            label = HF_LABEL_MAP.get(item["label"].lower(), None)
            if label:
                scores[label] = max(scores[label], float(item["score"]))
        return _normalise(scores)
    except Exception as exc:
        print(f"[TextEmotion] HF inference error: {exc} – using keyword fallback")
        return _keyword_scores(text)


def _keyword_scores(text: str) -> Dict[str, float]:
    """Simple bag-of-words keyword matching with frequency counts."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    scores: Dict[str, float] = {e: 0.0 for e in EMOTIONS}
    for emotion, keywords in _KEYWORD_LEXICON.items():
        hits = sum(1 for kw in keywords if kw in words)
        scores[emotion] = float(hits)

    total = sum(scores.values())
    if total == 0:
        return _uniform_scores()
    return _normalise(scores)


def _uniform_scores() -> Dict[str, float]:
    base = 1.0 / len(EMOTIONS)
    return {e: round(base, 4) for e in EMOTIONS}


def _normalise(scores: Dict[str, float]) -> Dict[str, float]:
    total = sum(scores.values())
    if total == 0:
        return _uniform_scores()
    return {e: round(v / total, 4) for e, v in scores.items()}
