"""
Emotion-to-Music Recommendation Engine.

Uses Russell's Circumplex Model of Affect:
    - Valence  : x-axis  (0 = very negative … 1 = very positive)
    - Energy   : y-axis  (0 = calm/sleepy   … 1 = high arousal)

Algorithm
---------
1. Map detected emotion to a target (valence, energy) coordinate.
2. Compute Euclidean distance between target and every song in the DB.
3. Return the K nearest songs sorted by ascending distance.

A soft blend is supported: if the caller passes a full emotion_vector
(probability dict), the target coordinate is computed as the weighted
centroid of all emotion coordinates, giving smoother recommendations.
"""

import math
import os
from typing import Dict, List, Optional

import pandas as pd


def _sanitize(val):
    """Replace NaN/Inf floats with None so Flask can serialize them as JSON null."""
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    return val

from config import EMOTION_COORDINATES, EMOTIONS, SONGS_DB_PATH, TOP_K

# ---------------------------------------------------------------------------
# Load song database once
# ---------------------------------------------------------------------------
_db: Optional[pd.DataFrame] = None


def _load_db() -> pd.DataFrame:
    global _db
    if _db is not None:
        return _db
    if not os.path.exists(SONGS_DB_PATH):
        raise FileNotFoundError(
            f"Song database not found at {SONGS_DB_PATH}. "
            "Run scripts/generate_songs_db.py to create it."
        )
    _db = pd.read_csv(SONGS_DB_PATH)
    print(f"[Recommendation] Loaded {len(_db)} songs from database.")
    return _db


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def recommend(
    primary_emotion: str,
    emotion_vector: Optional[Dict[str, float]] = None,
    k: int = TOP_K,
    origin_filter: Optional[str] = None,
) -> List[Dict]:
    """
    Return the top-k song recommendations for the detected emotion.

    Parameters
    ----------
    primary_emotion : str   The dominant emotion label.
    emotion_vector  : dict  Full probability dict (enables blended target).
    k               : int   Number of songs to return.
    origin_filter   : str   'Bollywood', 'Hollywood', 'all', or None for no filter.
    """
    db = _load_db()

    # Filter by origin — accepts a string, a list, or "all"/empty for no filter
    if origin_filter and "origin" in db.columns:
        origins = [origin_filter] if isinstance(origin_filter, str) else list(origin_filter)
        origins_lc = [o.lower() for o in origins if o.lower() != "all"]
        if origins_lc:
            filtered = db[db["origin"].str.lower().isin(origins_lc)]
            if len(filtered) >= k:
                db = filtered

    target_v, target_e = _target_coordinates(primary_emotion, emotion_vector)
    songs_with_dist = _compute_distances(db, target_v, target_e)
    top_k = songs_with_dist[:k]
    return _format_results(top_k, target_v, target_e)


def get_all_songs() -> List[Dict]:
    """Return all songs in the database (for the /songs endpoint)."""
    db = _load_db()
    return db.to_dict(orient="records")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _target_coordinates(
    primary_emotion: str,
    emotion_vector: Optional[Dict[str, float]],
) -> tuple:
    """
    Compute the target (valence, energy) coordinate.

    If emotion_vector is provided, use a probability-weighted centroid
    across all 7 emotion coordinates (smoother than a hard lookup).
    """
    if emotion_vector:
        v, e = 0.0, 0.0
        for emotion, prob in emotion_vector.items():
            coords = EMOTION_COORDINATES.get(emotion, EMOTION_COORDINATES["neutral"])
            v += prob * coords["valence"]
            e += prob * coords["energy"]
        return v, e

    coords = EMOTION_COORDINATES.get(primary_emotion, EMOTION_COORDINATES["neutral"])
    return coords["valence"], coords["energy"]


def _euclidean(v1: float, e1: float, v2: float, e2: float) -> float:
    return math.sqrt((v1 - v2) ** 2 + (e1 - e2) ** 2)


def _compute_distances(
    db: pd.DataFrame,
    target_v: float,
    target_e: float,
) -> List[Dict]:
    rows = db.to_dict(orient="records")
    for row in rows:
        sv = float(row.get("valence", 0.5))
        se = float(row.get("energy", 0.5))
        row["distance"] = round(_euclidean(target_v, target_e, sv, se), 4)
    rows.sort(key=lambda r: r["distance"])
    return rows


def _format_results(
    songs: List[Dict],
    target_v: float,
    target_e: float,
) -> List[Dict]:
    """Add a match_pct field (0–100) based on max possible distance (√2 ≈ 1.414)."""
    max_dist = math.sqrt(2)
    result = []
    for song in songs:
        d = song.get("distance", max_dist)
        match_pct = round((1.0 - d / max_dist) * 100, 1)
        clean = {k: _sanitize(v) for k, v in song.items()}
        result.append({**clean, "match_pct": match_pct})
    return result
