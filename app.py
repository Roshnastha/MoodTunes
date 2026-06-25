"""
Flask application — Emotion-based Music Recommendation System.

Routes
------
GET  /                      → Serve the single-page frontend
POST /analyze/text          → Text emotion analysis
POST /analyze/facial        → Facial emotion analysis (base64 image)
POST /recommend             → Fuse scores + return song recommendations
GET  /songs                 → Full song database
GET  /questions             → Q&A prompts
"""

import sys
import os

# Ensure project root is on the path so imports work when run directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from config import FLASK_DEBUG, FLASK_HOST, FLASK_PORT, QA_QUESTIONS_V2, TOP_K
from models import text_emotion, facial_emotion, fusion, recommendation

app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/questions", methods=["GET"])
def get_questions():
    return jsonify({"questions": QA_QUESTIONS_V2})


@app.route("/analyze/text", methods=["POST"])
def analyze_text():
    """
    Expects JSON body: { "text": "I feel really great today..." }
    Returns: { "scores": {...}, "primary_emotion": "happy" }
    """
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400

    scores = text_emotion.analyze(text)
    primary = max(scores, key=scores.get)

    return jsonify({
        "scores": scores,
        "primary_emotion": primary,
        "input_text": text[:200],
    })


@app.route("/analyze/facial", methods=["POST"])
def analyze_facial():
    """
    Expects JSON body: { "image": "<base64 data-URI or raw base64>" }
    Returns: { "scores": {...}, "primary_emotion": "...", "confidence": 0.X, "face_detected": bool }
    """
    data = request.get_json(silent=True) or {}
    b64_image = data.get("image", "").strip()

    if not b64_image:
        return jsonify({"error": "No image provided"}), 400

    result = facial_emotion.analyze(b64_image)
    return jsonify(result)


@app.route("/recommend", methods=["POST"])
def recommend():
    """
    Expects JSON body:
    {
        "text_scores"     : {"happy": 0.8, ...},
        "facial_scores"   : {"happy": 0.6, ...},   # optional
        "facial_confidence": 0.72,                  # optional
        "use_facial"      : true,                   # optional, default true
        "k"               : 10                      # optional, default TOP_K
    }
    Returns: { "songs": [...], "primary_emotion": "...", "fusion_result": {...} }
    """
    data = request.get_json(silent=True) or {}

    text_scores = data.get("text_scores", {})
    facial_scores = data.get("facial_scores", {})
    facial_confidence = float(data.get("facial_confidence", 0.0))
    use_facial = bool(data.get("use_facial", True))
    k = int(data.get("k", TOP_K))
    origin_filter = data.get("origin_filter", "")

    if not text_scores:
        return jsonify({"error": "text_scores are required"}), 400

    # Fuse emotion signals
    fusion_result = fusion.fuse(
        text_scores=text_scores,
        facial_scores=facial_scores,
        facial_confidence=facial_confidence,
        use_facial=use_facial and bool(facial_scores),
    )

    # Get song recommendations
    songs = recommendation.recommend(
        primary_emotion=fusion_result["primary_emotion"],
        emotion_vector=fusion_result["scores"],
        k=k,
        origin_filter=origin_filter,
    )

    return jsonify({
        "songs": songs,
        "primary_emotion": fusion_result["primary_emotion"],
        "fusion_result": fusion_result,
    })


@app.route("/songs", methods=["GET"])
def all_songs():
    """Return the full song database."""
    try:
        songs = recommendation.get_all_songs()
        return jsonify({"songs": songs, "total": len(songs)})
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 500


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Route not found"}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error", "details": str(e)}), 500


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
