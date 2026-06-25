import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
STATIC_DIR = os.path.join(BASE_DIR, "static")

SONGS_DB_PATH = os.path.join(DATA_DIR, "songs_database.csv")
FACIAL_MODEL_PATH = os.path.join(DATA_DIR, "facial_emotion_model.h5")
HAAR_CASCADE_PATH = os.path.join(DATA_DIR, "haarcascade_frontalface_default.xml")

# 7 unified emotion classes
EMOTIONS = ["happy", "sad", "angry", "neutral", "surprise", "fear", "disgust"]

# Russell's Circumplex Model: emotion → (valence, energy)
# valence: -1 (negative) to +1 (positive)
# energy:   0 (calm/low) to  1 (high/active)
EMOTION_COORDINATES = {
    "happy":    {"valence": 0.85,  "energy": 0.80},
    "sad":      {"valence": 0.15,  "energy": 0.20},
    "angry":    {"valence": 0.20,  "energy": 0.88},
    "neutral":  {"valence": 0.50,  "energy": 0.45},
    "surprise": {"valence": 0.70,  "energy": 0.82},
    "fear":     {"valence": 0.18,  "energy": 0.70},
    "disgust":  {"valence": 0.12,  "energy": 0.55},
}

# Text → Facial fusion weights (default)
DEFAULT_W1 = 0.55   # text weight
DEFAULT_W2 = 0.45   # facial weight

# If facial model confidence < this threshold, downweight it
FACIAL_CONFIDENCE_THRESHOLD = 0.50
LOW_CONFIDENCE_W1 = 0.80
LOW_CONFIDENCE_W2 = 0.20

# Number of recommended songs to return
TOP_K = 10

# Label mapping from HuggingFace emotion model to our unified labels
HF_LABEL_MAP = {
    "joy":      "happy",
    "happiness":"happy",
    "happy":    "happy",
    "sadness":  "sad",
    "sad":      "sad",
    "anger":    "angry",
    "angry":    "angry",
    "neutral":  "neutral",
    "surprise": "surprise",
    "fear":     "fear",
    "disgust":  "disgust",
    "love":     "happy",
    "optimism": "happy",
    "pessimism":"sad",
}

# CNN input shape
IMG_SIZE = 48
IMG_CHANNELS = 1  # grayscale

# Flask
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = True

# Legacy Q&A prompts (kept for backward compat)
QA_QUESTIONS = [
    "How would you describe your mood right now in a few words?",
    "What kind of activity have you been doing today?",
    "Is there something on your mind that's affecting how you feel?",
    "What type of music are you in the mood for — something calm, energetic, or somewhere in between?",
    "If your current feeling were a color, what would it be and why?",
]

# Structured multi-modal Q&A — 10 questions across 6 input types
# Each question's weights guide the frontend's live emotion computation
QA_QUESTIONS_V2 = [
    {
        "id": "q1",
        "type": "emoji_scale",
        "text": "How are you feeling?",
        "icon": "🌡️",
        "options": [
            {"emoji": "😴", "label": "Exhausted",
             "weights": {"sad": 0.40, "neutral": 0.30, "disgust": 0.20, "fear": 0.10}},
            {"emoji": "😔", "label": "Down",
             "weights": {"sad": 0.65, "neutral": 0.20, "disgust": 0.15}},
            {"emoji": "😐", "label": "Okay",
             "weights": {"neutral": 0.80, "sad": 0.10, "happy": 0.10}},
            {"emoji": "🙂", "label": "Good",
             "weights": {"happy": 0.60, "neutral": 0.30, "surprise": 0.10}},
            {"emoji": "🤩", "label": "Amazing",
             "weights": {"happy": 0.80, "surprise": 0.15, "neutral": 0.05}},
        ],
    },
    {
        "id": "q2",
        "type": "slider",
        "text": "Energy level?",
        "icon": "⚡",
        "min_label": "Drained",
        "max_label": "Buzzing",
        "min_emoji": "🪫",
        "max_emoji": "⚡",
        "default": 50,
        "weight_type": "energy",
    },
    {
        "id": "q3",
        "type": "word_chips",
        "text": "Pick every word that fits",
        "icon": "💬",
        "words": [
            {"word": "calm",        "weights": {"neutral": 0.70, "happy": 0.30}},
            {"word": "excited",     "weights": {"happy": 0.60, "surprise": 0.40}},
            {"word": "anxious",     "weights": {"fear": 0.70, "angry": 0.20, "neutral": 0.10}},
            {"word": "grateful",    "weights": {"happy": 0.80, "neutral": 0.20}},
            {"word": "frustrated",  "weights": {"angry": 0.70, "disgust": 0.20, "sad": 0.10}},
            {"word": "lonely",      "weights": {"sad": 0.75, "neutral": 0.15, "fear": 0.10}},
            {"word": "motivated",   "weights": {"happy": 0.50, "surprise": 0.30, "neutral": 0.20}},
            {"word": "overwhelmed", "weights": {"fear": 0.50, "angry": 0.30, "sad": 0.20}},
            {"word": "peaceful",    "weights": {"neutral": 0.60, "happy": 0.40}},
            {"word": "numb",        "weights": {"sad": 0.50, "disgust": 0.30, "neutral": 0.20}},
            {"word": "tired",       "weights": {"sad": 0.40, "neutral": 0.40, "disgust": 0.20}},
            {"word": "hopeful",     "weights": {"happy": 0.60, "surprise": 0.20, "neutral": 0.20}},
        ],
        "optional": True,
    },
    {
        "id": "q4",
        "type": "visual_cards",
        "text": "What music fits right now?",
        "icon": "🎵",
        "options": [
            {"icon": "🎸", "label": "Loud & fast",    "sub": "Rock, metal, high-energy",
             "weights": {"angry": 0.35, "happy": 0.35, "surprise": 0.30}},
            {"icon": "🎹", "label": "Slow & deep",    "sub": "Ballads, lo-fi, cinematic",
             "weights": {"sad": 0.65, "neutral": 0.20, "fear": 0.15}},
            {"icon": "🕺", "label": "Upbeat & fun",   "sub": "Pop, R&B, feel-good",
             "weights": {"happy": 0.75, "surprise": 0.15, "neutral": 0.10}},
            {"icon": "🌊", "label": "Calm & chill",   "sub": "Ambient, acoustic, mellow",
             "weights": {"neutral": 0.60, "sad": 0.25, "fear": 0.15}},
        ],
    },
    {
        "id": "q5",
        "type": "visual_cards",
        "text": "Which music world? (pick one or more)",
        "icon": "🌏",
        "optional": True,
        "multi_select": True,
        "options": [
            {"icon": "🌍", "label": "Hollywood",  "sub": "Western & international",  "origin": "Hollywood"},
            {"icon": "🎬", "label": "Bollywood",  "sub": "Hindi film music",          "origin": "Bollywood"},
            {"icon": "🌟", "label": "Kollywood",  "sub": "Tamil cinema",              "origin": "Kollywood"},
            {"icon": "🦚", "label": "Tollywood",  "sub": "Telugu cinema",             "origin": "Tollywood"},
            {"icon": "🌴", "label": "Mollywood",  "sub": "Malayalam cinema",          "origin": "Mollywood"},
            {"icon": "🌾", "label": "Punjabi",    "sub": "Bhangra & Punjabi pop",     "origin": "Punjabi"},
            {"icon": "🌸", "label": "K-Pop",      "sub": "Korean pop",                "origin": "K-Pop"},
            {"icon": "💃", "label": "Latin",      "sub": "Latin & reggaeton",         "origin": "Latin"},
            {"icon": "🎵", "label": "Mix it up",  "sub": "Surprise me",               "origin": "all"},
        ],
    },
]
