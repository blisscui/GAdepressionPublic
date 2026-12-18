"""
Paths, emotion labels and BDI-II cutoffs.
"""
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(PROJECT_ROOT)

DATA_ROOT = os.path.join(REPO_ROOT, 'data', 'participants')
BDI_PATH = os.path.join(REPO_ROOT, 'data', 'bdi_items.csv')

OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')

# BDI-II clinical cutoffs
BDI_CUTOFF = 14  # Low Risk < 14, At Risk >= 14

def classify_severity(score):
    """Classify BDI-II score into severity category."""
    if score <= 13:
        return 'Minimal'
    elif score <= 19:
        return 'Mild'
    elif score <= 28:
        return 'Moderate'
    return 'Severe'

def classify_group(score):
    """Classify BDI-II score into risk group."""
    return 'Low Risk' if score < BDI_CUTOFF else 'At Risk'

# Emotion index mapping (from trial records testName field)
# Note: trial records use "Embarrasment" (misspelled) for index 1
EMOTION_INDEX_MAP = {
    1: 'Embarrassment',
    2: 'Awe',
    3: 'Sadness',
    4: 'Fear',
    5: 'Happiness',
    6: 'Disgust',
    7: 'Amusement',
    8: 'Anger',
    9: 'Contempt',
    10: 'Surprise',
    11: 'Interest',
    12: 'Pride',
    13: 'Shame'
}


# Canonical list of emotions (sorted alphabetically)
EMOTIONS = sorted(EMOTION_INDEX_MAP.values())

# Name normalization for trial records (handles misspellings)
EMOTION_NAME_NORMALIZE = {
    'embarrasment': 'Embarrassment',
    'embarrassment': 'Embarrassment',
    'awe': 'Awe',
    'sadness': 'Sadness',
    'fear': 'Fear',
    'happiness': 'Happiness',
    'disgust': 'Disgust',
    'amusement': 'Amusement',
    'anger': 'Anger',
    'contempt': 'Contempt',
    'surprise': 'Surprise',
    'interest': 'Interest',
    'pride': 'Pride',
    'shame': 'Shame',
}

def normalize_emotion_name(name):
    """Normalize emotion name from trial records (handles misspellings)."""
    return EMOTION_NAME_NORMALIZE.get(name.lower().strip(), name.strip())

# Metrics used in analysis
METRICS = ['Endpoint position', 'Net change', 'Stability', 'Range', 'Convergence']
