from pathlib import Path
import joblib
import pandas as pd
from src.data_preprocessing import FEATURES, CATEGORIES

MODEL_PATH = Path("models/student_model.joblib")


def load_model_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def predict_with_probabilities(values):
    """Run inference and return prediction, top confidence, ordered class probabilities, and bundle."""
    bundle = load_model_bundle()
    if bundle is None:
        raise FileNotFoundError("No trained model found. Train the model first.")
    row = pd.DataFrame([{k: values[k] for k in FEATURES}], columns=FEATURES)
    model = bundle["model"]
    prediction = str(model.predict(row)[0])
    confidence = None
    probabilities = {}
    if hasattr(model, "predict_proba"):
        raw_probs = model.predict_proba(row)[0]
        classes = [str(c) for c in getattr(model, "classes_", bundle.get("classes", []))]
        prob_map = dict(zip(classes, [float(p) for p in raw_probs]))
        for cat in CATEGORIES:
            if cat in prob_map:
                probabilities[cat] = prob_map[cat]
        for cat, prob in prob_map.items():
            if cat not in probabilities:
                probabilities[cat] = prob
        confidence = float(max(raw_probs))
    return prediction, confidence, probabilities, bundle


def predict_one(values):
    """Run inference and return (prediction, confidence, bundle)."""
    prediction, confidence, _, bundle = predict_with_probabilities(values)
    return prediction, confidence, bundle
