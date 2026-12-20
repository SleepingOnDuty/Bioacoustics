# prediction.py
# Loads a saved model and predicts the soundscape category for a new audio clip.

from pathlib import Path

import numpy as np
import pandas as pd

from src.audio_processing import load_audio
from src.feature_extraction import extract_features
from src.model_training import load_model_artifact


def predict_from_features(artifact, features):
    pipeline = artifact["pipeline"]
    feature_cols = list(artifact["feature_columns"])

    row = {col: float(features.get(col, np.nan)) for col in feature_cols}
    X = pd.DataFrame([row], columns=feature_cols)

    predicted_label = str(pipeline.predict(X)[0])
    probabilities = {}

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(X)[0]
        classes = list(getattr(pipeline, "classes_", artifact.get("classes", [])))
        for cls_name, p in zip(classes, probs):
            probabilities[str(cls_name)] = round(float(p), 4)

    return {
        "predicted_label": predicted_label,
        "probabilities": probabilities,
        "model_name": artifact.get("model_name", "Unknown"),
    }


def predict_audio(model_or_path, audio, target_sr=22050):
    if isinstance(model_or_path, (str, Path)):
        artifact = load_model_artifact(model_or_path)
    else:
        artifact = model_or_path

    if isinstance(audio, dict):
        audio_obj = audio
    else:
        audio_obj = load_audio(audio, target_sr=target_sr)

    feats = extract_features(audio_obj["signal"], audio_obj["sample_rate"])
    result = predict_from_features(artifact, feats)
    result["source_name"] = audio_obj["source_name"]
    result["is_silent"] = audio_obj["is_silent"]
    return result
