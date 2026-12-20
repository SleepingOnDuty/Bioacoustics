# Tests for training, saving, loading, and predicting with our scikit-learn models.

import numpy as np
import pandas as pd
import pytest

from src.feature_extraction import extract_features
from src.model_training import load_model_artifact, save_model_artifact, train_and_evaluate
from src.prediction import predict_from_features


@pytest.fixture
def fake_dataset():
    # Make a small synthetic 3-class dataset with group labels so tests run fast
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False)
    rng = np.random.default_rng(7)
    rows = []

    for g in range(6):
        sig_bio = (0.25 * np.sin(2 * np.pi * (3500 + 80 * g) * t) + 0.01 * rng.standard_normal(sr)).astype(np.float32)
        f = extract_features(sig_bio, sr)
        f["label"] = "biological"
        f["group"] = f"fold_{g}"
        rows.append(f)

        sig_hum = (0.35 * np.sin(2 * np.pi * (220 + 15 * g) * t) + 0.01 * rng.standard_normal(sr)).astype(np.float32)
        f = extract_features(sig_hum, sr)
        f["label"] = "human_generated"
        f["group"] = f"fold_{g}"
        rows.append(f)

        sig_nat = (0.15 * rng.standard_normal(sr)).astype(np.float32)
        f = extract_features(sig_nat, sr)
        f["label"] = "natural_environmental"
        f["group"] = f"fold_{g}"
        rows.append(f)

    return pd.DataFrame(rows)


def test_random_forest_flow(fake_dataset, tmp_path):
    res = train_and_evaluate(fake_dataset, "Random Forest", "label", "group", test_size=0.33, cv_folds=3)
    assert "GroupShuffleSplit" in res["split_strategy"]
    assert res["confusion_matrix"].shape == (3, 3)

    path = tmp_path / "rf.joblib"
    save_model_artifact(res, path)
    loaded = load_model_artifact(path)

    sample = fake_dataset.iloc[0].drop(["label", "group"]).to_dict()
    pred = predict_from_features(loaded, sample)
    assert pred["predicted_label"] in {"biological", "human_generated", "natural_environmental"}


def test_svm_and_logreg(fake_dataset):
    for name in ["SVM (RBF)", "Logistic Regression"]:
        res = train_and_evaluate(fake_dataset, name, "label", "group", test_size=0.33, cv_folds=3)
        assert res["metrics"]["accuracy"] >= 0.5
