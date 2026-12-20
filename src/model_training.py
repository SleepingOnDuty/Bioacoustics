# model_training.py
# Custom scikit-learn models for classifying soundscapes (biological, natural, human-generated).
# Uses group-based splits when a group column is given so related clips don't leak between train and test.

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SKIP_COLS = {"label", "category", "target", "filename", "path", "group", "source_id", "fold"}


def get_model_builders(random_state=42):
    # Each model is wrapped in a Pipeline so imputation and scaling stay inside each fold
    return {
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=random_state, class_weight="balanced")),
        ]),
        "SVM (RBF)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=random_state)),
        ]),
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
        ]),
    }


def validate_dataset(df, target_col="label", group_col="group"):
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")
    if target_col not in df.columns:
        raise ValueError(f"Column '{target_col}' not found in the CSV.")

    y = df[target_col].astype(str).str.strip()
    keep = y.notna() & (y != "") & (y.str.lower() != "nan")
    df = df.loc[keep].copy()
    y = y.loc[keep]

    feature_cols = [
        c for c in df.columns
        if c not in SKIP_COLS and c != target_col and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not feature_cols:
        raise ValueError("No numeric feature columns found.")

    X = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    class_counts = y.value_counts().to_dict()
    if len(class_counts) < 2:
        raise ValueError("Need at least 2 classes to train a classifier.")

    min_count = min(class_counts.values())
    max_count = max(class_counts.values())
    imbalance_ratio = round(max_count / max(min_count, 1), 2)

    warnings = []
    if min_count < 3:
        warnings.append(f"Some classes have fewer than 3 samples (min={min_count}).")
    if imbalance_ratio >= 2.0:
        warnings.append(f"Classes are imbalanced (ratio={imbalance_ratio}). Using balanced class weights.")
    nan_count = int(X.isna().sum().sum())
    if nan_count > 0:
        warnings.append(f"Found {nan_count} missing/Inf values - filling with median.")

    groups = None
    if group_col and group_col in df.columns:
        groups = df[group_col].astype(str)
    else:
        warnings.append("No group column found, using normal stratified split instead.")

    report = {
        "n_samples": len(df),
        "n_features": len(feature_cols),
        "class_counts": class_counts,
        "imbalance_ratio": imbalance_ratio,
        "has_groups": groups is not None,
        "warnings": warnings,
    }
    return X, y, groups, feature_cols, report


def train_and_evaluate(df, model_name="Random Forest", target_col="label", group_col="group", test_size=0.25, cv_folds=5, random_state=42):
    builders = get_model_builders(random_state=random_state)
    if model_name not in builders:
        raise ValueError(f"Unknown model: {model_name}")

    X, y, groups, feature_cols, data_report = validate_dataset(df, target_col, group_col)
    classes = sorted(y.unique().tolist())

    # Split by group if available to stop data leakage
    use_groups = groups is not None and groups.nunique() >= 2
    if use_groups:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(X, y, groups=groups))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        groups_train = groups.iloc[train_idx]
        split_strategy = "GroupShuffleSplit (prevents leakage)"
    else:
        stratify = y if y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify
        )
        groups_train = None
        split_strategy = "Stratified/Random split"

    pipeline = builders[model_name]

    # Run cross-validation only on the training set
    cv_scores = []
    if use_groups and groups_train is not None and groups_train.nunique() >= 2:
        k = min(cv_folds, int(groups_train.nunique()))
        cv_scores = cross_val_score(
            builders[model_name], X_train, y_train, groups=groups_train, cv=GroupKFold(n_splits=k), scoring="accuracy"
        ).tolist()
        cv_strategy = f"GroupKFold (k={k})"
    else:
        min_cls = int(y_train.value_counts().min())
        if min_cls >= 2:
            k = min(cv_folds, min_cls)
            cv_scores = cross_val_score(
                builders[model_name], X_train, y_train, cv=StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state), scoring="accuracy"
            ).tolist()
            cv_strategy = f"StratifiedKFold (k={k})"
        else:
            cv_strategy = "Skipped (too few samples)"

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    return {
        "model_name": model_name,
        "pipeline": pipeline,
        "feature_columns": feature_cols,
        "classes": classes,
        "split_strategy": split_strategy,
        "cv_strategy": cv_strategy,
        "cv_scores": [round(float(s), 4) for s in cv_scores],
        "cv_mean": round(float(np.mean(cv_scores)), 4) if cv_scores else None,
        "cv_std": round(float(np.std(cv_scores)), 4) if cv_scores else None,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision_weighted": round(float(precision_score(y_test, preds, average="weighted", zero_division=0)), 4),
            "recall_weighted": round(float(recall_score(y_test, preds, average="weighted", zero_division=0)), 4),
            "f1_weighted": round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4),
        },
        "confusion_matrix": confusion_matrix(y_test, preds, labels=classes),
        "classification_report_dict": classification_report(y_test, preds, labels=classes, output_dict=True, zero_division=0),
        "classification_report_text": classification_report(y_test, preds, labels=classes, zero_division=0),
        "data_report": data_report,
    }


def save_model_artifact(result, output_path):
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cm = result["confusion_matrix"]
    data = {
        "model_name": result["model_name"],
        "pipeline": result["pipeline"],
        "feature_columns": result["feature_columns"],
        "classes": result["classes"],
        "metrics": result["metrics"],
        "cv_strategy": result["cv_strategy"],
        "cv_mean": result["cv_mean"],
        "cv_std": result["cv_std"],
        "split_strategy": result["split_strategy"],
        "confusion_matrix": cm.tolist() if isinstance(cm, np.ndarray) else cm,
        "classification_report_text": result["classification_report_text"],
        "data_report": result["data_report"],
    }
    joblib.dump(data, out)
    return out


def load_model_artifact(model_path):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)
