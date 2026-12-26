"""Inference helper to load saved model bundles and predict point/element deviations."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import get_project_root, load_config


def load_models(models_dir: Path | None = None) -> tuple[dict, dict]:
    """Load saved classification and regression bundles from models/."""
    if models_dir is None:
        cfg = load_config()
        models_dir = get_project_root() / cfg["paths"]["models_dir"]

    clf_bundle = joblib.load(models_dir / "classifier_bundle.joblib")
    reg_bundle = joblib.load(models_dir / "regressor_bundle.joblib")
    return clf_bundle, reg_bundle


def predict_points(pt_df: pd.DataFrame, clf_bundle: dict | None = None) -> pd.DataFrame:
    """Predict deviation class and class probabilities for point-level features."""
    if clf_bundle is None:
        clf_bundle, _ = load_models()

    feature_cols = clf_bundle["feature_cols"]
    X = pt_df.reindex(columns=feature_cols, fill_value=0.0).to_numpy(dtype=np.float32)
    X_s = clf_bundle["scaler"].transform(X)

    preds_idx = clf_bundle["model"].predict(X_s)
    probs = clf_bundle["model"].predict_proba(X_s)
    labels = clf_bundle["label_encoder"].inverse_transform(preds_idx)

    out = pd.DataFrame({"predicted_class": labels}, index=pt_df.index)
    for i, cls_name in enumerate(clf_bundle["label_encoder"].classes_):
        out[f"prob_{cls_name.lower().replace(' ', '_')}"] = np.round(probs[:, i], 4)
    return out


def predict_elements(elem_df: pd.DataFrame, reg_bundle: dict | None = None) -> pd.Series:
    """Predict mean deviation in mm for each BIM element."""
    if reg_bundle is None:
        _, reg_bundle = load_models()

    feature_cols = reg_bundle["feature_cols"]
    X = elem_df.reindex(columns=feature_cols, fill_value=0.0).fillna(0.0).to_numpy(dtype=np.float32)
    X_s = reg_bundle["scaler"].transform(X)
    preds = reg_bundle["model"].predict(X_s)
    return pd.Series(np.round(preds, 2), index=elem_df.index, name="predicted_mean_dev_mm")
