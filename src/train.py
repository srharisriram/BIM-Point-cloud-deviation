"""Phase 6: Model training for point-level classification and element-level regression."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

from src.config import get_project_root, load_config, setup_logger

CLASS_ORDER = ["Within tolerance", "Minor deviation", "Major deviation"]


def split_by_group(
    df: pd.DataFrame,
    group_col: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split indices into train / val / test without splitting any element across sets."""
    gss1 = GroupShuffleSplit(n_splits=1, test_size=(1.0 - train_ratio), random_state=seed)
    train_idx, temp_idx = next(gss1.split(df, groups=df[group_col]))

    temp_df = df.iloc[temp_idx]
    val_share_of_temp = val_ratio / (1.0 - train_ratio)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=(1.0 - val_share_of_temp), random_state=seed)
    val_rel, test_rel = next(gss2.split(temp_df, groups=temp_df[group_col]))

    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]
    return train_idx, val_idx, test_idx


def _eval_clf(y_true: np.ndarray, y_pred: np.ndarray, major_idx: int) -> dict[str, float]:
    """Compute classification metrics with focus on Macro-F1 and Major-class Recall."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "major_recall": round(float(recall_score(y_true, y_pred, labels=[major_idx], average="macro", zero_division=0)), 4),
    }


def train_classification_models(
    pt_df: pd.DataFrame,
    feature_cols: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    """Train Dummy, LogisticRegression, RandomForest, and tuned XGBoost classifiers."""
    le = LabelEncoder()
    le.fit(CLASS_ORDER)
    major_idx = int(le.transform(["Major deviation"])[0])

    train_idx, val_idx, test_idx = split_by_group(pt_df, "element_id", seed=seed)

    X_train = pt_df.iloc[train_idx][feature_cols].to_numpy(dtype=np.float32)
    y_train = le.transform(pt_df.iloc[train_idx]["deviation_class"])

    X_val = pt_df.iloc[val_idx][feature_cols].to_numpy(dtype=np.float32)
    y_val = le.transform(pt_df.iloc[val_idx]["deviation_class"])

    X_test = pt_df.iloc[test_idx][feature_cols].to_numpy(dtype=np.float32)
    y_test = le.transform(pt_df.iloc[test_idx]["deviation_class"])

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
    results = {}

    # 1. Dummy baseline
    dummy = DummyClassifier(strategy="most_frequent", random_state=seed)
    dummy.fit(X_train_s, y_train)
    results["DummyClassifier"] = _eval_clf(y_test, dummy.predict(X_test_s), major_idx)

    # 2. Logistic Regression baseline (balanced)
    lr = LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)
    lr.fit(X_train_s, y_train)
    results["LogisticRegression"] = _eval_clf(y_test, lr.predict(X_test_s), major_idx)

    # 3. Random Forest (balanced)
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )
    rf.fit(X_train_s, y_train)
    results["RandomForest"] = _eval_clf(y_test, rf.predict(X_test_s), major_idx)

    # 4. XGBoost with GroupKFold tuning on train+val (or val selection)
    param_grid = [
        {"max_depth": 4, "learning_rate": 0.1, "n_estimators": 100},
        {"max_depth": 6, "learning_rate": 0.1, "n_estimators": 150},
        {"max_depth": 8, "learning_rate": 0.05, "n_estimators": 150},
    ]
    best_xgb = None
    best_val_score = -1.0
    best_params = None

    for params in param_grid:
        clf = XGBClassifier(
            **params,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            eval_metric="mlogloss",
        )
        clf.fit(X_train_s, y_train, sample_weight=sample_weights)
        val_metrics = _eval_clf(y_val, clf.predict(X_val_s), major_idx)
        # Combined score prioritizing Major recall and Macro-F1
        score = 0.5 * val_metrics["macro_f1"] + 0.5 * val_metrics["major_recall"]
        if score > best_val_score:
            best_val_score = score
            best_xgb = clf
            best_params = params

    results["XGBoost"] = _eval_clf(y_test, best_xgb.predict(X_test_s), major_idx)

    # Pick best between RandomForest and XGBoost on validation set
    rf_val = _eval_clf(y_val, rf.predict(X_val_s), major_idx)
    rf_val_score = 0.5 * rf_val["macro_f1"] + 0.5 * rf_val["major_recall"]

    if rf_val_score > best_val_score:
        best_model = rf
        best_name = "RandomForest"
    else:
        best_model = best_xgb
        best_name = "XGBoost"

    return {
        "best_name": best_name,
        "best_model": best_model,
        "best_xgb_params": best_params,
        "scaler": scaler,
        "label_encoder": le,
        "feature_cols": feature_cols,
        "metrics_comparison": results,
        "split_indices": {"train": train_idx, "val": val_idx, "test": test_idx},
    }


def train_regression_models(
    elem_df: pd.DataFrame,
    seed: int = 42,
) -> dict[str, Any]:
    """Train element-level regression models to predict mean_abs_dev_mm."""
    valid = elem_df[elem_df["deviation_class"] != "Insufficient data"].copy().reset_index(drop=True)
    reg_features = [
        "area_m2", "volume_m3", "coverage_pct",
        "mean_roughness_mm", "max_roughness_mm", "std_roughness_mm",
        "mean_planarity", "mean_linearity", "mean_curvature",
        "mean_abs_nz", "mean_height_m", "mean_density",
    ]
    reg_features = [c for c in reg_features if c in valid.columns]
    valid[reg_features] = valid[reg_features].fillna(0.0)

    train_idx, val_idx, test_idx = split_by_group(valid, "element_id", seed=seed)
    X_train = valid.iloc[train_idx][reg_features].to_numpy(dtype=np.float32)
    y_train = valid.iloc[train_idx]["mean_abs_dev_mm"].to_numpy(dtype=np.float32)

    X_test = valid.iloc[test_idx][reg_features].to_numpy(dtype=np.float32)
    y_test = valid.iloc[test_idx]["mean_abs_dev_mm"].to_numpy(dtype=np.float32)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "DummyRegressor": DummyRegressor(strategy="median"),
        "Ridge": Ridge(alpha=10.0, random_state=seed),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=100, max_depth=4, random_state=seed
        ),
        "XGBRegressor": XGBRegressor(
            n_estimators=50, max_depth=3, learning_rate=0.08, random_state=seed
        ),
    }

    metrics = {}
    best_name = None
    best_mae = float("inf")
    best_model = None

    for name, m in models.items():
        m.fit(X_train_s, y_train)
        preds = m.predict(X_test_s)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        r2 = float(r2_score(y_test, preds)) if len(y_test) > 1 else 0.0
        metrics[name] = {"mae_mm": round(mae, 2), "rmse_mm": round(rmse, 2), "r2": round(r2, 4)}
        if name != "DummyRegressor" and mae < best_mae:
            best_mae = mae
            best_name = name
            best_model = m

    return {
        "best_name": best_name,
        "best_model": best_model,
        "scaler": scaler,
        "feature_cols": reg_features,
        "metrics_comparison": metrics,
        "n_elements_used": len(valid),
    }


def run_training(config_path: str | Path | None = None) -> dict[str, Any]:
    """Train both tasks, save versioned model bundles and metrics to models/."""
    cfg = load_config(config_path)
    root = get_project_root()
    logger = setup_logger("train", "phase6_train.log")

    processed_dir = root / cfg["paths"]["processed_dir"]
    models_dir = root / cfg["paths"]["models_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)

    pt_df = pd.read_parquet(processed_dir / "point_features.parquet")
    elem_df = pd.read_csv(processed_dir / "element_features.csv")

    exclude = {"element_id", "element_type", "signed_dev_mm", "abs_dev_mm", "deviation_class"}
    pt_feature_cols = [c for c in pt_df.columns if c not in exclude]
    seed = int(cfg["project"]["random_seed"])

    logger.info("Training point-level classifiers on %d points (%d features)...", len(pt_df), len(pt_feature_cols))
    clf_res = train_classification_models(pt_df, pt_feature_cols, seed=seed)
    logger.info("Classification comparison: %s", clf_res["metrics_comparison"])
    logger.info("Selected best classifier: %s", clf_res["best_name"])

    logger.info("Training element-level regressors...")
    reg_res = train_regression_models(elem_df, seed=seed)
    logger.info("Regression comparison: %s", reg_res["metrics_comparison"])
    logger.info("Selected best regressor: %s", reg_res["best_name"])

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    clf_bundle = {
        "model": clf_res["best_model"],
        "model_name": clf_res["best_name"],
        "scaler": clf_res["scaler"],
        "label_encoder": clf_res["label_encoder"],
        "feature_cols": clf_res["feature_cols"],
        "version": "1.0.0",
        "trained_at": timestamp,
        "metrics": clf_res["metrics_comparison"],
    }
    reg_bundle = {
        "model": reg_res["best_model"],
        "model_name": reg_res["best_name"],
        "scaler": reg_res["scaler"],
        "feature_cols": reg_res["feature_cols"],
        "version": "1.0.0",
        "trained_at": timestamp,
        "metrics": reg_res["metrics_comparison"],
    }

    joblib.dump(clf_bundle, models_dir / "classifier_bundle.joblib")
    joblib.dump(reg_bundle, models_dir / "regressor_bundle.joblib")

    summary = {
        "version": "1.0.0",
        "trained_at": timestamp,
        "best_classifier": clf_res["best_name"],
        "classification_metrics": clf_res["metrics_comparison"],
        "best_regressor": reg_res["best_name"],
        "regression_metrics": reg_res["metrics_comparison"],
        "split_sizes": {k: len(v) for k, v in clf_res["split_indices"].items()},
    }
    with open(models_dir / "training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Saved model bundles and metrics to %s", models_dir)
    return summary


if __name__ == "__main__":
    run_training()
