"""Phase 7: Model evaluation, SHAP explainability, and error analysis figures."""

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

from src.config import get_project_root, load_config, setup_logger
from src.train import split_by_group


def _setup_matplotlib(cache_dir: Path):
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def run_evaluation(config_path: str | Path | None = None) -> dict[str, Any]:
    """Evaluate saved models on the held-out test set and generate SHAP + error plots."""
    cfg = load_config(config_path)
    root = get_project_root()
    logger = setup_logger("evaluate", "phase7_evaluate.log")

    processed_dir = root / cfg["paths"]["processed_dir"]
    models_dir = root / cfg["paths"]["models_dir"]
    figures_dir = root / cfg["paths"]["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt = _setup_matplotlib(root / cfg["paths"]["logs_dir"] / "mpl_cache")

    clf_bundle = joblib.load(models_dir / "classifier_bundle.joblib")
    reg_bundle = joblib.load(models_dir / "regressor_bundle.joblib")

    pt_df = pd.read_parquet(processed_dir / "point_features.parquet")
    elem_df = pd.read_csv(processed_dir / "element_features.csv")

    seed = int(cfg["project"]["random_seed"])
    _, _, test_idx = split_by_group(pt_df, "element_id", seed=seed)
    test_df = pt_df.iloc[test_idx].copy().reset_index(drop=True)

    feature_cols = clf_bundle["feature_cols"]
    le = clf_bundle["label_encoder"]
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    X_test_s = clf_bundle["scaler"].transform(X_test)
    y_test = le.transform(test_df["deviation_class"])

    model = clf_bundle["model"]
    y_pred = model.predict(X_test_s)
    y_prob = model.predict_proba(X_test_s)

    class_names = list(le.classes_)
    cls_report = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    try:
        roc_auc = float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro"))
    except Exception:
        roc_auc = float("nan")

    # 1. Confusion Matrix Figure
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"Test Set Confusion Matrix ({clf_bundle['model_name']})")
    plt.tight_layout()
    plt.savefig(figures_dir / "phase7_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. Feature Importance Figure
    importances = getattr(model, "feature_importances_", None)
    top_features: list[dict[str, Any]] = []
    if importances is not None:
        order = np.argsort(importances)[::-1]
        sorted_names = [feature_cols[i] for i in order]
        sorted_vals = [float(importances[i]) for i in order]
        top_features = [
            {"feature": n, "importance": round(v, 4)}
            for n, v in zip(sorted_names[:5], sorted_vals[:5])
        ]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(sorted_names[:10][::-1], sorted_vals[:10][::-1], color="teal")
        ax.set_title(f"Top 10 Geometric Features ({clf_bundle['model_name']})")
        ax.set_xlabel("Feature Importance")
        plt.tight_layout()
        plt.savefig(figures_dir / "phase7_feature_importance.png", dpi=150)
        plt.close(fig)

    # 3. SHAP Summary Figure (on 2,000 test points for speed)
    rng = np.random.default_rng(seed)
    n_shap = min(2000, len(X_test_s))
    shap_idx = rng.choice(len(X_test_s), size=n_shap, replace=False)
    X_shap = pd.DataFrame(X_test_s[shap_idx], columns=feature_cols)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_shap)

    major_idx = list(class_names).index("Major deviation")
    if isinstance(shap_values, list):
        sv_major = shap_values[major_idx]
    elif shap_values.ndim == 3:
        sv_major = shap_values[:, :, major_idx]
    else:
        sv_major = shap_values

    plt.figure(figsize=(9, 6))
    shap.summary_plot(sv_major, X_shap, show=False, max_display=10)
    plt.title("SHAP Impact on Predicting 'Major deviation'")
    plt.tight_layout()
    plt.savefig(figures_dir / "phase7_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. 3D Visual Examples: Correct vs Wrong Predictions
    correct_mask = y_pred == y_test
    pts_test = test_df[["x", "y", "z"]].to_numpy()
    vis_idx = rng.choice(len(pts_test), size=min(15000, len(pts_test)), replace=False)
    c_vis = correct_mask[vis_idx]

    fig = plt.figure(figsize=(13, 5))
    ax1 = fig.add_subplot(121, projection="3d")
    p_ok = pts_test[vis_idx][c_vis]
    ax1.scatter(p_ok[:, 0], p_ok[:, 1], p_ok[:, 2], c="limegreen", s=1.0, alpha=0.5)
    ax1.set_title(f"Correct Predictions ({int(correct_mask.sum()):,} pts)")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")

    ax2 = fig.add_subplot(122, projection="3d")
    p_err = pts_test[vis_idx][~c_vis]
    ax2.scatter(p_err[:, 0], p_err[:, 1], p_err[:, 2], c="crimson", s=1.5, alpha=0.7)
    ax2.set_title(f"Misclassified Points ({int((~correct_mask).sum()):,} pts)")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")

    plt.tight_layout()
    plt.savefig(figures_dir / "phase7_correct_vs_wrong_3d.png", dpi=150)
    plt.close(fig)

    # 5. Regression Test Metrics
    valid_el = elem_df[elem_df["deviation_class"] != "Insufficient data"].copy().reset_index(drop=True)
    reg_cols = reg_bundle["feature_cols"]
    valid_el[reg_cols] = valid_el[reg_cols].fillna(0.0)
    _, _, el_test_idx = split_by_group(valid_el, "element_id", seed=seed)
    X_el_test = reg_bundle["scaler"].transform(valid_el.iloc[el_test_idx][reg_cols].to_numpy(dtype=np.float32))
    y_el_test = valid_el.iloc[el_test_idx]["mean_abs_dev_mm"].to_numpy(dtype=np.float32)
    y_el_pred = reg_bundle["model"].predict(X_el_test)

    reg_metrics = {
        "model": reg_bundle["model_name"],
        "mae_mm": round(float(mean_absolute_error(y_el_test, y_el_pred)), 2),
        "rmse_mm": round(float(root_mean_squared_error(y_el_test, y_el_pred)), 2),
        "r2": round(float(r2_score(y_el_test, y_el_pred)), 4),
    }

    report = {
        "classifier": clf_bundle["model_name"],
        "test_points": len(test_df),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "roc_auc_ovr": round(roc_auc, 4) if not np.isnan(roc_auc) else None,
        "per_class": {
            k: {m: round(float(v), 4) for m, v in cls_report[k].items()}
            for k in class_names
        },
        "top_5_features": top_features,
        "regression": reg_metrics,
    }

    report_path = root / "reports" / "evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("Evaluation report saved to %s", report_path)
    logger.info("Classification: acc=%.4f, macro_f1=%.4f, roc_auc=%.4f", acc, macro_f1, roc_auc)
    logger.info("Top 5 features: %s", top_features)
    logger.info("Regression: %s", reg_metrics)
    return report


if __name__ == "__main__":
    run_evaluation()
