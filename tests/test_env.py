"""Phase 0 Hello World test: verify all required libraries import cleanly."""

import importlib
import logging
from pathlib import Path

REQUIRED_MODULES = [
    "numpy",
    "pandas",
    "scipy",
    "open3d",
    "laspy",
    "ifcopenshell",
    "trimesh",
    "sklearn",
    "xgboost",
    "shap",
    "plotly",
    "matplotlib",
    "streamlit",
    "yaml",
    "joblib",
    "pytest",
    "fpdf",
    "openpyxl",
]


def test_all_imports():
    """Confirm every core library imports without errors and log versions."""
    log_dir = Path("reports/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "phase0_setup.log"

    logging.basicConfig(
        filename=str(log_file),
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )

    for module_name in REQUIRED_MODULES:
        mod = importlib.import_module(module_name)
        version = getattr(mod, "__version__", "installed")
        logging.info("Imported %s (%s)", module_name, version)
        assert mod is not None
