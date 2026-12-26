"""Configuration and logging helpers for the Scan-vs-BIM pipeline."""

import logging
from pathlib import Path

import yaml


def get_project_root() -> Path:
    """Return the root directory of the project."""
    return Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> dict:
    """Load settings from config.yaml without hard-coding paths."""
    root = get_project_root()
    path = Path(config_path) if config_path else root / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found at {path}. "
            "Please make sure config.yaml exists in the project root."
        )
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logger(name: str, log_filename: str) -> logging.Logger:
    """Create a logger that writes to both console and reports/logs/."""
    root = get_project_root()
    log_dir = root / "reports" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / log_filename

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger
