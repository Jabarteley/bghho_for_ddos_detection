"""Utility helpers for filesystem and result persistence."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not already exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_json(data: Any, path: str | Path) -> None:
    """Save JSON data with readable indentation."""
    with Path(path).open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def set_random_seed(seed: int) -> None:
    """Set Python, NumPy, and TensorFlow seeds when TensorFlow is available."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass
