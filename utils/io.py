import json
import os
from typing import Any, Dict

import numpy as np


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(obj: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_normalizer_state(state: Dict[str, np.ndarray], path: str) -> None:
    np.savez(path, **state)


def load_normalizer_state(path: str) -> Dict[str, np.ndarray]:
    obj = np.load(path, allow_pickle=True)
    out = {k: obj[k] for k in obj.files}
    return out
