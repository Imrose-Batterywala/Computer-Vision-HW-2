from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from .data import LabelMapping


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json(path: str | Path):
    return json.loads(Path(path).read_text())


def save_json(path: str | Path, payload) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, default=_json_default))


def save_label_mapping(path: str | Path, label_mapping: LabelMapping) -> None:
    save_json(path, label_mapping.to_dict())


def load_label_mapping(path: str | Path) -> LabelMapping:
    return LabelMapping.from_dict(load_json(path))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    moved = {
        "pixel_values": batch["pixel_values"].to(device),
        "image_ids": batch["image_ids"],
        "orig_sizes": batch["orig_sizes"],
    }
    if "pixel_mask" in batch:
        moved["pixel_mask"] = batch["pixel_mask"].to(device)
    if "labels" in batch:
        moved["labels"] = [{key: value.to(device) for key, value in labels.items()} for labels in batch["labels"]]
    return moved


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
