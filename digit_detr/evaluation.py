from __future__ import annotations

import io
from contextlib import redirect_stdout
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .data import LabelMapping


def export_predictions(
    image_ids: list[int],
    orig_sizes: list[tuple[int, int]],
    outputs: list[dict],
    label_mapping: LabelMapping,
) -> list[dict]:
    predictions = []
    for image_id, orig_size, result in zip(image_ids, orig_sizes, outputs):
        image_height, image_width = orig_size
        boxes = result["boxes"].detach().cpu().tolist()
        scores = result["scores"].detach().cpu().tolist()
        labels = result["labels"].detach().cpu().tolist()
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box
            x1 = min(max(float(x1), 0.0), float(image_width))
            y1 = min(max(float(y1), 0.0), float(image_height))
            x2 = min(max(float(x2), 0.0), float(image_width))
            y2 = min(max(float(y2), 0.0), float(image_height))
            width = max(0.0, x2 - x1)
            height = max(0.0, y2 - y1)
            if width <= 0.0 or height <= 0.0:
                continue
            predictions.append(
                {
                    "image_id": int(image_id),
                    "bbox": [float(x1), float(y1), float(width), float(height)],
                    "score": float(score),
                    "category_id": int(label_mapping.hf_to_coco[int(label)]),
                }
            )
    return predictions


def coco_metrics(
    annotation_path: str | Path,
    predictions: list[dict],
    image_ids: list[int] | None = None,
) -> dict[str, float]:
    if not predictions:
        return {
            "coco_map": 0.0,
            "coco_map_50": 0.0,
            "coco_map_75": 0.0,
            "coco_map_small": 0.0,
            "coco_map_medium": 0.0,
            "coco_map_large": 0.0,
            "coco_mar_1": 0.0,
            "coco_mar_10": 0.0,
            "coco_mar_100": 0.0,
        }

    with redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(annotation_path))
        detections = ground_truth.loadRes(predictions)
        evaluator = COCOeval(ground_truth, detections, "bbox")
        if image_ids is not None:
            evaluator.params.imgIds = list(image_ids)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    stats = evaluator.stats.tolist()
    return {
        "coco_map": float(stats[0]),
        "coco_map_50": float(stats[1]),
        "coco_map_75": float(stats[2]),
        "coco_map_small": float(stats[3]),
        "coco_map_medium": float(stats[4]),
        "coco_map_large": float(stats[5]),
        "coco_mar_1": float(stats[6]),
        "coco_mar_10": float(stats[7]),
        "coco_mar_100": float(stats[8]),
    }
