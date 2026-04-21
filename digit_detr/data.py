from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import albumentations as A
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


@dataclass(frozen=True)
class LabelMapping:
    id2label: dict[int, str]
    label2id: dict[str, int]
    coco_to_hf: dict[int, int]
    hf_to_coco: dict[int, int]

    def to_dict(self) -> dict[str, dict[str, int | str]]:
        return {
            "id2label": {str(key): value for key, value in self.id2label.items()},
            "label2id": dict(self.label2id),
            "coco_to_hf": {str(key): value for key, value in self.coco_to_hf.items()},
            "hf_to_coco": {str(key): value for key, value in self.hf_to_coco.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, dict[str, int | str]]) -> "LabelMapping":
        return cls(
            id2label={int(key): str(value) for key, value in payload["id2label"].items()},
            label2id={str(key): int(value) for key, value in payload["label2id"].items()},
            coco_to_hf={int(key): int(value) for key, value in payload["coco_to_hf"].items()},
            hf_to_coco={int(key): int(value) for key, value in payload["hf_to_coco"].items()},
        )


def load_coco_json(annotation_path: str | Path) -> dict:
    return json.loads(Path(annotation_path).read_text())


def build_label_mapping(annotation_path: str | Path) -> LabelMapping:
    payload = load_coco_json(annotation_path)
    categories = sorted(payload["categories"], key=lambda item: item["id"])
    id2label = {index: str(category["name"]) for index, category in enumerate(categories)}
    label2id = {label: idx for idx, label in id2label.items()}
    coco_to_hf = {int(category["id"]): index for index, category in enumerate(categories)}
    hf_to_coco = {index: int(category["id"]) for index, category in enumerate(categories)}
    return LabelMapping(id2label=id2label, label2id=label2id, coco_to_hf=coco_to_hf, hf_to_coco=hf_to_coco)


def build_train_augmentations() -> A.Compose:
    return A.Compose(
        [
            A.Affine(
                scale=(0.95, 1.05),
                translate_percent={"x": (-0.02, 0.02), "y": (-0.05, 0.05)},
                rotate=(-3, 3),
                shear={"x": (-2, 2), "y": (0, 0)},
                border_mode=0,
                fill=0,
                p=0.60,
            ),
            A.OneOf(
                [
                    A.RandomBrightnessContrast(
                        brightness_limit=0.15,
                        contrast_limit=0.15,
                        p=1.0,
                    ),
                    A.RandomGamma(gamma_limit=(90, 110), p=1.0),
                ],
                p=0.50,
            ),
            A.OneOf(
                [
                    A.GaussNoise(std_range=(0.02, 0.06), p=1.0),
                    A.GaussianBlur(blur_limit=(3, 3), p=1.0),
                ],
                p=0.15,
            ),
        ],
        bbox_params=A.BboxParams(
            format="coco",
            label_fields=["category_ids", "iscrowd"],
            min_area=1.0,
            min_visibility=0.30,
            clip=True,
        ),
    )


class CocoDetectionDataset(Dataset):
    def __init__(
        self,
        image_dir: str | Path,
        annotation_path: str | Path,
        label_mapping: LabelMapping,
        transforms: A.Compose | None = None,
        max_samples: int | None = None,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.annotation_path = Path(annotation_path)
        self.label_mapping = label_mapping
        self.transforms = transforms

        payload = load_coco_json(self.annotation_path)
        images = sorted(payload["images"], key=lambda item: item["id"])
        if max_samples is not None:
            images = images[:max_samples]
        self.images = images
        selected_ids = {item["id"] for item in self.images}

        annotations_by_image: dict[int, list[dict]] = defaultdict(list)
        for annotation in payload["annotations"]:
            image_id = annotation["image_id"]
            if image_id in selected_ids:
                annotations_by_image[image_id].append(annotation)
        self.annotations_by_image = dict(annotations_by_image)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict:
        record = self.images[index]
        image = np.array(Image.open(self.image_dir / record["file_name"]).convert("RGB"))
        annotations = self.annotations_by_image[record["id"]]
        target = self._build_target(record["id"], annotations)

        if self.transforms is not None:
            transformed_target, transformed_image = self._apply_transforms(image, target)
            if transformed_target["annotations"]:
                target = transformed_target
                image = transformed_image

        return {
            "image": image,
            "target": target,
            "image_id": int(record["id"]),
            "orig_size": (int(record["height"]), int(record["width"])),
        }

    def _build_target(self, image_id: int, annotations: list[dict]) -> dict:
        return {
            "image_id": int(image_id),
            "annotations": [
                {
                    "bbox": [float(value) for value in annotation["bbox"]],
                    "category_id": self.label_mapping.coco_to_hf[int(annotation["category_id"])],
                    "area": float(annotation["area"]),
                    "iscrowd": int(annotation.get("iscrowd", 0)),
                }
                for annotation in annotations
            ],
        }

    def _apply_transforms(self, image: np.ndarray, target: dict) -> tuple[dict, np.ndarray]:
        bboxes = [annotation["bbox"] for annotation in target["annotations"]]
        category_ids = [annotation["category_id"] for annotation in target["annotations"]]
        iscrowd = [annotation["iscrowd"] for annotation in target["annotations"]]

        transformed = self.transforms(
            image=image,
            bboxes=bboxes,
            category_ids=category_ids,
            iscrowd=iscrowd,
        )

        annotations = []
        for bbox, category_id, crowd_flag in zip(
            transformed["bboxes"],
            transformed["category_ids"],
            transformed["iscrowd"],
        ):
            bbox = [float(value) for value in bbox]
            width = max(0.0, bbox[2])
            height = max(0.0, bbox[3])
            annotations.append(
                {
                    "bbox": bbox,
                    "category_id": int(category_id),
                    "area": float(width * height),
                    "iscrowd": int(crowd_flag),
                }
            )

        return {"image_id": target["image_id"], "annotations": annotations}, transformed["image"]


class TestImageDataset(Dataset):
    def __init__(self, image_dir: str | Path, max_samples: int | None = None) -> None:
        self.image_dir = Path(image_dir)
        images = sorted(self.image_dir.glob("*.png"), key=lambda path: int(path.stem))
        if max_samples is not None:
            images = images[:max_samples]
        self.images = images

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict:
        image_path = self.images[index]
        image = np.array(Image.open(image_path).convert("RGB"))
        height, width = image.shape[:2]
        return {
            "image": image,
            "image_id": int(image_path.stem),
            "orig_size": (int(height), int(width)),
        }


def build_training_collate_fn(image_processor):
    def collate_fn(batch: list[dict]) -> dict:
        encoded = image_processor(
            images=[sample["image"] for sample in batch],
            annotations=[sample["target"] for sample in batch],
            return_tensors="pt",
        )
        encoded["image_ids"] = [sample["image_id"] for sample in batch]
        encoded["orig_sizes"] = [sample["orig_size"] for sample in batch]
        return encoded

    return collate_fn


def build_inference_collate_fn(image_processor):
    def collate_fn(batch: list[dict]) -> dict:
        encoded = image_processor(
            images=[sample["image"] for sample in batch],
            return_tensors="pt",
        )
        encoded["image_ids"] = [sample["image_id"] for sample in batch]
        encoded["orig_sizes"] = [sample["orig_size"] for sample in batch]
        return encoded

    return collate_fn
