from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from digit_detr import (
    TestImageDataset,
    build_inference_collate_fn,
    ensure_dir,
    export_predictions,
    load_checkpoint_bundle,
    save_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Deformable DETR inference and export COCO-style JSON.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, default=Path("data/test"))
    parser.add_argument("--output-json", type=Path, default=Path("predictions.json"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--score-threshold", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    ensure_dir(args.output_json.parent)

    model, image_processor, label_mapping = load_checkpoint_bundle(args.checkpoint_dir)
    model.to(device)
    model.eval()

    dataset = TestImageDataset(args.images_dir, max_samples=args.max_images)
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=build_inference_collate_fn(image_processor),
        persistent_workers=args.num_workers > 0,
    )

    predictions = []
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Inference"):
            pixel_values = batch["pixel_values"].to(device)
            pixel_mask = batch.get("pixel_mask")
            if pixel_mask is not None:
                pixel_mask = pixel_mask.to(device)

            outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask)
            results = image_processor.post_process_object_detection(
                outputs,
                threshold=args.score_threshold,
                target_sizes=batch["orig_sizes"],
                top_k=args.top_k,
            )
            predictions.extend(export_predictions(batch["image_ids"], batch["orig_sizes"], results, label_mapping))

    predictions.sort(key=lambda item: (item["image_id"], -item["score"]))
    save_json(args.output_json, predictions)
    print(f"Saved {len(predictions)} detections to {args.output_json}")


if __name__ == "__main__":
    main()
