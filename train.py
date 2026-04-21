from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import wandb
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup

from digit_detr import (
    CocoDetectionDataset,
    build_finetuning_model,
    build_label_mapping,
    build_train_augmentations,
    build_training_collate_fn,
    coco_metrics,
    ensure_dir,
    export_predictions,
    load_checkpoint_bundle,
    move_batch_to_device,
    save_json,
    save_label_mapping,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Deformable DETR digit detector.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--lr-transformer", type=float, default=2e-4)
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--grad-clip-norm", type=float, default=0.1)
    parser.add_argument("--image-shortest-edge", type=int, default=640)
    parser.add_argument("--image-longest-edge", type=int, default=960)
    parser.add_argument("--eval-top-k", type=int, default=100)
    parser.add_argument(
        "--auxiliary-loss",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply detection losses to intermediate decoder layers.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-images", type=Path, default=Path("data/train"))
    parser.add_argument("--valid-images", type=Path, default=Path("data/valid"))
    parser.add_argument("--train-annotations", type=Path, default=Path("data/train.json"))
    parser.add_argument("--valid-annotations", type=Path, default=Path("data/valid.json"))
    parser.add_argument("--model-name", type=str, default="SenseTime/deformable-detr")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/deformable-detr-digits"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-valid-samples", type=int, default=None)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb-project", type=str, default="digit-detection")
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, choices=["online", "offline", "disabled"], default="online")
    return parser.parse_args()


def create_optimizer(model, lr_transformer: float, lr_backbone: float, weight_decay: float) -> AdamW:
    backbone_params = []
    transformer_params = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("model.backbone."):
            backbone_params.append(parameter)
        else:
            transformer_params.append(parameter)

    return AdamW(
        [
            {"params": transformer_params, "lr": lr_transformer},
            {"params": backbone_params, "lr": lr_backbone},
        ],
        weight_decay=weight_decay,
    )


def save_checkpoint(
    checkpoint_dir: Path,
    model,
    image_processor,
    label_mapping,
    optimizer,
    scheduler,
    scaler,
    epoch: int,
    global_step: int,
    best_map: float,
    args: argparse.Namespace,
) -> None:
    checkpoint_dir = ensure_dir(checkpoint_dir)
    model.save_pretrained(checkpoint_dir)
    image_processor.save_pretrained(checkpoint_dir)
    save_label_mapping(checkpoint_dir / "label_mapping.json", label_mapping)
    torch.save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "best_map": best_map,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "args": vars(args),
        },
        checkpoint_dir / "training_state.pt",
    )


def load_training_state(checkpoint_dir: Path, optimizer, scheduler, scaler) -> tuple[int, int, float]:
    state_path = checkpoint_dir / "training_state.pt"
    if not state_path.exists():
        return 0, 0, float("-inf")

    state = torch.load(state_path, map_location="cpu")
    optimizer.load_state_dict(state["optimizer_state_dict"])
    scheduler.load_state_dict(state["scheduler_state_dict"])
    if scaler is not None and state["scaler_state_dict"] is not None:
        scaler.load_state_dict(state["scaler_state_dict"])
    return int(state["epoch"]) + 1, int(state["global_step"]), float(state["best_map"])


@torch.no_grad()
def evaluate(model, image_processor, data_loader, annotation_path: Path, label_mapping, device, top_k: int) -> tuple[dict, list[dict]]:
    model.eval()
    predictions = []
    image_ids = []

    for batch in tqdm(data_loader, desc="Validation", leave=False):
        batch = move_batch_to_device(batch, device)
        outputs = model(pixel_values=batch["pixel_values"], pixel_mask=batch.get("pixel_mask"))
        results = image_processor.post_process_object_detection(
            outputs,
            threshold=0.0,
            target_sizes=batch["orig_sizes"],
            top_k=top_k,
        )
        predictions.extend(export_predictions(batch["image_ids"], batch["orig_sizes"], results, label_mapping))
        image_ids.extend(batch["image_ids"])

    metrics = coco_metrics(annotation_path, predictions, image_ids=image_ids)
    return metrics, predictions


def train_one_epoch(
    model,
    data_loader,
    optimizer,
    scheduler,
    scaler,
    device,
    epoch: int,
    args: argparse.Namespace,
    run,
    global_step: int,
) -> tuple[float, int]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    running_batches = 0
    max_steps = args.max_train_steps or len(data_loader)
    progress = tqdm(data_loader, desc=f"Epoch {epoch + 1}/{args.epochs}", leave=False)
    should_step = False

    for step, batch in enumerate(progress):
        if step >= max_steps:
            break

        batch = move_batch_to_device(batch, device)
        use_amp = scaler is not None
        with torch.autocast(device_type=device.type, enabled=use_amp, dtype=torch.float16):
            outputs = model(
                pixel_values=batch["pixel_values"],
                pixel_mask=batch.get("pixel_mask"),
                labels=batch["labels"],
            )
            loss = outputs.loss / args.gradient_accumulation_steps

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % args.gradient_accumulation_steps == 0:
            should_step = False
            if scaler is not None:
                scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), args.grad_clip_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
        else:
            should_step = True

        loss_value = float(outputs.loss.detach().cpu().item())
        running_loss += loss_value
        running_batches += 1
        progress.set_postfix(loss=f"{loss_value:.4f}")

        if run is not None and global_step > 0 and global_step % args.log_interval == 0:
            log_payload = {
                "train/loss": loss_value,
                "train/lr_transformer": optimizer.param_groups[0]["lr"],
                "train/lr_backbone": optimizer.param_groups[1]["lr"],
                "train/epoch": epoch + (step + 1) / max_steps,
                "train/global_step": global_step,
            }
            for key, value in outputs.loss_dict.items():
                log_payload[f"train/{key}"] = float(value.detach().cpu().item())
            run.log(log_payload, step=global_step)

    if should_step:
        if scaler is not None:
            scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), args.grad_clip_norm)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1

    average_loss = running_loss / max(1, running_batches)
    return average_loss, global_step


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)
    run_config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}

    if args.resume is not None:
        model, image_processor, label_mapping = load_checkpoint_bundle(args.resume)
    else:
        label_mapping = build_label_mapping(args.train_annotations)
        model, image_processor = build_finetuning_model(
            model_name=args.model_name,
            label_mapping=label_mapping,
            image_shortest_edge=args.image_shortest_edge,
            image_longest_edge=args.image_longest_edge,
            auxiliary_loss=args.auxiliary_loss,
        )

    model.to(device)

    train_dataset = CocoDetectionDataset(
        image_dir=args.train_images,
        annotation_path=args.train_annotations,
        label_mapping=label_mapping,
        transforms=build_train_augmentations(),
        max_samples=args.max_train_samples,
    )
    valid_dataset = CocoDetectionDataset(
        image_dir=args.valid_images,
        annotation_path=args.valid_annotations,
        label_mapping=label_mapping,
        transforms=None,
        max_samples=args.max_valid_samples,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=build_training_collate_fn(image_processor),
        persistent_workers=args.num_workers > 0,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=build_training_collate_fn(image_processor),
        persistent_workers=args.num_workers > 0,
    )

    optimizer = create_optimizer(
        model=model,
        lr_transformer=args.lr_transformer,
        lr_backbone=args.lr_backbone,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = min(len(train_loader), args.max_train_steps or len(train_loader))
    optimizer_steps_per_epoch = math.ceil(steps_per_epoch / args.gradient_accumulation_steps)
    total_training_steps = max(1, optimizer_steps_per_epoch * args.epochs)
    warmup_steps = int(total_training_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    scaler = torch.amp.GradScaler("cuda") if args.amp and device.type == "cuda" else None
    start_epoch = 0
    global_step = 0
    best_map = float("-inf")
    if args.resume is not None:
        start_epoch, global_step, best_map = load_training_state(args.resume, optimizer, scheduler, scaler)

    save_json(output_dir / "run_args.json", vars(args))
    run = None
    if args.wandb_mode != "disabled":
        run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config=run_config,
            dir=str(output_dir),
            mode=args.wandb_mode,
        )
        wandb.define_metric("val/coco_map", summary="max")

    for epoch in range(start_epoch, args.epochs):
        train_loss, global_step = train_one_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            epoch=epoch,
            args=args,
            run=run,
            global_step=global_step,
        )

        metrics, predictions = evaluate(
            model=model,
            image_processor=image_processor,
            data_loader=valid_loader,
            annotation_path=args.valid_annotations,
            label_mapping=label_mapping,
            device=device,
            top_k=args.eval_top_k,
        )

        epoch_payload = {
            "epoch": epoch,
            "train_loss": train_loss,
            "global_step": global_step,
            **metrics,
        }
        save_json(output_dir / f"valid_predictions_epoch_{epoch:03d}.json", predictions)

        if run is not None:
            run.log(
                {
                    "train/epoch_loss": train_loss,
                    "train/global_step": global_step,
                    "val/coco_map": metrics["coco_map"],
                    "val/coco_map_50": metrics["coco_map_50"],
                    "val/coco_map_75": metrics["coco_map_75"],
                    "val/coco_mar_100": metrics["coco_mar_100"],
                    "epoch": epoch + 1,
                },
                step=global_step,
            )

        save_checkpoint(
            checkpoint_dir=output_dir / "last",
            model=model,
            image_processor=image_processor,
            label_mapping=label_mapping,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            global_step=global_step,
            best_map=max(best_map, metrics["coco_map"]),
            args=args,
        )

        if metrics["coco_map"] >= best_map:
            best_map = metrics["coco_map"]
            save_checkpoint(
                checkpoint_dir=output_dir / "best",
                model=model,
                image_processor=image_processor,
                label_mapping=label_mapping,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                global_step=global_step,
                best_map=best_map,
                args=args,
            )

        print(
            f"Epoch {epoch + 1}: train_loss={train_loss:.4f} "
            f"val_coco_map={metrics['coco_map']:.4f} val_coco_map_50={metrics['coco_map_50']:.4f}"
        )
        save_json(output_dir / "latest_metrics.json", epoch_payload)

    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
