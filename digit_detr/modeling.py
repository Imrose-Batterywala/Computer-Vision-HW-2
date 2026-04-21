from __future__ import annotations

from pathlib import Path

from transformers import AutoConfig, AutoImageProcessor, AutoModelForObjectDetection
from transformers.models.deformable_detr.modeling_deformable_detr import DeformableDetrDecoder, DeformableDetrEncoder

from .data import LabelMapping
from .utils import load_label_mapping


def reinitialize_transformer(model) -> None:
    encoder = DeformableDetrEncoder(model.config)
    decoder = DeformableDetrDecoder(model.config)

    if model.config.with_box_refine:
        decoder.bbox_embed = model.bbox_embed
    if model.config.two_stage:
        decoder.class_embed = model.class_embed

    model.model.encoder = encoder
    model.model.decoder = decoder


def build_finetuning_model(
    model_name: str,
    label_mapping: LabelMapping,
    image_shortest_edge: int,
    image_longest_edge: int,
    auxiliary_loss: bool,
):
    config = AutoConfig.from_pretrained(model_name)
    config.num_labels = len(label_mapping.id2label)
    config.id2label = label_mapping.id2label
    config.label2id = label_mapping.label2id
    config.auxiliary_loss = auxiliary_loss
    image_processor = AutoImageProcessor.from_pretrained(
        model_name,
        size={"shortest_edge": image_shortest_edge, "longest_edge": image_longest_edge},
    )
    model = AutoModelForObjectDetection.from_pretrained(
        model_name,
        config=config,
        ignore_mismatched_sizes=True,
    )
    reinitialize_transformer(model)
    return model, image_processor


def load_checkpoint_bundle(checkpoint_dir: str | Path):
    checkpoint_dir = Path(checkpoint_dir)
    label_mapping = load_label_mapping(checkpoint_dir / "label_mapping.json")
    image_processor = AutoImageProcessor.from_pretrained(checkpoint_dir)
    model = AutoModelForObjectDetection.from_pretrained(checkpoint_dir)
    return model, image_processor, label_mapping
