"""Run a trained checkpoint over the test split and report metrics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from .config import load_config, resolve_path
from .data.dataset import get_dataloaders
from .device import pick_device
from .models.classifier import build_model


def evaluate(config_path: str | Path | None = None) -> None:
    config = load_config(config_path) if config_path else load_config()
    device = pick_device()

    _, _, test_dl, label_map = get_dataloaders(config)
    inv_label_map = {v: k for k, v in label_map.items()}
    class_names = [inv_label_map[i] for i in range(len(label_map))]

    output_dir = resolve_path(config["train"]["output_dir"])
    ckpt_path = output_dir / config["train"]["checkpoint_name"]
    ckpt = torch.load(ckpt_path, map_location=device)

    model = build_model(ckpt["model_name"], num_classes=len(label_map), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    all_preds: list[int] = []
    all_labels: list[int] = []
    with torch.no_grad():
        for images, labels in test_dl:
            images = images.to(device)
            logits = model(images)
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.tolist())

    preds = np.array(all_preds)
    labels = np.array(all_labels)
    acc = (preds == labels).mean()
    print(f"Test accuracy: {acc:.4f}")
    print()
    print(classification_report(labels, preds, target_names=class_names, digits=3))

    cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=120)
    print(f"Saved confusion matrix to {cm_path}")
