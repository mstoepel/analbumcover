"""Two-stage transfer learning training loop."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import load_config, resolve_path
from .data.dataset import get_dataloaders
from .device import pick_device
from .models.classifier import build_model, freeze_backbone, unfreeze_all


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    desc: str = "",
) -> tuple[float, float]:
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss = 0.0
    total_correct = 0
    total_n = 0
    with torch.set_grad_enabled(train_mode):
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_n += images.size(0)
    return total_loss / max(total_n, 1), total_correct / max(total_n, 1)


def _save_checkpoint(
    model: nn.Module,
    label_map: dict[str, int],
    model_name: str,
    image_size: int,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "label_map": label_map,
            "model_name": model_name,
            "image_size": image_size,
        },
        out_path,
    )


def train(config_path: str | Path | None = None) -> Path:
    config = load_config(config_path) if config_path else load_config()
    set_seed(config["seed"])

    device = pick_device()
    print(f"Using device: {device}")

    train_dl, val_dl, _, label_map = get_dataloaders(config)
    print(f"Genres: {label_map}")
    print(f"Train: {len(train_dl.dataset)}  Val: {len(val_dl.dataset)}")

    model_cfg = config["model"]
    train_cfg = config["train"]
    model = build_model(model_cfg["name"], num_classes=len(label_map), pretrained=model_cfg["pretrained"])
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    output_dir = resolve_path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / train_cfg["checkpoint_name"]
    log_path = output_dir / train_cfg["log_csv"]

    log_rows: list[dict] = []
    best_val_loss = float("inf")

    def step(stage: str, num_epochs: int, lr: float) -> None:
        nonlocal best_val_loss
        params = [p for p in model.parameters() if p.requires_grad]
        optim = AdamW(params, lr=lr, weight_decay=train_cfg["weight_decay"])
        sched = CosineAnnealingLR(optim, T_max=max(num_epochs, 1))
        for epoch in range(1, num_epochs + 1):
            train_loss, train_acc = _run_epoch(
                model, train_dl, criterion, device, optim, desc=f"{stage} train e{epoch}"
            )
            val_loss, val_acc = _run_epoch(
                model, val_dl, criterion, device, None, desc=f"{stage} val e{epoch}"
            )
            sched.step()
            print(
                f"[{stage} {epoch}/{num_epochs}] "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )
            log_rows.append(
                {
                    "stage": stage,
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                }
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                _save_checkpoint(
                    model,
                    label_map,
                    model_cfg["name"],
                    config["data"]["image_size"],
                    ckpt_path,
                )
                print(f"  saved best checkpoint to {ckpt_path}")

    # Stage 1: train head only
    freeze_backbone(model)
    step("head", train_cfg["epochs_head"], train_cfg["lr_head"])
    # Stage 2: fine-tune everything
    unfreeze_all(model)
    step("finetune", train_cfg["epochs_finetune"], train_cfg["lr_finetune"])

    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["stage", "epoch", "train_loss", "train_acc", "val_loss", "val_acc"],
        )
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"Wrote training log to {log_path}")
    print(f"Best val_loss={best_val_loss:.4f}  checkpoint={ckpt_path}")

    label_map_path = output_dir / "label_map.json"
    with open(label_map_path, "w") as f:
        json.dump(label_map, f, indent=2)
    return ckpt_path
