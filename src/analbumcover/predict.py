"""Single-image inference."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from .data.dataset import eval_transforms
from .device import pick_device
from .models.classifier import build_model


class GenreClassifier:
    """Wraps a trained checkpoint for repeated inference."""

    def __init__(self, checkpoint_path: str | Path, device: torch.device | None = None) -> None:
        self.device = device or pick_device()
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.label_map: dict[str, int] = ckpt["label_map"]
        self.inv_label_map = {v: k for k, v in self.label_map.items()}
        self.image_size: int = ckpt["image_size"]
        self.model = build_model(
            ckpt["model_name"], num_classes=len(self.label_map), pretrained=False
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.transform = eval_transforms(self.image_size)

    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict[str, float]:
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = F.softmax(self.model(tensor), dim=1)[0].cpu().tolist()
        return {self.inv_label_map[i]: float(p) for i, p in enumerate(probs)}
