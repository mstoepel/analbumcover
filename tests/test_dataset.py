"""Smoke tests for dataset, transforms, and model wiring."""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from PIL import Image

from analbumcover.data.dataset import (
    AlbumCoverDataset,
    build_label_map,
    eval_transforms,
    load_manifest,
    stratified_split,
)
from analbumcover.models.classifier import build_model


def _make_fixture(tmp_path: Path, n_per_genre: int = 4) -> Path:
    covers_root = tmp_path / "covers"
    manifest_path = tmp_path / "manifest.csv"
    rows = []
    for genre in ("metal", "pop"):
        (covers_root / genre).mkdir(parents=True, exist_ok=True)
        for i in range(n_per_genre):
            album_id = f"{genre}{i}"
            img_path = covers_root / genre / f"{album_id}.jpg"
            Image.new("RGB", (64, 64), color=(i * 30 % 255, 100, 200)).save(img_path)
            rows.append(
                {
                    "album_id": album_id,
                    "genre": genre,
                    "artist": "x",
                    "album_name": "y",
                    "path": str(img_path.relative_to(tmp_path)),
                }
            )
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["album_id", "genre", "artist", "album_name", "path"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return manifest_path


def test_dataset_returns_correctly_shaped_tensor(tmp_path: Path) -> None:
    manifest_path = _make_fixture(tmp_path)
    rows = load_manifest(manifest_path)
    label_map = build_label_map(rows)
    ds = AlbumCoverDataset(rows, label_map, eval_transforms(224))

    image, label = ds[0]
    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, 224, 224)
    assert image.dtype == torch.float32
    assert label in label_map.values()
    assert len(ds) == 8


def test_stratified_split_keeps_all_genres(tmp_path: Path) -> None:
    manifest_path = _make_fixture(tmp_path, n_per_genre=10)
    rows = load_manifest(manifest_path)
    train, val, test = stratified_split(rows, train_frac=0.7, val_frac=0.15, seed=0)
    assert len(train) + len(val) + len(test) == len(rows)
    assert {r.genre for r in train} == {"metal", "pop"}
    assert {r.genre for r in val} == {"metal", "pop"}
    assert {r.genre for r in test} == {"metal", "pop"}


def test_build_model_output_dim() -> None:
    # Use a tiny pretrained=False model so the test stays offline + fast.
    model = build_model("resnet18", num_classes=5, pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 5)
