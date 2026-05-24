"""Gradio demo: drop an album cover, get genre predictions."""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
from PIL import Image

from .config import load_config, resolve_path
from .predict import GenreClassifier


def build_interface(checkpoint_path: Path) -> gr.Interface:
    clf = GenreClassifier(checkpoint_path)

    def infer(image: Image.Image) -> dict[str, float]:
        if image is None:
            return {}
        return clf.predict(image)

    return gr.Interface(
        fn=infer,
        inputs=gr.Image(type="pil", label="Album cover"),
        outputs=gr.Label(num_top_classes=3, label="Predicted genre"),
        title="Album Cover Genre Classifier",
        description="Drop an album cover image; the model returns its top-3 genre guesses.",
        allow_flagging="never",
    )


def main() -> None:
    config = load_config()
    ckpt_path = resolve_path(config["train"]["output_dir"]) / config["train"]["checkpoint_name"]
    if not ckpt_path.exists():
        raise SystemExit(
            f"Checkpoint not found at {ckpt_path}. Train a model first via scripts/train.py."
        )
    iface = build_interface(ckpt_path)
    iface.launch(server_name=os.environ.get("GRADIO_HOST", "127.0.0.1"))


if __name__ == "__main__":
    main()
