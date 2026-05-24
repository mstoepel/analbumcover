# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Predict music genre from album cover art. Fine-tunes a pretrained ResNet50
(via `timm`) on covers fetched from the Spotify Web API and ships a Gradio
demo. Python 3.10+, PyTorch, `uv` for env/deps.

## Commands

```bash
# install / sync deps
uv sync

# run a single test (or all)
uv run pytest tests/test_dataset.py::test_build_model_output_dim -q
uv run pytest

# lint
uv run ruff check .

# end-to-end pipeline (Spotify creds required for fetch — see .env.example)
uv run python scripts/fetch_data.py --genres metal,pop --limit 20   # smoke fetch
uv run python scripts/fetch_data.py                                  # full fetch
uv run python scripts/train.py
uv run python scripts/evaluate.py
uv run python -m analbumcover.app                                    # Gradio demo
```

All CLIs accept `--config path/to/other.yaml` to override
[`configs/default.yaml`](configs/default.yaml), which is the single source of
truth for genres, image size, batch size, epochs, learning rates, and output
paths.

## Architecture

The pipeline is **fetch → manifest → train → evaluate / demo**, and the
`data/manifest.csv` file is the contract between stages.

- `data/spotify_client.py` and `data/download.py` write
  `data/covers/<genre>/<album_id>.jpg` plus a manifest CSV
  (`album_id, genre, artist, album_name, path`). `album_id` (not filename
  parsing) is the dedupe key. Manifest `path` is **relative to the manifest's
  parent directory** — `load_manifest` resolves it.
- `data/dataset.py` reads the manifest, builds a sorted genre→int `label_map`,
  does a **seeded stratified 70/15/15 split**, and returns three DataLoaders
  plus the label_map. ImageNet mean/std normalization is required because the
  backbone is pretrained on ImageNet.
- `models/classifier.py` is a thin `timm.create_model` factory plus
  `freeze_backbone` / `unfreeze_all` helpers that rely on `timm`'s
  `get_classifier()` to identify the head.
- `train.py` runs **two-stage transfer learning**: warm up the head with the
  backbone frozen (`lr_head`), then unfreeze and fine-tune everything at
  `lr_finetune`. Checkpoints save `state_dict` **plus `label_map`,
  `model_name`, and `image_size`** — `predict.py` and `evaluate.py` reconstruct
  the model from these fields, so don't drop them.
- `predict.GenreClassifier` is the shared inference path used by both
  `evaluate.py` and `app.py` — keep transforms consistent by routing all
  inference through it (or through `eval_transforms`).
- `device.pick_device()` orders CUDA > MPS > CPU. MPS works for inference but
  some ops still fall back to CPU.

`config.py` exposes `REPO_ROOT` and `resolve_path()` — use it to turn config's
relative paths into absolute ones from anywhere in the codebase.

## Constraints worth remembering

- **NumPy is pinned to `<2`** because the project pins `torch<2.3` for Intel
  Mac wheel compatibility, and PyTorch 2.2 was built against NumPy 1.x. Don't
  upgrade NumPy without also bumping torch and confirming the user's platform
  still has wheels.
- The Spotify search API caps results at offset 1000 / 50 per page —
  `search_albums_by_genre` silently clamps to that. Don't promise more.
- `data/` and `models/` are gitignored. Fixtures for tests are built inline in
  `tests/test_dataset.py` (tiny PIL images); don't add real album covers to
  the repo.
