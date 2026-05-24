# analbumcover

Predict a music album's genre from its cover art. Fine-tunes a pretrained
ResNet50 (via [`timm`](https://github.com/huggingface/pytorch-image-models))
on album covers fetched from the Spotify Web API, and ships with a Gradio
demo for drag-and-drop inference.

This is a modernized rewrite of an original 2016 Keras/Theano experiment.

## Setup

Requires Python 3.10+ and [`uv`](https://github.com/astral-sh/uv).

```bash
uv sync
cp .env.example .env
# edit .env and fill in your Spotify client ID + secret
# (free signup at https://developer.spotify.com/dashboard)
```

## Fetch training data

```bash
uv run python scripts/fetch_data.py
```

Downloads ~5k 640×640 album covers across 10 broad genres (metal, rock, pop,
hip-hop, jazz, classical, electronic, country, R&B, folk) into
`data/covers/<genre>/<album_id>.jpg` and writes a manifest to `data/manifest.csv`.

For a smoke test:

```bash
uv run python scripts/fetch_data.py --genres metal,pop --limit 20
```

## Train

```bash
uv run python scripts/train.py
```

Two-stage transfer learning: warm up the classifier head, then fine-tune the
full backbone at a lower learning rate. Best checkpoint (by validation loss)
is written to `models/best.pt`; per-epoch metrics go to `models/training_log.csv`.

## Evaluate

```bash
uv run python scripts/evaluate.py
```

Prints overall accuracy, per-class precision/recall/F1, and saves a confusion
matrix to `models/confusion_matrix.png`.

## Demo

```bash
uv run python -m analbumcover.app
```

Opens a Gradio interface at <http://127.0.0.1:7860> — drag in an album cover
and see top-3 genre predictions.

## Tests

```bash
uv run pytest
```

## Configuration

All knobs (genres, image size, batch size, epochs, learning rates) live in
[`configs/default.yaml`](configs/default.yaml). Pass `--config path/to/other.yaml`
to any CLI to override.

## Project layout

```
src/analbumcover/
├── config.py              # YAML config loading
├── device.py              # CUDA / MPS / CPU autodetect
├── data/
│   ├── spotify_client.py  # Spotify Web API client
│   ├── download.py        # cover downloader + manifest builder
│   └── dataset.py         # PyTorch Dataset, transforms, stratified split
├── models/
│   └── classifier.py      # timm-backed model factory + freeze helpers
├── train.py               # two-stage transfer learning loop
├── evaluate.py            # test-set metrics + confusion matrix
├── predict.py             # single-image inference wrapper
└── app.py                 # Gradio demo
```
