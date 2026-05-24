"""CLI: fetch album covers from Spotify into data/covers/<genre>/."""

from __future__ import annotations

import argparse

from analbumcover.config import load_config, resolve_path
from analbumcover.data.download import fetch_genres


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to YAML config (defaults to configs/default.yaml)")
    parser.add_argument(
        "--genres",
        default=None,
        help="Comma-separated genre list to override the config (e.g., 'metal,pop').",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Override config's albums_per_genre (useful for smoke tests).",
    )
    args = parser.parse_args()

    config = load_config(args.config) if args.config else load_config()
    genres = args.genres.split(",") if args.genres else config["genres"]
    limit = args.limit if args.limit is not None else config["fetch"]["albums_per_genre"]

    fetch_genres(
        genres=[g.strip() for g in genres],
        albums_per_genre=limit,
        covers_root=resolve_path(config["data"]["covers_root"]),
        manifest_path=resolve_path(config["data"]["manifest_path"]),
    )


if __name__ == "__main__":
    main()
