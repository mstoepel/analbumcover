"""CLI: train the album cover genre classifier."""

from __future__ import annotations

import argparse

from analbumcover.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to YAML config (defaults to configs/default.yaml)")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
