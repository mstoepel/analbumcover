"""CLI: evaluate a trained checkpoint on the test split."""

from __future__ import annotations

import argparse

from analbumcover.evaluate import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to YAML config (defaults to configs/default.yaml)")
    args = parser.parse_args()
    evaluate(args.config)


if __name__ == "__main__":
    main()
