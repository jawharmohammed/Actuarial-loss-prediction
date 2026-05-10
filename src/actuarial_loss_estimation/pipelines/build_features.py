"""Pipeline: raw CSV → processed features → data/processed/.

Run:  python -m actuarial_loss_estimation.pipelines.build_features
      python -m actuarial_loss_estimation.pipelines.build_features --no-embeddings
"""
from __future__ import annotations

import argparse

from ..config import load_config
from ..features.build import build_features, save_processed
from ..utils import get_logger

log = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build processed features and save to data/processed/")
    p.add_argument("--data-config", default="data", help="YAML config name (default: data)")
    p.add_argument("--features-config", default="features", help="YAML config name (default: features)")
    p.add_argument("--no-embeddings", action="store_true", help="Skip OpenAI embedding generation")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_cfg = load_config(args.data_config)
    feat_cfg = load_config(args.features_config)

    if args.no_embeddings:
        feat_cfg["embeddings"]["enabled"] = False
        log.info("Embeddings disabled via --no-embeddings")

    processed = build_features(data_cfg, feat_cfg)
    save_processed(processed)
    log.info("Done — processed artefacts saved to data/processed/")


if __name__ == "__main__":
    main()
