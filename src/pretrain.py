#!/usr/bin/env python3
"""MLRR pretraining of PreLaRIN on the training graph of one task."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

from data import load_holdout_task, positive_edges
from larin import build_larin
from mlrr import pretrain_mlrr
from train import device_for, seed_everything
from result_io import save_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    config = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    OmegaConf.resolve(config)
    seed_everything(int(config.general.seed))
    device = device_for(config)
    print(OmegaConf.to_yaml(config, resolve=True), flush=True)

    data = config.data
    task = load_holdout_task(data.root_path, data.split_root, data.data_type, data.dataset, data.tf_num)
    feature = task["train_feature"].to(device)
    edges = positive_edges(task["train_pairs"], device)
    model = build_larin(config, feature.size(1), build_decoder=False).to(device)

    start = time.time()
    metrics = pretrain_mlrr(config, model, feature, edges)
    save_results({
        "name": config.general.name,
        "stage": "pretrain",
        "dataset": data.dataset,
        "tf_num": data.tf_num,
        "seed": config.general.seed,
        "checkpoint": config.pretraining.checkpoint,
        "time_sec": f"{time.time() - start:.1f}",
        **{key: f"{value:.4f}" for key, value in metrics.items()},
    }, Path(config.general.output_csv))


if __name__ == "__main__":
    main()
