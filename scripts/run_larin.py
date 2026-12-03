#!/usr/bin/env python3
"""Train and evaluate LaRIN or PreLaRIN on one BEELINE-KGC inductive gene-holdout task.

LaRIN is trained from scratch. PreLaRIN is first pretrained with Masked Latent
Relation Recovery (MLRR) and then fine-tuned from the final pretraining
checkpoint of the same seed. All hyperparameters are in configs/larin.yaml.

Example:
    python scripts/run_larin.py --method larin --dataset hESC --tf-num 500 --seed 0
    python scripts/run_larin.py --method prelarin --dataset hESC --tf-num 500 --seed 0
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASETS = ("hESC", "hHEP", "mDC", "mESC", "mHSC-E", "mHSC-GM", "mHSC-L")


def run(script: str, config_path: Path, log_path: Path) -> None:
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "src" / script), "--config", str(config_path)],
            cwd=REPO_ROOT, check=True, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", choices=("larin", "prelarin"), required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--tf-num", type=int, choices=(500, 1000), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0, help="-1 for CPU")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "larin.yaml")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "runs")
    args = parser.parse_args()
    run_dir = (args.output_root.resolve() / args.method / args.dataset
               / f"TFs+{args.tf_num}" / f"seed_{args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)

    config = OmegaConf.load(args.config)
    config.data.root_path = str(REPO_ROOT / "benchmark_dataset")
    config.data.split_root = str(REPO_ROOT / "data_tf_holdout")
    config.data.dataset = args.dataset
    config.data.tf_num = args.tf_num
    config.general.seed = args.seed
    config.general.gpu = args.gpu
    name = f"{args.method}__{args.dataset}__TFs{args.tf_num}__seed{args.seed}"

    if args.method == "prelarin":
        checkpoint = run_dir / "pretrain" / "last.pt"
        config.general.name = f"{name}__pretrain"
        config.general.output_csv = str(run_dir / "pretrain_results.csv")
        config.pretraining.checkpoint = str(checkpoint)
        OmegaConf.save(config, run_dir / "pretrain_config.yaml")
        run("pretrain.py", run_dir / "pretrain_config.yaml", run_dir / "pretrain.log")
        config.training.pretrained_checkpoint = str(checkpoint)

    config.general.name = name
    config.general.output_csv = str(run_dir / "results.csv")
    OmegaConf.save(config, run_dir / "train_config.yaml")
    run("train.py", run_dir / "train_config.yaml", run_dir / "train.log")
    print(f"Results written to {config.general.output_csv}")


if __name__ == "__main__":
    main()
