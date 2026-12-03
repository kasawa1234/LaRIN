#!/usr/bin/env python3
"""Train LaRIN (or fine-tune PreLaRIN) on one task and test the selected checkpoint."""

from __future__ import annotations

import argparse
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR

from data import complete_edge_index, load_holdout_task, positive_edge_mask, positive_edges, symmetrize
from evaluation import CHECKPOINT_METRICS, BestCheckpointSelector, evaluate_logits, positive_matrix
from larin import build_larin
from mlrr import load_pretrain_checkpoint
from result_io import save_results


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_for(config: DictConfig) -> torch.device:
    gpu = int(config.general.gpu)
    return torch.device(f"cuda:{gpu}" if torch.cuda.is_available() and gpu >= 0 else "cpu")


@dataclass
class Task:
    """Training graph over non-held-out genes; evaluation graph over all genes."""

    train_feature: torch.Tensor
    train_edge_index: torch.Tensor
    train_positive_mask: torch.Tensor
    train_pairs: torch.Tensor
    eval_feature: torch.Tensor
    eval_edge_index: torch.Tensor
    eval_positive_mask: torch.Tensor
    val_pairs: torch.Tensor
    test_pairs: torch.Tensor
    val_known_positive: torch.Tensor
    test_known_positive: torch.Tensor
    holdout_mask: torch.Tensor


def prepare_task(config: DictConfig, device: torch.device) -> Task:
    data = config.data
    raw = load_holdout_task(data.root_path, data.split_root, data.data_type, data.dataset, data.tf_num)
    train_feature = raw["train_feature"].to(device)
    eval_feature = raw["feature"].to(device)
    as_tensor = lambda pairs: torch.from_numpy(pairs.astype(np.int64)).to(device)  # noqa: E731
    train_pairs = as_tensor(raw["train_pairs"])
    train_global_pairs = as_tensor(raw["train_pairs_global"])
    val_pairs, test_pairs = as_tensor(raw["val_pairs"]), as_tensor(raw["test_pairs"])

    train_positive = symmetrize(positive_edges(raw["train_pairs"], device))
    eval_positive = symmetrize(positive_edges(raw["train_pairs_global"], device))
    train_edges = complete_edge_index(train_feature.size(0), device)
    eval_edges = complete_edge_index(eval_feature.size(0), device)

    holdout_mask = torch.zeros(eval_feature.size(0), dtype=torch.bool, device=device)
    holdout_mask[list(raw["holdout_tf_set"])] = True
    return Task(
        train_feature=train_feature,
        train_edge_index=train_edges,
        train_positive_mask=positive_edge_mask(train_edges, train_positive, train_feature.size(0)),
        train_pairs=train_pairs,
        eval_feature=eval_feature,
        eval_edge_index=eval_edges,
        eval_positive_mask=positive_edge_mask(eval_edges, eval_positive, eval_feature.size(0)),
        val_pairs=val_pairs,
        test_pairs=test_pairs,
        # Filtered ranking removes other known positives.
        val_known_positive=positive_matrix(eval_feature.size(0), [train_global_pairs, val_pairs], device),
        test_known_positive=positive_matrix(
            eval_feature.size(0), [train_global_pairs, val_pairs, test_pairs], device
        ),
        holdout_mask=holdout_mask,
    )


def train_epoch(config, task: Task, model, optimizer, scheduler) -> float:
    """One full-batch optimizer step on the saved training pairs."""
    model.train()
    optimizer.zero_grad()
    pairs, labels = task.train_pairs[:, :2].long(), task.train_pairs[:, 2].float()
    h, vq_loss, graph = model.encode(
        task.train_feature, task.train_edge_index, task.train_positive_mask,
        compute_vq_loss=True, required_edge_index=pairs.T,
    )
    logits = model.pair_logits(*model.decoder.embed(h), pairs, graph)
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    if vq_loss is not None:
        loss = loss + float(config.training.vq_weight) * vq_loss
    loss.backward()
    optimizer.step()
    scheduler.step()
    return float(loss)


@torch.no_grad()
def evaluation_logits(task: Task, model) -> torch.Tensor:
    model.eval()
    return model.all_pair_logits(task.eval_feature, task.eval_edge_index, task.eval_positive_mask)


def train(config: DictConfig, device: torch.device) -> dict[str, float]:
    settings = config.training
    task = prepare_task(config, device)
    model = build_larin(config, task.train_feature.size(1)).to(device)
    pretrained = {"pretrained_epochs": 0.0}
    if settings.pretrained_checkpoint:
        # PreLaRIN: start from MLRR and keep the codebook frozen.
        pretrained = load_pretrain_checkpoint(Path(settings.pretrained_checkpoint), model, device)
        model.freeze_codebook(True)
        print(f"Loaded pretrain checkpoint: {settings.pretrained_checkpoint}", flush=True)

    optimizer = Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(settings.lr), weight_decay=float(settings.weight_decay),
    )
    scheduler = StepLR(optimizer, step_size=int(settings.lr_step_size), gamma=float(settings.lr_gamma))
    selector = BestCheckpointSelector()

    epochs = int(settings.epochs)
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(config, task, model, optimizer, scheduler)
        text = ""
        # Validate every `validation_interval` epochs and at the final epoch.
        if epoch % int(settings.validation_interval) == 0 or epoch == epochs:
            val_metrics = evaluate_logits(
                evaluation_logits(task, model), task.val_pairs, task.val_known_positive,
                task.holdout_mask,
            )
            selector.update(epoch, val_metrics, model.state_dict())
            text = " ".join(f"val_{name}={val_metrics[name]:.4f}" for name in CHECKPOINT_METRICS)
        if epoch == 1 or epoch % int(settings.log_interval) == 0 or epoch == epochs:
            print(f"Epoch {epoch:4d}/{epochs} loss={train_loss:.4f} {text}".rstrip(), flush=True)

    # Test the checkpoint with the best validation filtered MRR once.
    best = selector.select()
    model.load_state_dict(best.state_dict)
    metrics = evaluate_logits(
        evaluation_logits(task, model), task.test_pairs, task.test_known_positive, task.holdout_mask
    )
    metrics["best_epoch"] = float(best.epoch)
    metrics.update({f"best_val_{name}": value for name, value in best.metrics.items()})
    metrics.update(pretrained)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    config = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    OmegaConf.resolve(config)
    seed_everything(int(config.general.seed))
    print(OmegaConf.to_yaml(config, resolve=True), flush=True)

    start = time.time()
    metrics = train(config, device_for(config))
    save_results({
        "name": config.general.name,
        "stage": "train",
        "dataset": config.data.dataset,
        "tf_num": config.data.tf_num,
        "seed": config.general.seed,
        "pretrained_checkpoint": config.training.pretrained_checkpoint,
        "time_sec": f"{time.time() - start:.1f}",
        **{key: f"{value:.4f}" for key, value in metrics.items()},
    }, Path(config.general.output_csv))


if __name__ == "__main__":
    main()
