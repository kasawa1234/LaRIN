"""BEELINE-KGC data for the inductive gene-holdout setting."""

from __future__ import annotations

import os.path as osp

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler


def load_expression(root_path, data_type, dataset, tf_num):
    """Gene-wise standardized expression profiles x_i (genes in rows)."""
    path = osp.join(
        osp.expanduser(root_path), f"{data_type} Dataset", dataset,
        f"TFs+{tf_num}", "BL--ExpressionData.csv",
    )
    expression = pd.read_csv(path, index_col=0)
    if expression.index.has_duplicates or expression.columns.has_duplicates:
        raise ValueError(f"Expression labels must be unique: {path}")
    if expression.shape[0] == 0 or expression.shape[1] == 0:
        raise ValueError(f"Expression matrix must be non-empty: {path}")
    feature = StandardScaler().fit_transform(
        expression.values.astype(np.float32).T
    ).T.astype(np.float32)
    return torch.from_numpy(feature), expression.index.tolist()


def _read_pairs(path):
    frame = pd.read_csv(path)
    if not {"TF", "Target", "Label"}.issubset(frame.columns):
        frame = pd.read_csv(path, index_col=0)
    return frame[["TF", "Target", "Label"]].values.astype(np.int64)


def _read_tf_set(path):
    frame = pd.read_csv(path)
    is_tf = frame["type"].astype(str).str.strip().str.upper() == "TF"
    return set(frame.loc[is_tf, "node"].astype(int).tolist())


def load_holdout_task(root_path, split_root, data_type, dataset, tf_num):
    """Load one task; held-out TFs are removed from the training graph.

    Train pairs are re-indexed to the training gene set, while validation and
    test pairs keep global gene indices and are scored on the full gene set.
    """
    feature, gene_names = load_expression(root_path, data_type, dataset, tf_num)
    split_dir = osp.join(osp.expanduser(split_root), data_type, dataset, f"TFs+{tf_num}")
    train_pairs = _read_pairs(osp.join(split_dir, "Train_set.csv"))
    val_pairs = _read_pairs(osp.join(split_dir, "Validation_set.csv"))
    test_pairs = _read_pairs(osp.join(split_dir, "Test_set.csv"))
    holdout_tfs = _read_tf_set(osp.join(split_dir, "TF_holdout.csv"))

    train_nodes = sorted(set(range(feature.size(0))) - holdout_tfs)
    global_to_local = {node: index for index, node in enumerate(train_nodes)}
    local_train_pairs = np.array(
        [
            [global_to_local[int(tf)], global_to_local[int(target)], int(label)]
            for tf, target, label in train_pairs
            if int(tf) in global_to_local and int(target) in global_to_local
        ],
        dtype=np.int64,
    ).reshape(-1, 3)
    return {
        "feature": feature,
        "train_feature": feature[torch.tensor(train_nodes, dtype=torch.long)],
        "gene_names": gene_names,
        "train_pairs": local_train_pairs,
        "train_pairs_global": train_pairs,
        "val_pairs": val_pairs,
        "test_pairs": test_pairs,
        "holdout_tf_set": holdout_tfs,
    }


def complete_edge_index(num_nodes: int, device: torch.device) -> torch.Tensor:
    """All ordered gene pairs without self-loops (the candidate space)."""
    nodes = torch.arange(num_nodes, device=device)
    source = nodes.repeat_interleave(num_nodes)
    target = nodes.repeat(num_nodes)
    keep = source != target
    return torch.stack([source[keep], target[keep]])


def positive_edge_mask(
    edge_index: torch.Tensor, positive_edge_index: torch.Tensor, num_nodes: int,
) -> torch.Tensor:
    if positive_edge_index.numel() == 0:
        return torch.zeros(edge_index.size(1), dtype=torch.bool, device=edge_index.device)
    edge_ids = edge_index[0].long() * num_nodes + edge_index[1].long()
    positive_ids = torch.sort(torch.unique(
        positive_edge_index[0].long() * num_nodes + positive_edge_index[1].long()
    )).values
    locations = torch.searchsorted(positive_ids, edge_ids)
    valid = locations < positive_ids.numel()
    return valid & (positive_ids[locations.clamp_max(positive_ids.numel() - 1)] == edge_ids)


def positive_edges(pairs: np.ndarray, device: torch.device) -> torch.Tensor:
    positive = pairs[pairs[:, 2] == 1, :2]
    return torch.from_numpy(positive.astype(np.int64)).T.to(device)


def symmetrize(edges: torch.Tensor) -> torch.Tensor:
    return torch.unique(torch.cat([edges, edges.flip(0)], dim=1), dim=1)
