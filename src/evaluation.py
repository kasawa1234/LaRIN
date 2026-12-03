from __future__ import annotations

from dataclasses import dataclass

import torch


CHECKPOINT_METRICS = (
    "MRR_filtered",
    "Hits@10_filtered",
    "Hits@50_filtered",
)
HITS_K = (1, 3, 5, 10, 20, 50)


def positive_matrix(
    num_nodes: int,
    pair_sets: list[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    matrix = torch.zeros((num_nodes, num_nodes), dtype=torch.bool, device=device)
    for pairs in pair_sets:
        positive = pairs[pairs[:, 2] == 1, :2].long()
        if positive.numel():
            matrix[positive[:, 0], positive[:, 1]] = True
    return matrix


def _average_tie_rank(scores: torch.Tensor, true_scores: torch.Tensor) -> torch.Tensor:
    greater = (scores > true_scores[:, None]).sum(dim=1)
    equal = (scores == true_scores[:, None]).sum(dim=1)
    return greater.to(torch.float32) + (equal.to(torch.float32) + 1.0) / 2.0


def positive_ranking_ranks(
    scores_matrix: torch.Tensor,
    positive_pairs: torch.Tensor,
    known_positive: torch.Tensor,
    holdout_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return evaluated positive pairs and their official raw/filtered ranks."""
    pairs = positive_pairs[positive_pairs[:, 2] == 1, :2].long()
    if holdout_mask is not None and pairs.numel():
        keep = holdout_mask[pairs[:, 0]] | holdout_mask[pairs[:, 1]]
        pairs = pairs[keep]

    if not pairs.numel():
        empty = scores_matrix.new_empty(0, dtype=torch.float32)
        return pairs, empty, empty

    source, target = pairs[:, 0], pairs[:, 1]
    scores = scores_matrix[source].clone()
    row = torch.arange(pairs.size(0), device=scores_matrix.device)
    scores[row, source] = -torch.inf
    true_scores = scores[row, target]
    raw_rank = _average_tie_rank(scores, true_scores)

    filtered_scores = scores.masked_fill(known_positive[source], -torch.inf)
    filtered_scores[row, target] = true_scores
    filtered_rank = _average_tie_rank(filtered_scores, true_scores)
    return pairs, raw_rank, filtered_rank


def ranking_metrics(
    probabilities: torch.Tensor,
    positive_pairs: torch.Tensor,
    known_positive: torch.Tensor,
    holdout_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    pairs, raw_rank, filtered_rank = positive_ranking_ranks(
        probabilities, positive_pairs, known_positive, holdout_mask
    )
    if not pairs.numel():
        result = {
            "MRR": 0.0,
            "MR": float(probabilities.size(0)),
            "MRR_filtered": 0.0,
            "MR_filtered": float(probabilities.size(0)),
        }
        for k in HITS_K:
            result[f"Hits@{k}"] = 0.0
            result[f"Hits@{k}_filtered"] = 0.0
        return result

    result = {
        "MRR": float(raw_rank.reciprocal().mean()),
        "MR": float(raw_rank.mean()),
        "MRR_filtered": float(filtered_rank.reciprocal().mean()),
        "MR_filtered": float(filtered_rank.mean()),
    }
    for k in HITS_K:
        result[f"Hits@{k}"] = float((raw_rank <= k).float().mean())
        result[f"Hits@{k}_filtered"] = float((filtered_rank <= k).float().mean())
    return result


def evaluate_logits(
    logits_matrix: torch.Tensor,
    split_pairs: torch.Tensor,
    known_positive: torch.Tensor,
    holdout_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Filtered KGC metrics of the positives that touch a held-out TF."""
    return ranking_metrics(torch.sigmoid(logits_matrix), split_pairs, known_positive, holdout_mask)


@dataclass
class CheckpointRecord:
    epoch: int
    metrics: dict[str, float]
    state_dict: dict[str, torch.Tensor]


class BestCheckpointSelector:
    """Keep the checkpoint with the best validation filtered MRR.

    Ties are broken by filtered Hits@10, Hits@50 and then the earlier epoch.
    """

    def __init__(self):
        self.best: CheckpointRecord | None = None
        self._best_key = None

    def update(self, epoch: int, metrics: dict[str, float], state_dict) -> None:
        key = (*(metrics[name] for name in CHECKPOINT_METRICS), -epoch)
        if self.best is not None and key <= self._best_key:
            return
        self._best_key = key
        self.best = CheckpointRecord(
            epoch=epoch,
            metrics=dict(metrics),
            state_dict={name: value.detach().cpu().clone() for name, value in state_dict.items()},
        )

    def select(self) -> CheckpointRecord:
        if self.best is None:
            raise RuntimeError("No validation checkpoint was recorded")
        return self.best
