"""Discrete relation induction: the latent multi-relational graph of LaRIN."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LatentRelationGraph:
    """Relations of every encoded pair and the induced message graph.

    ``continuous_relation`` holds z_ij from the relation encoder and
    ``relation`` the quantized relation; ``relation_type`` is the relation
    index r_ij.
    """

    edge_index: torch.Tensor
    positive_mask: torch.Tensor
    continuous_relation: torch.Tensor
    relation: torch.Tensor
    relation_type: torch.Tensor
    codebook: torch.Tensor
    num_nodes: int

    def _locations(self, pairs: torch.Tensor) -> torch.Tensor:
        pair_ids = pairs[:, 0].long() * self.num_nodes + pairs[:, 1].long()
        edge_ids = self.edge_index[0].long() * self.num_nodes + self.edge_index[1].long()
        sorted_ids, order = torch.sort(edge_ids)
        locations = torch.searchsorted(sorted_ids, pair_ids)
        valid = locations < sorted_ids.numel()
        valid &= sorted_ids[locations.clamp_max(sorted_ids.numel() - 1)] == pair_ids
        if not bool(valid.all()):
            raise ValueError("A decoded pair is missing from the relation graph")
        return order[locations]

    def continuous_relation_for_pairs(self, pairs: torch.Tensor) -> torch.Tensor:
        return self.continuous_relation[self._locations(pairs)]

    @property
    def message_edge_index(self) -> torch.Tensor:
        return self.edge_index[:, self.positive_mask]

    @property
    def message_relation(self) -> torch.Tensor:
        return self.relation[self.positive_mask]


def encode_relations(
    relation_encoder: nn.Module, x: torch.Tensor, edge_index: torch.Tensor, chunk_size: int,
) -> torch.Tensor:
    source, target = edge_index.long()
    if source.numel() <= chunk_size:
        return relation_encoder(x, source, target)
    return torch.cat([
        relation_encoder(x, source[start:start + chunk_size], target[start:start + chunk_size])
        for start in range(0, source.numel(), chunk_size)
    ])


def _frozen_copy(quantizer):
    """Snapshot of the codebook used for pairs that must not update it."""
    snapshot = deepcopy(quantizer)
    snapshot.train(quantizer.training)
    for parameter in snapshot.parameters():
        parameter.requires_grad_(False)
    return snapshot


def _quantize_positives(quantizer, relation, update_codebook, compute_vq_loss):
    """Quantize positive-edge relations.

    With a live codebook this is the full VQ step (EMA update, commitment,
    diversity and orthogonality losses). With a frozen codebook only the
    commitment term L_com is kept.
    """
    if update_codebook:
        quantized, relation_type, vq_loss = quantizer(relation)
        return quantized, relation_type.long(), vq_loss
    quantized, relation_type, _ = quantizer(relation, freeze_codebook=True)
    vq_loss = None
    if compute_vq_loss:
        vq_loss = quantizer.commitment_weight * F.mse_loss(
            F.normalize(relation, dim=-1, eps=1e-6), quantized.detach()
        )
    return quantized, relation_type.long(), vq_loss


def _relation_edges(edge_index, positive_mask, required_edge_index, num_nodes):
    """Pairs that need a relation: observed positives plus the pairs to decode."""
    positive_edges = edge_index[:, positive_mask]
    parts = [positive_edges]
    if required_edge_index is not None and required_edge_index.numel():
        parts.append(required_edge_index.to(edge_index.device).long())
    merged = torch.cat(parts, dim=1)
    ids = torch.sort(torch.unique(merged[0].long() * num_nodes + merged[1].long())).values
    edges = torch.stack([ids // num_nodes, ids % num_nodes])
    positive_ids = torch.sort(torch.unique(
        positive_edges[0].long() * num_nodes + positive_edges[1].long()
    )).values
    if positive_ids.numel():
        locations = torch.searchsorted(positive_ids, ids)
        is_positive = locations < positive_ids.numel()
        is_positive &= positive_ids[locations.clamp_max(positive_ids.numel() - 1)] == ids
    else:
        is_positive = torch.zeros(ids.numel(), dtype=torch.bool, device=ids.device)
    return edges, is_positive


def induce_latent_relations(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    positive_mask: torch.Tensor,
    *,
    relation_encoder: nn.Module,
    quantizer,
    update_codebook: bool,
    compute_vq_loss: bool,
    chunk_size: int,
    required_edge_index: torch.Tensor | None = None,
) -> tuple[LatentRelationGraph, torch.Tensor | None]:
    positive_mask = positive_mask.bool()
    if not bool(quantizer._codebook.initted) and bool(positive_mask.any()):
        with torch.no_grad():
            positive_relation = encode_relations(
                relation_encoder, x, edge_index[:, positive_mask], chunk_size
            )
            quantizer(positive_relation.detach(), freeze_codebook=True)
    frozen_quantizer = _frozen_copy(quantizer)
    codebook = frozen_quantizer.codebook.detach().clone()

    edge_index, positive_mask = _relation_edges(
        edge_index, positive_mask, required_edge_index, x.size(0)
    )
    continuous = encode_relations(relation_encoder, x, edge_index, chunk_size)
    relation = continuous.new_empty(continuous.size(0), continuous.size(1))
    relation_type = torch.empty(continuous.size(0), dtype=torch.long, device=x.device)

    vq_loss = None
    positive_indices = positive_mask.nonzero(as_tuple=False).flatten()
    if positive_indices.numel():
        quantized, positive_type, vq_loss = _quantize_positives(
            quantizer if update_codebook else frozen_quantizer,
            continuous[positive_indices], update_codebook, compute_vq_loss,
        )
        relation[positive_indices] = quantized
        relation_type[positive_indices] = positive_type
    other_indices = (~positive_mask).nonzero(as_tuple=False).flatten()
    for start in range(0, other_indices.numel(), chunk_size):
        ids = other_indices[start:start + chunk_size]
        quantized, code, _ = frozen_quantizer(continuous[ids], freeze_codebook=True)
        relation[ids] = quantized
        relation_type[ids] = code.long()

    return LatentRelationGraph(
        edge_index=edge_index,
        positive_mask=positive_mask,
        continuous_relation=continuous,
        relation=relation,
        relation_type=relation_type,
        codebook=codebook,
        num_nodes=x.size(0),
    ), vq_loss
