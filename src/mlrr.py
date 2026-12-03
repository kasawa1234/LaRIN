"""Masked Latent Relation Recovery (MLRR), the pretraining objective of PreLaRIN."""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.optim import Adam

from larin import ResidualOddsDecoder


def _state_dict_cpu(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in module.state_dict().items()}


def save_pretrain_checkpoint(path: Path, *, config, model, decoder, metrics, **extra_modules):
    """Encoder (node projection, relation encoder, codebook, message passing)
    and the masked-edge decoder; together they initialize the PreLaRIN model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "encoder_state_dict": _state_dict_cpu(model),
        "decoder_state_dict": _state_dict_cpu(decoder),
        **{f"{name}_state_dict": _state_dict_cpu(module) for name, module in extra_modules.items()},
        "metrics": dict(metrics),
        "config": OmegaConf.to_container(config, resolve=True),
    }, path)


def load_pretrain_checkpoint(path: Path, model, device: torch.device) -> dict[str, float]:
    """Load the full pretrained LaRIN (encoder + decoder) strictly."""
    checkpoint = torch.load(path, map_location=device)
    state = dict(checkpoint["encoder_state_dict"])
    state.update({f"decoder.{name}": value for name, value in checkpoint["decoder_state_dict"].items()})
    model.load_state_dict(state, strict=True)
    return {"pretrained_epochs": float(checkpoint["metrics"].get("pretrain_epochs", 0.0))}


def mask_edges(positive_edges: torch.Tensor, mask_rate: float):
    """Split the observed positives into a residual graph and masked edges."""
    if not 0.0 < mask_rate < 1.0:
        raise ValueError("pretraining.edge_mask_rate must be in (0, 1)")
    edge_count = positive_edges.size(1)
    if edge_count < 2:
        raise ValueError("MLRR requires at least two positive edges")
    masked_count = min(edge_count - 1, max(1, int(round(edge_count * mask_rate))))
    order = torch.randperm(edge_count, device=positive_edges.device)
    return positive_edges[:, order[masked_count:]], positive_edges[:, order[:masked_count]]


def corrupt_targets(positive_edges: torch.Tensor, query_edges: torch.Tensor, num_nodes: int,
                    negative_ratio: int) -> torch.Tensor:
    """For each masked positive (i, j), sample (i, j') with j' not a known target of i."""
    source = query_edges[0].long().repeat_interleave(int(negative_ratio))
    target = torch.randint(num_nodes, source.shape, device=source.device)
    known_ids = torch.sort(torch.unique(
        positive_edges[0].long() * num_nodes + positive_edges[1].long()
    )).values

    def is_invalid(candidate_source, candidate_target):
        candidate_ids = candidate_source * num_nodes + candidate_target
        locations = torch.searchsorted(known_ids, candidate_ids)
        known = locations < known_ids.numel()
        known &= known_ids[locations.clamp_max(known_ids.numel() - 1)] == candidate_ids
        return known | (candidate_source == candidate_target)

    invalid = is_invalid(source, target)
    for _ in range(32):
        if not bool(invalid.any()):
            break
        target[invalid] = torch.randint(num_nodes, (int(invalid.sum()),), device=source.device)
        invalid = is_invalid(source, target)
    if bool(invalid.any()):
        candidates = torch.arange(num_nodes, device=source.device)
        for index in invalid.nonzero(as_tuple=False).flatten().tolist():
            valid = ~is_invalid(source[index].expand_as(candidates), candidates)
            if not bool(valid.any()):
                raise ValueError(f"Source node {int(source[index])} has no valid negative target")
            target[index] = candidates[valid][0]
    return torch.stack([source, target])


@torch.no_grad()
def sinkhorn_targets(logits: torch.Tensor, iterations: int) -> torch.Tensor:
    """Balanced teacher relation targets over the codebook."""
    assignments = torch.exp(logits - logits.max()).T
    assignments /= assignments.sum().clamp_min(torch.finfo(assignments.dtype).tiny)
    code_count, sample_count = assignments.shape
    for _ in range(max(1, int(iterations))):
        assignments /= assignments.sum(dim=1, keepdim=True).clamp_min(1e-12)
        assignments /= code_count
        assignments /= assignments.sum(dim=0, keepdim=True).clamp_min(1e-12)
        assignments /= sample_count
    assignments *= sample_count
    return assignments.T


@torch.no_grad()
def ema_update(teacher: torch.nn.Module, student: torch.nn.Module, momentum: float) -> None:
    for teacher_parameter, student_parameter in zip(teacher.parameters(), student.parameters()):
        teacher_parameter.mul_(momentum).add_(student_parameter.detach(), alpha=1.0 - momentum)


@torch.no_grad()
def codebook_statistics(model, feature, positive_edges) -> dict[str, float]:
    source, target = positive_edges.long()
    relation = torch.cat([
        model.relation_encoder(feature, source[start:start + model.chunk_size],
                               target[start:start + model.chunk_size])
        for start in range(0, positive_edges.size(1), model.chunk_size)
    ])
    _, relation_type, _ = model.quantizer(relation, freeze_codebook=True)
    counts = torch.bincount(relation_type.long().flatten(), minlength=model.num_codes).float()
    probability = counts[counts > 0] / counts.sum().clamp_min(1.0)
    entropy = -(probability * probability.log()).sum() / math.log(model.num_codes)
    return {
        "pretrain_code_usage": float((counts > 0).sum() / model.num_codes),
        "pretrain_code_entropy": float(entropy),
    }


def pretrain_mlrr(config, model, feature, positive_edges) -> dict[str, float]:
    """MLRR: recover teacher relation targets and existence of masked edges.

    L = l_rel L_rel + l_lat L_lat + l_bal L_bal + l_edge L_edge + l_VQ L_VQ
    """
    settings = config.pretraining
    if not positive_edges.numel():
        raise ValueError("Pretraining requires at least one positive edge")
    epochs = int(settings.epochs)
    model.freeze_codebook(False)

    # EMA teacher of the relation encoder generates relation targets.
    teacher = deepcopy(model.relation_encoder).to(feature.device)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    relation_predictor = torch.nn.Sequential(
        torch.nn.Linear(2 * model.embedding_dim, config.model.relation_encoder_hidden),
        torch.nn.GELU(),
        torch.nn.Linear(config.model.relation_encoder_hidden, model.relation_dim),
    ).to(feature.device)
    edge_decoder = ResidualOddsDecoder(
        model.embedding_dim, config.model.decoder_hidden_dim, config.model.output_dim,
        model.relation_dim, temperature=config.model.decoder.temperature,
        alpha_init=config.model.decoder.alpha_init,
        output_dropout=config.model.output_dropout,
    ).to(feature.device)

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    parameters.extend(relation_predictor.parameters())
    parameters.extend(edge_decoder.parameters())
    optimizer = Adam(parameters, lr=float(settings.lr), weight_decay=float(settings.weight_decay))

    model.train()
    relation_predictor.train()
    edge_decoder.train()
    source, target = positive_edges.long()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        residual_edges, masked_edges = mask_edges(positive_edges, float(settings.edge_mask_rate))
        negative_edges = corrupt_targets(
            positive_edges, masked_edges, feature.size(0), int(settings.negative_ratio)
        )

        # Codebook update and L_VQ on the clean positive relations.
        clean_relation = model.relation_encoder(feature, source, target)
        _, _, vq_loss = model.quantizer(clean_relation)

        # Student: message passing over the residual graph only.
        h, _, _ = model.encode(
            feature, residual_edges,
            torch.ones(residual_edges.size(1), dtype=torch.bool, device=feature.device),
            compute_vq_loss=False,
        )
        masked_source, masked_target = masked_edges.long()
        predicted_relation = relation_predictor(torch.cat([h[masked_source], h[masked_target]], dim=-1))

        codebook = F.normalize(model.quantizer.codebook.detach(), dim=-1)
        student_logits = (F.normalize(predicted_relation, dim=-1) @ codebook.T) / float(
            settings.student_temperature
        )
        with torch.no_grad():
            teacher_relation = teacher(feature, masked_source, masked_target)
            teacher_logits = (F.normalize(teacher_relation, dim=-1) @ codebook.T) / float(
                settings.teacher_temperature
            )
            teacher_target = sinkhorn_targets(teacher_logits, int(settings.sinkhorn_iterations))

        # Latent relation recovery.
        relation_loss = -(teacher_target * F.log_softmax(student_logits, dim=-1)).sum(dim=-1).mean()
        latent_loss = (1.0 - F.cosine_similarity(predicted_relation, teacher_relation, dim=-1)).mean()
        marginal = torch.softmax(student_logits, dim=-1).mean(dim=0)
        balance_loss = (marginal * (marginal.clamp_min(1e-12).log() + math.log(marginal.numel()))).sum()

        # Masked edge recovery against corrupted-target negatives.
        scoring_edges = torch.cat([masked_edges, negative_edges], dim=1)
        edge_labels = torch.cat([
            torch.ones(masked_edges.size(1), device=feature.device),
            torch.zeros(negative_edges.size(1), device=feature.device),
        ])
        scoring_relation = model.relation_encoder(feature, scoring_edges[0], scoring_edges[1])
        tf_embedding, target_embedding = edge_decoder.embed(h)
        edge_logits = edge_decoder(
            tf_embedding, target_embedding, scoring_edges.T, scoring_relation,
            model.quantizer.codebook, gradient_mask=edge_labels.bool(),
        )
        edge_loss = F.binary_cross_entropy_with_logits(edge_logits, edge_labels)

        loss = (
            float(settings.relation_weight) * relation_loss
            + float(settings.latent_weight) * latent_loss
            + float(settings.balance_weight) * balance_loss
            + float(settings.vq_weight) * vq_loss
            + float(settings.edge_weight) * edge_loss
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, float(settings.gradient_clip))
        optimizer.step()
        ema_update(teacher, model.relation_encoder, float(settings.teacher_momentum))

        final = {
            "pretrain_loss": float(loss.detach()),
            "pretrain_relation_loss": float(relation_loss.detach()),
            "pretrain_latent_loss": float(latent_loss.detach()),
            "pretrain_balance_loss": float(balance_loss.detach()),
            "pretrain_edge_loss": float(edge_loss.detach()),
            "pretrain_vq_loss": float(vq_loss.detach()),
        }
        if epoch == 1 or epoch % int(settings.log_interval) == 0 or epoch == epochs:
            print(f"Pretrain {epoch:4d}/{epochs} " + " ".join(
                f"{name.removeprefix('pretrain_')}={value:.4f}" for name, value in final.items()
            ), flush=True)

    metrics = {"pretrain_epochs": float(epochs), **final,
               **codebook_statistics(model, feature, positive_edges)}
    checkpoint = Path(str(settings.checkpoint))
    save_pretrain_checkpoint(
        checkpoint, config=config, model=model, decoder=edge_decoder, metrics=metrics,
        relation_predictor=relation_predictor, teacher_relation_encoder=teacher,
    )
    print(f"Saved pretrain checkpoint: {checkpoint}", flush=True)
    return metrics
