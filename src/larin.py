"""LaRIN: latent relation induction for gene regulatory network inference."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter
from vector_quantize_pytorch import VectorQuantize

from relation import LatentRelationGraph, induce_latent_relations


class RelationEncoder(nn.Module):
    """Directed relation encoder z_ij = f_enc([x_i || x_j])."""

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * input_dim, hidden_dim), nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x, source, target):
        return self.net(torch.cat([x[source.long()], x[target.long()]], dim=-1))


def make_codebook(relation_dim, num_codes, *, commitment_weight, decay,
                  dead_code_threshold, diversity_weight, orthogonal_weight):
    """Shared VQ codebook: cosine assignment, straight-through estimator,
    k-means initialization, EMA updates and dead-code replacement."""
    return VectorQuantize(
        dim=relation_dim, codebook_size=num_codes, decay=decay,
        commitment_weight=commitment_weight,
        orthogonal_reg_weight=orthogonal_weight, orthogonal_reg_active_codes_only=True,
        codebook_diversity_loss_weight=diversity_weight,
        threshold_ema_dead_code=dead_code_threshold, use_cosine_sim=True,
        kmeans_init=True, rotation_trick=False,
    )


class RelationConditionedLayer(nn.Module):
    """One layer of relation-conditioned (CompGCN-style) message passing."""

    def __init__(self, in_dim, out_dim, relation_dim, dropout):
        super().__init__()
        self.rel_projection = nn.Linear(relation_dim, in_dim, bias=False)       # W_r
        self.message_projection = nn.Linear(in_dim, out_dim, bias=False)     # W_m
        self.self_projection = nn.Linear(in_dim, out_dim, bias=False)        # W_s
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.residual_gate = nn.Linear(2 * out_dim, out_dim)                 # W_g
        self.residual = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()  # W_res

    def forward(self, h, edge_index, relation):
        source, target = edge_index.long()
        # m_{i->j} = W_m (h_i - W_r z~_ij)
        message = self.message_projection(h[source] - self.rel_projection(relation))
        ones = relation.new_ones(source.numel())
        degree = scatter(ones, target, dim=0, dim_size=h.size(0), reduce="sum")
        message = message / degree[target].clamp_min(1.0).sqrt()[:, None]
        aggregated = scatter(message, target, dim=0, dim_size=h.size(0), reduce="sum")
        output = self.dropout(self.norm(F.leaky_relu(aggregated + self.self_projection(h), 0.2)))
        residual = self.residual(h)
        gate = torch.sigmoid(self.residual_gate(torch.cat([output, residual], dim=-1)))
        return gate * output + (1.0 - gate) * residual


class BilinearScorer(nn.Module):
    """Relation-free base scorer f_base(h_i, h_j) = h_i^T W h_j."""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, dim))
        nn.init.xavier_uniform_(self.weight, gain=1.414)

    def forward(self, head, tail):
        return ((head @ self.weight) * tail).sum(dim=-1, keepdim=True)


class TuckerScorer(nn.Module):
    """Relation correction scorer f_rel(h_i, c_r, h_j) with a TuckER core."""

    def __init__(self, dim, relation_dim):
        super().__init__()
        self.rel_proj = nn.Linear(relation_dim, dim, bias=False)
        self.core = nn.Parameter(torch.empty(dim, dim, dim))
        nn.init.xavier_uniform_(self.core.view(dim, -1), gain=1.414)

    def forward(self, head, tail, relation):
        weight = torch.einsum("abc,nb->nac", self.core, self.rel_proj(relation))
        return torch.einsum("ni,nij,nj->n", head, weight, tail).unsqueeze(-1)


class ResidualOddsDecoder(nn.Module):
    """Residual Latent-Relation Odds Decoder.

    s(i,j) = s_base(i,j) + log sum_r pi_ij,r exp(alpha * Delta_r(i,j)),
    where pi_ij is the encoder-induced mixing distribution over the codebook.
    The same module is the masked-edge decoder of MLRR, so it transfers as is.
    """

    def __init__(self, embedding_dim, hidden_dim, output_dim, relation_dim, *,
                 temperature, alpha_init, output_dropout):
        super().__init__()
        self.temperature = float(temperature)
        self.output_dropout = float(output_dropout)
        self.tf_hidden = nn.Linear(embedding_dim, hidden_dim)
        self.target_hidden = nn.Linear(embedding_dim, hidden_dim)
        self.tf_output = nn.Linear(hidden_dim, output_dim)
        self.target_output = nn.Linear(hidden_dim, output_dim)
        self.relation_scorer = TuckerScorer(output_dim, relation_dim)
        self.base_scorer = BilinearScorer(output_dim)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def embed(self, h):
        """Regulator-role and target-role output embeddings."""
        tf = F.leaky_relu(self.tf_hidden(h))
        tf = F.dropout(tf, self.output_dropout, self.training)
        tf = F.leaky_relu(self.tf_output(tf))
        tf = F.dropout(tf, self.output_dropout, self.training)
        target = F.leaky_relu(self.target_hidden(h))
        target = F.dropout(target, self.output_dropout, self.training)
        target = F.leaky_relu(self.target_output(target))
        target = F.dropout(target, self.output_dropout, self.training)
        return tf, target

    def mixing_distribution(self, continuous_relation, codebook):
        """pi_ij,r = softmax_r(cos(z_ij, sg(c_r)) / tau)."""
        logits = F.normalize(continuous_relation, dim=-1) @ F.normalize(codebook, dim=-1).T
        return torch.softmax(logits / max(self.temperature, 1e-6), dim=-1)

    def forward(self, tf_embedding, target_embedding, pairs, continuous_relation, codebook,
                *, gradient_mask=None):
        """Logits s(i,j) of the given pairs.

        ``gradient_mask`` restricts which pairs back-propagate through pi_ij
        into the relation encoder (MLRR uses masked positives only).
        """
        codebook = codebook.detach()
        posterior = self.mixing_distribution(continuous_relation, codebook)
        if gradient_mask is not None:
            posterior = torch.where(gradient_mask.view(-1, 1), posterior, posterior.detach())
        head = tf_embedding[pairs[:, 0].long()]
        tail = target_embedding[pairs[:, 1].long()]
        num_pairs, num_codes = head.size(0), codebook.size(0)
        relation_logits = self.relation_scorer(
            head[:, None, :].expand(-1, num_codes, -1).reshape(num_pairs * num_codes, -1),
            tail[:, None, :].expand(-1, num_codes, -1).reshape(num_pairs * num_codes, -1),
            codebook[None, :, :].expand(num_pairs, -1, -1).reshape(num_pairs * num_codes, -1),
        ).view(num_pairs, num_codes)
        base_logits = self.base_scorer(head, tail).flatten()
        correction = torch.logsumexp(
            posterior.clamp_min(torch.finfo(posterior.dtype).tiny).log()
            + self.alpha * relation_logits,
            dim=-1,
        )
        return base_logits + correction


class LaRIN(nn.Module):
    def __init__(
        self, input_dim, *, hidden_dims=(128, 64, 64), decoder_hidden_dim=32,
        output_dim=16, dropout=0.35, output_dropout=0.01, num_codes=16, relation_dim=64,
        relation_encoder_hidden=512, commitment_weight=0.15, vq_decay=0.95,
        dead_code_threshold=2.0, diversity_weight=0.2, orthogonal_weight=0.02,
        decoder_temperature=0.2, alpha_init=0.1, chunk_size=65536,
        pair_chunk_size=8192, build_decoder=True,
    ):
        super().__init__()
        self.num_codes = num_codes
        self.relation_dim = relation_dim
        self.embedding_dim = hidden_dims[-1]
        self.chunk_size = int(chunk_size)
        self.pair_chunk_size = int(pair_chunk_size)
        self.codebook_frozen = False

        self.node_projection = nn.Linear(input_dim, hidden_dims[0])          # f_node
        self.relation_encoder = RelationEncoder(input_dim, relation_encoder_hidden, relation_dim)
        self.quantizer = make_codebook(
            relation_dim, num_codes, commitment_weight=commitment_weight, decay=vq_decay,
            dead_code_threshold=dead_code_threshold, diversity_weight=diversity_weight,
            orthogonal_weight=orthogonal_weight,
        )
        dims = [(hidden_dims[0], hidden_dims[0]), (hidden_dims[0], hidden_dims[1]),
                (hidden_dims[1], hidden_dims[2])]
        self.layers = nn.ModuleList([
            RelationConditionedLayer(a, b, relation_dim, dropout) for a, b in dims
        ])
        self.decoder = ResidualOddsDecoder(
            self.embedding_dim, decoder_hidden_dim, output_dim, relation_dim,
            temperature=decoder_temperature, alpha_init=alpha_init,
            output_dropout=output_dropout,
        ) if build_decoder else None

    def freeze_codebook(self, freeze: bool = True):
        self.codebook_frozen = bool(freeze)

    def encode(self, x, edge_index, positive_mask, compute_vq_loss=False,
               required_edge_index=None) -> tuple[torch.Tensor, torch.Tensor | None, LatentRelationGraph]:
        """Induce latent relations and run relation-conditioned message passing."""
        compute_vq = self.training and compute_vq_loss
        graph, vq_loss = induce_latent_relations(
            x, edge_index, positive_mask,
            relation_encoder=self.relation_encoder, quantizer=self.quantizer,
            update_codebook=compute_vq and not self.codebook_frozen,
            compute_vq_loss=compute_vq, chunk_size=self.chunk_size,
            required_edge_index=required_edge_index,
        )
        h = F.leaky_relu(self.node_projection(x), 0.2)
        message_edge_index, message_relation = graph.message_edge_index, graph.message_relation
        for index, layer in enumerate(self.layers):
            h = layer(h, message_edge_index, message_relation)
            if index < len(self.layers) - 1:
                h = F.elu(h)
        return h, vq_loss, graph

    def pair_logits(self, tf_embedding, target_embedding, pairs, graph):
        return self.decoder(
            tf_embedding, target_embedding, pairs,
            graph.continuous_relation_for_pairs(pairs), graph.codebook,
        )

    def all_pair_logits(self, x, edge_index, positive_mask):
        """Logit matrix over every ordered gene pair."""
        nodes = torch.arange(x.size(0), device=x.device)
        source = nodes.repeat_interleave(nodes.numel())
        target = nodes.repeat(nodes.numel())
        h, _, graph = self.encode(
            x, edge_index, positive_mask, required_edge_index=torch.stack([source, target])
        )
        tf_embedding, target_embedding = self.decoder.embed(h)
        chunks = []
        for start in range(0, source.numel(), self.pair_chunk_size):
            stop = start + self.pair_chunk_size
            pairs = torch.stack([source[start:stop], target[start:stop]], dim=1)
            chunks.append(self.pair_logits(tf_embedding, target_embedding, pairs, graph))
        return torch.cat(chunks).view(nodes.numel(), nodes.numel())


def build_larin(config, input_dim, *, build_decoder=True) -> LaRIN:
    model, vq = config.model, config.model.vq
    return LaRIN(
        input_dim,
        hidden_dims=tuple(model.hidden_dims),
        decoder_hidden_dim=model.decoder_hidden_dim,
        output_dim=model.output_dim,
        dropout=model.dropout,
        output_dropout=model.output_dropout,
        num_codes=model.num_codes,
        relation_dim=model.relation_dim,
        relation_encoder_hidden=model.relation_encoder_hidden,
        commitment_weight=vq.commitment_weight,
        vq_decay=vq.decay,
        dead_code_threshold=vq.dead_code_threshold,
        diversity_weight=vq.diversity_weight,
        orthogonal_weight=vq.orthogonal_weight,
        decoder_temperature=model.decoder.temperature,
        alpha_init=model.decoder.alpha_init,
        chunk_size=model.chunk_size,
        pair_chunk_size=model.pair_chunk_size,
        build_decoder=build_decoder,
    )
