"""Exact inference architecture used by the released CC-3DVG checkpoint."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


CORNER_SIGNS = (
    (-1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (1.0, -1.0, -1.0), (1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0), (-1.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, 1.0),
)


def center_size_to_corners(boxes: Tensor) -> Tensor:
    if boxes.shape[-1] != 6:
        raise ValueError("boxes must end in six center-size values")
    boxes = torch.nan_to_num(boxes)
    center = boxes[..., :3]
    half_size = boxes[..., 3:].clamp_min(0.0) * 0.5
    signs = boxes.new_tensor(CORNER_SIGNS)
    return center.unsqueeze(-2) + half_size.unsqueeze(-2) * signs


class ClusterSelectionModule(nn.Module):
    def __init__(self, hidden_dim: int = 192, heads: int = 6,
                 layers: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.query_branch = nn.Sequential(nn.LayerNorm(288), nn.Linear(288, hidden_dim))
        self.score_branch = nn.Sequential(
            nn.Linear(1, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, hidden_dim))
        self.corner_branch = nn.Sequential(
            nn.LayerNorm(24), nn.Linear(24, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim))
        self.population_branch = nn.Sequential(
            nn.LayerNorm(9), nn.Linear(9, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim))
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.text_projection = nn.Sequential(nn.LayerNorm(288), nn.Linear(288, hidden_dim))
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, heads, dropout=dropout, batch_first=True)
        self.cross_dropout = nn.Dropout(dropout)
        self.cross_ffn_norm = nn.LayerNorm(hidden_dim)
        self.cross_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim))
        self.cross_ffn_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=heads, dim_feedforward=hidden_dim * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.candidate_encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1))

    def forward(self, members: Tensor, member_mask: Tensor,
                member_scalars: Tensor, population_scalars: Tensor,
                counts: list[int], text: Tensor,
                text_padding_mask: Tensor) -> Tensor:
        valid = member_mask.unsqueeze(-1).to(members.dtype)
        denominator = valid.sum(1).clamp_min(1.0)
        pooled_query = (members.detach() * valid).sum(1) / denominator
        pooled_score = (member_scalars[..., :1].detach() * valid).sum(1) / denominator
        corners = center_size_to_corners(member_scalars[..., 1:7].detach())
        corner_valid = member_mask[:, :, None, None].to(corners.dtype)
        pooled_corners = ((corners * corner_valid).sum(1)
                          / corner_valid.sum(1).clamp_min(1.0)).flatten(1)
        flat_state = self.input_norm(
            self.query_branch(pooled_query) + self.score_branch(pooled_score)
            + self.corner_branch(pooled_corners)
            + self.population_branch(population_scalars.detach()))
        batch, maximum = len(counts), max(counts + [1])
        states = flat_state.new_zeros(batch, maximum, flat_state.shape[-1])
        cluster_mask = torch.zeros(batch, maximum, dtype=torch.bool, device=flat_state.device)
        offset = 0
        for row, count in enumerate(counts):
            if count:
                states[row, :count] = flat_state[offset:offset + count]
                cluster_mask[row, :count] = True
            offset += count
        safe_cluster_mask = cluster_mask.clone()
        safe_cluster_mask[~safe_cluster_mask.any(1), 0] = True
        safe_text_mask = text_padding_mask.detach().clone()
        projected_text = self.text_projection(text.detach())
        empty_text = safe_text_mask.all(1)
        if bool(empty_text.any()):
            safe_text_mask[empty_text, 0] = False
            projected_text = projected_text.clone()
            projected_text[empty_text, 0] = 0.0
        attended, _ = self.cross_attention(
            self.cross_norm(states), projected_text, projected_text,
            key_padding_mask=safe_text_mask, need_weights=False)
        states = states + self.cross_dropout(attended)
        states = states + self.cross_ffn_dropout(self.cross_ffn(self.cross_ffn_norm(states)))
        states = states * cluster_mask.unsqueeze(-1).to(states.dtype)
        states = self.candidate_encoder(states, src_key_padding_mask=~safe_cluster_mask)
        logits = self.score_head(self.output_norm(states)).squeeze(-1)
        return (torch.cat([logits[row, :count] for row, count in enumerate(counts) if count])
                if any(counts) else logits.sum()[None] * 0.0)


class ClusterLocalizationModule(nn.Module):
    def __init__(self, scalar_mean: Tensor, scalar_std: Tensor,
                 hidden_dim: int = 128) -> None:
        super().__init__()
        self.register_buffer("scalar_mean", scalar_mean.reshape(1, 1, 12).float())
        self.register_buffer(
            "scalar_std", scalar_std.reshape(1, 1, 12).float().clamp_min(1e-6))
        self.head = nn.Sequential(
            nn.Linear(300, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, queries: Tensor, scalars: Tensor, mask: Tensor) -> Tensor:
        normalized_scalars = (scalars - self.scalar_mean) / self.scalar_std
        query = F.layer_norm(queries, (queries.shape[-1],))
        features = torch.cat((query, normalized_scalars), dim=-1)
        return self.head(features).squeeze(-1).masked_fill(~mask, -1e4)


class CC3DVG(nn.Module):
    def __init__(self, scalar_mean: Tensor, scalar_std: Tensor) -> None:
        super().__init__()
        self.selector = ClusterSelectionModule()
        self.localizer = ClusterLocalizationModule(scalar_mean, scalar_std)

