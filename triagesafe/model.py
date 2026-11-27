"""Multimodal triage network: XLM-R text encoder + vitals MLP, ordinal + imbalance-aware loss.

Loss = LogitAdjustedCE  +  gamma * ExpectedOrdinalDistance
  * LogitAdjustedCE (Menon et al., ICLR 2021): CE on (logits + tau*log prior). Trains a
    Bayes-consistent *balanced* classifier without discarding data (no oversampling).
  * ExpectedOrdinalDistance: sum_k p_k * |k - y|  -> errors far from truth cost more,
    with an optional asymmetry `under_weight` > 1 that penalises predicting LESS urgent.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultimodalTriage(nn.Module):
    def __init__(self, backbone: str = "xlm-roberta-base", tab_dim: int = 21, num_classes: int = 5,
                 use_tabular: bool = True, dropout: float = 0.1, tab_hidden: int = 128):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(backbone)
        h = self.encoder.config.hidden_size
        self.use_tabular = use_tabular
        if use_tabular:
            self.tab = nn.Sequential(
                nn.Linear(tab_dim, tab_hidden), nn.LayerNorm(tab_hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(tab_hidden, tab_hidden), nn.GELU(),
            )
            fused = h + tab_hidden
        else:
            fused = h
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(fused, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, input_ids, attention_mask, tab=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(out.dtype)
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)  # mean pool (chief complaints are tiny)
        z = self.drop(pooled)
        if self.use_tabular:
            z = torch.cat([z, self.tab(tab)], dim=-1)
        return self.head(z)


class OrdinalLogitAdjustedLoss(nn.Module):
    def __init__(self, prior, tau: float = 1.0, gamma: float = 0.5, under_weight: float = 1.5):
        super().__init__()
        self.register_buffer("log_prior", torch.log(torch.as_tensor(prior, dtype=torch.float32)))
        self.tau, self.gamma, self.under_weight = tau, gamma, under_weight
        self.register_buffer("ks", torch.arange(len(prior), dtype=torch.float32))

    def forward(self, logits, y):
        la = logits + self.tau * self.log_prior  # train on adjusted logits; predict with raw logits
        ce = F.cross_entropy(la, y)
        p = F.softmax(logits.float(), dim=-1)
        diff = self.ks[None, :] - y[:, None].float()          # k - y ; >0 means predicting less urgent
        w = torch.where(diff > 0, torch.full_like(diff, self.under_weight), torch.ones_like(diff))
        eod = (p * diff.abs() * w).sum(-1).mean()
        return ce + self.gamma * eod, {"ce": ce.detach(), "eod": eod.detach()}
