"""Train conditional pooling over typed interventions."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from core.reasoning.counterfactuals.reliability import CONFIDENCE, PROBES, STATIC, TOKEN_FIELDS


class ProbeAttention(nn.Module):
    def __init__(self, conditional=True):
        super().__init__()
        self.conditional = conditional
        self.baseline_size = len(CONFIDENCE) + len(STATIC)
        width = 24
        self.token = nn.Linear(len(TOKEN_FIELDS), width)
        self.types = nn.Parameter(torch.empty(len(PROBES), width))
        nn.init.normal_(self.types, std=0.1)
        self.transition_head = nn.Linear(self.baseline_size + width, 4)
        self.query = nn.Linear(self.baseline_size, width)
        self.head = nn.Sequential(nn.Linear(self.baseline_size + width, 24), nn.ReLU(), nn.Linear(24, 1))

    def forward(self, x, mask, *, transitions=False):
        baseline = x[:, :self.baseline_size]
        tokens = x[:, self.baseline_size:].reshape(-1, len(PROBES), 1 + len(TOKEN_FIELDS))
        hidden = (self.token(tokens[..., 1:]) + self.types).relu()
        attention = mask.float()
        if self.conditional:
            query = self.query(baseline)
            logits = (hidden * query[:, None, :]).sum(-1) / math.sqrt(hidden.shape[-1])
            logits = logits.masked_fill(~mask, -1e30)
            attention = logits.softmax(-1) * mask
        attention = attention / attention.sum(-1, keepdim=True).clamp_min(1e-12)
        score = self.head(torch.cat((baseline, (hidden * attention[..., None]).sum(1)), dim=1)).squeeze(-1)
        if transitions:
            per_token = torch.cat((baseline[:, None, :].expand(-1, hidden.shape[1], -1), hidden), dim=-1)
            return score, self.transition_head(per_token)
        return score

    def export(self, family, penalty, mean, scale):
        def values(tensor):
            return tensor.detach().cpu().tolist()

        layers = (self.head[0], self.head[2])
        return {
            "feature_set": "full", "family": family, "regularization": penalty,
            "mean": mean.tolist(), "scale": scale.tolist(),
            "weights": [values(layer.weight.T) for layer in layers],
            "intercepts": [values(layer.bias) for layer in layers],
            "pool": {
                "token_weight": values(self.token.weight.T),
                "token_bias": values(self.token.bias),
                "type_embedding": values(self.types),
                "query_weight": values(self.query.weight.T),
                "query_bias": values(self.query.bias),
            },
        }


def fit_attention(x, y, weights, mean, scale, family, penalty, seed, transition_targets=None, *, device="cpu"):
    torch.manual_seed(seed)
    model = ProbeAttention(conditional=family != "mean_pool").to(device)
    data = torch.as_tensor((x - mean) / scale, dtype=torch.float32, device=device)
    mask = torch.as_tensor(x[:, len(CONFIDENCE) + len(STATIC)::1 + len(TOKEN_FIELDS)] > 0, device=device)
    labels = torch.as_tensor(y, dtype=torch.float32, device=device)
    sample_weight = torch.as_tensor(np.asarray(weights), dtype=torch.float32, device=device)
    use_auxiliary = family == "attention" and transition_targets is not None
    if use_auxiliary:
        targets = torch.as_tensor(transition_targets, dtype=torch.long, device=device)
        valid = (targets >= 0) & mask
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01 / penalty)
    for _ in range(100):
        optimizer.zero_grad()
        if use_auxiliary:
            logits, transition_logits = model(data, mask, transitions=True)
            auxiliary = F.cross_entropy(transition_logits[valid], targets[valid], reduction="none")
            token_weight = sample_weight[:, None].expand_as(valid)[valid]
            auxiliary = (auxiliary * token_weight).sum() / token_weight.sum()
        else:
            logits = model(data, mask)
            auxiliary = 0.0
        losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        ((losses * sample_weight).mean() + 0.2 * auxiliary).backward()
        optimizer.step()
    return model.export("attention" if family == "attention_no_aux" else family, penalty, mean, scale)
