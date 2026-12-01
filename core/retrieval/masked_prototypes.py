"""Availability-aware multimodal ranking with a bounded prototype bank."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize


class ResidualProjection(nn.Module):
    def __init__(self, dim, rank):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, embedding):
        return embedding + self.up(self.down(embedding))


class MaskedPrototypeRanker(nn.Module):
    def __init__(self, bank, active, projection_rank=None, selective=False, bounded_fusion=False):
        super().__init__()
        if (bank.ndim != 4 or bank.shape[0] != 3 or bank.shape[1] < 2
                or active.shape != bank.shape[:-1] or not torch.isfinite(bank).all()
                or not active.any(dim=-1).all()):
            raise ValueError("Prototype bank needs finite image, text, and fused support for every label")
        self.register_buffer("bank", bank)
        self.register_buffer("active", active)
        dim = bank.shape[-1]
        if projection_rank is None:
            self.image_projection = nn.Linear(dim, dim, bias=False)
            self.text_projection = nn.Linear(dim, dim, bias=False)
            nn.init.eye_(self.image_projection.weight)
            nn.init.eye_(self.text_projection.weight)
        else:
            self.image_projection = ResidualProjection(dim, projection_rank)
            self.text_projection = ResidualProjection(dim, projection_rank)
        self.gate = nn.Sequential(nn.Linear(2 * dim + 2, 128), nn.GELU(), nn.Linear(128, 3))
        self.bounded_fusion = bounded_fusion
        if bounded_fusion:
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
        self.selection = nn.Sequential(nn.Linear(2 * dim, 128), nn.GELU(), nn.Linear(128, 1)) if selective else None

    def selection_probability(self, image, text):
        if self.selection is None:
            raise ValueError("This retriever has no learned acceptance head")
        features = torch.cat((self.image_projection(image), self.text_projection(text)), dim=-1)
        return self.selection(features).squeeze(-1).sigmoid()

    def forward(self, image, text, availability=None):
        if availability is None:
            availability = torch.stack((image.norm(dim=-1) > 0, text.norm(dim=-1) > 0), dim=-1)
        image = torch.where(availability[:, :1], image, 0)
        text = torch.where(availability[:, 1:], text, 0)
        enabled = torch.cat((availability, availability.all(dim=-1, keepdim=True)), dim=-1)
        weights = self.gate(torch.cat((image, text, availability.to(image)), dim=-1))
        if self.bounded_fusion:
            prior = weights.new_tensor([0.0, 0.0, -2.0])
            weights = prior + 0.35 * weights.tanh()
        weights = weights.masked_fill(~enabled, -1e9).softmax(dim=-1)
        weights = weights * enabled
        image = normalize(self.image_projection(image))
        text = normalize(self.text_projection(text))
        queries = torch.stack((image, text, normalize(image + text)), dim=1)
        similarities = torch.einsum("bmd,mckd->bmck", queries, self.bank) / 0.05
        similarities = similarities.masked_fill(~self.active, -1e9)
        logits = similarities.logsumexp(dim=-1) - self.active.sum(dim=-1).log()
        return (weights[:, :, None] * logits).sum(dim=1)


class PrototypeScores:
    """Adapt canonical logits to the shared stability and retrieval interfaces."""

    def __init__(self, ranker, labels, metadata, mode=None):
        self.ranker = ranker
        self.labels = labels
        self.metadata = metadata
        self.mode = mode
        self.modality_prototypes = {
            name: normalize((ranker.bank[index] * ranker.active[index, :, :, None]).sum(dim=1)).cpu().numpy()
            for index, name in enumerate(("image", "text"))
        }

    @torch.inference_mode()
    def posterior_distribution(self, values):
        if self.mode is not None:
            values = values.to(self.ranker.bank.device)
            missing = torch.zeros_like(values)
            values = self.ranker(values, missing) if self.mode == "image" else self.ranker(missing, values)
        logits = values[0].detach().cpu().double()
        order = sorted(range(len(self.labels)), key=lambda i: (-float(logits[i]), self.labels[i]))
        probabilities = logits.softmax(dim=0)
        return {
            "distribution": {self.labels[i]: float(probabilities[i]) for i in order},
            "scores": {self.labels[i]: float(logits[i]) for i in order},
            "top_label": self.labels[order[0]],
            "top_prob": float(probabilities[order[0]]),
            "num_clusters": len(order),
        }

    def retrieve(self, values, top_k=10):
        scores = self.posterior_distribution(values)["scores"]
        metadata = dict(zip(self.labels, self.metadata, strict=True))
        return [{"diagnosis_label": label, "score": score, "metadata": metadata[label]}
                for label, score in list(scores.items())[:top_k]]


def prototype_bank(image, text, target, groups, labels, max_prototypes, seed):
    from sklearn.cluster import KMeans

    features = torch.stack((image, text, normalize(image + text)), dim=1)
    bank = torch.zeros(3, len(labels), max_prototypes, image.shape[-1])
    active = torch.zeros(bank.shape[:-1], dtype=torch.bool)
    for category in range(len(labels)):
        grouped = sorted(set(groups[target == category]))
        subset = target == category
        count = min(max_prototypes, max(1, math.isqrt(len(grouped))))
        means = torch.stack([features[subset & (groups == group)].mean(dim=0) for group in grouped])
        for modality in range(3):
            vectors = normalize(means[:, modality])
            if count == 1:
                centers = vectors.mean(dim=0, keepdim=True)
            else:
                estimator = KMeans(n_clusters=count, random_state=seed, n_init=10).fit(np.asarray(vectors))
                centers = torch.from_numpy(estimator.cluster_centers_[np.unique(estimator.labels_)])
            bank[modality, category, :len(centers)] = normalize(centers)
            active[modality, category, :len(centers)] = True
    return bank, active
