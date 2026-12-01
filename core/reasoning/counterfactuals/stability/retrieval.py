from __future__ import annotations

import faiss
import numpy as np


class StabilityRetriever:
    def __init__(self, index, metadata, modality_prototypes=None):
        self.index = index
        self.metadata = metadata
        if not metadata or index.ntotal != len(metadata):
            raise ValueError("The stability index and metadata must contain the same nonzero number of entries")
        self.modality_prototypes = modality_prototypes

    @classmethod
    def from_kb(cls, kb):
        prototypes = None
        if kb.kb_mode == "concept":
            prototypes = {}
            for modality in ("image", "text"):
                vectors = np.load(kb.kb_dir / f"{modality}_embeddings.npy")
                if vectors.shape != (len(kb.metadata), kb.index.d) or not np.isfinite(vectors).all():
                    raise ValueError(f"Invalid {modality} prototypes in {kb.kb_dir}")
                prototypes[modality] = vectors
        return cls(kb.index, kb.metadata, prototypes)

    def retrieve(self, emb, top_k=10):
        q = emb.detach().cpu().numpy().astype("float32")
        if q.ndim == 1:
            q = q.reshape(1, -1)

        faiss.normalize_L2(q)
        scores, idxs = self.index.search(q, top_k)

        results = []
        for s, i in zip(scores[0], idxs[0]):
            if i < 0 or i >= len(self.metadata):
                continue

            meta = self.metadata[int(i)]
            results.append({
                "diagnosis_label": meta.get("diagnosis_label", "unknown"),
                "score": float(s),
                "metadata": meta,
            })

        return results

    def posterior_distribution(self, emb, temperature: float = 0.05):
        q = emb.detach().cpu().numpy().astype("float32")
        if q.ndim == 1:
            q = q.reshape(1, -1)

        faiss.normalize_L2(q)
        scores, idxs = self.index.search(q, self.index.ntotal)

        raw = scores[0].astype(np.float64)
        z = (raw - raw.max()) / max(temperature, 1e-6)
        z = z - z.max()
        probs = np.exp(z)
        probs = probs / (probs.sum() + 1e-12)

        dist = {}
        category_scores = {}
        for score, p, i in zip(raw, probs, idxs[0]):
            if i < 0 or i >= len(self.metadata):
                continue
            meta = self.metadata[int(i)]
            label = meta.get("diagnosis_label", "unknown")
            dist[label] = dist.get(label, 0.0) + float(p)
            category_scores.setdefault(label, float(score))

        return {
            "distribution": dist,
            "scores": category_scores,
            "num_clusters": len(dist),
            "top_label": max(dist, key=dist.get) if dist else "unknown",
            "top_prob": max(dist.values()) if dist else 0.0,
        }
