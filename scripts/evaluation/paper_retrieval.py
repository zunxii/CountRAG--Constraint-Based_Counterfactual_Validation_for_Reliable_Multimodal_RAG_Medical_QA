"""Matched text, image and fusion comparisons on a locked study manifest."""

import csv
import json
from collections import defaultdict

import numpy as np
import torch
from torch.nn.functional import normalize

from core.embeddings.biomedclip import BioMedCLIPEncoder
from scripts.evaluation.current_model import encode_unique
from scripts.training.train_reliability import weights


def encode_images(stack, rows, batch_size, encoder):
    paths = {row["image_hash"]: row["resolved_image"] for row in rows}
    return encode_unique(paths, lambda keys: encoder.encode_image_batch(
        [stack.image_loader.load(paths[key]) for key in keys]), batch_size, "images")


def encode_queries(stack, rows, batch_size, encoder=None):
    encoder = encoder or stack.encoder
    images = encode_images(stack, rows, batch_size, encoder)
    texts = encode_unique((row["question"] for row in rows), encoder.encode_text_batch,
                          batch_size, "query text")
    return images, texts


def instance_rows(train, manifest):
    instances = {}
    with open(manifest, newline="", encoding="utf-8") as stream:
        for raw, query in zip(csv.DictReader(stream), train, strict=True):
            text = " ".join(" ".join(raw.get(field, "").lower().split()) for field in ("context", "description")).strip()
            label = query["diagnosis_label"]
            image = query["image_hash"]
            key = (label, image, text or label)
            instances.setdefault(key, None)
    return list(instances)


def full_rank_metrics(ranking, target):
    hit_indices = np.flatnonzero(np.asarray(ranking) == target)
    hits = hit_indices + 1
    discounts = 1 / np.log2(np.arange(2, 12))
    top_hits = hits[hits <= 10]
    return {
        **{f"R@{k}": float(np.any(hits <= k)) for k in (1, 5, 10)},
        "MRR": float(1 / hits[0]) if len(hits) else 0.0,
        "MAP": float(np.mean(np.arange(1, len(hits) + 1) / hits)) if len(hits) else 0.0,
        "NDCG@10": float(discounts[top_hits - 1].sum() / discounts[:min(len(hits), 10)].sum()) if len(hits) else 0.0,
        "distinct_labels_at_5": len(set(ranking[:5])),
    }


def evaluate_retrieval(stack, train, rows, train_path, batch_size, outputs, ranking_path, lora_queries, *, full_suite=False):
    corpus = instance_rows(train, train_path)
    concept_members = defaultdict(dict)
    concept_text = {}
    for label, image, text in corpus:
        concept_members[label].setdefault(image, None)
        concept_text.setdefault(label, text)

    group_weights = weights([row["group_id"] for row in rows])

    def summarize(matrix, labels, name):
        metrics = []
        label_array = np.asarray(labels)
        for row, scores in zip(rows, matrix, strict=True):
            order = np.argsort(-scores, kind="stable")
            ranking = label_array[order].tolist()
            result = full_rank_metrics(ranking, row["diagnosis_label"])
            distinct = list(dict.fromkeys(ranking)) if full_suite else []
            if full_suite:
                distinct_result = full_rank_metrics(distinct, row["diagnosis_label"])
                result.update({f"distinct_{key}": distinct_result[key] for key in ("R@1", "R@5", "R@10", "MRR")})
            metrics.append(result)
            ranking_path.write(json.dumps({
                "configuration": name, "query_id": row["query_id"], "group": row["group_id"],
                "reference_category": row["diagnosis_label"], "top10": ranking[:10], "metrics": result,
                **({"distinct_top10": distinct[:10]} if full_suite else {}),
            }) + "\n")
        return {
            "query_weighted": {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]},
            "image_group_weighted": {k: float(np.average([m[k] for m in metrics], weights=group_weights))
                                     for k in metrics[0]},
        }

    measurements = {}
    for kind in ("base", "lora"):
        encoder = stack.encoder if kind == "lora" else BioMedCLIPEncoder(device=stack.device)
        images = encode_images(stack, train, batch_size, encoder)
        query_images, query_texts = (lora_queries if kind == "lora"
                                    else encode_queries(stack, rows, batch_size, encoder))
        corpus_texts = encode_unique((text for _, _, text in corpus), encoder.encode_text_batch,
                                     batch_size, "training descriptions")
        qi = normalize(torch.stack([query_images[row["image_hash"]] for row in rows])).numpy()
        qt = normalize(torch.stack([query_texts[row["question"]] for row in rows])).numpy()
        labels, image_keys, text_keys = zip(*corpus, strict=True)
        instance_image = normalize(torch.stack([images[key] for key in image_keys])).numpy()
        instance_text = normalize(torch.stack([corpus_texts[key] for key in text_keys])).numpy()
        if kind == "lora":
            labels_concept = stack.labels
            prototypes = stack.retrievers["adaptive_fusion"].modality_prototypes
            concept_image, concept_caption = prototypes["image"], prototypes["text"]
        else:
            labels_concept = sorted(concept_members)
            concept_image = normalize(torch.stack([
                torch.stack([images[key] for key in concept_members[label]]).mean(dim=0)
                for label in labels_concept
            ])).numpy()
            concept_caption = normalize(torch.stack([corpus_texts[concept_text[label]] for label in labels_concept])).numpy()
        for level, names, image, caption in (
            ("instance", labels, instance_image, instance_text),
            ("concept", labels_concept, concept_image, concept_caption),
        ):
            image_scores, text_scores = qi @ image.T, qt @ caption.T
            for mode, scores in (("text", text_scores), ("image", image_scores),
                                 ("mean_fusion", (image_scores + text_scores) / 2)):
                name = f"{level}_{kind}_{mode}"
                measurements[name] = summarize(scores, names, name)
        if kind == "base":
            del encoder

    adaptive = [[output["scores"]["fused"][label] for label in stack.labels] for output in outputs]
    key = "concept_lora_adaptive_fusion"
    measurements[key] = summarize(np.asarray(adaptive), stack.labels, key)
    if full_suite:
        from pathlib import Path
        from scripts.evaluation.flat_evidence_resampling import flat_evidence

        flat, _, _, training_groups, _ = flat_evidence(stack)
        if training_groups & {row["group_id"] for row in rows}:
            raise ValueError("Flat KB overlaps the test groups")
        metadata = json.loads((Path(stack.paths["kb_flat_dir"]) / "metadata.json").read_text())
        flat_labels = [entry["diagnosis_label"] for entry in metadata]
        images, texts = lora_queries
        fused = []
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                batch = rows[start:start + batch_size]
                image = torch.stack([images[row["image_hash"]] for row in batch]).to(stack.device)
                text = torch.stack([texts[row["question"]] for row in batch]).to(stack.device)
                fused.append(stack.fusion(image, text).cpu().numpy())
        measurements["instance_lora_adaptive_fusion"] = summarize(
            np.concatenate(fused) @ flat.T, flat_labels, "instance_lora_adaptive_fusion"
        )
    return measurements
