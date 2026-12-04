"""Audit frozen Top-1 reliability under class-balanced changes to Flat KB evidence."""

import argparse
import csv
import json
from collections import defaultdict
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from configs.eval_contract import load_eval_contract
from core.kb.image_loader import content_hash
from core.reasoning.counterfactuals.model_stack import ConceptModelStack
from scripts.evaluation.current_model import dump_json, load_queries
from scripts.evaluation.paper_flagging import confidence_scores, labels_weights, metrics
from scripts.evaluation.paper_probe_gate import matched_comparisons, threshold_at
from scripts.evaluation.paper_report import read_jsonl
from scripts.evaluation.paper_retrieval import encode_queries

SUPPORT_GROUPS = 3
BUDGETS = (0.20, 0.30)
BASELINE = "probability_margin"


def max_sample_weights(count, sample_size):
    """Distribution over sorted ranks of the maximum in a uniform subset."""
    if not 1 <= sample_size <= count:
        raise ValueError("Each category needs at least the requested number of evidence groups")
    return np.array([comb(rank, sample_size - 1) for rank in range(count)]) / comb(count, sample_size)


def evidence_contrast(sorted_scores, weights, candidates):
    """Probability that a rival beats Top-1 when both get equally many groups."""
    winner, *rivals = candidates
    present = sorted_scores[winner]
    cumulative = np.r_[0, weights[winner].cumsum()]
    probabilities = []
    for rival in rivals:
        values = sorted_scores[rival]
        left = np.searchsorted(present, values, side="left")
        right = np.searchsorted(present, values, side="right")
        probabilities.append(float(weights[rival] @ ((cumulative[left] + cumulative[right]) / 2)))
    return probabilities


def flat_evidence(stack):
    paths = stack.paths
    root = Path(paths["kb_flat_dir"])
    metadata = json.loads((root / "metadata.json").read_text())
    index_path = root / "index.faiss"
    index = faiss.read_index(str(index_path))
    manifest = Path(paths["flat_kb_train_csv"])
    expected_hash = stack.contract["study"]["manifests_sha256"]["flat_kb_train"]
    if content_hash(manifest) != expected_hash or index.ntotal != len(metadata):
        raise ValueError("Flat KB does not match its training input")
    with manifest.open(newline="") as stream:
        mapping = {(str(stack.resolve_image(row["image_path"])), row["category"]): row["group_id"]
                   for row in csv.DictReader(stream)}
    keys = [(str(Path(row["image_path"]).resolve()), row["diagnosis_label"]) for row in metadata]
    if len(keys) != len(mapping) or set(keys) != mapping.keys():
        raise ValueError("Expected one flat entry for every image and category in the training manifest")
    groups = defaultdict(lambda: defaultdict(list))
    for index_id, (image, label) in enumerate(keys):
        groups[label][mapping[image, label]].append(index_id)
    group_indices = {label: list(groups[label].values()) for label in stack.labels}
    probabilities = {label: max_sample_weights(len(indices), SUPPORT_GROUPS)
                     for label, indices in group_indices.items()}
    vectors = np.stack([index.reconstruct(i) for i in range(index.ntotal)])
    return vectors, group_indices, probabilities, set(mapping.values()), content_hash(index_path)


def embeddings(stack, rows):
    images, texts = encode_queries(stack, rows, 24)
    views = {name: [] for name in ("full", "omit_text", "omit_image")}
    with torch.inference_mode():
        for start in range(0, len(rows), 24):
            batch = rows[start:start + 24]
            image = torch.stack([images[r["image_hash"]] for r in batch]).to(stack.device)
            text = torch.stack([texts[r["question"]] for r in batch]).to(stack.device)
            for name, pair in (("full", (image, text)), ("omit_text", (image, torch.zeros_like(text))),
                               ("omit_image", (torch.zeros_like(image), text))):
                views[name].append(stack.fusion(*pair).cpu().numpy())
    return {name: np.concatenate(values) for name, values in views.items()}


def score_split(stack, root, split, flat, groups, probabilities, training_groups, output):
    path_key = "dev_split_csv" if split == "dev" else "eval_split_csv"
    path = stack.paths[path_key]
    if content_hash(path) != stack.contract["study"]["manifests_sha256"][split]:
        raise ValueError(f"The {split} manifest changed")
    rows = load_queries(stack, path, {})
    cached = read_jsonl(root / f"{split}_probes.jsonl")
    if training_groups & {row["group_id"] for row in rows}:
        raise ValueError(f"{split} examples overlap the Flat KB training groups")
    encoded = embeddings(stack, rows)
    index = stack.retrievers["adaptive_fusion"].index
    labels = stack.labels
    centers = np.stack([index.reconstruct(i) for i in range(index.ntotal)])
    fused = encoded["full"] @ centers.T
    distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    scores = confidence_scores(cached)
    scores["nearest_boundary"] = []
    for name in ("flat_top3_support", "equal_group_resampling", "resampling_with_modality_agreement"):
        scores[name] = []
    by_view = {}
    for name, vectors in encoded.items():
        pair = vectors @ flat.T
        by_view[name] = {
            label: np.sort(np.stack([pair[:, indices].max(axis=1) for indices in refs], axis=1), axis=1)
            for label, refs in groups.items()
        }
    with (output / f"{split}_scores.jsonl").open("x") as stream:
        for i, (row, original) in enumerate(zip(rows, cached, strict=True)):
            if (row["query_id"], row["group_id"], row["diagnosis_label"]) != (
                    original["query_id"], original["group_id"], original["reference_category"]):
                raise ValueError(f"{split} predictions do not match the manifest")
            prior = np.array([original["scores"]["fused"][label] for label in labels])
            if not np.allclose(fused[i], prior, rtol=0, atol=3e-6):
                raise ValueError(f"{split} fused scores changed")
            candidates = original["fused_top5"]
            winner, *rivals = candidates
            winner_idx = labels.index(winner)
            rest = np.arange(len(labels)) != winner_idx
            scores["nearest_boundary"].append(float(-np.min(
                (prior[winner_idx] - prior[rest]) / distances[winner_idx, rest])))
            support = {label: float(by_view["full"][label][i, -SUPPORT_GROUPS:].mean()) for label in candidates}
            scores["flat_top3_support"].append(max(support[r] for r in rivals) - support[winner])
            pairwise = {
                view: evidence_contrast({label: values[label][i] for label in candidates}, probabilities, candidates)
                for view, values in by_view.items()
            }
            scores["equal_group_resampling"].append(max(pairwise["full"]))
            scores["resampling_with_modality_agreement"].append(float(np.min(
                [pairwise["full"], pairwise["omit_text"], pairwise["omit_image"]], axis=0).max()))
            stream.write(json.dumps({
                "query_id": original["query_id"], "group_id": original["group_id"],
                "reference_category": original["reference_category"], "fused_top5": candidates,
                "relative_support": support, "rival_win_probabilities_in_top5_order": pairwise,
                "error_scores": {name: float(values[i]) for name, values in scores.items()},
            }, allow_nan=False) + "\n")
    return cached, {name: np.asarray(values) for name, values in scores.items()}


def report(dev, test, dev_scores, test_scores, repeats):
    dev_groups = {r["group_id"] for r in dev}
    test_groups = {r["group_id"] for r in test}
    if dev_groups & test_groups:
        raise ValueError("Development and test overlap")
    dev_error, dev_weight = labels_weights(dev)
    error, weight = labels_weights(test)
    points = {}
    matched = {}
    comparators = tuple(name for name in test_scores if name != BASELINE)
    for budget in BUDGETS:
        results = {}
        for name, score in test_scores.items():
            cutoff, correct_flag = threshold_at(dev_error, dev_scores[name], dev_weight, budget)
            flagged = score >= cutoff if cutoff is not None else np.zeros(len(test), dtype=bool)
            results[name] = {"cutoff": cutoff, "dev_correct_flag_rate": correct_flag,
                             **metrics(error, flagged, weight, score)}
        points[str(budget)] = results
        matched[str(budget)] = matched_comparisons(
            [test], [test_scores], BASELINE, [budget], comparators, repeats)
    return {
        "scope": "Exploratory scoring on the previously inspected balanced split. No model fitted.",
        "dev_queries": len(dev), "dev_image_groups": len(dev_groups),
        "test_queries": len(test), "test_image_groups": len(test_groups),
        "support_groups_drawn_per_label": SUPPORT_GROUPS,
        "frozen_dev_cutoffs": points, "matched_test_roc": matched,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.output.exists() or args.bootstrap < 2:
        parser.error("Use a new output path and at least two bootstrap draws")
    config = args.study / "contract.yaml"
    stack = ConceptModelStack(load_eval_contract(config), device=args.device)
    cache = args.study / "evaluation/reliability_diagnostic"
    provenance = json.loads((cache / "provenance.json").read_text())
    if (provenance["contract_sha256"] != content_hash(config) or provenance["artifacts"] != stack.artifacts
            or provenance["manifests"] != stack.contract["study"]["manifests_sha256"]):
        raise ValueError("Cached predictions use different retrieval artifacts")
    flat, groups, probabilities, training_groups, flat_digest = flat_evidence(stack)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with TemporaryDirectory(dir=args.output.parent) as tmp, threadpool_limits(limits=2):
        result = Path(tmp) / "report"
        result.mkdir()
        dev, ds = score_split(stack, cache, "dev", flat, groups, probabilities, training_groups, result)
        test, ts = score_split(stack, cache, "test", flat, groups, probabilities, training_groups, result)
        dump_json(result / "summary.json", {
            "retrieval_provenance": provenance, "flat_index_sha256": flat_digest,
            **report(dev, test, ds, ts, args.bootstrap),
        })
        result.rename(args.output)
    print(f"Saved evidence resampling audit to {args.output}", flush=True)


if __name__ == "__main__":
    main()
