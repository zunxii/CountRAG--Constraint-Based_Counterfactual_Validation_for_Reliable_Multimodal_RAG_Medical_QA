"""Evaluate a frozen concept model and its reliability gate."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from configs.eval_contract import load_eval_contract
from core.kb.image_loader import content_hash
from core.reasoning.counterfactuals.model_stack import ConceptModelStack
from core.reasoning.counterfactuals.stability.stability_metrics import js_divergence
from core.reasoning.counterfactuals.reliability import (
    ReliabilityGate, decide_for_embeddings, evaluate_probes, reliability_features, score_input_probes,
)
from core.reasoning.counterfactuals.input_probes import IMAGE_PROBES, occlude_image, truncate_text
from scripts.utils.eval_query_loader import EvaluationQueryDataset


def dump_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load_queries(stack, path, image_hashes, *, allow_unseen=False):
    rows = EvaluationQueryDataset(path).queries
    for row in rows:
        image = stack.resolve_image(row["image_path"])
        if image not in image_hashes:
            image_hashes[image] = content_hash(image)
        row["resolved_image"] = image
        row["image_hash"] = image_hashes[image]
        if not row["question"] or (not allow_unseen and row["diagnosis_label"] not in stack.labels):
            raise ValueError(f"Invalid question or category in {path} at query {row['query_id']}")
    return rows


def encode_unique(keys, encode_batch, batch_size, description):
    keys = list(dict.fromkeys(keys))
    results = {}
    for offset in range(0, len(keys), batch_size):
        batch = keys[offset:offset + batch_size]
        vectors = encode_batch(batch).detach().cpu()
        if len(vectors) != len(batch) or not torch.isfinite(vectors).all():
            raise ValueError(f"Invalid encoder output for {description}, batch at {offset}")
        results.update(zip(batch, vectors, strict=True))
        if offset == 0 or len(results) == len(keys) or (offset // batch_size + 1) % 10 == 0:
            print(f"Encoded {len(results)}/{len(keys)} {description}", flush=True)
    return results


def select_training_references(rows, overlapping, seed):
    groups = {}
    for row in rows:
        if row["image_hash"] not in overlapping:
            groups.setdefault(row.get("group_id", row["image_hash"]), []).append(row)
    rng = random.Random(seed)
    return [rng.choice(group) for group in groups.values()]


def fit_calibration(stack, rows, images, texts, train_path, batch_size):
    if not rows:
        raise ValueError("No training queries remain for distance calibration")
    fused = []
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset:offset + batch_size]
            image = torch.stack([images[row["image_hash"]] for row in batch]).to(stack.device)
            text = torch.stack([texts[row["question"]] for row in batch]).to(stack.device)
            fused.append(stack.fusion(image, text).cpu())
    embeddings = torch.cat(fused).numpy()
    centroid = embeddings.mean(axis=0)
    distances = np.linalg.norm(embeddings - centroid, axis=1)
    return {
        "centroid": centroid.tolist(),
        "distance_p95": float(np.quantile(distances, 0.95)),
        "distance_quantiles": {str(percentile): float(np.quantile(distances, percentile / 100))
                               for percentile in (90, 95, 99)},
        "num_training_queries": len(rows),
        "num_training_image_groups": len({row["image_hash"] for row in rows}),
        "selection": "one seeded training question per independent group, excluding image overlaps",
        "train_manifest_sha256": content_hash(train_path),
        "artifacts": stack.artifacts,
    }


def rank(scores):
    return sorted(scores, key=scores.get, reverse=True)


def entropy_confidence(probabilities):
    return float(sum(p * np.log(p) for p in probabilities if p > 0))


def evaluate_query(stack, runner, zero_runner, row, image, text, overlaps, gate=None, replacements=None):
    seed = stack.noise_seed(row["image_hash"], row["question"])
    result, zero, image_only, text_only = evaluate_probes(stack, runner, zero_runner, image, text, seed)
    baseline = result["baseline_distribution"]
    modes = {"image_only": image_only, "text_only": text_only}
    extra = score_input_probes(stack, runner, image, text, replacements)
    features = reliability_features(result, zero, image_only, text_only, extra)
    scores = {"adaptive_fusion": baseline["scores"]}
    scores.update({mode: output["scores"] for mode, output in modes.items()})
    scores["mean_modal_scores"] = {
        label: (scores["image_only"][label] + scores["text_only"][label]) / 2.0
        for label in stack.labels
    }
    variants = {
        "replace_text_with_image_prototype_mean": result["no_text_distribution"],
        "replace_image_with_text_prototype_mean": result["no_image_distribution"],
        "zero_text": zero["no_text_distribution"],
        "zero_image": zero["no_image_distribution"],
        "image_only": modes["image_only"],
        "text_only": modes["text_only"],
    }
    variants.update({f"gaussian_{scale}": value for scale, value in result["noisy_by_scale"].items()})
    variants.update(extra)
    top_probabilities = sorted(baseline["distribution"].values(), reverse=True)
    constraints = result["constraints"]
    output = {
        "query_id": row["query_id"],
        "image_group": row["image_hash"],
        "exact_image_in_training_manifest": row["image_hash"] in overlaps,
        "reference_category": row["diagnosis_label"],
        "predictions": {mode: rank(values)[0] for mode, values in scores.items()},
        "category_scores": scores,
        "adaptive_probabilities": baseline["distribution"],
        "decision": result["decision"],
        "has_both_modalities": bool(torch.any(image)) and bool(torch.any(text)),
        "reliability_features": features,
        "constraint_scores": constraints["scores"],
        "gate_triggers": constraints["triggers"],
        "robustness_level": constraints["robustness_level"],
        "query_distance": result["query_distance"],
        "confidence": {
            "max_probability": top_probabilities[0],
            "probability_margin": top_probabilities[0] - top_probabilities[1],
            "negative_entropy": entropy_confidence(top_probabilities),
            "negative_max_perturbation_js": -constraints["max_js_divergence"],
            "constraint_aggregate": constraints["aggregate_score"],
        },
        "perturbations": {
            name: {
                "top_category": value["top_label"],
                "js_nats": js_divergence(baseline["distribution"], value["distribution"]),
            }
            for name, value in variants.items()
        },
    }
    if getattr(stack.fusion, "selection", None) is not None:
        with torch.inference_mode():
            accepted = stack.fusion.selection_probability(image.to(stack.device), text.to(stack.device))
        output["selective_net_error_score"] = 1 - float(accepted[0])
    if "question_type" in row:
        output["question_type"] = row["question_type"]
    if gate is not None:
        output["learned_decision"] = decide_for_embeddings(gate, baseline["top_label"], features, image, text)
    if "group_id" in row:
        output["evaluation_group"] = row["group_id"]
    return output


def retrieval_metrics(rows):
    metrics = {}
    for mode in rows[0]["category_scores"]:
        ranks = np.array([
            rank(row["category_scores"][mode]).index(row["reference_category"]) + 1
            if row["reference_category"] in row["category_scores"][mode] else np.inf
            for row in rows
        ])
        group_ids = [row.get("evaluation_group", row["image_group"]) for row in rows]
        labels = [row["reference_category"] for row in rows]
        group_counts = Counter(group_ids)
        category_counts = Counter(labels)
        metrics[mode] = {
            "recall_at_1": float(np.mean(ranks == 1)),
            "recall_at_5": float(np.mean(ranks <= 5)),
            "mean_reciprocal_rank": float(np.mean(1 / ranks)),
            "correct_top_1": int(np.sum(ranks == 1)),
            "group_weighted_recall_at_1": float(np.average(ranks == 1,
                                                            weights=[1 / group_counts[group] for group in group_ids])),
            "class_macro_recall_at_1": float(np.average(ranks == 1,
                                                         weights=[1 / category_counts[label] for label in labels])),
            "per_category": {
                label: {
                    "queries": count,
                    "recall_at_1": float(np.mean(ranks[np.asarray(labels) == label] == 1)),
                }
                for label, count in sorted(category_counts.items())
            },
        }
    return metrics


def abstention_metrics(errors, accepted):
    accepted_errors = int(errors[accepted].sum())
    return {
        "coverage": float(accepted.mean()),
        "accepted_risk": float(errors[accepted].mean()) if accepted.any() else None,
        "accepted_wrong": accepted_errors,
        "accepted_correct": int(accepted.sum()) - accepted_errors,
        "abstained_wrong": int(errors.sum()) - accepted_errors,
        "abstained_correct": int((~accepted & ~errors).sum()),
    }


def risk_prefix(errors, confidence):
    """Average risk within score ties, equivalent to random tie-breaking."""
    order = np.argsort(-confidence, kind="stable")
    scores = confidence[order]
    ends = np.r_[np.flatnonzero(np.diff(scores)) + 1, len(errors)]
    starts = np.r_[0, ends[:-1]]
    group_errors = np.add.reduceat(errors[order].astype(float), starts)
    expected = np.repeat(group_errors / (ends - starts), ends - starts)
    return np.cumsum(expected) / np.arange(1, len(errors) + 1)


def clustered_intervals(rows, errors, accepted, confidence, seed, repeats):
    if not repeats:
        return {}
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row.get("evaluation_group", row["image_group"]), []).append(index)
    if len(groups) < 2:
        return {}
    members = list(groups.values())
    adaptive_correct = ~errors
    image_correct = np.array([
        row["predictions"]["image_only"] == row["reference_category"] for row in rows
    ])
    rng = np.random.default_rng(seed)
    retrieval_deltas = []
    gate_deltas = {name: [] for name in confidence}
    for _ in range(repeats):
        selection = rng.integers(len(members), size=len(members))
        indices = np.concatenate([members[group] for group in selection])
        retrieval_deltas.append(adaptive_correct[indices].mean() - image_correct[indices].mean())
        sample_accept = accepted[indices]
        count = int(sample_accept.sum())
        if count:
            sample_errors = errors[indices]
            risk = sample_errors[sample_accept].mean()
            for name, values in confidence.items():
                matched_risk = risk_prefix(sample_errors, values[indices])[count - 1]
                gate_deltas[name].append(risk - matched_risk)
    def interval(values):
        return np.quantile(values, [0.025, 0.975]).tolist() if values else None

    return {
        "replicates": repeats,
        "adaptive_minus_image_recall_at_1": interval(retrieval_deltas),
        "rule_gate_minus_baseline_risk_at_matched_coverage": {
            name: interval(values) for name, values in gate_deltas.items()
        },
    }


def summarize(rows, seed, repeats):
    errors = np.array([
        row["predictions"]["adaptive_fusion"] != row["reference_category"] for row in rows
    ])
    accepted = np.array([row["decision"]["status"] == "accept" for row in rows])
    confidence = {
        name: np.array([row["confidence"][name] for row in rows])
        for name in rows[0]["confidence"]
    }
    confidence["random_rejection"] = np.zeros(len(rows))
    count = int(accepted.sum())
    comparisons = {}
    for name, values in confidence.items():
        curve = risk_prefix(errors, values)
        comparisons[name] = {
            "area_under_risk_coverage": float(curve.mean()),
            "risk_at_rule_gate_coverage": float(curve[count - 1]) if count else None,
            "risk_at_fixed_coverage": {
                str(level): float(curve[max(1, round(level * len(rows))) - 1])
                for level in (0.8, 0.9, 0.95)
            },
            "error_detection_average_precision": (
                float(average_precision_score(errors, -values)) if errors.any() else None
            ),
            "error_detection_auroc": (
                float(roc_auc_score(errors, -values)) if errors.any() and not errors.all() else None
            ),
        }
    perturbations = {}
    for name in sorted({name for row in rows for name in row["perturbations"]}):
        transitions = Counter()
        js_values = []
        for row, error in zip(rows, errors):
            variant = row["perturbations"].get(name)
            if variant is None:
                continue
            js_values.append(variant["js_nats"])
            before = row["predictions"]["adaptive_fusion"]
            after = variant["top_category"]
            if before != after:
                if not error:
                    transitions["correct_to_wrong"] += 1
                elif after == row["reference_category"]:
                    transitions["wrong_to_correct"] += 1
                else:
                    transitions["wrong_to_different_wrong"] += 1
        perturbations[name] = {
            "mean_js_nats": float(np.mean(js_values)),
            "top_category_change_rate": sum(transitions.values()) / len(js_values),
            **{key: transitions[key] for key in (
                "correct_to_wrong", "wrong_to_correct", "wrong_to_different_wrong"
            )},
        }
    summary = {
        "queries": len(rows),
        "image_groups": len({row["image_group"] for row in rows}),
        "reference_category_counts": dict(Counter(row["reference_category"] for row in rows)),
        "retrieval": retrieval_metrics(rows),
        "rule_gate": abstention_metrics(errors, accepted),
        "rule_gate_trigger_ablations": {
            name: abstention_metrics(
                errors,
                np.array([not any(active for key, active in row["gate_triggers"].items() if key != name)
                          for row in rows]),
            )
            for name in rows[0]["gate_triggers"]
        },
        "confidence_baselines": comparisons,
        "perturbations": perturbations,
    }
    has_study_groups = "evaluation_group" in rows[0]
    key = "paired_group_bootstrap_95_ci" if has_study_groups else "paired_image_group_bootstrap_95_ci"
    summary[key] = clustered_intervals(rows, errors, accepted, confidence, seed, repeats)
    if "learned_decision" in rows[0]:
        learned = np.array([row["learned_decision"]["status"] == "accept" for row in rows])
        summary["learned_gate"] = abstention_metrics(errors, learned)
    if has_study_groups:
        summary["evaluation_groups"] = len({row["evaluation_group"] for row in rows})
    return summary


def audit_question_shortcuts(train, evaluated):
    def normalize(text):
        return " ".join(re.findall(r"[\w]+", text.casefold()))

    def template(text):
        return re.sub(r"\d+", "<number>", normalize(text))

    training_templates = {template(row["question"]) for row in train}
    mentions_label = [
        row for row in evaluated
        if len(label := normalize(row["diagnosis_label"])) >= 4
        and f" {label} " in f" {normalize(row['question'])} "
    ]
    return {
        "explicit_label_mentions": len(mentions_label),
        "questions_with_training_templates": sum(template(row["question"]) in training_templates for row in evaluated),
        "distinct_evaluated_templates": len({template(row["question"]) for row in evaluated}),
    }


def add_arguments(parser):
    parser.add_argument("--contract", default="configs/evaluation_contract.yaml")
    parser.add_argument("--kb-dir")
    parser.add_argument("--gate-bundle", type=Path)
    parser.add_argument("--masked-retriever", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--device")
    parser.add_argument("--output-dir", default="outputs/evaluation/current_model")
    parser.add_argument("--limit", type=int, help="Smoke-test limit for both train and evaluation rows")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--challenge", choices=("clean", "omit-image", "omit-text", "center-occlusion", "random-image-swap"),
                        default="clean")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)


def run(args):
    if args.batch_size < 1 or args.threads < 1 or args.bootstrap_repeats < 0:
        raise ValueError("Use positive batch size and threads and nonnegative bootstrap repetitions")
    if args.limit is not None and args.limit < 1:
        raise ValueError("The smoke-test limit must be positive")
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} already exists. Choose a fresh --output-dir.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as scratch:
        staging = Path(scratch) / "results"
        staging.mkdir()
        count = run_evaluation(args, staging)
        staging.rename(output_dir)
    print(f"Saved {count} predictions, calibration, and summary in {output_dir}", flush=True)


def run_evaluation(args, output_dir):
    torch.set_num_threads(args.threads)
    contract = load_eval_contract(args.contract)
    stack = ConceptModelStack(contract, kb_dir=args.kb_dir, device=args.device, masked_retriever=args.masked_retriever)
    if args.challenge != "clean" and not (stack.has_masked_retrieval and args.gate_bundle):
        raise ValueError("Stress evaluation requires a frozen masked gate bundle")
    train_path = contract["paths"]["train_split_csv"]
    eval_path = contract["paths"]["dev_split_csv" if args.split == "dev" else "eval_split_csv"]
    hashes = {}
    train = load_queries(stack, train_path, hashes)
    test = load_queries(stack, eval_path, hashes, allow_unseen=contract.get("study", {}).get("dataset") == "slake")
    overlapping = {row["image_hash"] for row in train} & {row["image_hash"] for row in test}
    study = contract.get("study")
    if study:
        for file, split in ((train_path, "train"), (eval_path, args.split)):
            if content_hash(file) != study["manifests_sha256"][split]:
                raise ValueError(f"Study {split} manifest changed")
        train_groups = {row["group_id"] for row in train}
        eval_groups = {row["group_id"] for row in test}
        if overlapping or not train_groups.isdisjoint(eval_groups):
            raise ValueError("Study evaluation overlaps the training split")
    seed = contract["environment"]["seed"]
    calibration_rows = select_training_references(train, overlapping, seed) if args.gate_bundle is None else []
    if args.limit is not None:
        calibration_rows = calibration_rows[:args.limit]
        test = test[:args.limit]
    if not test:
        raise ValueError("The requested evaluation manifest is empty")

    queries = calibration_rows + test
    paths_by_hash = {row["image_hash"]: row["resolved_image"] for row in queries}
    def load_eval_image(key):
        value = stack.image_loader.load(paths_by_hash[key])
        return occlude_image(value) if args.challenge == "center-occlusion" else value

    encoding_start = perf_counter()
    images = encode_unique(
        paths_by_hash,
        lambda keys: stack.encoder.encode_image_batch(
            [load_eval_image(key) for key in keys]
        ),
        args.batch_size, "images",
    )
    texts = encode_unique(
        sorted((row["question"] for row in queries), key=len), stack.encoder.encode_text_batch,
        args.batch_size, "questions",
    )
    gate = None
    if args.gate_bundle is None:
        calibration = fit_calibration(stack, calibration_rows, images, texts, train_path, args.batch_size)
    else:
        bundle = json.loads(args.gate_bundle.read_text())
        if bundle["contract_sha256"] != content_hash(args.contract):
            raise ValueError("Gate bundle belongs to a different study contract")
        calibration = bundle["retrieval_calibration"]
        if calibration["train_manifest_sha256"] != content_hash(train_path):
            raise ValueError("Gate calibration belongs to a different training manifest")
        gate = ReliabilityGate(bundle, stack.artifacts, contract.get("counterfactual", {}), calibration)
    dump_json(output_dir / "calibration.json", calibration)
    runner = stack.make_runner(calibration)
    zero_runner = stack.make_runner(calibration, perturbation_reference="zero")
    replacement_features = {}
    if stack.has_masked_retrieval:
        for name, transform in IMAGE_PROBES.items():
            replacement_features[name] = encode_unique(
                (row["image_hash"] for row in test),
                lambda keys: stack.encoder.encode_image_batch(
                    [transform(load_eval_image(key)) for key in keys]
                ),
                args.batch_size, name,
            )
        replacement_features["text_truncation"] = encode_unique(
            (row["question"] for row in test),
            lambda keys: stack.encoder.encode_text_batch([truncate_text(key) for key in keys]),
            args.batch_size, "truncated text",
        )
    encoding_seconds = perf_counter() - encoding_start
    if args.challenge == "random-image-swap":
        donors = stack.donors.get("image_swap")
        if donors is None:
            raise ValueError("The frozen masked retriever has no training donor bank")
        for key, original in images.items():
            acceptable = torch.nonzero((original.to(donors) @ donors.T) < 0.999).flatten()
            if not len(acceptable):
                raise ValueError("No distinct donor image for the stress test")
            index = stack.noise_seed(key, "random-image-swap") % len(acceptable)
            images[key] = donors[acceptable[index]].cpu()
        for name in IMAGE_PROBES:
            del replacement_features[name]
    if args.challenge == "omit-image":
        images = {key: torch.zeros_like(value) for key, value in images.items()}
        for name in IMAGE_PROBES:
            del replacement_features[name]
    if args.challenge == "omit-text":
        texts = {key: torch.zeros_like(value) for key, value in texts.items()}
        del replacement_features["text_truncation"]

    rows = []
    scoring_times = []
    with (output_dir / "predictions.jsonl").open("x") as stream:
        for row in test:
            scoring_start = perf_counter()
            result = evaluate_query(
                stack, runner, zero_runner, row,
                images[row["image_hash"]].unsqueeze(0), texts[row["question"]].unsqueeze(0),
                overlapping, gate,
                {name: embeddings[row["image_hash"] if name.startswith("image_") else row["question"]].unsqueeze(0)
                 for name, embeddings in replacement_features.items()},
            )
            scoring_times.append(perf_counter() - scoring_start)
            rows.append(result)
            stream.write(json.dumps(result, allow_nan=False) + "\n")

    subsets = {args.split if study else "legacy_holdout": rows}
    nonoverlapping = [row for row in rows if not row["exact_image_in_training_manifest"]]
    abnormality = [row for row in rows if row.get("question_type", "").casefold() == "abnormality"]
    if abnormality and len(abnormality) < len(rows):
        subsets["abnormality"] = abnormality
    if nonoverlapping and len(nonoverlapping) != len(rows):
        subsets["excluding_exact_train_image_duplicates"] = nonoverlapping
    summary = {
        "challenge": args.challenge,
        "timing": {
            "encoding_and_setup_seconds": float(encoding_seconds),
            "unique_image_embeddings": len(images),
            "unique_question_embeddings": len(texts),
            "encoded_input_probe_views": {name: len(values) for name, values in replacement_features.items()},
            "post_encoding_query_ms_median": float(1000 * np.median(scoring_times)),
            "post_encoding_query_ms_p95": float(1000 * np.quantile(scoring_times, 0.95)),
        },
        "protocol": study["protocol"] if study else (
            "frozen legacy CLIPSyntel artifacts; historical split has train/test image overlap"
        ),
        "smoke_test": args.limit is not None,
        "device": stack.device,
        "contract": {"path": args.contract, "sha256": content_hash(args.contract)},
        "question_shortcut_audit": audit_question_shortcuts(train, test),
        "out_of_vocabulary_queries": sum(row["reference_category"] not in stack.labels for row in rows),
        "test_manifest": {"path": eval_path, "sha256": content_hash(eval_path)},
        "knowledge_base": str(stack.kb_dir),
        "knowledge_base_unique_image_support": stack.image_support,
        "artifact_sha256": stack.artifacts,
        "exact_image_overlap": {
            "groups": len(overlapping),
            "training_manifest_queries": sum(row["image_hash"] in overlapping for row in train),
            "evaluated_queries": len(rows) - len(nonoverlapping),
        },
        "subsets": {
            name: summarize(subset, seed, 0 if args.limit else args.bootstrap_repeats)
            for name, subset in subsets.items()
        },
    }
    if "selective_net_error_score" in rows[0]:
        from scripts.training.train_reliability import errors, groups, risk_at_coverage, weights
        weighted = weights(groups(rows))
        error = errors(rows)
        score = np.array([row["selective_net_error_score"] for row in rows])
        summary["selective_net_baseline"] = {
            "group_weighted_risk_at_70": risk_at_coverage(error, score, weighted),
            "group_weighted_risk_at_90": risk_at_coverage(error, score, weighted, 0.9),
        }
    if gate is not None:
        from scripts.training.train_reliability import evaluate
        summary["gate_comparison"] = evaluate(rows, bundle, seed, args.bootstrap_repeats)
    if study:
        summary["study"] = study
        summary["evaluated_split"] = args.split
    dump_json(output_dir / "summary.json", summary)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    run(parser.parse_args())
