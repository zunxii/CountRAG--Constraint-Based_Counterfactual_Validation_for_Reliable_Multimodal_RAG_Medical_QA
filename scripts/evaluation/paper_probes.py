"""Distribution-level interventions and diagnosis-level stability."""

from collections import Counter

import numpy as np
import torch

from core.reasoning.counterfactuals.stability.runner import StabilityRunner
from core.reasoning.counterfactuals.stability.stability_metrics import js_divergence


NEUTRAL = {"image_neutral": "text_only", "text_neutral": "image_only"}
GATE_PROBES = ("text_neutral", "image_neutral", "noise_0.01", "noise_0.05", "noise_0.1")
SAVED_PROBES = ("prototype_text", "prototype_image", "noise_0.01", "noise_0.05", "noise_0.1")


def score_order(values):
    return sorted(values, key=values.get, reverse=True)


def shift(baseline, variant):
    top = baseline["top_label"]
    values = variant["distribution"]
    return [
        js_divergence(baseline["distribution"], variant["distribution"]),
        variant["distribution"][top] - baseline["distribution"][top],
        sum(value > values[top] for value in values.values()) / (len(values) - 1),
        float(variant["top_label"] != top),
    ]


def overlap(left, right):
    return len(set(left[:5]) & set(right[:5])) / min(5, len(left), len(right))


def profile(output):
    prob = np.asarray(list(output["distribution"].values()))
    return {
        "top_diagnosis": output["top_label"],
        "max_cosine_similarity": max(output["scores"].values()),
        "entropy_bits": float(-np.dot(prob[prob > 0], np.log2(prob[prob > 0]))),
        "similarity_variance": float(np.var(list(output["scores"].values()))),
    }


def run_probes(stack, row, image, text, runner, zero):
    seed = stack.noise_seed(row["image_hash"], row["question"])
    _, baseline, text_neutral, image_neutral, noise = runner.probe_distributions(image, text, noise_seed=seed)
    zero_text = zero.score_pair(image, torch.zeros_like(text))
    zero_image = zero.score_pair(torch.zeros_like(image), text)
    views = {
        "fused": baseline, "text_neutral": text_neutral, "image_neutral": image_neutral,
        "zero_text": zero_text, "zero_image": zero_image,
        "image_only": stack.retrievers["image_only"].posterior_distribution(image),
        "text_only": stack.retrievers["text_only"].posterior_distribution(text),
        **{f"noise_{k}": v for k, v in noise.items()},
    }
    orders = {name: score_order(view["distribution"]) for name, view in views.items()}
    original_top = baseline["top_label"]
    actual = row["diagnosis_label"]
    features = {}
    perturbations = {}
    for name, view in views.items():
        if name == "fused":
            continue
        response = shift(baseline, view)
        features[name] = response
        changed = view["top_label"] != original_top
        transition = (
            "unchanged" if not changed else "correct_to_wrong" if original_top == actual
            else "wrong_to_correct" if view["top_label"] == actual else "wrong_to_different_wrong"
        )
        perturbations[name] = {
            "top_prediction": view["top_label"],
            "js_nats": response[0],
            "transition": transition,
            "top5_overlap": overlap(orders["fused"], orders[name]),
            "fused_top5_rank_changes": {label: orders[name].index(label) - i
                                        for i, label in enumerate(orders["fused"][:5])},
            "fused_top5_retained": [label for label in orders["fused"][:5] if label in orders[name][:5]],
        }
    probability = np.array(list(baseline["distribution"].values()))
    return {
        "query_id": row["query_id"], "group_id": row["group_id"], "reference_category": actual,
        "question_type": row.get("question_type"),
        "fused_top_prediction": original_top, "fused_top5": orders["fused"][:5],
        "scores": {name: view["scores"] for name, view in views.items()},
        "probabilities": {name: view["distribution"] for name, view in views.items()},
        "confidence": [float(probability.max()), float(np.diff(np.sort(probability)[-2:])[0]),
                       float(-np.dot(probability[probability > 0], np.log(probability[probability > 0]))
                             / np.log(len(probability)))],
        "probe_features": features, "perturbations": perturbations,
        "profiles": {name: profile(views[name]) for name in ("fused", *NEUTRAL)},
        "remaining_modality": {
            name: {"top1_agreement": views[name]["top_label"] == views[pure]["top_label"],
                   "top5_overlap": overlap(orders[name], orders[pure]),
                   "js_nats": js_divergence(views[name]["distribution"], views[pure]["distribution"])}
            for name, pure in {**NEUTRAL, "zero_image": "text_only", "zero_text": "image_only"}.items()
        },
    }


def evaluate_probes(stack, rows, images, texts, group_weights):
    options = {"contract": stack.contract, "device": stack.device}
    runner = StabilityRunner(stack.retrievers["adaptive_fusion"], stack.fusion, **options)
    zero = StabilityRunner(stack.retrievers["adaptive_fusion"], stack.fusion, **options, perturbation_reference="zero")
    outputs = [run_probes(stack, row, images[row["image_hash"]][None], texts[row["question"]][None], runner, zero)
               for row in rows]
    reference_vectors = runner._references
    dual = runner.score_pair(reference_vectors["image"], reference_vectors["text"])
    isolated = {
        "neutral_image_in_image_index": profile(stack.retrievers["image_only"].posterior_distribution(reference_vectors["image"])),
        "neutral_text_in_text_index": profile(stack.retrievers["text_only"].posterior_distribution(reference_vectors["text"])),
        "both_neutral_in_fused_index": profile(dual),
    }

    def weighted(values):
        return float(np.average(values, weights=group_weights))

    neutral_comparisons = {}
    for name in outputs[0]["remaining_modality"]:
        records = [row["remaining_modality"][name] for row in outputs]
        neutral_comparisons[name] = {key: weighted([x[key] for x in records]) for key in records[0]}
        counts = Counter(row["perturbations"][name]["top_prediction"] for row in outputs)
        neutral_comparisons[name]["top_diagnosis_counts"] = {label: counts[label] for label in stack.labels}
    profiles = {
        name: {metric: weighted([row["profiles"][name][metric] for row in outputs])
               for metric in ("max_cosine_similarity", "entropy_bits", "similarity_variance")}
        for name in ("fused", *NEUTRAL)
    }
    neutral = {"fixed_vector_profiles": isolated, "query_view_profiles": profiles,
               "remaining_modality_comparison": neutral_comparisons}
    report = {}
    wrong = np.array([row["fused_top_prediction"] != row["reference_category"] for row in outputs])
    for name in outputs[0]["perturbations"]:
        records = [row["perturbations"][name] for row in outputs]
        categories = ("unchanged", "correct_to_wrong", "wrong_to_correct", "wrong_to_different_wrong")
        subsets = {}
        for label, mask in (("baseline_correct", ~wrong), ("baseline_wrong", wrong)):
            if mask.any():
                shifts = np.asarray([record["js_nats"] for record in records])
                changed = np.asarray([record["transition"] != "unchanged" for record in records])
                subsets[label] = {
                    "queries": int(mask.sum()),
                    "mean_js_nats": float(np.average(shifts[mask], weights=group_weights[mask])),
                    "top_prediction_change_rate": float(np.average(changed[mask], weights=group_weights[mask])),
                }
        report[name] = {
            "by_baseline_correctness": subsets,
            "mean_js_nats": weighted([x["js_nats"] for x in records]),
            "mean_fused_top5_retention": weighted([x["top5_overlap"] for x in records]),
            "transitions": {category: sum(x["transition"] == category for x in records) for category in categories},
            "group_weighted_transition_rate": {
                category: weighted([x["transition"] == category for x in records]) for category in categories
            },
        }
    return outputs, neutral, report
