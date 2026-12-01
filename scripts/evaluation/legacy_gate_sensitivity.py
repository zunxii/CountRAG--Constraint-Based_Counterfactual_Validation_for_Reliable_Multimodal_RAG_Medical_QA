"""Sweep legacy rule weights, thresholds and triggers on development records."""

import argparse
import json
from pathlib import Path

import numpy as np

from configs.eval_contract import load_eval_contract
from core.reasoning.constraints.extractor import ConstraintExtractor
from core.reasoning.counterfactuals.stability.stability_metrics import robustness_level
from scripts.training.train_reliability import errors, groups, read_rows, risk_at_coverage, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.development / "summary.json").read_text())
    if summary.get("evaluated_split") != "dev" or summary["smoke_test"]:
        raise ValueError("Run rule sensitivity on full development results")
    rows = read_rows([args.development / "predictions.jsonl"])
    calibration = json.loads((args.development / "calibration.json").read_text())
    extractor = ConstraintExtractor(load_eval_contract(args.contract))
    initial = extractor.weights.copy()
    sample_weights = weights(groups(rows))
    wrong = errors(rows)

    def extract(row, margin, distance, remove):
        scores = row["constraint_scores"].copy()
        if margin != 0.05:
            p = sorted(row["adaptive_probabilities"].values(), reverse=True)
            scores["decision_boundary_proximity"] = float(1 / (1 + np.exp(-12 * (p[0] - p[1] - margin))))
        if distance != calibration["distance_p95"]:
            scores["ood_validity"] = float(np.exp(-np.logaddexp(0, 4 * (row["query_distance"] / distance - 1))))
        level = row.get("robustness_level")
        if level is None:
            variants = row["perturbations"]
            keys = ("replace_text_with_image_prototype_mean", "replace_image_with_text_prototype_mean", "gaussian_0.05")
            level = robustness_level(round(max(variants[key]["js_nats"] for key in keys), 4))
        triggers = extractor.evaluate_gate(scores, level)["triggers"]
        return any(value for name, value in triggers.items() if name != remove)

    def evaluate(margin=0.05, distance=calibration["distance_p95"], remove=None):
        reject = np.array([extract(row, margin, distance, remove) for row in rows])
        accepted = ~reject
        total = sample_weights[accepted].sum()
        return {
            "group_weighted_coverage": float(total / sample_weights.sum()),
            "group_weighted_accepted_error": float(np.average(wrong[accepted], weights=sample_weights[accepted])) if total else None,
            "group_weighted_risk_at_70": risk_at_coverage(wrong, reject, sample_weights),
            "wrong_accepted": int(np.sum(accepted & (wrong == 1))),
            "correct_rejected": int(np.sum(reject & (wrong == 0))),
        }

    result = {"published": evaluate()}
    extractor.weights = dict.fromkeys(initial, 1 / len(initial))
    result["uniform_weights"] = evaluate()
    for name in initial:
        for multiplier in (0.75, 1.25):
            adjusted = {**initial, name: initial[name] * multiplier}
            extractor.weights = {axis: value / sum(adjusted.values()) for axis, value in adjusted.items()}
            result[f"weight:{name}:{multiplier}"] = evaluate()
    extractor.weights = initial
    for multiplier in (0.75, 1.25):
        result[f"margin:{multiplier}"] = evaluate(margin=0.05 * multiplier)
    for percentile, distance in calibration.get("distance_quantiles", {}).items():
        result[f"distance_percentile:{percentile}"] = evaluate(distance=distance)
    for name in rows[0]["gate_triggers"]:
        result[f"remove:{name}"] = evaluate(remove=name)
    with args.output.open("x") as stream:
        json.dump({"split": "development", "sweep": result}, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
