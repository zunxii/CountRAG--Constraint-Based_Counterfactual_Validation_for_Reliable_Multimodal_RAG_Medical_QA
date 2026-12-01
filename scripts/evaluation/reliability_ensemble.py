"""Evaluate a five-member deep ensemble on identical grouped queries."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.training.train_reliability import groups, read_rows, risk_at_coverage, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member-evaluations", type=Path, nargs=5, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    members = [read_rows([directory / "predictions.jsonl"]) for directory in args.member_evaluations]
    summaries = [json.loads((directory / "summary.json").read_text()) for directory in args.member_evaluations]
    adapters = {summary["artifact_sha256"]["lora_adapter"] for summary in summaries}
    if len(adapters) != 5 or any(summary.get("smoke_test") for summary in summaries):
        raise ValueError("Supply five distinct full evaluations")
    if len({summary["test_manifest"]["sha256"] for summary in summaries}) != 1:
        raise ValueError("Ensemble evaluations must share the query manifest")

    def identity(rows):
        return [(row["query_id"], row["evaluation_group"], row["reference_category"]) for row in rows]

    reference = members[0]
    if any(identity(member) != identity(reference) for member in members):
        raise ValueError("Ensemble queries do not match")
    probabilities = []
    labels = sorted(reference[0]["adaptive_probabilities"])
    for member in members:
        if any(sorted(row["adaptive_probabilities"]) != labels for row in member):
            raise ValueError("Ensemble members must share the same label space")
        probabilities.append([[row["adaptive_probabilities"][label] for label in labels] for row in member])
    posterior = np.mean(probabilities, axis=0)
    predictions = np.asarray(labels)[posterior.argmax(axis=1)]
    errors = predictions != np.array([row["reference_category"] for row in reference])
    sample_weights = weights(groups(reference))
    score = -posterior.max(axis=1)
    output = {
        "members": sorted(adapters), "queries": len(reference),
        "group_weighted_recall_at_1": float(np.average(~errors, weights=sample_weights)),
        "group_weighted_risk_at_70": risk_at_coverage(errors, score, sample_weights),
        "group_weighted_risk_at_90": risk_at_coverage(errors, score, sample_weights, 0.9),
        "risk_coverage_curve": [
            {"coverage": float(level), "risk": risk_at_coverage(errors, score, sample_weights, level)}
            for level in np.linspace(0.05, 1.0, 20)
        ],
    }
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
