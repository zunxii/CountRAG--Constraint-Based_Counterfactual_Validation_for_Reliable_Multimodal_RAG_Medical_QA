"""Aggregate matched held-out selective-risk results across training seeds."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.training.train_reliability import errors, groups, method_scores, read_rows, risk_at_coverage, weights


def query_identity(rows):
    return [(row["query_id"], row["evaluation_group"], row["image_group"], row["reference_category"])
            for row in rows]


def paired_retrieval(candidate, baseline, repeats, seed):
    identity = query_identity(candidate[0])
    aligned = [*candidate, *baseline]
    if any(query_identity(rows) != identity for rows in aligned):
        raise ValueError("Retrieval comparison requires the same held-out rows for every seed and method")
    ids = groups(candidate[0])
    sample_weight = weights(ids)
    difference = np.stack([errors(control) - errors(new)
                           for new, control in zip(candidate, baseline, strict=True)])
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(ids == group) for group in np.unique(ids)]
    estimates = []
    for _ in range(repeats):
        indices = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        estimates.append(np.average(difference[:, indices], axis=1, weights=sample_weight[indices]).mean())
    per_seed = np.average(difference, axis=1, weights=sample_weight)
    return {
        "mean_group_weighted_recall_at_1_delta": float(per_seed.mean()),
        "per_seed_group_weighted_recall_at_1_delta": per_seed.tolist(),
        "paired_group_ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
    }


def paired_system_risk(candidate, baseline, repeats, seed):
    ids = groups(candidate[0][0])
    sample_weight = weights(ids)
    members = [np.flatnonzero(ids == group) for group in np.unique(ids)]
    trials = []
    for (new_rows, new_bundle), (old_rows, old_bundle) in zip(candidate, baseline, strict=True):
        if query_identity(new_rows) != query_identity(old_rows):
            raise ValueError("System risk comparison requires identical held-out queries")
        new_score = method_scores(new_rows, new_bundle)[new_bundle["selected_model"]]
        old_score = method_scores(old_rows, old_bundle)[old_bundle["selected_comparator"]]
        trials.append((errors(new_rows), new_score, errors(old_rows), old_score))

    def difference(indices):
        weight = sample_weight[indices]
        return np.array([
            risk_at_coverage(new_wrong[indices], new_score[indices], weight)
            - risk_at_coverage(old_wrong[indices], old_score[indices], weight)
            for new_wrong, new_score, old_wrong, old_score in trials
        ])

    observed = difference(np.arange(len(ids)))
    rng = np.random.default_rng(seed)
    estimates = [
        difference(np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])).mean()
        for _ in range(repeats)
    ]
    return {
        "mean_group_weighted_risk_at_70_delta": float(observed.mean()),
        "per_seed_risk_delta": observed.tolist(),
        "paired_group_ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
    }


def aggregate(records, repeats, seed):
    first_rows = records[0][0]

    expected = query_identity(first_rows)
    first_groups = groups(first_rows)
    sample_weight = weights(first_groups)
    members = [np.flatnonzero(first_groups == group) for group in np.unique(first_groups)]
    trials = []
    for rows, bundle in records:
        if query_identity(rows) != expected:
            raise ValueError("Seed runs must evaluate identical, ordered held-out queries")
        values = method_scores(rows, bundle)
        trials.append((errors(rows), values[bundle["selected_model"]], values[bundle["selected_comparator"]],
                       values[bundle["probe_free_ablation"]]))

    def deltas(indices):
        result = []
        for error, selected, comparator, ablation in trials:
            risks = [risk_at_coverage(error[indices], method[indices], sample_weight[indices])
                     for method in (selected, comparator, ablation)]
            result.append([risks[0] - risks[1], risks[0] - risks[2]])
        return np.asarray(result)

    observed = deltas(np.arange(len(first_rows)))
    rng = np.random.default_rng(seed)
    draws = [
        deltas(np.concatenate([members[index] for index in rng.integers(len(members), size=len(members))])).mean(axis=0)
        for _ in range(repeats)
    ]
    intervals = np.quantile(draws, [0.025, 0.975], axis=0)
    output = {}
    for index, baseline in enumerate(("selected_comparator", "probe_free_ablation")):
        delta = float(observed[:, index].mean())
        low, high = [float(x) for x in intervals[:, index]]
        output[baseline] = {
            "mean_delta": delta, "ci95": [low, high], "per_seed_delta": observed[:, index].tolist(),
            "passes_effect_criterion": delta <= -0.02 and high < 0.0,
        }
    return {"query_count": len(first_rows), "independent_group_count": len(members),
            "bootstrap_replicates": repeats, "matched_coverage": 0.7, "comparisons": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, nargs=3, required=True)
    parser.add_argument("--masked-retriever", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    suffix = "_masked" if args.masked_retriever else ""
    records = []
    for root in args.study:
        evaluation = root / "evaluation" / f"gate_test{suffix}"
        summary = json.loads((evaluation / "summary.json").read_text())
        bundle = json.loads((root / f"gate{suffix}.json").read_text())
        if (summary.get("evaluated_split") != "test" or summary["smoke_test"]
                or summary.get("challenge", "clean") != "clean"
                or summary["artifact_sha256"] != bundle["artifacts"]):
            raise ValueError(f"Unverified held-out gate evaluation: {root}")
        records.append((read_rows([evaluation / "predictions.jsonl"]), bundle))
    report = aggregate(records, 2000, 42)
    if args.masked_retriever:
        baseline_paths = [root / "evaluation" / "gate_test" / "predictions.jsonl" for root in args.study]
        baseline = [read_rows([path]) for path in baseline_paths]
        report["masked_vs_legacy_retrieval"] = paired_retrieval([rows for rows, _ in records],
                                                               baseline, 2000, 42)
        baseline_bundles = [json.loads((root / "gate.json").read_text()) for root in args.study]
        report["masked_vs_legacy_risk_at_70"] = paired_system_risk(
            records, list(zip(baseline, baseline_bundles, strict=True)), 2000, 42,
        )
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
