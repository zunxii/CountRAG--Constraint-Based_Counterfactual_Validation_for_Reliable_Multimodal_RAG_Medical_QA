"""Compare local evidence with and without probe responses in a grouped gate pilot."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from core.kb.image_loader import content_hash
from scripts.evaluation.current_model import dump_json
from scripts.evaluation.flat_evidence_resampling import BASELINE, BUDGETS
from scripts.evaluation.paper_flagging import labels_weights, metrics
from scripts.evaluation.paper_probe_gate import matched_comparisons, threshold_at, tpr_at_fpr
from scripts.evaluation.paper_report import read_jsonl


VIEWS = ("full", "omit_text", "omit_image")
FEATURES = ("local_support_gap", "resampled_support", "omit_text_response", "omit_image_response")
MODELS = {"local_evidence": 1, "local_evidence_and_resampling": 2, "local_evidence_and_probes": len(FEATURES)}


def load(path):
    rows, features, targets = [], [], []
    for row in read_jsonl(path):
        top, *rivals = row["fused_top5"]
        support = row["relative_support"]
        full, text, image = (np.asarray(row["rival_win_probabilities_in_top5_order"][view]) for view in VIEWS)
        features.append(np.stack(([support[rival] - support[top] for rival in rivals], full - 0.5,
                                  text - full, image - full), axis=1))
        truth = row["reference_category"]
        targets.append([0 if top == truth else 1 if rival == truth else -1 for rival in rivals])
        rows.append({**row, "fused_top_prediction": top})
    return rows, np.asarray(features), np.asarray(targets)


def fit(x, targets, weights):
    valid = targets >= 0
    query_weight = weights / valid.sum(axis=1).clip(min=1)
    mass = np.broadcast_to(query_weight[:, None], targets.shape)[valid]
    if np.unique(targets[valid]).size != 2:
        raise ValueError("The pairwise fit needs both preference labels")
    scaler = StandardScaler(with_mean=False).fit(x[valid], sample_weight=mass)
    clf = LogisticRegression(C=0.1, fit_intercept=False, max_iter=2000)
    clf.fit(scaler.transform(x[valid]), targets[valid], sample_weight=mass / mass.mean())
    if clf.n_iter_[0] == clf.max_iter:
        raise RuntimeError("The pairwise head did not converge")
    return clf.coef_[0] / scaler.scale_


def record(error, scores, weights):
    return {
        "error_auroc": float(roc_auc_score(error, scores, sample_weight=weights)),
        "wrong_flag_rate_at_matched_correct_flag_rate": {
            str(budget): tpr_at_fpr(error, scores, weights, budget) for budget in BUDGETS
        },
    }


def split_groups(groups, error, targets, seed):
    for fit_rows, calibration in GroupShuffleSplit(n_splits=32, test_size=0.5, random_state=seed).split(
            groups, groups=groups):
        if (np.unique(error[calibration]).size == 2
                and np.unique(targets[fit_rows][targets[fit_rows] >= 0]).size == 2):
            return fit_rows, calibration
    raise ValueError("Unable to make disjoint fit and cutoff groups")


def evaluate(dev, test, x, xt, targets, seed, repeats):
    dev_error, weight = labels_weights(dev)
    error, test_weight = labels_weights(test)
    group_ids = np.array([r["group_id"] for r in dev])
    unique, inverse = np.unique(group_ids, return_inverse=True)
    if set(unique) & {r["group_id"] for r in test}:
        raise ValueError("Development and test groups overlap")
    subgroup_errors = np.bincount(inverse, weights=dev_error) > 0
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(unique, subgroup_errors))
    fitting, cal = split_groups(group_ids, dev_error, targets, seed)
    cal_rows = [dev[i] for i in cal]
    cal_error, cal_weight = labels_weights(cal_rows)
    oof = {}
    cal_scores = {name: np.array([dev[i]["error_scores"][name] for i in cal])
                  for name in (BASELINE, "nearest_boundary", "flat_top3_support")}
    test_scores = {name: np.array([row["error_scores"][name] for row in test]) for name in cal_scores}
    coefficients = {}
    for name, width in MODELS.items():
        train_matrix, test_matrix = x[:, :, :width], xt[:, :, :width]
        predictions = np.empty(len(dev))
        for _, held_groups in folds:
            held = np.isin(inverse, held_groups)
            weights = fit(train_matrix[~held], targets[~held], weight[~held])
            predictions[held] = (train_matrix[held] @ weights).max(axis=1)
        oof[name] = record(dev_error, predictions, weight)
        coefficients[name] = fit(train_matrix[fitting], targets[fitting], weight[fitting])
        cal_scores[name] = (train_matrix[cal] @ coefficients[name]).max(axis=1)
        test_scores[name] = (test_matrix @ coefficients[name]).max(axis=1)
    for name in (BASELINE, "nearest_boundary", "flat_top3_support"):
        oof[name] = record(dev_error, np.array([r["error_scores"][name] for r in dev]), weight)
    points, matched, ablation = {}, {}, {}
    for budget in BUDGETS:
        points[str(budget)] = {}
        for name, score in test_scores.items():
            cutoff, realized = threshold_at(cal_error, cal_scores[name], cal_weight, budget)
            flags = score >= cutoff if cutoff is not None else np.zeros(len(score), dtype=bool)
            points[str(budget)][name] = {"threshold": cutoff, "dev_correct_flag_rate": realized,
                                        **metrics(error, flags, test_weight, score)}
        matched[str(budget)] = matched_comparisons(
            [test], [test_scores], BASELINE, [budget], tuple(n for n in test_scores if n != BASELINE), repeats)
        ablation[str(budget)] = matched_comparisons(
            [test], [test_scores], "local_evidence_and_resampling", [budget],
            ("local_evidence_and_probes",), repeats)
    return {
        "scope": "Exploratory pilot on frozen seed-42 retrieval. The test split has been inspected previously.",
        "features": {name: FEATURES[:width] for name, width in MODELS.items()},
        "fit_groups": sorted(set(group_ids[fitting])), "cutoff_groups": sorted(set(group_ids[cal])),
        "matched_dev_oof": oof, "frozen_dev_cutoffs": points, "matched_test_roc": matched,
        "matched_test_probe_ablation": ablation,
        "final_pairwise_coefficients": {name: value.tolist() for name, value in coefficients.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.output.exists() or args.bootstrap < 2:
        parser.error("Use a fresh report path and at least two bootstrap draws")
    dev_path, test_path = (args.evidence / f"{split}_scores.jsonl" for split in ("dev", "test"))
    dev, x, y = load(dev_path)
    test, xt, _ = load(test_path)
    with threadpool_limits(limits=2):
        result = evaluate(dev, test, x, xt, y, args.seed, args.bootstrap)
    dump_json(args.output, {
        "evidence_sha256": {split: content_hash(path) for split, path in (("dev", dev_path), ("test", test_path))},
        **result,
    })
    print(f"Saved pairwise pilot to {args.output}", flush=True)


if __name__ == "__main__":
    main()
