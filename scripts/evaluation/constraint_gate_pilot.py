"""Fit a small reliability gate on the paper's three cached probe views."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits
from torch import nn

from configs.eval_contract import load_eval_contract
from core.kb.image_loader import content_hash
from scripts.evaluation.current_model import dump_json
from scripts.evaluation.paper_flagging import confidence_scores, labels_weights, metrics
from scripts.evaluation.paper_probe_gate import frozen_artifacts, matched_comparisons, threshold_at, tpr_at_fpr
from scripts.evaluation.paper_probes import score_order
from scripts.evaluation.paper_report import read_jsonl


VIEWS = ("text_neutral", "image_neutral", "noise_0.05")
FIELDS = ("js_nats", "original_top1_probability_change", "original_top1_normalized_rank", "top5_retention")
BUDGETS = (0.20, 0.30)
MODELS = ("js_only", "js_rank_retention")


def network(input_fields=len(FIELDS)):
    return nn.Sequential(
        nn.Linear(input_fields, 8),
        nn.GELU(),
        nn.Flatten(),
        nn.Linear(len(VIEWS) * 8, 8),
        nn.GELU(),
        nn.Linear(8, 1),
        nn.Flatten(0),
    )


def features(row):
    original = row["fused_top5"]
    if len(original) != 5 or original[0] != row["fused_top_prediction"]:
        raise ValueError("Expected the original, ordered fused Top-5")
    values, switched = [], []
    for view in VIEWS:
        js, change, rank, _ = row["probe_features"][view]
        ranking = score_order(row["scores"][view])
        retained = len(set(original) & set(ranking[:5])) / len(original)
        values.append((js, change, rank, retained))
        switched.append(ranking[0] != original[0])
    return values, switched


def verified_probe_rows(cache, path):
    rows = read_jsonl(cache)
    with path.open(newline="") as stream:
        for index, (row, item) in enumerate(zip(rows, csv.DictReader(stream), strict=True)):
            if (row["query_id"], row["group_id"], row["reference_category"]) != (
                    index, item["group_id"], item["category"]):
                raise ValueError(f"Probe records do not match the manifest: {cache}")
    return rows


def load_split(root, paths, manifest_hashes, split):
    path = Path(paths["dev_split_csv" if split == "dev" else "eval_split_csv"])
    if content_hash(path) != manifest_hashes[split]:
        raise ValueError(f"Manifest changed: {path}")
    cache = root / f"{split}_probes.jsonl"
    rows = verified_probe_rows(cache, path)
    values, switches = zip(*(features(row) for row in rows), strict=True)
    matrix = np.asarray(values, dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Invalid probe features in {split}")
    return rows, matrix, np.asarray(switches), content_hash(cache)


def fit(matrix, wrong, weight, model_name, seed, epochs, capture_epochs=()):
    # Group weights make each image contribute equally regardless of query count.
    mean = np.average(matrix, axis=0, weights=weight)
    scale = np.sqrt(np.average((matrix - mean) ** 2, axis=0, weights=weight))
    scale[scale < 1e-8] = 1
    mean, scale = (torch.as_tensor(value, dtype=torch.float32) for value in (mean, scale))
    data = (torch.from_numpy(matrix) - mean) / scale
    if model_name == "js_only":
        data[:, :, 1:] = 0
    target = torch.as_tensor(wrong, dtype=torch.float32)
    mass = torch.as_tensor(weight / weight.sum(), dtype=torch.float32)
    torch.manual_seed(seed)
    model = network()
    if matrix.shape[-1] > len(FIELDS):
        # Give the two ablation arms the same initial weights on their common inputs.
        state = model.state_dict()
        state["0.weight"] = nn.functional.pad(state["0.weight"], (0, matrix.shape[-1] - len(FIELDS)))
        model = network(matrix.shape[-1])
        model.load_state_dict(state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.02)
    history = []
    snapshots = {}
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = (nn.functional.binary_cross_entropy_with_logits(model(data), target, reduction="none") * mass).sum()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite probe gate loss")
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch, "fit_binary_cross_entropy": float(loss.detach())})
        if epoch in capture_epochs:
            snapshots[epoch] = {key: value.detach().clone() for key, value in model.state_dict().items()}
    bundle = {"state_dict": model.state_dict(), "mean": mean, "scale": scale, "model": model_name,
              "epochs": epochs, "history": history}
    if capture_epochs:
        bundle["snapshots"] = snapshots
    return bundle


@torch.inference_mode()
def score(bundle, matrix):
    model = network(bundle["mean"].shape[-1]).eval()
    model.load_state_dict(bundle["state_dict"])
    values = (torch.from_numpy(matrix) - bundle["mean"]) / bundle["scale"]
    if bundle["model"] == "js_only":
        values[:, :, 1:] = 0
    return model(values).numpy()


def grouped_summary(error, weight, scores):
    return {model: {
        "auroc": float(roc_auc_score(error, values, sample_weight=weight)),
        "average_precision": float(average_precision_score(error, values, sample_weight=weight)),
        "wrong_flag_rate_at_matched_correct_flag_rate": {
            str(budget): tpr_at_fpr(error, values, weight, budget) for budget in BUDGETS
        },
    } for model, values in scores.items()}


def grouped_experiment(dev, test, features_dev, features_test, switches, args, output):
    groups = np.array([row["group_id"] for row in dev])
    test_groups = {row["group_id"] for row in test}
    unique, inverse = np.unique(groups, return_inverse=True)
    if set(unique) & test_groups:
        raise ValueError("Development and test image groups overlap")
    wrong, weight = labels_weights(dev)
    group_wrong = np.bincount(inverse, weights=wrong) > 0
    group_fit, group_cal = train_test_split(np.arange(len(unique)), test_size=0.5, random_state=args.seed,
                                           stratify=group_wrong)
    fitting, calibration = np.isin(inverse, group_fit), np.isin(inverse, group_cal)
    cal_rows = [row for row, keep in zip(dev, calibration, strict=True) if keep]
    cal_wrong, cal_weight = labels_weights(cal_rows)
    test_wrong, test_weight = labels_weights(test)
    methods = ("probability_margin", "entropy")
    oof = {name: confidence_scores(dev)[name] for name in methods}
    cal_scores = {name: values[calibration] for name, values in oof.items()}
    test_scores = {name: confidence_scores(test)[name] for name in methods}
    folds = list(StratifiedKFold(5, shuffle=True, random_state=args.seed).split(unique, group_wrong))
    histories = {}
    for name in MODELS:
        oof[name] = np.empty(len(dev))
        for fold, (_, held_groups) in enumerate(folds):
            held = np.isin(inverse, held_groups)
            model = fit(features_dev[~held], wrong[~held], weight[~held], name, args.seed + fold, args.epochs)
            oof[name][held] = score(model, features_dev[held])
        model = fit(features_dev[fitting], wrong[fitting], weight[fitting], name, args.seed, args.epochs)
        cal_scores[name] = score(model, features_dev[calibration])
        path = output / f"{name}.pt"
        torch.save(model, path)
        restored = torch.load(path, map_location="cpu", weights_only=True)
        test_scores[name] = score(restored, features_test)
        if not np.array_equal(test_scores[name], score(model, features_test)):
            raise RuntimeError("Saved gate did not reproduce its scores")
        histories[name] = model["history"]

    points, matched, decisions = {}, {}, {}
    for budget in BUDGETS:
        frozen = {}
        flags = {}
        for name, values in test_scores.items():
            threshold, actual = threshold_at(cal_wrong, cal_scores[name], cal_weight, budget)
            flags[name] = values >= threshold if threshold is not None else np.zeros(len(test), dtype=bool)
            frozen[name] = {"threshold": threshold, "calibration_correct_flag_rate": actual,
                            **metrics(test_wrong, flags[name], test_weight, values)}
        points[str(budget)] = frozen
        decisions[str(budget)] = flags
        matched[str(budget)] = {
            baseline: matched_comparisons([test], [test_scores], baseline, [budget],
                                          ("js_rank_retention",), args.bootstrap)["comparisons"]["js_rank_retention"]
            for baseline in (*methods, "js_only")
        }

    with (output / "test_predictions.jsonl").open("x") as stream:
        for i, row in enumerate(test):
            stream.write(json.dumps({
                "query_id": row["query_id"], "group_id": row["group_id"],
                "fused_top5": row["fused_top5"], "reference_category": row["reference_category"],
                "top1_switched_by_view": dict(zip(VIEWS, switches[i].tolist(), strict=True)),
                "error_scores": {name: float(values[i]) for name, values in test_scores.items()},
                "flagged_by_budget": {budget: {name: bool(values[i]) for name, values in flags.items()}
                                      for budget, flags in decisions.items()},
            }, allow_nan=False) + "\n")
    return {
        "views": VIEWS, "feature_names": FIELDS, "epochs": args.epochs,
        "fit_groups": unique[group_fit].tolist(), "calibration_groups": unique[group_cal].tolist(),
        "fit_queries": int(fitting.sum()), "calibration_queries": int(calibration.sum()),
        "test_queries": len(test), "test_image_groups": len(test_groups),
        "fit_loss_history": histories,
        "grouped_dev_cv": grouped_summary(wrong, weight, oof),
        "test_score_discrimination": grouped_summary(test_wrong, test_weight, test_scores),
        "frozen_dev_cutoffs": points,
        "matched_test_roc_gain_from_full_probe_gate": matched,
        "observed_switch_indicator": metrics(test_wrong, switches.any(axis=1), test_weight),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1 or args.bootstrap < 2:
        parser.error("Use a new output directory, positive epochs and at least two bootstrap draws")
    config = args.study / "contract.yaml"
    contract = load_eval_contract(config)
    cache = args.study / "evaluation/reliability_diagnostic"
    provenance = json.loads((cache / "provenance.json").read_text())
    manifests = contract["study"]["manifests_sha256"]
    if (provenance["contract_sha256"] != content_hash(config)
            or provenance["artifacts"] != frozen_artifacts(contract) or provenance["manifests"] != manifests):
        raise ValueError("Cached probes belong to a different retrieval run")
    train_path = Path(contract["paths"]["train_split_csv"])
    if content_hash(train_path) != manifests["train"]:
        raise ValueError("The retrieval training manifest changed")
    with train_path.open(newline="") as stream:
        trained = {r["group_id"] for r in csv.DictReader(stream)}
    dev, x, _, dev_hash = load_split(cache, contract["paths"], manifests, "dev")
    test, xt, switches, test_hash = load_split(cache, contract["paths"], manifests, "test")
    if trained & {r["group_id"] for r in dev + test}:
        raise ValueError("Probe evaluation overlaps retriever fitting groups")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=args.output.parent) as tmp, threadpool_limits(limits=1):
        dst = Path(tmp) / "report"
        dst.mkdir()
        result = grouped_experiment(dev, test, x, xt, switches, args, dst)
        dump_json(dst / "summary.json", {
            "scope": "Exploratory balanced seed-42 pilot. Gate trained on development groups of a frozen "
                     "retriever. Test split previously inspected. Full balanced retrieval cross-fitting pending.",
            "retrieval_provenance": provenance, "probe_prediction_hashes": {"dev": dev_hash, "test": test_hash},
            **result,
        })
        dst.rename(args.output)
    print(f"Saved small neural gate pilot to {args.output}", flush=True)


if __name__ == "__main__":
    main()
