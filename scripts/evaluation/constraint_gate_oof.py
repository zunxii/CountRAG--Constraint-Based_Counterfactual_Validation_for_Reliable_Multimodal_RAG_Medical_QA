"""Fit the balanced out-of-fold gate and isolate the effect of rival features."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from configs.eval_contract import load_eval_contract
from core.kb.image_loader import content_hash
from scripts.evaluation.constraint_gate_pilot import (
    BUDGETS, FIELDS, VIEWS, features, fit, grouped_summary, load_split, score, verified_probe_rows,
)
from scripts.evaluation.current_model import dump_json
from scripts.evaluation.paper_flagging import confidence_scores, labels_weights, metrics
from scripts.evaluation.paper_probe_gate import frozen_artifacts, matched_comparisons, threshold_at, tpr_at_fpr
from scripts.evaluation.paper_report import read_jsonl
from scripts.utils.study_data import FIELDS as MANIFEST_FIELDS


EPOCHS = (20, 40, 60, 80)
BASELINE = "probability_margin"
PILOT = "dev_trained_nn"
OOF = "oof_nn"
RIVALS = "oof_nn_with_rivals"


def manifest_rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def manifest_counter(rows):
    return Counter(tuple(row[field] for field in MANIFEST_FIELDS) for row in rows)


def load_oof(root, config, source_train):
    complete = json.loads((root / "complete.json").read_text())
    if (complete["contract_sha256"] != content_hash(config)
            or not complete["group_stratified"] or not complete["candidate_probes"]):
        raise ValueError("Expected candidate-probe cross-fitting from the balanced contract")
    saved = complete["predictions_sha256"]
    if len(saved) != 5:
        raise ValueError("All five candidate-probe folds are required")
    expected = manifest_counter(source_train)
    recovered = Counter()
    groups, result = set(), []
    for fold in range(5):
        directory = root / f"fold-{fold}"
        file = directory / "evaluation/constraint_probes/predictions.jsonl"
        if content_hash(file) != saved[str(file.relative_to(root))]:
            raise ValueError(f"Probe records changed in fold {fold}")
        fold_path = directory / "contract.yaml"
        contract = load_eval_contract(fold_path)
        held = Path(contract["paths"]["eval_split_csv"])
        summary = json.loads(file.with_name("summary.json").read_text())
        fold_manifests = contract["study"]["manifests_sha256"]
        if (summary["contract_sha256"] != content_hash(fold_path)
                or summary["heldout_manifest_sha256"] != fold_manifests["test"]
                or summary["artifact_sha256"] != frozen_artifacts(contract)):
            raise ValueError(f"Probe provenance changed in fold {fold}")
        partitions = {}
        for name, key in (("train", "train_split_csv"), ("dev", "dev_split_csv"), ("test", "eval_split_csv")):
            path = contract["paths"][key]
            if content_hash(path) != fold_manifests[name]:
                raise ValueError(f"Manifest changed in fold {fold}")
            partitions[name] = manifest_rows(path)
        if manifest_counter(partitions["train"] + partitions["dev"] + partitions["test"]) != expected:
            raise ValueError(f"Fold {fold} uses different data")
        fold_groups = {name: {row["group_id"] for row in rows} for name, rows in partitions.items()}
        if (fold_groups["train"] & fold_groups["dev"]
                or fold_groups["test"] & (groups | fold_groups["train"] | fold_groups["dev"])):
            raise ValueError(f"Image groups overlap in fold {fold}")
        rows = verified_probe_rows(file, held)
        if summary["queries"] != len(rows) or summary["image_groups"] != len(fold_groups["test"]):
            raise ValueError(f"Fold {fold} has incomplete probe records")
        recovered.update(manifest_counter(partitions["test"]))
        groups.update(fold_groups["test"])
        result.extend(rows)
    if recovered != expected:
        raise ValueError("Expected one out-of-fold record for every training query")
    return result, complete


def add_rival_features(rows, matrix):
    changes = []
    for row in rows:
        winner, *rivals = row["fused_top5"]
        scores = row["scores"]
        original = scores["fused"]
        changes.append([
            [(scores[view][rival] - scores[view][winner]) - (original[rival] - original[winner])
             for rival in rivals]
            for view in VIEWS
        ])
    values = np.concatenate((matrix, np.asarray(changes, dtype=np.float32)), axis=-1)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite rival scores")
    return values


def save_gates(output, xs, ds, ts, train_error, train_weight, dev, test, select, cal, old_bundle, seed):
    selected = [row for row, use in zip(dev, select, strict=True) if use]
    y, w = labels_weights(selected)
    methods = (BASELINE, "entropy")
    dev_conf, test_conf = confidence_scores(dev), confidence_scores(test)
    dev_scores = {name: dev_conf[name] for name in methods}
    test_scores = {name: test_conf[name] for name in methods}
    dev_scores[PILOT] = score(old_bundle, ds[OOF])
    test_scores[PILOT] = score(old_bundle, ts[OOF])
    history = {}
    for name in (OOF, RIVALS):
        bundle = fit(xs[name], train_error, train_weight, name, seed, EPOCHS[-1], capture_epochs=EPOCHS)
        snapshots = bundle.pop("snapshots")
        selection_scores = {
            epoch: score({**bundle, "state_dict": parameters}, ds[name][select])
            for epoch, parameters in snapshots.items()
        }
        stats = {epoch: {"wrong_flag_rate_at_20_percent": tpr_at_fpr(y, values, w, BUDGETS[0]),
                         "average_precision": float(average_precision_score(y, values, sample_weight=w))}
                 for epoch, values in selection_scores.items()}
        best = max(stats, key=lambda e: (stats[e]["wrong_flag_rate_at_20_percent"],
                                         stats[e]["average_precision"], -e))
        history[name] = {"fixed_epochs": EPOCHS[-1], "selected_epoch": best, "validation": stats,
                         "loss": bundle["history"]}
        for variant, epoch in ((name, EPOCHS[-1]), (f"{name}_dev_selected", best)):
            checkpoint = {**bundle, "state_dict": snapshots[epoch], "epochs": epoch,
                          "history": bundle["history"][:epoch]}
            path = output / f"{variant}.pt"
            torch.save(checkpoint, path)
            dev_scores[variant] = score(checkpoint, ds[name])
            test_scores[variant] = score(torch.load(path, weights_only=True, map_location="cpu"), ts[name])
    return ({name: values[select] for name, values in dev_scores.items()},
            {name: values[cal] for name, values in dev_scores.items()}, test_scores, history)


def measure(test, dev, selected, calibration, cal_scores, test_scores, select_scores, repeats, output):
    fit_dev = [row for row, use in zip(dev, selected, strict=True) if use]
    cal_rows = [row for row, use in zip(dev, calibration, strict=True) if use]
    y, w = labels_weights(cal_rows)
    error, weight = labels_weights(test)
    comparisons = {
        BASELINE: (PILOT, OOF, RIVALS, f"{OOF}_dev_selected", f"{RIVALS}_dev_selected"),
        PILOT: (OOF,),
        OOF: (RIVALS,),
        f"{OOF}_dev_selected": (f"{RIVALS}_dev_selected",),
    }
    points, matched, flags_by_budget = {}, {}, {}
    for budget in BUDGETS:
        points[str(budget)] = {}
        flags_by_budget[str(budget)] = {}
        for name, values in test_scores.items():
            cutoff, actual = threshold_at(y, cal_scores[name], w, budget)
            flags = values >= cutoff if cutoff is not None else np.zeros(len(test), dtype=bool)
            points[str(budget)][name] = {"cutoff": cutoff, "calibration_correct_flag_rate": actual,
                                         **metrics(error, flags, weight, values)}
            flags_by_budget[str(budget)][name] = flags
        matched[str(budget)] = {
            reference: matched_comparisons([test], [test_scores], reference, [budget], methods, repeats)
            for reference, methods in comparisons.items()
        }
    with (output / "test_predictions.jsonl").open("x") as stream:
        for i, row in enumerate(test):
            stream.write(json.dumps({
                "query_id": row["query_id"], "group_id": row["group_id"], "fused_top5": row["fused_top5"],
                "reference_category": row["reference_category"],
                "error_scores": {name: float(values[i]) for name, values in test_scores.items()},
                "flags": {budget: {name: bool(values[i]) for name, values in masks.items()}
                          for budget, masks in flags_by_budget.items()},
            }, allow_nan=False) + "\n")
    select_y, select_w = labels_weights(fit_dev)
    return {
        "selection_metrics": grouped_summary(select_y, select_w, select_scores),
        "test_discrimination": grouped_summary(error, weight, test_scores),
        "frozen_cutoffs": points, "matched_test_comparisons": matched,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--crossfit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.output.exists() or args.bootstrap < 2:
        parser.error("Use a new output directory and at least two bootstrap draws")
    cfg_path = args.study / "contract.yaml"
    contract = load_eval_contract(cfg_path)
    paths, manifests = contract["paths"], contract["study"]["manifests_sha256"]
    cache = args.study / "evaluation/reliability_diagnostic"
    pilot = args.study / "evaluation/constraint_gate_pilot"
    prior = json.loads((pilot / "summary.json").read_text())
    provenance = json.loads((cache / "provenance.json").read_text())
    if (provenance != prior["retrieval_provenance"] or provenance["contract_sha256"] != content_hash(cfg_path)
            or provenance["artifacts"] != frozen_artifacts(contract) or provenance["manifests"] != manifests):
        raise ValueError("Expected the same frozen retrieval model used in the pilot")
    if content_hash(paths["train_split_csv"]) != manifests["train"]:
        raise ValueError("The balanced training manifest changed")
    train, crossfit = load_oof(args.crossfit, cfg_path, manifest_rows(paths["train_split_csv"]))
    dev, ds, _, dev_hash = load_split(cache, paths, manifests, "dev")
    test, ts, _, test_hash = load_split(cache, paths, manifests, "test")
    if prior["probe_prediction_hashes"] != {"dev": dev_hash, "test": test_hash}:
        raise ValueError("Expected the pilot dev and test predictions")
    train_groups, dev_groups, test_groups = ({row["group_id"] for row in rows} for rows in (train, dev, test))
    if train_groups & (dev_groups | test_groups) or dev_groups & test_groups:
        raise ValueError("Train, development or test image groups overlap")
    selection, calibration = set(prior["fit_groups"]), set(prior["calibration_groups"])
    if selection & calibration or selection | calibration != dev_groups:
        raise ValueError("Expected disjoint pilot groups for selection and calibration")
    selected = np.array([r["group_id"] in selection for r in dev])
    cal = np.array([r["group_id"] in calibration for r in dev])
    x = np.asarray([features(row)[0] for row in train], dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Invalid out-of-fold features")
    error, weight = labels_weights(train)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=args.output.parent) as tmp, threadpool_limits(limits=1):
        dst = Path(tmp) / "report"
        dst.mkdir()
        bundle = torch.load(pilot / "js_rank_retention.pt", weights_only=True, map_location="cpu")
        inputs = [{OOF: values, RIVALS: add_rival_features(rows, values)}
                  for rows, values in ((train, x), (dev, ds), (test, ts))]
        ss, cs, scores, history = save_gates(dst, *inputs, error, weight, dev, test, selected, cal,
                                             bundle, contract["environment"]["seed"])
        old_scores = [row["error_scores"]["js_rank_retention"] for row in read_jsonl(pilot / "test_predictions.jsonl")]
        if not np.allclose(scores[PILOT], old_scores, rtol=0, atol=1e-6):
            raise ValueError("Could not reproduce the pilot score")
        results = measure(test, dev, selected, cal, cs, scores, ss, args.bootstrap, dst)
        dump_json(dst / "summary.json", {
            "scope": "Balanced seed 42. Previously inspected test. Original final retrieval frozen.",
            "retrieval_provenance": provenance, "crossfit_provenance": crossfit,
            "query_counts": {"fit": len(train), "dev": len(dev), "test": len(test)},
            "image_groups": {"fit": len(train_groups), "selection": len(selection),
                             "calibration": len(calibration), "test": len(test_groups)},
            "original_fields": FIELDS, "rival_fields": [f"relative_cosine_gap_change_rank_{i}" for i in range(2, 6)],
            "views": VIEWS, "history": history, **results,
        })
        dst.rename(args.output)
    print(f"Saved out-of-fold gate comparison to {args.output}", flush=True)


if __name__ == "__main__":
    main()
