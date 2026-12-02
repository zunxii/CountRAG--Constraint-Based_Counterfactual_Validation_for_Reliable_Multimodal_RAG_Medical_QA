"""Train and evaluate the original fused Top-1 error detector."""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from core.kb.image_loader import content_hash
from core.reasoning.counterfactuals.reliability import gate_logits, sigmoid
from scripts.evaluation.paper_probes import GATE_PROBES, SAVED_PROBES
from scripts.training.train_reliability import partition_development, read_rows, weights


def saved_record(row):
    features = row["reliability_features"]
    return {
        "group_id": row["evaluation_group"], "reference_category": row["reference_category"],
        "fused_top_prediction": row["predictions"]["adaptive_fusion"],
        "confidence": features["confidence"],
        "probe_features": {key: [features["tokens"][saved][i] for i in (0, 1, 3, 4)]
                           for key, saved in zip(GATE_PROBES, SAVED_PROBES, strict=True)},
    }


def feature_matrix(rows, probes):
    return np.asarray([row["confidence"] + ([value for name in GATE_PROBES
                       for value in row["probe_features"][name]] if probes else []) for row in rows])


def labels_weights(rows):
    return (np.asarray([row["fused_top_prediction"] != row["reference_category"] for row in rows]),
            weights([row["group_id"] for row in rows]))


def choose_threshold(error, scores, sample_weight):
    fp, tp, thresholds = roc_curve(error, scores, sample_weight=sample_weight, drop_intermediate=False)
    index = max(range(len(tp)), key=lambda i: (round(tp[i] - fp[i], 12), tp[i], thresholds[i]))
    return float(thresholds[index]) if np.isfinite(thresholds[index]) else None


@threadpool_limits.wrap(limits=2, user_api="blas")
def fit_detector(train, selection, calibration, probes, seed):
    x, dev, cal = [feature_matrix(rows, probes) for rows in (train, selection, calibration)]
    error, weight = labels_weights(train)
    dev_error, dev_weight = labels_weights(selection)
    mean = np.average(x, weights=weight, axis=0)
    std = np.sqrt(np.average((x - mean) ** 2, weights=weight, axis=0))
    std[std < 1e-8] = 1
    candidates = []
    for alpha in (0.01, 0.1, 1.0, 10.0):
        estimator = MLPClassifier(hidden_layer_sizes=(32, 16), solver="lbfgs", alpha=alpha,
                                  max_iter=2000, max_fun=40000, random_state=seed)
        estimator.fit((x - mean) / std, error, sample_weight=weight / weight.mean())
        candidates.append({
            "mean": mean.tolist(), "scale": std.tolist(),
            "weights": [a.tolist() for a in estimator.coefs_],
            "intercepts": [a.tolist() for a in estimator.intercepts_],
            "alpha": alpha, "with_probes": probes, "iterations": estimator.n_iter_,
        })
    model = max(candidates, key=lambda m: (
        average_precision_score(dev_error, gate_logits(m, dev), sample_weight=dev_weight), m["alpha"],
    ))
    cal_error, cal_weight = labels_weights(calibration)
    logits = gate_logits(model, cal)
    calibrator = LogisticRegression().fit(logits[:, None], cal_error, sample_weight=cal_weight / cal_weight.mean())
    slope = max(0., calibrator.coef_[0, 0])
    intercept = float(calibrator.intercept_[0])
    if slope == 0:
        p = np.average(cal_error, weights=cal_weight)
        intercept = float(np.log(p / (1 - p)))
    probabilities = sigmoid(logits * slope + intercept)
    model.update(calibration_slope=float(slope), calibration_intercept=intercept,
                 threshold=choose_threshold(cal_error, probabilities, cal_weight))
    return model


def confidence_scores(rows):
    confidence = np.asarray([row["confidence"] for row in rows])
    return {"maximum_probability": -confidence[:, 0], "probability_margin": -confidence[:, 1],
            "entropy": confidence[:, 2]}


def load_flagging_inputs(root, contract_hash, artifacts):
    crossfit = root / "crossfit"
    proof = json.loads((crossfit / "complete.json").read_text())
    paths = sorted(crossfit.glob("fold-*/evaluation/test/predictions.jsonl"))
    if (len(paths) != 5 or proof["contract_sha256"] != contract_hash or proof["predictions_sha256"]
            != {str(path.relative_to(crossfit)): content_hash(path) for path in paths}):
        raise ValueError("Crossfit inputs are incomplete or changed")
    captured = set()
    all_training = []
    for path in paths:
        rows = read_rows([path])
        groups = {row["evaluation_group"] for row in rows}
        if captured & groups:
            raise ValueError("Crossfit evaluation groups overlap")
        captured |= groups
        all_training.extend(rows)
    dev_path = root / "evaluation/gate_dev_input"
    summary = json.loads((dev_path / "summary.json").read_text())
    if (summary["contract"]["sha256"] != contract_hash or summary["artifact_sha256"] != artifacts
            or summary["smoke_test"] or summary["evaluated_split"] != "dev"):
        raise ValueError("Development inputs use different artifacts")
    dev = read_rows([dev_path / "predictions.jsonl"])
    if captured & {row["evaluation_group"] for row in dev}:
        raise ValueError("Gate development overlaps crossfit groups")
    return all_training, dev, proof["predictions_sha256"]


def fit_bundle(root, contract, contract_hash, artifacts):
    all_training, dev, fold_hashes = load_flagging_inputs(root, contract_hash, artifacts)
    train = [saved_record(row) for row in all_training]
    seed = contract["environment"]["seed"]
    selection, calibration = [[saved_record(row) for row in part] for part in
                              partition_development(dev, contract["study"].get("split_seed", seed))]
    error, sample_weight = labels_weights(calibration)
    return {
        "contract_sha256": contract_hash, "artifacts": artifacts, "crossfit": fold_hashes,
        "selection_groups": sorted({row["group_id"] for row in selection}),
        "calibration_groups": sorted({row["group_id"] for row in calibration}),
        "probe_order": list(GATE_PROBES),
        "models": {name: fit_detector(train, selection, calibration, probing, seed)
                   for name, probing in (("confidence_mlp", False), ("probe_mlp", True))},
        "confidence_thresholds": {name: choose_threshold(error, values, sample_weight)
                                  for name, values in confidence_scores(calibration).items()},
    }


def flagging_arrays(rows, bundle):
    scores = confidence_scores(rows)
    thresholds = bundle["confidence_thresholds"].copy()
    for name, model in bundle["models"].items():
        logits = gate_logits(model, feature_matrix(rows, model["with_probes"]))
        scores[name] = sigmoid(logits * model["calibration_slope"] + model["calibration_intercept"])
        thresholds[name] = model["threshold"]
    flags = {name: values >= thresholds[name] if thresholds[name] is not None else np.zeros(len(rows), dtype=bool)
             for name, values in scores.items()}
    flags["plain_fused"] = np.zeros(len(rows), dtype=bool)
    return scores, flags


def metrics(error, flagged, sample_weight, scores=None):
    wrong_flagged = error & flagged
    wrong_passed = error & ~flagged
    right_flagged = ~error & flagged
    right_passed = ~error & ~flagged
    report = {name: int(mask.sum()) for name, mask in (
        ("wrong_flagged", wrong_flagged), ("wrong_passed", wrong_passed),
        ("correct_flagged", right_flagged), ("correct_passed", right_passed),
    )}
    report.update(
        flagged_fraction=float(np.average(flagged, weights=sample_weight)),
        wrong_flag_rate=float(np.average(flagged[error], weights=sample_weight[error])) if error.any() else None,
        correct_flag_rate=float(np.average(flagged[~error], weights=sample_weight[~error])) if (~error).any() else None,
        error_among_flags=float(np.average(error[flagged], weights=sample_weight[flagged])) if flagged.any() else None,
        error_among_passes=float(np.average(error[~flagged], weights=sample_weight[~flagged])) if (~flagged).any() else None,
    )
    if scores is not None and np.unique(error).size == 2:
        report["error_detection_auroc"] = float(roc_auc_score(error, scores, sample_weight=sample_weight))
        report["error_detection_average_precision"] = float(average_precision_score(error, scores, sample_weight=sample_weight))
    return report


def add_decisions(rows, bundle):
    scores, flags = flagging_arrays(rows, bundle)
    for index, row in enumerate(rows):
        row["flagging"] = {name: {"flagged": bool(values[index]),
                                  "error_score": float(scores[name][index]) if name in scores else None}
                           for name, values in flags.items()}
    error, sample_weight = labels_weights(rows)
    return {name: metrics(error, mask, sample_weight, scores.get(name)) for name, mask in flags.items()}
