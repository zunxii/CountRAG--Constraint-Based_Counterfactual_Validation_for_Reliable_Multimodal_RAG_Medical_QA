"""Fit and calibrate selective prediction models from grouped retrieval outputs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
import os

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier

from core.kb.image_loader import content_hash
from core.reasoning.counterfactuals.reliability import PROBES, SCHEMA, feature_vector, gate_logits, sigmoid


from threadpoolctl import threadpool_limits

FEATURE_SETS = ("confidence", "static", "probes", "full")
COVERAGE = 0.7


def read_rows(paths):
    rows = [json.loads(line) for path in paths for line in path.read_text().splitlines() if line.strip()]
    if not rows or any("evaluation_group" not in row or "reliability_features" not in row for row in rows):
        raise ValueError("Grouped reliability prediction records are required")
    if any(row["exact_image_in_training_manifest"] for row in rows):
        raise ValueError("Reliability predictions overlap retriever training")
    return rows


def groups(rows):
    return np.array([row["evaluation_group"] for row in rows])


def weights(group_ids):
    counts = Counter(group_ids)
    return np.array([1 / counts[group] for group in group_ids])


def errors(rows):
    return np.array([row["predictions"]["adaptive_fusion"] != row["reference_category"] for row in rows], dtype=int)


def risk_at_coverage(error, score, weight, coverage=COVERAGE):
    order = np.argsort(score, kind="stable")
    score, error, weight = score[order], error[order], weight[order]
    starts = np.r_[0, np.flatnonzero(np.diff(score)) + 1]
    mass = np.add.reduceat(weight, starts)
    losses = np.add.reduceat(weight * error, starts)
    end = np.cumsum(mass)
    target = coverage * end[-1]
    retained = np.clip(target - (end - mass), 0.0, mass)
    return float(np.dot(retained, losses / mass) / target)


def raw_scores(rows):
    return np.array([list(row["category_scores"]["adaptive_fusion"].values()) for row in rows])


def fit_temperature(rows):
    weight = weights(groups(rows))
    cases = []
    for row, sample_weight in zip(rows, weight, strict=True):
        values = row["category_scores"]["adaptive_fusion"]
        if row["reference_category"] in values:
            cases.append((list(values.values()), values[row["reference_category"]], sample_weight))
    if not cases:
        return 1.0
    logits, correct, weight = [np.asarray(value) for value in zip(*cases, strict=True)]
    result = minimize_scalar(
        lambda log_temp: np.average(logsumexp(logits / np.exp(log_temp), axis=1) - correct / np.exp(log_temp),
                                    weights=weight),
        bounds=(-5, 5), method="bounded",
    )
    return float(np.exp(result.x))


def model_vectors(rows, feature_set, excluded_probes=()):
    return np.stack([
        feature_vector(
            {**row["reliability_features"], "tokens": {
                key: value for key, value in row["reliability_features"]["tokens"].items()
                if key not in excluded_probes
            }},
            feature_set,
        )
        for row in rows
    ])


def method_scores(rows, bundle):
    scores = {
        "negative_max_probability": -np.array([row["reliability_features"]["confidence"][0] for row in rows]),
        "negative_margin": -np.array([row["reliability_features"]["confidence"][1] for row in rows]),
        "entropy": np.array([row["reliability_features"]["confidence"][2] for row in rows]),
        "rule_gate": np.array([row["decision"]["status"] != "accept" for row in rows], dtype=float),
    }
    views = {"image_blur", "image_compression", "text_truncation"}
    if all(views <= row["reliability_features"]["tokens"].keys() for row in rows):
        adjusted = [
            row["reliability_features"]["confidence"][0]
            + sum(row["reliability_features"]["tokens"][name][1] for name in sorted(views)) / (1 + len(views))
            for row in rows
        ]
        scores["view_average_confidence"] = -np.array(adjusted)
    if "temperature" in bundle:
        logits = raw_scores(rows)
        scale = bundle["temperature"]
        scores["temperature_scaled_max_probability"] = -np.exp(
            logits.max(axis=1) / scale - logsumexp(logits / scale, axis=1)
        )
        scores["energy"] = -scale * logsumexp(logits / scale, axis=1)
    for name, model in bundle["models"].items():
        matrix = model_vectors(rows, model["feature_set"], model.get("excluded_probes", ()))
        logits = gate_logits(model, matrix)
        scores[name] = sigmoid(logits * model["calibration_slope"] + model["calibration_intercept"])
    return scores


def evaluate(rows, bundle, seed, repeats=2000):
    group_ids = groups(rows)
    weight = weights(group_ids)
    error = errors(rows)
    scores = method_scores(rows, bundle)
    results = {}
    for name, model in bundle["models"].items():
        probability = scores[name]
        accepted = (probability <= model["threshold"]) & np.array(
            [row.get("has_both_modalities", True) for row in rows],
        )
        mass = weight[accepted].sum()
        results[name] = {
            "coverage": float(mass / weight.sum()),
            "accepted_error": float(np.average(error[accepted], weights=weight[accepted])) if mass else None,
            "wrong_accepted": int(np.sum(accepted & (error == 1))),
            "correct_rejected": int(np.sum(~accepted & (error == 0))),
            "brier": float(brier_score_loss(error, probability, sample_weight=weight)),
        }
    selected_model = bundle["models"][bundle["selected_model"]]
    if selected_model["feature_set"] in {"full", "probes"}:
        ordered = np.argsort(scores["negative_max_probability"])
        rng = np.random.default_rng(seed)
        donors = np.arange(len(rows))
        for band in np.array_split(ordered, min(10, len(rows))):
            donors[band] = rng.permutation(band)
        shuffled = [
            {**row, "reliability_features": {**row["reliability_features"],
             "tokens": rows[index]["reliability_features"]["tokens"]}}
            for row, index in zip(rows, donors, strict=True)
        ]
        vector = model_vectors(shuffled, selected_model["feature_set"], selected_model.get("excluded_probes", ()))
        logits = gate_logits(selected_model, vector)
        scores["shuffled_probe_control"] = sigmoid(logits * selected_model["calibration_slope"]
                                                  + selected_model["calibration_intercept"])
    for name, score in scores.items():
        coverage_grid = np.linspace(0.05, 1.0, 20)
        curve = np.array([risk_at_coverage(error, score, weight, c) for c in coverage_grid])
        results.setdefault(name, {}).update(
            risk_at_70=risk_at_coverage(error, score, weight),
            risk_at_90=risk_at_coverage(error, score, weight, 0.9),
            error_average_precision=float(average_precision_score(error, score, sample_weight=weight)) if error.any() else None,
            error_auroc=float(roc_auc_score(error, score, sample_weight=weight)) if len(set(error)) > 1 else None,
            risk_coverage_curve=[{"coverage": float(c), "risk": float(r)}
                                 for c, r in zip(coverage_grid, curve, strict=True)],
            grid_area_under_risk_coverage=float(curve.mean()),
            grid_coverage_at_5_percent_risk=max((float(c) for c, r in zip(coverage_grid, curve, strict=True)
                                                 if r <= 0.05), default=0.0),
        )
    selected = bundle["selected_model"]
    comparator = bundle["selected_comparator"]
    if comparator == "view_average_confidence" and comparator not in scores:
        # Some stress modes lack the physical view inputs. Preserve an explicit missing comparator.
        comparator = None
    intervals = {}
    indices = [np.flatnonzero(group_ids == group) for group in np.unique(group_ids)]
    if len(indices) > 1 and repeats:
        rng = np.random.default_rng(seed)
        others = (comparator, bundle.get("probe_free_ablation", "mlp_static"))
        deltas = {name: [] for name in others if name in scores}
        for _ in range(repeats):
            draw = np.concatenate([indices[i] for i in rng.integers(len(indices), size=len(indices))])
            selected_risk = risk_at_coverage(error[draw], scores[selected][draw], weight[draw])
            for name, values in deltas.items():
                values.append(selected_risk - risk_at_coverage(error[draw], scores[name][draw], weight[draw]))
        intervals = {name: np.quantile(values, [0.025, 0.975]).tolist() for name, values in deltas.items()}
    return {
        "queries": len(rows), "groups": len(indices), "methods": results,
        "selected_model": selected, "selected_comparator": comparator,
        "paired_risk_delta_at_70_ci95": intervals,
    }


@threadpool_limits.wrap(limits=2, user_api="blas")
def fit_model(train, selection, calibration, feature_set, family, seed, excluded_probes=(), *, device="cpu"):
    x, valid, calibrate = [
        model_vectors(rows, feature_set, excluded_probes)
        for rows in (train, selection, calibration)
    ]
    y = errors(train)
    weight = weights(groups(train))
    mean = np.average(x, axis=0, weights=weight)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weight))
    scale[scale < 1e-8] = 1.0
    train_weight = weight / weight.mean()

    transition_targets = None
    if family == "attention":
        transition_targets = np.full((len(train), len(PROBES)), -1)
        for column, probe in enumerate(PROBES):
            if probe.startswith("noise_"):
                variant = "gaussian_" + probe.removeprefix("noise_")
                for index, row in enumerate(train):
                    result = row["perturbations"].get(variant)
                    if result is not None:
                        transition_targets[index, column] = 2 * y[index] + (result["top_category"] != row["reference_category"])
        if (transition_targets < 0).all():
            transition_targets = None

    def fit(penalty):
        if family in {"attention", "attention_no_aux", "mean_pool"}:
            from scripts.training.probe_attention import fit_attention
            return fit_attention(x, y, train_weight, mean, scale, family, penalty, seed, transition_targets, device=device)
        estimator = (
            LogisticRegression(C=penalty, max_iter=2000, random_state=seed)
            if family == "logistic"
            else MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", solver="lbfgs",
                               alpha=1 / penalty, max_iter=1000, max_fun=20000, random_state=seed)
        )
        estimator.fit((x - mean) / scale, y, sample_weight=train_weight)
        if family == "logistic":
            layers, intercepts = [estimator.coef_.T], [estimator.intercept_]
        else:
            layers, intercepts = estimator.coefs_, estimator.intercepts_
        return {
            "feature_set": feature_set, "family": family, "regularization": penalty,
            "mean": mean.tolist(), "scale": scale.tolist(),
            "weights": [layer.tolist() for layer in layers],
            "intercepts": [bias.tolist() for bias in intercepts],
        }

    selection_error, selection_weights = errors(selection), weights(groups(selection))
    model = min(
        (fit(penalty) for penalty in (0.01, 0.1, 1.0, 10.0)),
        key=lambda candidate: risk_at_coverage(selection_error, gate_logits(candidate, valid), selection_weights),
    )
    model["excluded_probes"] = list(excluded_probes)
    model["selection_risk_at_70"] = risk_at_coverage(selection_error, gate_logits(model, valid), selection_weights)
    logits = gate_logits(model, calibrate)
    cal_weights = weights(groups(calibration))
    calibrator = LogisticRegression(C=1.0, max_iter=1000)
    calibrator.fit(logits[:, None], errors(calibration), sample_weight=cal_weights / cal_weights.mean())
    slope = max(0.0, float(calibrator.coef_[0, 0]))
    if slope > 0:
        intercept = float(calibrator.intercept_[0])
    else:
        prevalence = np.average(errors(calibration), weights=cal_weights)
        intercept = float(np.log(prevalence / (1 - prevalence)))
    probabilities = sigmoid(logits * slope + intercept)
    order = np.argsort(probabilities)
    cutoff = np.searchsorted(np.cumsum(cal_weights[order]), COVERAGE * cal_weights.sum())
    model.update(calibration_slope=slope, calibration_intercept=intercept,
                 threshold=float(probabilities[order[cutoff]]))
    return model


def partition_development(dev, seed):
    ids = groups(dev)
    for select, calibrate in GroupShuffleSplit(32, test_size=0.5, random_state=seed).split(dev, groups=ids):
        parts = [[dev[index] for index in indices] for indices in (select, calibrate)]
        if all(len(set(errors(part))) == 2 for part in parts):
            return parts
    raise ValueError("Development needs separate selection and calibration groups containing both outcomes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crossfit", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", help="Device for PyTorch attention fits")
    args = parser.parse_args()

    import torch
    import yaml
    torch.set_num_threads(4)
    contract = yaml.safe_load(args.contract.read_text())
    fold_paths = sorted(args.crossfit.glob("fold-*/evaluation/test/predictions.jsonl"))
    expected = json.loads((args.crossfit / "complete.json").read_text())
    study_hash = content_hash(args.contract)
    if (len(fold_paths) != 5 or expected["contract_sha256"] != study_hash
            or expected["predictions_sha256"] != {str(p.relative_to(args.crossfit)): content_hash(p) for p in fold_paths}):
        raise ValueError("Cross-fit result is incomplete or belongs to a different study")

    train = read_rows(fold_paths)
    dev = read_rows([args.development / "predictions.jsonl"])
    if not set(groups(train)).isdisjoint(groups(dev)) or len(set(errors(train))) < 2:
        raise ValueError("Gate training needs both outcomes and groups disjoint from development")
    selection, calibration = partition_development(dev, contract.get("study", {}).get("split_seed", args.seed))
    retrieval_calibration = json.loads((args.development / "calibration.json").read_text())
    dev_summary = json.loads((args.development / "summary.json").read_text())
    if dev_summary["smoke_test"] or dev_summary["contract"]["sha256"] != study_hash:
        raise ValueError("Use complete development predictions from the same contract")

    candidates = [
        (f"{family}_{features}", features, family, ())
        for family in ("logistic", "mlp") for features in FEATURE_SETS
    ]
    candidates.extend((f"{family}_full", "full", family, ())
                      for family in ("attention", "attention_no_aux", "mean_pool"))
    candidates.append(("attention_static", "full", "attention_no_aux", PROBES))
    for prefix, excluded in {
        "omission": ("image_only", "text_only", "zero_image", "zero_text"),
        "degradation": tuple(name for name in PROBES if name.startswith("noise_"))
                       + ("image_blur", "image_compression", "text_truncation"),
        "conflict": ("image_swap", "text_swap"),
        "prototype": ("prototype_text", "prototype_image"),
    }.items():
        candidates.append((f"attention_without_{prefix}", "full", "attention_no_aux", excluded))

    models = {}
    for index, (name, features, family, excluded) in enumerate(candidates, 1):
        fit_device = "cpu" if family in {"logistic", "mlp"} else args.device
        print(f"Gate model {index}/{len(candidates)}: fitting {name} on {fit_device} (4 regularization settings)", flush=True)
        models[name] = fit_model(train, selection, calibration, features, family, args.seed, excluded,
                                 device=fit_device)
        print(f"Gate model {index}/{len(candidates)}: finished {name}", flush=True)
    bundle = {
        "schema": SCHEMA, "artifacts": retrieval_calibration["artifacts"],
        "temperature": fit_temperature(calibration),
        "probe_contract": contract.get("counterfactual", {}),
        "retrieval_calibration": retrieval_calibration,
        "contract_sha256": study_hash,
        "train_prediction_hashes": expected["predictions_sha256"],
        "dev_predictions_sha256": content_hash(args.development / "predictions.jsonl"),
        "selection_groups": sorted(set(groups(selection))),
        "calibration_groups": sorted(set(groups(calibration))),
        "models": models,
    }
    bundle["selected_model"] = min(
        (name for name, model in models.items() if name != "attention_static" and not model["excluded_probes"]
         and model["feature_set"] in ("probes", "full")),
        key=lambda name: models[name]["selection_risk_at_70"],
    )
    baseline = {
        name: model["selection_risk_at_70"]
        for name, model in models.items() if name == "attention_static" or model["feature_set"] in ("confidence", "static")
    }
    measurements = {"rule_gate", "negative_max_probability", "negative_margin", "entropy",
                    "temperature_scaled_max_probability", "energy", "view_average_confidence"}
    results = evaluate(selection, {**bundle, "selected_comparator": "negative_margin"}, args.seed, 0)
    baseline.update({name: value["risk_at_70"] for name, value in results["methods"].items()
                     if name in measurements})
    bundle["selected_comparator"] = min(baseline, key=baseline.get)
    selected_name = bundle["selected_model"]
    family = selected_name.split("_", 1)[0]
    bundle["probe_free_ablation"] = f"{family}_static" if family in {"logistic", "mlp"} else "attention_static"
    bundle["development"] = {
        "selection_cases": len(selection), "calibration_cases": len(calibration),
        "comparator_selection_risks_at_70": baseline,
        "selected_risk_at_70_for_selection": models[selected_name]["selection_risk_at_70"],
        "selection_report": evaluate(selection, bundle, args.seed, 0),
        "calibration_fit_diagnostics": evaluate(calibration, bundle, args.seed, 0),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent) as stream:
        json.dump(bundle, stream, indent=2, allow_nan=False)
        stream.flush()
        os.link(stream.name, args.output)
    print(f"Saved gate bundle to {args.output}", flush=True)


if __name__ == "__main__":
    main()
