"""Fit the probe-only reliability gate and score cached evaluations of frozen retrieval."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from configs.eval_contract import load_eval_contract, model_artifact_paths
from core.kb.image_loader import content_hash
from scripts.evaluation.current_model import dump_json
from scripts.evaluation.paper_flagging import confidence_scores, labels_weights, load_flagging_inputs, metrics
from scripts.evaluation.paper_probes import GATE_PROBES, SAVED_PROBES, score_order
from scripts.evaluation.paper_report import mean_metrics, read_jsonl
from scripts.training.train_reliability import partition_development


PROBES = ("zero_text", "zero_image", *GATE_PROBES[2:])
FEATURES = ("js_nats", "top_probability_change", "normalized_rank", "top_changed")
PROTOTYPE_GATE = "prototype_ablation"
PRIMARY_GATE = "probe_gate"
CONFIDENCE_GATE = "confidence_logistic"
SETTINGS = {
    "logistic": (0.01, 0.1, 1.0, 10.0),
    "boosted_trees": (50, 100),
    "mlp": (10.0,),
}
EPSILON = 1e-12


def frozen_artifacts(contract):
    paths = contract["paths"]
    models = paths["models"]
    files = model_artifact_paths(models["lora_dir"], models["fusion_model_file"])
    kb = Path(paths["kb_concept_dir"])
    for name in ("metadata.json", "concept_index.faiss", "image_index.faiss", "text_index.faiss",
                 "image_embeddings.npy", "text_embeddings.npy"):
        files[name] = kb / name
    return {name: content_hash(path) for name, path in files.items()}


def normalize_record(row):
    if "reliability_features" not in row:
        return row
    features = row["reliability_features"]
    probe_keys = (*PROBES, *SAVED_PROBES[:2])
    probes = {key: [features["tokens"][key][column] for column in (0, 1, 3, 4)]
              for key in probe_keys}
    for paper_name, saved_name in zip(GATE_PROBES[:2], SAVED_PROBES[:2], strict=True):
        probes[paper_name] = probes.pop(saved_name)
    return {
        "query_id": row["query_id"], "group_id": row["evaluation_group"],
        "reference_category": row["reference_category"],
        "fused_top_prediction": row["predictions"]["adaptive_fusion"],
        "confidence": features["confidence"], "probe_features": probes,
    }


def feature_matrix(rows, probes):
    values = ([row["confidence"] for row in rows] if probes is None else
              [[value for name in probes for value in row["probe_features"][name]] for row in rows])
    matrix = np.asarray(values, dtype=float)
    width = 3 if probes is None else len(probes) * len(FEATURES)
    if matrix.ndim != 2 or matrix.shape[1] != width or not np.isfinite(matrix).all():
        raise ValueError("Invalid gate feature matrix")
    return matrix


def metadata(rows):
    return [(row["query_id"], row["group_id"], row["reference_category"]) for row in rows]


def same_queries(row_sets):
    keys = metadata(row_sets[0])
    if len(set(keys)) != len(keys) or any(metadata(rows) != keys for rows in row_sets[1:]):
        raise ValueError("Expected the same ordered, unique queries and groups across evaluations")


def cached_evaluation(path, info, split, manifest_hash):
    source = json.loads((path / "summary.json").read_text())
    expected = {**info, "split": split, "smoke_test": False,
                "evaluation_manifest_sha256": manifest_hash}
    if any(source.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Cached {split} evaluation does not match its frozen contract: {path}")
    rows = read_jsonl(path / "query_predictions.jsonl")
    same_queries([rows])
    if (len(rows) != source["queries"] or len({r["group_id"] for r in rows}) != source["independent_groups"]):
        raise ValueError(f"Cached evaluation is incomplete: {path}")
    return rows, source


def score_distance(left, right):
    if left.keys() != right.keys():
        raise ValueError("Expected scores over the same concept label space")
    return max(abs(value - right[label]) for label, value in left.items())


def load_study(root):
    config_path = root / "contract.yaml"
    contract = load_eval_contract(config_path)
    paths = contract["paths"]
    hashes = contract["study"]["manifests_sha256"]
    for split, field in (("train", "train_split_csv"), ("dev", "dev_split_csv"), ("test", "eval_split_csv")):
        if content_hash(paths[field]) != hashes[split]:
            raise ValueError(f"Study {split} manifest changed: {root}")
    with Path(paths["train_split_csv"]).open(newline="") as stream:
        training_groups = {row["group_id"] for row in csv.DictReader(stream)}
    artifacts = frozen_artifacts(contract)
    info = {"contract_sha256": content_hash(config_path), "artifact_sha256": artifacts,
            "seed": contract["environment"]["seed"], "dataset": contract["study"]["dataset"]}
    train, dev, folds = load_flagging_inputs(root, info["contract_sha256"], artifacts)
    dev_dir = root / "evaluation/gate_dev_input"
    dev_source = json.loads((dev_dir / "summary.json").read_text())
    if dev_source["test_manifest"]["sha256"] != hashes["dev"]:
        raise ValueError(f"Gate development manifest mismatch: {root}")
    paper_dev, _ = cached_evaluation(root / "evaluation/paper_dev", info, "dev", hashes["dev"])
    dev_records = [normalize_record(row) for row in dev]
    same_queries([dev_records, paper_dev])
    for original, paper in zip(dev_records, paper_dev, strict=True):
        if original["fused_top_prediction"] != paper["fused_top_prediction"]:
            raise ValueError(f"Cached development runs disagree on the frozen Top-1: {root}")
    selection, calibration = partition_development(dev, contract["study"].get("split_seed", info["seed"]))
    train = [normalize_record(row) for row in train]
    selection = [normalize_record(row) for row in selection]
    calibration = [normalize_record(row) for row in calibration]
    groups = {part: sorted({row["group_id"] for row in rows})
              for part, rows in (("train", train), ("selection", selection), ("calibration", calibration))}
    if (not set(groups["train"]) <= training_groups
            or training_groups.intersection(groups["selection"] + groups["calibration"])):
        raise ValueError(f"Gate partitions do not match the frozen retriever split: {root}")
    return {
        "root": root, "info": info, "train": train, "selection": selection, "calibration": calibration,
        "groups": groups, "all_training_groups": training_groups, "manifests": hashes, "fold_hashes": folds,
        "dev_prediction_sha256": content_hash(dev_dir / "predictions.jsonl"),
        "score_repeatability": max(score_distance(original["category_scores"]["adaptive_fusion"],
                                                  paper["scores"]["fused"])
                                    for original, paper in zip(dev, paper_dev, strict=True)),
    }


def fit_model(rows, probes, family, setting, seed):
    matrix = feature_matrix(rows, probes)
    wrong, weight = labels_weights(rows)
    if np.unique(wrong).size != 2:
        raise ValueError("A reliability fit needs both correct and incorrect predictions")
    weight = weight / weight.mean()
    if family == "boosted_trees":
        model = HistGradientBoostingClassifier(
            max_iter=setting, max_depth=2, min_samples_leaf=20, learning_rate=0.05,
            l2_regularization=1.0, early_stopping=False, random_state=seed,
        )
        return model.fit(matrix, wrong, sample_weight=weight)
    if family == "logistic":
        model = LogisticRegression(C=setting, max_iter=2000)
    else:
        model = MLPClassifier(hidden_layer_sizes=(8,), solver="lbfgs", alpha=setting,
                              max_iter=2000, max_fun=40000, random_state=seed)
    return make_pipeline(StandardScaler(), model).fit(matrix, wrong, standardscaler__sample_weight=weight,
                                                      **{f"{type(model).__name__.lower()}__sample_weight": weight})


def model_scores(model, rows, probes):
    return model.predict_proba(feature_matrix(rows, probes))[:, 1]


def threshold_at(wrong, scores, weight, budget=None):
    if np.unique(wrong).size != 2:
        raise ValueError("A cutoff needs both correct and incorrect predictions")
    fpr, tpr, cutoffs = roc_curve(wrong, scores, sample_weight=weight, drop_intermediate=False)
    allowed = range(len(fpr)) if budget is None else np.flatnonzero(fpr <= budget + EPSILON)
    objective = tpr - fpr if budget is None else tpr
    best = max(allowed, key=lambda index: (round(objective[index], 12), -fpr[index]))
    cutoff = float(cutoffs[best]) if np.isfinite(cutoffs[best]) else None
    return cutoff, float(fpr[best])


def tpr_at_fpr(wrong, scores, weight, budget):
    fpr, tpr, _ = roc_curve(wrong, scores, sample_weight=weight, drop_intermediate=False)
    right = np.searchsorted(fpr, budget + EPSILON, side="right")
    left = right - 1
    if right == len(fpr) or abs(budget - fpr[left]) <= EPSILON:
        return float(tpr[left])
    fraction = (budget - fpr[left]) / (fpr[right] - fpr[left])
    return float(tpr[left] + fraction * (tpr[right] - tpr[left]))


def matched_comparisons(row_sets, score_sets, baseline, budgets, methods, repeats):
    same_queries(row_sets)
    group_ids = np.array([row["group_id"] for row in row_sets[0]])
    groups = [np.flatnonzero(group_ids == key) for key in np.unique(group_ids)]
    outcomes = [labels_weights(rows) for rows in row_sets]
    if any(np.unique(wrong).size != 2 for wrong, _ in outcomes):
        raise ValueError("Matched comparisons need both outcomes in every seed")

    def matched(index):
        return np.array([
            [tpr_at_fpr(wrong[index], score[name][index], weight[index], budget)
             for name in (baseline, *methods)]
            for (wrong, weight), score, budget in zip(outcomes, score_sets, budgets, strict=True)
        ])

    point = matched(np.arange(len(group_ids)))
    samples = []
    rng = np.random.default_rng(42)
    for _ in range(repeats):
        index = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if all(np.unique(wrong[index]).size == 2 for wrong, _ in outcomes):
            rates = matched(index).mean(axis=0)
            samples.append(rates[1:] - rates[0])
    valid = len(samples) >= max(2, int(0.95 * repeats))
    limits = np.quantile(samples, [0.025, 0.975], axis=0).T if valid else [None] * len(methods)
    return {
        "bootstrap_requested": repeats, "bootstrap_valid": len(samples),
        "target_correct_flag_rate_by_seed": budgets, "baseline": baseline,
        "baseline_wrong_flag_rate_by_seed": point[:, 0].tolist(),
        "comparisons": {
            name: {
                "wrong_flag_rate_by_seed": point[:, column].tolist(),
                "mean_wrong_flag_gain": float(np.mean(point[:, column] - point[:, 0])),
                "gain_ci95": limits[column - 1].tolist() if valid else None,
            }
            for column, name in enumerate(methods, 1)
        },
    }


def fit_candidates(studies, repeats):
    selections = [study["selection"] for study in studies]
    same_queries(selections)
    settings = [(family, setting) for family, values in SETTINGS.items() for setting in values]
    for study in studies:
        seed = study["info"]["seed"]
        train, selection = study["train"], study["selection"]
        study["candidates"] = {key: fit_model(train, PROBES, *key, seed) for key in settings}
        study["selection_scores"] = {
            **confidence_scores(selection),
            **{key: model_scores(model, selection, PROBES) for key, model in study["candidates"].items()},
        }
        study["confidence_candidates"] = {
            setting: fit_model(train, None, "logistic", setting, seed) for setting in SETTINGS["logistic"]
        }
        study["selection_scores"].update({
            (CONFIDENCE_GATE, setting): model_scores(model, selection, None)
            for setting, model in study["confidence_candidates"].items()
        })
        print(f"Seed {seed}: fitted candidates using {len(train)} cached out-of-fold queries", flush=True)
    outcomes = [labels_weights(rows) for rows in selections]
    scores = [study["selection_scores"] for study in studies]

    def mean_ap(key):
        return float(np.mean([average_precision_score(wrong, score[key], sample_weight=weight)
                              for (wrong, weight), score in zip(outcomes, scores, strict=True)]))

    confidence_setting = max(SETTINGS["logistic"], key=lambda setting: mean_ap((CONFIDENCE_GATE, setting)))
    for score in scores:
        score[CONFIDENCE_GATE] = score[(CONFIDENCE_GATE, confidence_setting)]
    comparator_aps = {method: mean_ap(method) for method in (*confidence_scores(selections[0]), CONFIDENCE_GATE)}
    comparator = max(comparator_aps, key=comparator_aps.get)
    budgets = [threshold_at(wrong, score[comparator], weight)[1]
               for (wrong, weight), score in zip(outcomes, scores, strict=True)]
    setting_rates = {
        key: float(np.mean([tpr_at_fpr(wrong, score[key], weight, budget)
                            for (wrong, weight), score, budget in zip(outcomes, scores, budgets, strict=True)]))
        for key in settings
    }
    finalists = {family: max(values, key=lambda setting: setting_rates[family, setting])
                 for family, values in SETTINGS.items()}
    for score in scores:
        score.update({family: score[family, setting] for family, setting in finalists.items()})
    evidence = matched_comparisons(selections, scores, "logistic", budgets, ("boosted_trees", "mlp"), repeats)
    promoted = [family for family, result in evidence["comparisons"].items()
                if result["gain_ci95"] is not None and result["gain_ci95"][0] > 0]
    winner = max(promoted, key=lambda name: setting_rates[name, finalists[name]]) if promoted else "logistic"
    return {
        "family": winner, "setting": finalists[winner], "confidence_setting": confidence_setting,
        "confidence_comparator": comparator, "confidence_selection_average_precision": comparator_aps,
        "candidate_matched_wrong_flag_rate": [
            {"family": family, "setting": setting, "wrong_flag_rate": rate}
            for (family, setting), rate in setting_rates.items()
        ],
        "finalists": finalists, "challenger_vs_logistic_on_selection": evidence,
    }


def gate_scores(rows, models):
    return {
        **confidence_scores(rows),
        PRIMARY_GATE: model_scores(models[PRIMARY_GATE], rows, PROBES),
        PROTOTYPE_GATE: model_scores(models[PROTOTYPE_GATE], rows, GATE_PROBES),
        CONFIDENCE_GATE: model_scores(models[CONFIDENCE_GATE], rows, None),
    }


def freeze_gate(study, choice, output):
    seed = study["info"]["seed"]
    family, setting = choice["family"], choice["setting"]
    models = {
        PRIMARY_GATE: study["candidates"][family, setting],
        PROTOTYPE_GATE: fit_model(study["train"], GATE_PROBES, family, setting, seed),
        CONFIDENCE_GATE: study["confidence_candidates"][choice["confidence_setting"]],
    }
    calibration = study["calibration"]
    scores = gate_scores(calibration, models)
    wrong, weight = labels_weights(calibration)
    comparator = choice["confidence_comparator"]
    baseline_threshold, budget = threshold_at(wrong, scores[comparator], weight)
    thresholds = {method: threshold_at(wrong, score, weight, budget)[0] for method, score in scores.items()
                  if method != comparator}
    thresholds.update({comparator: baseline_threshold, "plain_fused": None})
    joblib.dump(models, output / f"seed-{seed}-models.joblib")
    frozen = {
        **study["info"], "crossfit_prediction_sha256": study["fold_hashes"],
        "dev_prediction_sha256": study["dev_prediction_sha256"], "development_groups": study["groups"],
        "correct_flag_budget": budget, "thresholds": thresholds,
        "cutoff_metrics": flagging_metrics(calibration, scores, thresholds),
    }
    return models, frozen


def flagging_metrics(rows, scores, thresholds):
    wrong, weight = labels_weights(rows)
    decisions = {name: scores[name] >= cutoff if cutoff is not None else np.zeros(len(rows), dtype=bool)
                 for name, cutoff in thresholds.items()}
    return {name: metrics(wrong, flagged, weight, scores.get(name)) for name, flagged in decisions.items()}


def neutrality(rows, tolerance):
    _, weight = labels_weights(rows)
    output = {}
    for original, zero in zip(GATE_PROBES[:2], PROBES[:2], strict=True):
        differences, top1, top5 = [], [], []
        for row in rows:
            scores, probabilities = row["scores"], row["probabilities"]
            differences.append(score_distance(scores[original], scores[zero]))
            left, right = score_order(probabilities[original]), score_order(probabilities[zero])
            top1.append(left[0] == right[0])
            top5.append(left[:5] == right[:5])
        output[original] = {
            "reference": zero, "score_repeatability_tolerance": tolerance,
            "top1_agreement": float(np.average(top1, weights=weight)),
            "ordered_top5_agreement": float(np.average(top5, weights=weight)),
            "mean_query_max_score_change": float(np.average(differences, weights=weight)),
            "max_score_change": max(differences),
            "queries_exceeding_repeatability": int(np.count_nonzero(np.asarray(differences) > tolerance)),
            "passes_no_effect_check": bool(all(top1) and all(top5) and max(differences) <= tolerance),
        }
    return output


def evaluate(studies, frozen, output, comparator, repeats):
    row_sets, score_sets, summaries = [], [], {}
    for study, (models, config) in zip(studies, frozen, strict=True):
        seed = config["seed"]
        path = study["root"] / "evaluation/paper_test"
        rows, source = cached_evaluation(path, study["info"], "test", study["manifests"]["test"])
        excluded = study["all_training_groups"] | set(config["development_groups"]["selection"]
                                                     + config["development_groups"]["calibration"])
        if excluded & {row["group_id"] for row in rows}:
            raise ValueError(f"Evaluation overlaps gate fitting or development groups: {path}")
        rankings = [row for row in read_jsonl(path / "retrieval_predictions.jsonl")
                    if row["configuration"] == "concept_lora_adaptive_fusion"]
        if [(r["query_id"], r["group"], r["reference_category"]) for r in rankings] != metadata(rows):
            raise ValueError(f"Fused retrieval rankings do not match the probe cache: {path}")
        if any(rank["top10"][:5] != row["fused_top5"] or row["fused_top_prediction"] != row["fused_top5"][0]
               for rank, row in zip(rankings, rows, strict=True)):
            raise ValueError(f"Fused hypotheses differ between retrieval and probe outputs: {path}")
        scores = gate_scores(rows, models)
        row_sets.append(rows)
        score_sets.append(scores)
        thresholds = config["thresholds"]
        summaries[str(seed)] = {
            "source_predictions_sha256": content_hash(path / "query_predictions.jsonl"),
            "retrieval": source["retrieval"],
            "flagging": flagging_metrics(rows, scores, thresholds),
            "neutrality": neutrality(rows, study["score_repeatability"]),
        }
        with (output / f"seed-{seed}-predictions.jsonl").open("w") as stream:
            for index, row in enumerate(rows):
                record = {key: row[key] for key in ("query_id", "group_id", "reference_category",
                                                   "fused_top_prediction", "fused_top5")}
                record["flagging"] = {
                    name: {"score": float(scores[name][index]) if name in scores else None,
                           "flagged": bool(cutoff is not None and scores[name][index] >= cutoff)}
                    for name, cutoff in thresholds.items()
                }
                stream.write(json.dumps(record, allow_nan=False) + "\n")
    matched = matched_comparisons(row_sets, score_sets, comparator,
                                  [entry[1]["correct_flag_budget"] for entry in frozen],
                                  (PRIMARY_GATE, PROTOTYPE_GATE), repeats)
    return {
        "evidence_status": "previously_inspected_test_benchmark",
        "queries": len(row_sets[0]), "image_groups": len({row["group_id"] for row in row_sets[0]}),
        "seeds": summaries, "average": mean_metrics(list(summaries.values())),
        "matched_correct_flag_rate": matched,
        "neutrality_tolerance_source": "Maximum same-query fused score difference across two cached development runs",
    }


def write_report(output, report):
    dump_json(output / "summary.json", report)
    sources = {"mean": report["average"], **report["seeds"]}
    with (output / "flagging_table.csv").open("w", newline="") as stream:
        fields = list(report["seeds"][next(iter(report["seeds"]))]["flagging"][PRIMARY_GATE])
        writer = csv.DictWriter(stream, fieldnames=["seed", "method", *fields])
        writer.writeheader()
        for seed, source in sources.items():
            for name, row in source["flagging"].items():
                writer.writerow({"seed": seed, "method": name, **row})

    from generate_all_plots import heatmap, save_figure, set_publication_style
    import matplotlib.pyplot as plt

    set_publication_style()
    flags = report["average"]["flagging"]
    columns = ("wrong_flag_rate", "correct_flag_rate", "error_among_passes")
    values = [[flags[name][key] for key in columns] for name in flags]
    fig, axis = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    heatmap(axis, np.asarray(values) * 100, [name.replace("_", " ") for name in flags],
            ["Wrong flagged", "Correct flagged", "Errors among passed"],
            "Reliability Assessment at frozen thresholds", vmin=0, cbar_label="%")
    save_figure(fig, output, "query_flagging")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 2 or args.output.exists():
        parser.error("Use at least two bootstrap repeats and a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary, threadpool_limits(limits=2):
        output = Path(temporary) / "report"
        output.mkdir()
        studies = sorted([load_study(root) for root in args.study], key=lambda s: s["info"]["seed"])
        datasets = {s["info"]["dataset"] for s in studies}
        expected = [42, 43, 44] if datasets == {"clipsyntel"} else [42] if datasets == {"slake"} else []
        if [s["info"]["seed"] for s in studies] != expected or any(
                study["manifests"] != studies[0]["manifests"] for study in studies):
            parser.error("Use one manifest with CLIPSyntel seeds 42–44 or SLAKE seed 42")
        choice = fit_candidates(studies, args.bootstrap)
        frozen = [freeze_gate(study, choice, output) for study in studies]
        dump_json(output / "frozen_gate.json",
                  {"features_per_probe": FEATURES, "probes": PROBES, "prototype_ablation_probes": GATE_PROBES,
                   "selection": choice, "seeds": [entry[1] for entry in frozen]})
        print(f"Frozen gate: {choice['family']}, comparator: {choice['confidence_comparator']}", flush=True)
        write_report(output, evaluate(studies, frozen, output, choice["confidence_comparator"], args.bootstrap))
        output.rename(args.output)
    print(f"Saved reliability evaluation to {args.output}", flush=True)


if __name__ == "__main__":
    main()
