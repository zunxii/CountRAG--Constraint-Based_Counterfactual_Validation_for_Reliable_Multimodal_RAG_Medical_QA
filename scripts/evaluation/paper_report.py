"""Produce three-seed tables, paired grouped intervals and paper figures."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.evaluation.current_model import dump_json
from scripts.evaluation.paper_flagging import labels_weights


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def mean_metrics(summaries):
    result = {}
    for key, value in summaries[0].items():
        data = [summary.get(key) for summary in summaries]
        if any(item is None for item in data):
            continue
        if isinstance(value, dict):
            result[key] = mean_metrics(data)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            result[key] = float(np.mean(data))
    return result


def paired_intervals(seeds, ranking_paths, repeats):
    metadata = [[(r["query_id"], r["group_id"], r["reference_category"]) for r in rows] for rows in seeds]
    if any(items != metadata[0] for items in metadata[1:]):
        raise ValueError("All seeds must score the same ordered queries and groups")
    gids = np.array([r["group_id"] for r in seeds[0]])
    groups = [np.flatnonzero(gids == group) for group in np.unique(gids)]
    errors, weight = zip(*(labels_weights(rows) for rows in seeds), strict=True)
    comparisons = ("confidence_mlp", "maximum_probability", "probability_margin", "entropy")
    score = {name: np.array([[r["flagging"][name]["error_score"] for r in rows] for rows in seeds])
             for name in ("probe_mlp", *comparisons)}
    flags = {name: np.array([[r["flagging"][name]["flagged"] for r in rows] for rows in seeds])
             for name in score}
    retrieval = []
    columns = ("R@1", "R@5", "R@10", "MRR", "MAP", "NDCG@10", "distinct_labels_at_5")
    for path in ranking_paths:
        by_config = {}
        for row in read_jsonl(path):
            records = by_config.setdefault(row["configuration"], [])
            if (row["query_id"], row["group"], row["reference_category"]) != metadata[0][len(records)]:
                raise ValueError("Retrieval rankings do not match the flagging records")
            records.append([row["metrics"][key] for key in columns])
        retrieval.append(np.array(list(by_config.values())))
    retrieval = np.asarray(retrieval)
    rng = np.random.default_rng(42)
    sampled_retrieval = []
    sampled_flags = {name: [] for name in comparisons}
    for _ in range(repeats):
        ix = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        sampled_retrieval.append(np.mean([np.average(m[:, ix], axis=1, weights=w[ix])
                                         for m, w in zip(retrieval, weight, strict=True)], axis=0))
        deltas = {name: [] for name in comparisons}
        for seed, (target, mass) in enumerate(zip(errors, weight, strict=True)):
            truth = target[ix]
            if truth.min() == truth.max():
                break
            values = {}
            for name, v in score.items():
                flagged = flags[name][seed, ix]
                values[name] = np.array([
                    average_precision_score(truth, v[seed, ix], sample_weight=mass[ix]),
                    roc_auc_score(truth, v[seed, ix], sample_weight=mass[ix]),
                    np.average(flagged[truth], weights=mass[ix][truth]),
                    np.average(flagged[~truth], weights=mass[ix][~truth]),
                ])
            for name in comparisons:
                deltas[name].append(values["probe_mlp"] - values[name])
        if all(len(values) == len(seeds) for values in deltas.values()):
            for name, values in deltas.items():
                sampled_flags[name].append(np.mean(values, axis=0))

    limits = np.quantile(sampled_retrieval, [0.025, 0.975], axis=0)
    return {
        "retrieval_group_weighted_ci95": {
            name: {metric: limits[:, idx, j].tolist() for j, metric in enumerate(columns)}
            for idx, name in enumerate(by_config)
        },
        "probe_mlp_minus_baseline_ci95": {
            name: {metric: np.quantile(values, [0.025, 0.975], axis=0)[:, j].tolist()
                   for j, metric in enumerate(("average_precision", "auroc", "wrong_flag_rate", "correct_flag_rate"))} if values else None
            for name, values in sampled_flags.items()
        },
    }


def plots(report, output):
    from generate_all_plots import heatmap, save_figure, set_publication_style
    import matplotlib.pyplot as plt

    set_publication_style()
    average = report["average"]
    retrieval = average["retrieval"]
    labels = [name.replace("_", " ") for name in retrieval]
    columns = ["R@1", "R@5", "R@10", "MRR", "MAP", "NDCG@10"]
    retrieval_values = [[retrieval[name]["image_group_weighted"][key] for key in columns] for name in retrieval]
    figure, axis = plt.subplots(figsize=(11, 7), constrained_layout=True)
    heatmap(axis, np.asarray(retrieval_values), labels, columns,
            "Hypothesis Generation by retrieval configuration", vmin=0, vmax=1)
    save_figure(figure, output, "retrieval_matrix")

    flagging = average["flagging"]
    labels = [name.replace("_", " ") for name in flagging]
    values = np.array([[flagging[name].get(key) for key in ("flagged_fraction", "wrong_flag_rate",
                        "correct_flag_rate", "error_among_passes")] for name in flagging], dtype=float)
    figure, axis = plt.subplots(figsize=(9, 4), constrained_layout=True)
    heatmap(axis, values * 100, labels, ["Flagged", "Wrong flagged", "Correct flagged", "Error among passed"],
            "Learned Hypothesis Reliability Assessment", vmin=0, cbar_label="%")
    save_figure(figure, output, "query_flagging")

    perturbations = {k: v for k, v in average["counterfactual"].items() if k.startswith("noise_")
                     or k in ("image_neutral", "text_neutral")}
    transitions = ("correct_to_wrong", "wrong_to_correct", "wrong_to_different_wrong")
    values = [[v["group_weighted_transition_rate"][key] * 100 for key in transitions]
              for v in perturbations.values()]
    figure, axis = plt.subplots(figsize=(9, 4), constrained_layout=True)
    heatmap(axis, np.asarray(values), [k.replace("_", " ") for k in perturbations],
            ["Correct → wrong", "Wrong → correct", "Wrong → different wrong"],
            "Top-prediction changes under Counterfactual Probing", vmin=0, cbar_label="%")
    save_figure(figure, output, "counterfactual_transitions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    sources = [json.loads((path / "summary.json").read_text()) for path in args.evaluation]
    manifest_ids = {source["evaluation_manifest_sha256"] for source in sources}
    datasets = {source["dataset"] for source in sources}
    expected_seeds = [42, 43, 44] if datasets == {"clipsyntel"} else [42] if datasets == {"slake"} else []
    if (any(s["split"] != "test" or s["smoke_test"] for s in sources) or len(manifest_ids) != 1
            or sorted(s["seed"] for s in sources) != expected_seeds or args.bootstrap < 1):
        parser.error("Use full test evaluations on one manifest (CLIPSyntel seeds 42–44 or SLAKE seed 42)")
    predictions = [read_jsonl(path / "query_predictions.jsonl") for path in args.evaluation]
    intervals = paired_intervals(predictions, [path / "retrieval_predictions.jsonl" for path in args.evaluation],
                                 args.bootstrap)
    keys = ("retrieval", "neutrality", "counterfactual", "flagging")
    if all(source.get("flagging_abnormality") is not None for source in sources):
        keys += ("flagging_abnormality",)
    branches = {str(source["seed"]): {k: source[k] for k in keys} for source in sources}
    report = {"split": "test", "dataset": sources[0]["dataset"], "queries": sources[0]["queries"],
              "independent_groups": sources[0]["independent_groups"],
              "historical_holdout_inspection": sources[0]["historical_holdout_inspection"],
              "bootstrap_repeats": args.bootstrap, "seeds": branches,
              "average": mean_metrics(list(branches.values())), **intervals}
    args.output.mkdir(parents=True, exist_ok=False)
    dump_json(args.output / "summary.json", report)
    with (args.output / "retrieval_table.csv").open("w") as stream:
        writer = csv.writer(stream)
        rows = report["average"]["retrieval"]
        fields = list(next(iter(rows.values()))["image_group_weighted"])
        writer.writerow(["configuration", "weighting", *fields])
        for name, metrics in rows.items():
            for weighting, values in metrics.items():
                writer.writerow([name, weighting, *[values[key] for key in fields]])
    for field, filename in (("flagging", "flagging_table.csv"), ("counterfactual", "counterfactual_table.csv")):
        with (args.output / filename).open("w") as stream:
            table = report["average"][field]
            if field == "counterfactual":
                table = {name: {"mean_js_nats": scores["mean_js_nats"],
                                "mean_fused_top5_retention": scores["mean_fused_top5_retention"],
                                **scores["group_weighted_transition_rate"]}
                         for name, scores in table.items()}
            writer = csv.DictWriter(stream, fieldnames=["method", *dict.fromkeys(k for row in table.values() for k in row)])
            writer.writeheader()
            for name, values in table.items():
                writer.writerow({"method": name, **values})
    plots(report, args.output)


if __name__ == "__main__":
    main()
