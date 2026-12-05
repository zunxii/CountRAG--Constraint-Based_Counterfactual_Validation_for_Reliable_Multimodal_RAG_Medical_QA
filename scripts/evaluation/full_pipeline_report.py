"""Render the saved end-to-end test suite and check its per-query evidence."""

import csv
import json

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from generate_all_plots import heatmap, save_figure, set_publication_style
from scripts.evaluation.paper_flagging import labels_weights
from scripts.evaluation.paper_report import read_jsonl


def write_table(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def report(out):
    import matplotlib.pyplot as plt
    data = json.loads((out / "summary.json").read_text())
    rows = read_jsonl(out / "query_predictions.jsonl")
    retrieval = data["retrieval"]
    gates = data["reliability"]
    error, weight = labels_weights(rows)
    ids = [(r["query_id"], r["group_id"]) for r in rows]
    if len(set(ids)) != len(rows) or len(rows) != data["queries"]:
        raise ValueError("Incomplete query predictions")
    ranks = {}
    for r in read_jsonl(out / "retrieval_predictions.jsonl"):
        ranks.setdefault(r["configuration"], []).append(r)
    for name, records in ranks.items():
        if [(r["query_id"], r["group"]) for r in records] != ids:
            raise ValueError(f"Incomplete rankings for {name}")
    if [r["top10"][:5] for r in ranks["concept_lora_adaptive_fusion"]] != [r["fused_top5"] for r in rows]:
        raise ValueError("Gate and retrieval use different candidate lists")
    for point in gates["frozen_operating_points"]:
        flags = np.array([r["flags"][str(point["target"])][point["method"]] for r in rows])
        if (sum(flags & error), sum(flags & ~error)) != (point["wrong_flagged"], point["correct_flagged"]):
            raise ValueError("Flagging counts differ from per-query output")

    set_publication_style()
    figure, ax = plt.subplots(figsize=(9, 6))
    columns = ["R@1", "R@5", "distinct_R@5", "R@10", "MRR"]
    heatmap(ax, np.array([[v["image_group_weighted"][k] for k in columns] for v in retrieval.values()]),
            [name.replace("_", " ") for name in retrieval], ["R@1", "R@5", "Distinct R@5", "R@10", "MRR"],
            "Retrieval on held-out CLIPSyntel image groups", vmin=0, vmax=1)
    save_figure(figure, out, "retrieval_matrix")
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    selected = ["probability_margin", "confidence_only_lr", "combined_lr", "gate", "gate_with_rivals", "combined_nn"]
    for name in selected:
        values = np.asarray([r["error_scores"][name] for r in rows])
        x, y, _ = roc_curve(error, values, sample_weight=weight)
        axes[0].plot(x, y, label=name.replace("_", " "))
        points = [p for p in gates["frozen_operating_points"] if p["method"] == name]
        for p, marker in zip(points, ("o", "^"), strict=True):
            axes[1].scatter(p["correct_flag_rate"], p["wrong_flag_rate"], marker=marker,
                            color=axes[0].lines[-1].get_color(), s=60)
    for ax in axes:
        ax.set_xlabel("Fraction of correct Top-1 flagged")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Fraction of incorrect Top-1 flagged")
    axes[0].set_title("Matched test ROC")
    axes[1].set_title("Frozen dev cutoffs (circle 20%, triangle 30%)", fontsize=11)
    axes[0].legend(fontsize=8, loc="lower right")
    save_figure(figure, out, "gate_comparison")

    score = {name: np.array([r["error_scores"][name] for r in rows])
             for name in ("combined_lr", "confidence_only_lr", "probability_margin")}
    groups = np.array([r["group_id"] for r in rows])
    members = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(2000):
        index = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        if np.unique(error[index]).size == 2:
            auc = {name: roc_auc_score(error[index], s[index], sample_weight=weight[index]) for name, s in score.items()}
            differences.append([auc["combined_lr"] - auc[name] for name in ("confidence_only_lr", "probability_margin")])
    intervals = np.quantile(differences, [.025, .975], axis=0).T
    write_table(out / "auroc_comparison.csv", [
        {"method": "combined_lr", "baseline": name, "gain": gates["group_weighted_discrimination"]["combined_lr"]["auroc"]
         - gates["group_weighted_discrimination"][name]["auroc"], "lower95": lo, "upper95": hi, "valid_draws": len(differences)}
        for name, (lo, hi) in zip(("confidence_only_lr", "probability_margin"), intervals, strict=True)
    ])

    labels = sorted({r["reference_category"] for r in rows})
    label_rows = []
    for label in labels:
        mask = np.array([r["reference_category"] == label for r in rows])
        label_rows.append({"category": label, "queries": int(mask.sum()), "image_groups": len(set(groups[mask])),
                           "raw_wrong": int(sum(error[mask])), "group_weighted_R@1": np.average(~error[mask], weights=weight[mask]),
                           "group_weighted_R@5": np.average([label in r["fused_top5"] for r in rows if r["reference_category"] == label],
                                                          weights=weight[mask])})
    write_table(out / "per_category_retrieval.csv", label_rows)

    lines = ["# CLIPSyntel full-pipeline test", "",
             f"Seed {data['seed']}, {len(rows)} patient question/image pairs, {len(members)} image groups, {len(labels)} symptom categories. "
             f"The final fused Top-1 was correct on {sum(~error)} queries and wrong on {sum(error)}. "
             "Rates below give each image group equal weight. The test split was previously inspected.", "",
             "## Retrieval", "",
             "The saved cycle-trained LoRA is compared with the unadapted encoder. "
             "Mean fusion averages modality scores. Adaptive fusion uses the trained fusion checkpoint. "
             "Raw recall counts retrieved entries. Distinct recall collapses repeated category labels before truncating.", "",
             "| Configuration | R@1 | Raw R@5 | Distinct R@5 | R@10 | MRR |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, result in retrieval.items():
        m = result["image_group_weighted"]
        lines.append(f"| {name} | {m['R@1']:.1%} | {m['R@5']:.1%} | {m['distinct_R@5']:.1%} | {m['R@10']:.1%} | {m['MRR']:.3f} |")
    lines += ["", "## Counterfactual probing", "",
              "| View | Mean JS (nats) | Mean Top-5 overlap | Correct to wrong (queries) | Wrong to correct (queries) |",
              "|---|---:|---:|---:|---:|"]
    for name, m in data["counterfactual"].items():
        lines.append(f"| {name} | {m['mean_js_nats']:.4f} | {m['mean_fused_top5_retention']:.1%} | "
                     f"{m['transitions']['correct_to_wrong']} | {m['transitions']['wrong_to_correct']} |")
    lines += ["", "## Neutral references", "", "Agreement with retrieval from the remaining modality alone.", "",
              "| Fused input intervention | Top-1 agreement | Top-5 overlap | JS (nats) |", "|---|---:|---:|---:|"]
    for name, m in data["neutrality"]["remaining_modality_comparison"].items():
        lines.append(f"| {name} | {m['top1_agreement']:.1%} | {m['top5_overlap']:.1%} | {m['js_nats']:.4f} |")
    lines += ["", "## Reliability assessment", "",
              "Gate inputs use the original Top-1 and its three training-time probes (neutral text, neutral image, noise 0.05). "
              "Matched recall compares points on the test ROC. Frozen decisions use a cutoff chosen on 35 separate calibration image groups. "
              "Counts are raw queries. The logistic ablation uses identical fitting data, scaling procedure and regularization.", "",
              "| Gate | AUROC | Matched wrong caught 20% / 30% | Frozen 20% wrong caught / right flagged | Frozen 30% wrong caught / right flagged |",
              "|---|---:|---:|---:|---:|"]
    for name, m in gates["group_weighted_discrimination"].items():
        matched = m["wrong_flag_rate_at_matched_correct_flag_rate"]
        points = [p for p in gates["frozen_operating_points"] if p["method"] == name]
        cells = [f"{p['wrong_flagged']} / {p['correct_flagged']}" for p in points]
        lines.append(f"| {name} | {m['auroc']:.4f} | {matched['0.2']:.1%} / {matched['0.3']:.1%} | " + " | ".join(cells) + " |")
    lines += ["", "The plain retriever passes every query. The frozen-point coverage and residual error can be read from "
              "`gates.csv` as one minus flagged_fraction and error_among_passes. "
              "Paired image-group bootstrap intervals for matched recall are in `summary.json`. "
              "Intervals for combined LR AUROC gains are in `auroc_comparison.csv`.", "",
              "This evaluation uses one balanced split. The adapter comparison measures the full trained adapter. A separately trained "
              "LoRA without cycle loss would be needed to isolate the loss itself.",
              ""]
    lines += ["## What changed when logistic regression gained probe and rival features?", "",
              "Frozen dev cutoffs on the same test queries. Each count compares combined LR with confidence-only LR.", "",
              "| Target | Newly caught wrong | Previously caught wrong now passed | Newly flagged correct | Previously flagged correct now passed |",
              "|---|---:|---:|---:|---:|"]
    for budget in ("0.2", "0.3"):
        old = np.array([r["flags"][budget]["confidence_only_lr"] for r in rows])
        new = np.array([r["flags"][budget]["combined_lr"] for r in rows])
        lines.append(f"| {float(budget):.0%} | {sum(~old & new & error)} | {sum(old & ~new & error)} | "
                     f"{sum(~old & new & ~error)} | {sum(old & ~new & ~error)} |")
    lines += ["", "The existing adapter, fusion, concept and flat indexes, and probe-gate checkpoints were used for inference. "
              "The previously selected combined and confidence-only neural fits were reproduced on the saved out-of-fold "
              "training features. The two logistic fits used those same features. The resulting heads are saved in "
              "`combined_heads.pt` for subsequent runs.", ""]
    (out / "report.md").write_text("\n".join(lines))
