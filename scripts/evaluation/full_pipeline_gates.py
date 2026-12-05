"""Score frozen reliability gates and reproduce the balanced study's combined heads."""

import json
from shutil import copyfile

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

from configs.eval_contract import load_eval_contract
from core.kb.image_loader import content_hash
from scripts.evaluation.constraint_gate_oof import add_rival_features, load_oof, manifest_rows
from scripts.evaluation.constraint_gate_pilot import BUDGETS, VIEWS, features, grouped_summary, load_split, score
from scripts.evaluation.paper_flagging import confidence_scores, labels_weights, metrics
from scripts.evaluation.paper_probe_gate import matched_comparisons, threshold_at


class CombinedNet(nn.Module):
    def __init__(self, view_fields, conf_fields):
        super().__init__()
        self.view_net = nn.Sequential(nn.Linear(view_fields, 8), nn.GELU(), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(len(VIEWS) * 8 + conf_fields, 8), nn.GELU(),
                                  nn.Linear(8, 1), nn.Flatten(0))

    def forward(self, views, confidence):
        return self.head(torch.cat([self.view_net(views), confidence], dim=-1))


def inputs(rows):
    probe = np.asarray([features(row)[0] for row in rows], dtype=np.float32)
    confidence = np.asarray([row["confidence"] for row in rows], dtype=np.float32)
    return probe, add_rival_features(rows, probe), confidence


def normalize_training(values, weight):
    mean = np.average(values, axis=0, weights=weight)
    scale = np.sqrt(np.average((values - mean) ** 2, axis=0, weights=weight))
    scale[scale < 1e-8] = 1
    return tuple(torch.as_tensor(v, dtype=torch.float32) for v in (mean, scale))


def nn_model(combined, views, confidence):
    if combined:
        return CombinedNet(views.shape[-1], confidence.shape[-1])
    return nn.Sequential(nn.Linear(confidence.shape[-1], 8), nn.GELU(), nn.Linear(8, 1), nn.Flatten(0))


def prepare_heads(train, seed, folder):
    # Reproduce the previously selected 80-epoch heads using only out-of-fold training records.
    _, views, confidence = inputs(train)
    wrong, weight = labels_weights(train)
    stats = [normalize_training(v, weight) for v in (views, confidence)]
    normalized = [(torch.from_numpy(v) - mean) / scale
                  for v, (mean, scale) in zip((views, confidence), stats, strict=True)]
    target = torch.as_tensor(wrong, dtype=torch.float32)
    mass = torch.as_tensor(weight / weight.sum(), dtype=torch.float32)
    bundle = {"normalization": stats}
    for name in ("confidence_only_nn", "combined_nn"):
        combined = name == "combined_nn"
        torch.manual_seed(seed)
        model = nn_model(combined, views, confidence)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=.01)
        for _ in range(80):
            optimizer.zero_grad()
            logits = model(*normalized) if combined else model(normalized[1])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
            (loss * mass).sum().backward()
            optimizer.step()
        bundle[name] = model.state_dict()
    both = np.concatenate([views.reshape(len(train), -1), confidence], axis=1)
    for name, values in (("confidence_only_lr", confidence), ("combined_lr", both)):
        scaler = StandardScaler().fit(values, sample_weight=weight)
        lr = LogisticRegression(C=.1, max_iter=2000).fit(
            scaler.transform(values), wrong, sample_weight=weight / weight.mean())
        bundle[name] = [torch.from_numpy(v) for v in (scaler.mean_, scaler.scale_, lr.coef_[0], lr.intercept_)]
    file = folder / "combined_heads.pt"
    torch.save(bundle, file)
    return torch.load(file, weights_only=True, map_location="cpu")


@torch.inference_mode()
def score_heads(rows, bundle, networks):
    probe, views, confidence = inputs(rows)
    scores = confidence_scores(rows)
    for name, network in networks.items():
        scores[name] = score(network, views if name == "gate_with_rivals" else probe)
    both = np.concatenate([views.reshape(len(rows), -1), confidence], axis=1)
    for name, values in (("confidence_only_lr", confidence), ("combined_lr", both)):
        mean, scale, coef, intercept = (v.numpy() for v in bundle[name])
        # Mirror StandardScaler's in-place float32 subtraction and division.
        normalized = values.copy()
        normalized -= mean
        normalized /= scale
        scores[name] = normalized @ coef + intercept[0]
    normalized = [(torch.from_numpy(v) - mean) / scale
                  for v, (mean, scale) in zip((views, confidence), bundle["normalization"], strict=True)]
    for name in ("combined_nn", "confidence_only_nn"):
        combined = name == "combined_nn"
        model = nn_model(combined, views, confidence)
        model.load_state_dict(bundle[name])
        model.eval()
        logits = model(*normalized) if combined else model(normalized[1])
        scores[name] = logits.numpy()
    return scores


def evaluate_gates(study, test, out, heads_file=None):
    from scripts.evaluation.full_pipeline_report import write_table
    torch.set_num_threads(1)
    config = study / "contract.yaml"
    contract = load_eval_contract(config)
    paths = contract["paths"]
    train, complete = load_oof(study / "crossfit_constraint", config, manifest_rows(paths["train_split_csv"]))
    root = study / "evaluation"
    dev, _, _, dev_digest = load_split(root / "reliability_diagnostic", paths, contract["study"]["manifests_sha256"], "dev")
    pilot = root / "constraint_gate_pilot"
    pilot_info = json.loads((pilot / "summary.json").read_text())
    if dev_digest != pilot_info["probe_prediction_hashes"]["dev"]:
        raise ValueError("Calibration data differs from the saved gate run")
    cal_groups = set(pilot_info["calibration_groups"])
    cal = [row for row in dev if row["group_id"] in cal_groups]
    checkpoint_paths = {"previous_gate": pilot / "js_rank_retention.pt",
                        "gate": root / "constraint_gate_oof/oof_nn.pt",
                        "gate_with_rivals": root / "constraint_gate_oof/oof_nn_with_rivals.pt"}
    networks = {name: torch.load(path, weights_only=True, map_location="cpu") for name, path in checkpoint_paths.items()}
    if heads_file is None:
        heads = prepare_heads(train, contract["environment"]["seed"], out)
    else:
        source = json.loads(heads_file.with_name("summary.json").read_text())
        fit_info = source["reliability"]
        if (source["contract_sha256"] != content_hash(config)
                or fit_info["training_fold_hashes"] != complete["predictions_sha256"]
                or fit_info["checkpoint_sha256"]["combined_heads"] != content_hash(heads_file)):
            raise ValueError("Combined gate checkpoint does not match the training data or contract")
        copyfile(heads_file, out / "combined_heads.pt")
        heads = torch.load(out / "combined_heads.pt", weights_only=True, map_location="cpu")
    cal_scores, test_scores = [score_heads(rows, heads, networks) for rows in (cal, test)]
    error, weight = labels_weights(test)
    cal_error, cal_weight = labels_weights(cal)
    summary = grouped_summary(error, weight, test_scores)
    for i, row in enumerate(test):
        row["error_scores"] = {k: float(v[i]) for k, v in test_scores.items()}
        row["flags"] = {}
    table, comparisons = [], {}
    for budget in BUDGETS:
        decisions = {}
        for name, values in test_scores.items():
            cutoff, cal_rate = threshold_at(cal_error, cal_scores[name], cal_weight, budget)
            flagged = values >= cutoff if cutoff is not None else np.zeros(len(test), dtype=bool)
            decisions[name] = flagged
            point = metrics(error, flagged, weight, values)
            table.append({"method": name, "target": budget, "cutoff": cutoff, "calibration_false_flag_rate": cal_rate,
                          "matched_wrong_flag_rate": summary[name]["wrong_flag_rate_at_matched_correct_flag_rate"][str(budget)],
                          **point})
        for i, row in enumerate(test):
            row["flags"][str(budget)] = {name: bool(values[i]) for name, values in decisions.items()}
        comparisons[str(budget)] = {
            baseline: matched_comparisons([test], [test_scores], baseline, [budget], methods, 2000)
            for baseline, methods in (("probability_margin", [n for n in test_scores if n != "probability_margin"]),
                                      ("confidence_only_lr", ["combined_lr"]))
        }
    write_table(out / "gates.csv", table)
    return {"group_weighted_discrimination": summary, "frozen_operating_points": table, "paired_intervals": comparisons,
            "always_pass": metrics(error, np.zeros(len(test), dtype=bool), weight),
            "calibration_image_groups": len(cal_groups), "crossfit_queries": len(train),
            "training_fold_hashes": complete["predictions_sha256"], "checkpoint_sha256": {
                name: content_hash(file) for name, file in {**checkpoint_paths, "combined_heads": out / "combined_heads.pt"}.items()
            }}
