"""Run the paper retrieval matrix, intervention checks and query-level error detection."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from configs.eval_contract import load_eval_contract
from core.kb.image_loader import content_hash
from core.reasoning.counterfactuals.model_stack import ConceptModelStack
from scripts.evaluation.current_model import audit_question_shortcuts, dump_json, load_queries
from scripts.evaluation.paper_flagging import add_decisions, fit_bundle
from scripts.evaluation.paper_probes import GATE_PROBES, evaluate_probes
from scripts.evaluation.paper_retrieval import encode_queries, evaluate_retrieval
from scripts.training.train_reliability import weights


def run(args, out):
    config_path = args.study / "contract.yaml"
    config = load_eval_contract(config_path)
    digest = content_hash(config_path)
    paths = config["paths"]
    train_path = paths["train_split_csv"]
    eval_path = paths["dev_split_csv" if args.split == "dev" else "eval_split_csv"]
    expected = config["study"]["manifests_sha256"]
    if content_hash(train_path) != expected["train"] or content_hash(eval_path) != expected[args.split]:
        raise ValueError("Study manifest changed")
    stack = ConceptModelStack(config, device=args.device)
    hashes = {}
    train = load_queries(stack, train_path, hashes)
    slake = config["study"]["dataset"] == "slake"
    rows = load_queries(stack, eval_path, hashes, allow_unseen=slake)
    for field in ("group_id", "image_hash"):
        if {x[field] for x in train} & {x[field] for x in rows}:
            raise ValueError(f"Training and evaluation overlap for {field}")
    if args.split == "dev":
        gate = fit_bundle(args.study, config, digest, stack.artifacts)
        dump_json(out / "flag_gate.json", gate)
    else:
        gate = json.loads((args.study / "evaluation/paper_dev/flag_gate.json").read_text())
        if (gate["contract_sha256"] != digest or gate["artifacts"] != stack.artifacts
                or gate["probe_order"] != list(GATE_PROBES)):
            raise ValueError("The frozen flagging gate belongs to a different study")
    if args.limit:
        rows = rows[:args.limit]
    sample_weight = weights([row["group_id"] for row in rows])
    images, texts = encode_queries(stack, rows, args.batch_size)
    predictions, neutral, probes = evaluate_probes(stack, rows, images, texts, sample_weight)
    flags = add_decisions(predictions, gate)
    abnormality = [row for row in predictions if (row["question_type"] or "").casefold() == "abnormality"]

    with (out / "retrieval_predictions.jsonl").open("w") as stream:
        retrieval = evaluate_retrieval(stack, train, rows, train_path, args.batch_size, predictions, stream, (images, texts))
    with (out / "query_predictions.jsonl").open("w") as stream:
        for row in predictions:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    dump_json(out / "summary.json", {
        "dataset": config["study"]["dataset"], "split": args.split, "smoke_test": bool(args.limit),
        "seed": config["environment"]["seed"], "queries": len(rows),
        "independent_groups": len({row["group_id"] for row in rows}),
        "contract_sha256": digest, "evaluation_manifest_sha256": expected[args.split],
        "artifact_sha256": stack.artifacts,
        "grouping": {"exact_overlap": 0, "near_duplicate_detection": config["study"]["near_duplicate_detection"]},
        "question_shortcuts": audit_question_shortcuts(train, rows),
        "oov_queries": sum(row["diagnosis_label"] not in stack.labels for row in rows),
        "retrieval": retrieval, "neutrality": neutral, "counterfactual": probes, "flagging": flags,
        "flagging_abnormality": {"queries": len(abnormality), "results": add_decisions(abnormality, gate)}
                                if abnormality else None,
        "historical_holdout_inspection": "CLIPSyntel seed 42 Top-1 gate previously inspected"
                                          if not slake and args.split == "test" else None,
    })
    with (out / "retrieval_table.csv").open("w") as stream:
        writer = csv.writer(stream)
        measures = list(next(iter(retrieval.values()))["query_weighted"])
        writer.writerow(["configuration", "weighting", *measures])
        for name, variants in retrieval.items():
            for weighting, results in variants.items():
                writer.writerow([name, weighting, *[results[m] for m in measures]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and limit must be positive")
    torch.set_num_threads(4)
    name = f"paper_{args.split}" + (f"_smoke_{args.limit}" if args.limit else "")
    output = args.study / "evaluation" / name
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary, threadpool_limits(limits=2, user_api="blas"):
        target = Path(temporary) / "evaluation"
        target.mkdir()
        run(args, target)
        target.rename(output)
    print(f"Saved evaluation to {output}", flush=True)


if __name__ == "__main__":
    main()
