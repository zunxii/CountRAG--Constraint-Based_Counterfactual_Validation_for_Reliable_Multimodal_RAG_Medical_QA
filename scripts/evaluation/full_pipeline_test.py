"""Evaluate the balanced CLIPSyntel study from raw test images and questions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from threadpoolctl import threadpool_limits

from configs.eval_contract import load_eval_contract
from core.kb.image_loader import content_hash
from core.reasoning.counterfactuals.model_stack import ConceptModelStack
from scripts.evaluation.current_model import dump_json, load_queries
from scripts.evaluation.full_pipeline_report import report, write_table
from scripts.evaluation.paper_probes import evaluate_probes
from scripts.evaluation.paper_retrieval import encode_queries, evaluate_retrieval
from scripts.training.train_reliability import weights


def run(study, out, device, batch_size, heads_file=None):
    config = study / "contract.yaml"
    contract = load_eval_contract(config)
    stack = ConceptModelStack(contract, device=device)
    provenance = json.loads((study / "evaluation/reliability_diagnostic/provenance.json").read_text())
    expected = contract["study"]["manifests_sha256"]
    if (provenance["contract_sha256"] != content_hash(config) or provenance["artifacts"] != stack.artifacts
            or provenance["manifests"] != expected):
        raise ValueError("Retriever and gate provenance disagree")
    batches, hashes = {}, {}
    for name, key in (("train", "train_split_csv"), ("dev", "dev_split_csv"), ("test", "eval_split_csv")):
        path = contract["paths"][key]
        if content_hash(path) != expected[name]:
            raise ValueError(f"Modified {name} manifest")
        batches[name] = load_queries(stack, path, hashes)
    train, test = batches["train"], batches["test"]
    for key in ("image_hash", "group_id"):
        groups = [{r[key] for r in batch} for batch in batches.values()]
        if len(set.union(*groups)) != sum(map(len, groups)):
            raise ValueError(f"Overlap across splits on {key}")
    group_ids = [r["group_id"] for r in test]
    encoded = encode_queries(stack, test, batch_size)
    print(f"Running counterfactual probes on {len(test)} test pairs", flush=True)
    records, neutrality, interventions = evaluate_probes(stack, test, *encoded, weights(group_ids))
    print("Scoring retrieval ablations", flush=True)
    with (out / "retrieval_predictions.jsonl").open("x") as stream:
        retrieval = evaluate_retrieval(stack, train, test, contract["paths"]["train_split_csv"],
                                      batch_size, records, stream, encoded, full_suite=True)
    write_table(out / "retrieval.csv", [
        {"configuration": name, "weighting": weighting, **metrics}
        for name, data in retrieval.items() for weighting, metrics in data.items()
    ])
    print("Scoring reliability gates and paired comparisons", flush=True)
    from scripts.evaluation.full_pipeline_gates import evaluate_gates
    gates = evaluate_gates(study, records, out, heads_file)
    with (out / "query_predictions.jsonl").open("x") as stream:
        for row, result in zip(test, records, strict=True):
            result.update(image_path=row["image_path"], question=row["question"])
            stream.write(json.dumps(result, allow_nan=False) + "\n")
    dump_json(out / "summary.json", {
        "study": study.name, "seed": contract["environment"]["seed"], "split": "test (previously inspected)",
        "queries": len(test), "image_groups": len(set(group_ids)), "concepts": len(stack.labels),
        "contract_sha256": content_hash(config), "manifest_sha256": expected, "checkpoint_sha256": stack.artifacts,
        "flat_index_sha256": content_hash(Path(stack.paths["kb_flat_dir"]) / "index.faiss"),
        "retrieval": retrieval, "neutrality": neutrality, "counterfactual": interventions, "reliability": gates,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--heads", type=Path, help="Reuse combined_heads.pt from a completed suite for this study")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1:
        parser.error("Use a new output directory and a positive batch size")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with TemporaryDirectory(dir=args.output.parent) as tmp, threadpool_limits(limits=2):
        target = Path(tmp) / "suite"
        target.mkdir()
        run(args.study, target, args.device, args.batch_size, args.heads)
        report(target)
        target.rename(args.output)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
