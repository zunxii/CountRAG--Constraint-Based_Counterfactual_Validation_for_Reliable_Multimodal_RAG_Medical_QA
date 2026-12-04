"""Export per-candidate probe scores from a fitted, group-disjoint retrieval fold."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from threadpoolctl import threadpool_limits

from configs.eval_contract import load_eval_contract
from core.kb.image_loader import content_hash
from core.reasoning.counterfactuals.model_stack import ConceptModelStack
from core.reasoning.counterfactuals.stability.runner import StabilityRunner
from scripts.evaluation.current_model import dump_json, load_queries
from scripts.evaluation.paper_probes import run_probes
from scripts.evaluation.paper_retrieval import encode_queries


FIELDS = ("query_id", "group_id", "reference_category", "fused_top_prediction", "fused_top5", "scores",
          "confidence", "probe_features")


def export(config, output, device, batch_size):
    contract = load_eval_contract(config)
    paths = contract["paths"]
    expected = contract["study"]["manifests_sha256"]
    fields = {"train": "train_split_csv", "dev": "dev_split_csv", "test": "eval_split_csv"}
    for split, key in fields.items():
        if content_hash(paths[key]) != expected[split]:
            raise ValueError(f"Fold {split} manifest changed")
    stack = ConceptModelStack(contract, device=device)
    hashes = {}
    rows = {split: load_queries(stack, paths[key], hashes) for split, key in fields.items()}
    for key in ("group_id", "image_hash"):
        seen = {row[key] for split in ("train", "dev") for row in rows[split]}
        if seen & {row[key] for row in rows["test"]}:
            raise ValueError(f"Held-out rows overlap retriever train or development on {key}")
    held = rows["test"]
    images, texts = encode_queries(stack, held, batch_size)
    options = {"device": device, "contract": contract}
    runner = StabilityRunner(stack.retrievers["adaptive_fusion"], stack.fusion, **options)
    zero = StabilityRunner(stack.retrievers["adaptive_fusion"], stack.fusion,
                           perturbation_reference="zero", **options)
    with (output / "predictions.jsonl").open("x") as stream:
        for row in held:
            record = run_probes(stack, row, images[row["image_hash"]][None],
                                texts[row["question"]][None], runner, zero)
            stream.write(json.dumps({key: record[key] for key in FIELDS}, allow_nan=False) + "\n")
    dump_json(output / "summary.json", {
        "contract_sha256": content_hash(config), "heldout_manifest_sha256": expected["test"],
        "artifact_sha256": stack.artifacts, "queries": len(held),
        "image_groups": len({row["group_id"] for row in held}),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1:
        parser.error("Use a new output directory and positive batch size")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with TemporaryDirectory(dir=args.output.parent) as tmp, threadpool_limits(limits=2):
        dst = Path(tmp) / "probes"
        dst.mkdir()
        export(args.contract, dst, args.device, args.batch_size)
        dst.rename(args.output)
    print(f"Saved out-of-fold probe scores to {args.output}", flush=True)


if __name__ == "__main__":
    main()
