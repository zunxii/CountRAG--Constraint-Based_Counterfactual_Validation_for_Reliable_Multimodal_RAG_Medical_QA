"""Measure transfer of a frozen source error predictor on a target evaluation."""

import argparse
import json
from pathlib import Path

from core.kb.image_loader import content_hash
from core.reasoning.counterfactuals.reliability import SCHEMA
from scripts.training.train_reliability import evaluate, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", type=Path, required=True)
    parser.add_argument("--target-evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = json.loads(args.source_bundle.read_text())
    target = json.loads((args.target_evaluation / "summary.json").read_text())
    if source["schema"] != SCHEMA or target.get("smoke_test") or target.get("evaluated_split") != "test":
        raise ValueError("Transfer needs a current source bundle and a complete target test evaluation")
    if source["artifacts"] == target["artifact_sha256"]:
        raise ValueError("Source and target must have different retrieval artifacts")
    source_masked = "masked_retriever" in source["artifacts"]
    target_masked = "masked_retriever" in target["artifact_sha256"]
    if source_masked != target_masked:
        raise ValueError("Transfer needs matching feature semantics on both retrievers")

    predictions = args.target_evaluation / "predictions.jsonl"
    rows = read_rows([predictions])
    report = {
        "protocol": "frozen source gate and source threshold; target retriever",
        "source_bundle_sha256": content_hash(args.source_bundle),
        "target_predictions_sha256": content_hash(predictions),
        "target_contract": target["contract"],
        "gate_comparison": evaluate(rows, source, seed=42),
    }
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
