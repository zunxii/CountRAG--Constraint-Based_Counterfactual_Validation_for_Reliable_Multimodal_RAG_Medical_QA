"""Rank the same training-label vocabulary with a pinned local MedGemma model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from configs.eval_contract import load_eval_contract
from core.kb.image_loader import ImageLoader, content_hash, resolve_image_path
from scripts.training.train_reliability import risk_at_coverage, weights
from scripts.utils.eval_query_loader import EvaluationQueryDataset


def answer_score(model, prefix, completion):
    input_ids = prefix["input_ids"]
    length = len(completion)
    ids = torch.tensor([completion], dtype=input_ids.dtype, device=input_ids.device)
    values = dict(prefix)
    values["input_ids"] = torch.cat((input_ids, ids), dim=1)
    for name in ("attention_mask", "mm_token_type_ids", "token_type_ids"):
        if name in values:
            fill = 1 if name == "attention_mask" else 0
            values[name] = torch.cat((values[name], values[name].new_full((1, length), fill)), dim=1)
    start = input_ids.shape[1] - 1
    logits = model(**values, use_cache=False, logits_to_keep=length + 1).logits[0]
    if len(logits) == values["input_ids"].shape[1]:
        logits = logits[start:start + length]
    else:
        logits = logits[:length]
    log_probabilities = logits.float().log_softmax(dim=-1)
    return float(log_probabilities.gather(1, ids.T).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--model", required=True, help="MedGemma checkpoint or local snapshot")
    parser.add_argument("--revision", required=True, help="Pinned model revision for reproducibility")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    contract = load_eval_contract(args.contract)
    paths = contract["paths"]
    train_path = paths["train_split_csv"]
    eval_path = paths["dev_split_csv" if args.split == "dev" else "eval_split_csv"]
    hashes = contract["study"]["manifests_sha256"]
    if content_hash(train_path) != hashes["train"] or content_hash(eval_path) != hashes[args.split]:
        raise ValueError("The manifests differ from the study contract")
    train = EvaluationQueryDataset(train_path).queries
    rows = EvaluationQueryDataset(eval_path).queries
    if {row["group_id"] for row in train} & {row["group_id"] for row in rows}:
        raise ValueError("Study train and evaluation groups overlap")
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("Use a positive smoke-test limit")
        rows = rows[:args.limit]
    labels = sorted({row["diagnosis_label"] for row in train})
    root = Path(paths["image_root"])
    loader = ImageLoader(root)
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(args.model, revision=args.revision,
                                                        dtype=dtype).to(args.device).eval()
    candidates = {label: processor.tokenizer.encode(label, add_special_tokens=False) for label in labels}
    if not all(candidates.values()):
        raise ValueError("Every candidate must have a valid tokenization")
    prompt = "Answer this medical image question with a single short label. Question: "
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rankings = []
    with torch.inference_mode(), (args.output_dir / "predictions.jsonl").open("x") as stream:
        for row in rows:
            image = loader.load(resolve_image_path(root, row["image_path"]))
            chat = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt + row["question"]},
            ]}]
            prefix = processor.apply_chat_template(chat, tokenize=True, return_dict=True,
                                                   return_tensors="pt", add_generation_prompt=True)
            prefix = {
                key: value.to(args.device, dtype=dtype if value.is_floating_point() else value.dtype)
                if isinstance(value, torch.Tensor) else value
                for key, value in prefix.items()
            }
            scores = {label: answer_score(model, prefix, tokens) for label, tokens in candidates.items()}
            ranking = sorted(scores, key=scores.get, reverse=True)
            rankings.append((ranking[0] != row["diagnosis_label"], -scores[ranking[0]]))
            stream.write(json.dumps({
                "query_id": row["query_id"], "evaluation_group": row["group_id"],
                "reference_category": row["diagnosis_label"], "category_scores": scores,
            }, allow_nan=False) + "\n")
    error, uncertainty = np.asarray(rankings).T
    sample_weights = weights([row["group_id"] for row in rows])
    summary = {
        "model": args.model, "revision": args.revision, "scoring": "mean continuation log probability",
        "split": args.split, "smoke_test": args.limit is not None, "queries": len(rows),
        "group_weighted_recall_at_1": float(np.average(1 - error, weights=sample_weights)),
        "group_weighted_risk_at_70": risk_at_coverage(error, uncertainty, sample_weights),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
