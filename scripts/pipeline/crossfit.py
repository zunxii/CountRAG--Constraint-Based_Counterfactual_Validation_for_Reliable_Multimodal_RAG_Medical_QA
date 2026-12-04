"""Build group-disjoint out-of-fold predictions for reliability training."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
import subprocess
import sys
from uuid import uuid4

import yaml
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from configs.eval_contract import load_eval_contract
from core.kb.image_loader import content_hash
from scripts.utils.study_data import write_splits


def candidates(rows, seed):
    labels = [row["category"] for row in rows]
    group_ids = [row["group_id"] for row in rows]
    for train, heldout in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(rows, labels, group_ids):
        yield [rows[i] for i in train], [rows[i] for i in heldout]


def make_folds(rows, seed, require_full_label_space=True):
    categories = {row["category"] for row in rows}
    for attempt in range(32):
        folds = []
        for trainval, test in candidates(rows, seed + attempt):
            if require_full_label_space and {row["category"] for row in trainval} != categories:
                break
            inner = next((
                (train, dev) for train, dev in candidates(trainval, seed + attempt)
                if not require_full_label_space or {row["category"] for row in train} == categories
            ), None)
            if inner is None:
                break
            folds.append(dict(zip(("train", "dev", "test"), (*inner, test), strict=True)))
        if len(folds) == 5:
            return folds
    raise ValueError("Cannot construct five folds with training coverage for every category")


def make_image_stratified_folds(rows, seed):
    labels = defaultdict(set)
    for row in rows:
        labels[row["group_id"]].add(row["category"])
    if any(len(categories) != 1 for categories in labels.values()):
        raise ValueError("Image-group stratification requires one category per group")
    groups = sorted(labels)
    categories = [next(iter(labels[group])) for group in groups]
    if any(count < 5 for count in Counter(categories).values()):
        raise ValueError("Five stratified folds need at least five groups per category")
    folds = []
    for number, (fit_indices, held_indices) in enumerate(
            StratifiedKFold(5, shuffle=True, random_state=seed).split(groups, categories)):
        by_category = defaultdict(list)
        for index in fit_indices:
            by_category[categories[index]].append(groups[index])
        rng = Random(seed + number)
        validation = {group for choices in by_category.values()
                      for group in rng.sample(choices, max(1, round(len(choices) / 5)))}
        heldout = {groups[index] for index in held_indices}
        fold = {"train": [], "dev": [], "test": []}
        for row in rows:
            group = row["group_id"]
            split = "test" if group in heldout else "dev" if group in validation else "train"
            fold[split].append(row)
        folds.append(fold)
    return folds


def fold_contract(source, folder, splits, paired_folder=None):
    contract = load_eval_contract(source)
    contract.pop("_contract_path", None)
    manifests = folder / "manifests"
    write_splits(manifests, splits)
    contract["paths"].update(
        train_split_csv=str(manifests / "train.csv"),
        dev_split_csv=str(manifests / "dev.csv"),
        eval_split_csv=str(manifests / "test.csv"),
        eval_queries_csv=str(manifests / "test.csv"),
        outputs_root=str(folder),
        kb_concept_dir=str(folder / "kb"),
        kb_dir=str(folder / "kb"),
        models={"lora_dir": str(folder / "models/lora"),
                "fusion_model_file": str(folder / "models/fusion/fusion.pt")},
    )
    contract["study"]["source_model_contract"] = None
    contract["study"]["manifests_sha256"] = {name: content_hash(manifests / f"{name}.csv") for name in splits}
    if paired_folder is not None:
        paired = load_eval_contract(paired_folder / "contract.yaml")
        if paired["study"]["manifests_sha256"] != contract["study"]["manifests_sha256"]:
            raise ValueError("The paired LoRA adapter was trained on a different fold")
        contract["paths"]["models"]["lora_dir"] = paired["paths"]["models"]["lora_dir"]
    (folder / "contract.yaml").write_text(yaml.safe_dump(contract, sort_keys=False))


def quarantine_incomplete(directory, required):
    if directory.is_dir() and any(not (directory / name).is_file() for name in required):
        backup = directory.with_name(f"{directory.name}.incomplete-{uuid4().hex[:8]}")
        directory.rename(backup)
        print(f"Preserved incomplete output in {backup}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--lora-epochs", type=int, required=True)
    parser.add_argument("--masked-retriever", action="store_true")
    parser.add_argument("--group-stratified", action="store_true",
                        help="Stratify by category on unique image groups")
    parser.add_argument("--candidate-probes", action="store_true",
                        help="Save full candidate probe scores from the concept retriever")
    parser.add_argument("--fusion-epochs", type=int, required=True)
    args = parser.parse_args()
    if args.masked_retriever and args.candidate_probes:
        parser.error("Candidate probe export uses the concept retriever")
    source = args.contract.resolve()
    root = args.output.resolve()
    contract = load_eval_contract(source)
    train_manifest = Path(contract["paths"]["train_split_csv"])
    study = contract["study"]
    if content_hash(train_manifest) != study["manifests_sha256"]["train"]:
        raise ValueError("Training manifest changed")
    with train_manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    split_seed = study.get("split_seed", contract["environment"]["seed"])
    splits = (make_image_stratified_folds(rows, split_seed) if args.group_stratified else
              make_folds(rows, split_seed, require_full_label_space=study["dataset"] != "slake"))
    root.mkdir(parents=True, exist_ok=True)
    identity = {
        "contract_sha256": content_hash(source),
        "lora_epochs": args.lora_epochs, "fusion_epochs": args.fusion_epochs, "batch_size": args.batch_size,
    }
    if args.masked_retriever:
        identity["masked_retriever"] = True
    if args.group_stratified:
        identity["group_stratified"] = True
    if args.candidate_probes:
        identity["candidate_probes"] = True
    settings = root / "settings.json"
    if settings.exists():
        if json.loads(settings.read_text()) != identity:
            raise ValueError("Cross-fit settings changed. Use a fresh output directory")
    else:
        settings.write_text(json.dumps(identity, indent=2) + "\n")

    paired_root = root.parent / "crossfit"
    paired_complete = paired_root / "complete.json"
    reuse_paired = args.masked_retriever and paired_complete.is_file()
    if reuse_paired:
        completed = json.loads(paired_complete.read_text())
        if any(completed[key] != value for key, value in identity.items() if key != "masked_retriever"):
            raise ValueError("The paired cross-fit used different settings")
    predictions = {}
    for number, fold in enumerate(splits):
        print(f"Cross-fit fold {number + 1}/{len(splits)}", flush=True)
        folder = root / f"fold-{number}"
        if not (folder / "contract.yaml").exists():
            fold_contract(source, folder, fold, (paired_root / folder.name) if reuse_paired else None)
        adapter = Path(load_eval_contract(folder / "contract.yaml")["paths"]["models"]["lora_dir"])
        if adapter == folder / "models/lora":
            quarantine_incomplete(adapter, ("adapter_model.safetensors", "training_history.json"))
        output = folder / "evaluation" / ("constraint_probes" if args.candidate_probes else "test")
        required = ("summary.json", "predictions.jsonl")
        quarantine_incomplete(output, required if args.candidate_probes else (*required, "calibration.json"))
        if args.masked_retriever:
            fold_path = folder / "contract.yaml"
            base_arguments = [sys.executable, "-m", "scripts.evaluation.current_model",
                              "--device", args.device, "--batch-size", str(args.batch_size),
                              "--masked-retriever", str(folder / "models/masked_ranker.pt"),
                              "--contract", str(fold_path), "--split", "test", "--output-dir", str(output)]
            artifacts = {
                "lora": adapter / "adapter_model.safetensors",
                "masked-ranker": folder / "models/masked_ranker.pt",
            }
        else:
            quarantine_incomplete(folder / "models/fusion", ("fusion.pt", "training_history.json"))
            quarantine_incomplete(folder / "kb", ("build_inputs.json", "concept_index.faiss"))
            artifacts = {
                "lora": adapter / "adapter_model.safetensors",
                "fusion": folder / "models/fusion/fusion.pt",
                "kb": folder / "kb/build_inputs.json",
            }
            if not args.candidate_probes:
                artifacts["eval"] = output / "summary.json"
        stages = [stage for stage, path in artifacts.items() if not path.is_file()]
        if stages:
            subprocess.run(
                [sys.executable, "main.py", "study", "--dataset", study["dataset"],
                 "--run-dir", str(folder), "--device", args.device, "--batch-size", str(args.batch_size),
                 "--lora-epochs", str(args.lora_epochs), "--fusion-epochs", str(args.fusion_epochs),
                 "--stages", *stages],
                check=True,
            )
        if args.masked_retriever and not (output / "summary.json").exists():
            subprocess.run(base_arguments, check=True)
        if args.candidate_probes and not (output / "summary.json").exists():
            subprocess.run([sys.executable, "-m", "scripts.evaluation.cache_candidate_probes",
                            "--contract", str(folder / "contract.yaml"), "--device", args.device,
                            "--batch-size", str(args.batch_size), "--output", str(output)], check=True)
        path = output / "predictions.jsonl"
        predictions[str(path.relative_to(root))] = content_hash(path)
    (root / "complete.json").write_text(json.dumps({**identity, "predictions_sha256": predictions}, indent=2) + "\n")


if __name__ == "__main__":
    main()
