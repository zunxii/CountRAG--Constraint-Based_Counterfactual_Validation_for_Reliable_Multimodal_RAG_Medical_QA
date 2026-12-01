"""Run matched three-seed retrieval and reliability studies on one dataset."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from configs.eval_contract import load_eval_contract
from core.kb.image_loader import content_hash


def launch(arguments, stages, masked=False):
    if stages:
        subprocess.run([*arguments, *(["--masked-retriever"] if masked else []), "--stages", *stages], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("clipsyntel", "slake"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--existing-seed-42", type=Path, help="Reuse an existing study with the same locked splits")
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--duplicate-pairs", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--phase", choices=("development", "heldout"), default="development")
    args = parser.parse_args()

    roots = [args.root / f"seed-{seed}" for seed in (42, 43, 44)]
    if args.existing_seed_42:
        roots[0] = args.existing_seed_42
    expected_splits = None
    for model_seed, root in zip((42, 43, 44), roots, strict=True):
        command = [sys.executable, "main.py", "study", "--dataset", args.dataset, "--run-dir", str(root),
                   "--seed", str(model_seed), "--split-seed", "42", "--device", args.device,
                   "--batch-size", str(args.batch_size)]
        contract_path = root / "contract.yaml"
        if args.phase == "development" and not contract_path.is_file():
            options = {name: getattr(args, name) for name in ("metadata", "image_root", "duplicate_pairs")}
            prepare = [value for name, path in options.items() if path is not None
                       for value in ("--" + name.replace("_", "-"), str(path))]
            launch([*command, *prepare], ["prepare"])
        contract = load_eval_contract(contract_path)
        study = contract["study"]
        if (study["dataset"] != args.dataset or study.get("split_seed", 42) != 42
                or contract["environment"]["seed"] != model_seed):
            raise ValueError(f"Study uses incompatible dataset or seeds: {root}")
        if args.duplicate_pairs and study["reviewed_duplicate_pairs_sha256"] != content_hash(args.duplicate_pairs):
            raise ValueError(f"Duplicate review file changed: {root}")
        manifests = study["manifests_sha256"]
        if expected_splits is not None and manifests != expected_splits:
            raise ValueError("Seed runs must share all three manifests")
        expected_splits = manifests

        if args.phase == "development":
            baseline = {
                "lora": root / "models/lora/training_history.json",
                "fusion": root / "models/fusion/training_history.json",
                "kb": root / "kb/build_inputs.json",
                "gate-features": root / "evaluation/gate_dev_input/summary.json",
                "crossfit": root / "crossfit/complete.json",
                "train-gate": root / "gate.json",
            }
            new = {
                "masked-ranker": root / "models/masked_ranker.pt",
                "gate-features": root / "evaluation/gate_dev_input_masked/summary.json",
                "crossfit": root / "crossfit_masked/complete.json",
                "train-gate": root / "gate_masked.json",
            }
            launch(command, [stage for stage, output in baseline.items() if not output.is_file()])
            launch(command, [stage for stage, output in new.items() if not output.is_file()], masked=True)

    if args.phase == "heldout":
        for root in roots:
            for suffix in ("", "_masked"):
                if not (root / f"gate{suffix}.json").is_file():
                    raise FileNotFoundError(f"Finalize development gates before accessing test: {root}")
        for root in roots:
            bundle = json.loads((root / "gate_masked.json").read_text())
            dev = bundle["development"]
            if dev["selected_risk_at_70_for_selection"] >= dev["comparator_selection_risks_at_70"][bundle["selected_comparator"]]:
                raise ValueError(f"Masked gate did not beat the development comparator: {root}")
        for root in roots:
            command = [sys.executable, "main.py", "study", "--dataset", args.dataset, "--run-dir", str(root),
                       "--device", args.device, "--batch-size", str(args.batch_size)]
            for masked in (False, True):
                suffix = "_masked" if masked else ""
                if not (root / "evaluation" / f"gate_test{suffix}" / "summary.json").is_file():
                    launch(command, ["eval-gate"], masked=masked)
        for masked in (False, True):
            suffix = "_masked" if masked else ""
            output = args.root / f"gate_seed_summary{suffix}.json"
            if not output.exists():
                subprocess.run([sys.executable, "-m", "scripts.evaluation.reliability_seeds", "--study",
                                *map(str, roots), "--output", str(output),
                                *(["--masked-retriever"] if masked else [])], check=True)


if __name__ == "__main__":
    main()
