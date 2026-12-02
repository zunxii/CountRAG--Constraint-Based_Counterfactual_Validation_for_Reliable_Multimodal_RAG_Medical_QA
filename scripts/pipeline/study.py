"""Run one isolated study with shared manifests, model settings and outputs."""

import shlex
import subprocess
import sys
from pathlib import Path

import yaml

from configs.eval_contract import load_eval_contract
from core.kb.image_loader import content_hash


STAGES = ("prepare", "lora", "fusion", "kb", "kb-flat", "eval-dev", "masked-ranker", "selective-ranker", "gate-features", "crossfit", "train-gate", "eval", "eval-gate")
DEFAULT_STAGES = {
    "clipsyntel": ("prepare", "lora", "fusion", "kb", "eval-dev"),
    "slake": ("prepare", "lora", "masked-ranker"),
    "pad-ufes-20": ("prepare", "kb", "eval-dev"),
}


def add_arguments(parser):
    parser.add_argument("--dataset", choices=DEFAULT_STAGES, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, help="Source CSV for the prepare stage")
    parser.add_argument("--duplicate-pairs", type=Path, help="Reviewed near-duplicate CSV with left and right image paths")
    parser.add_argument("--image-root", type=Path, help="Directory containing the source images")
    parser.add_argument("--reuse-models-from", type=Path, help="Contract of a completed source study")
    parser.add_argument("--device", help="Defaults to cuda for a new study")
    parser.add_argument("--stages", nargs="+", choices=STAGES,
                        help="Default ends at development evaluation. Request eval for the test split.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, help="Hold split assignments fixed when changing the training seed")
    parser.add_argument("--balance-image-groups", action="store_true",
                        help="Prepare CLIPSyntel with per-category image group quotas")
    parser.add_argument("--dry-run", action="store_true", help="Print commands for an already prepared study")
    parser.add_argument("--lora-epochs", type=int, default=15)
    parser.add_argument("--fusion-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--masked-retriever", action="store_true", help="Use the supervised masked prototype retriever for gate stages")
    parser.add_argument("--eval-limit", type=int, help="Smoke test only")


def prepare(args, root):
    from scripts.utils.study_data import balanced_image_splits, grouped_splits, official_splits, read_dataset, write_splits

    if root.exists():
        raise FileExistsError(f"{root} already exists. Omit prepare to continue a study.")
    default_metadata = Path("data/raw/clipsyntel.csv") if args.dataset == "clipsyntel" else None
    default_images = Path("data/images") if args.dataset == "clipsyntel" else None
    metadata = args.metadata or default_metadata
    image_root = args.image_root or default_images
    if metadata is None or image_root is None:
        raise ValueError("This dataset needs --metadata and --image-root")

    contract = load_eval_contract()
    contract.pop("_contract_path", None)
    contract["environment"].update(device=args.device or "cuda", seed=args.seed)
    lora = root / "models" / "lora"
    fusion = root / "models" / "fusion" / "fusion.pt"
    source = args.reuse_models_from
    if args.dataset == "pad-ufes-20" and source is None:
        raise ValueError("Provide the source study contract with --reuse-models-from")
    if source is not None:
        source_models = load_eval_contract(source)["paths"]["models"]
        lora = Path(source_models["lora_dir"]).resolve()
        fusion = Path(source_models["fusion_model_file"]).resolve()
        missing = [path for path in (lora / "adapter_model.safetensors", fusion) if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing source model artifacts: {missing}")

    manifest_dir = root / "manifests"
    paths = contract["paths"]
    paths.update(
        raw_csv=str(metadata.resolve()),
        train_split_csv=str(manifest_dir / "train.csv"),
        dev_split_csv=str(manifest_dir / "dev.csv"),
        eval_split_csv=str(manifest_dir / "test.csv"),
        eval_queries_csv=str(manifest_dir / "test.csv"),
        image_root=str(image_root.resolve()),
        kb_concept_dir=str(root / "kb"),
        kb_flat_dir=str(root / "kb_flat"),
        kb_dir=str(root / "kb"),
        outputs_root=str(root),
        models={
            "lora_dir": str(lora),
            "fusion_model_file": str(fusion),
        },
    )
    contract["study"] = {
        "dataset": args.dataset,
        "protocol": "group-disjoint train, development and test splits",
        "source_model_contract": str(source.resolve()) if source else None,
        "reviewed_duplicate_pairs_sha256": content_hash(args.duplicate_pairs) if args.duplicate_pairs else None,
        "near_duplicate_detection": bool(args.duplicate_pairs),
    }

    rows = read_dataset(args.dataset, metadata, image_root, args.duplicate_pairs)
    split_seed = args.seed if args.split_seed is None else args.split_seed
    contract["study"]["split_seed"] = split_seed
    if args.balance_image_groups:
        splits = balanced_image_splits(rows, split_seed)
        contract["study"]["protocol"] = "category-stratified, image-group-disjoint train, development and test splits"
        unique_instances = {}
        for row in splits["train"]:
            key = (row["image_hash"], row["category"], row["context"], row["description"])
            unique_instances.setdefault(key, row)
        paths["flat_kb_train_csv"] = str(manifest_dir / "flat_kb_train.csv")
        manifests = {**splits, "flat_kb_train": list(unique_instances.values())}
    else:
        splits = official_splits(rows) if args.dataset == "slake" else grouped_splits(rows, split_seed)
        manifests = splits
    write_splits(manifest_dir, manifests)
    contract["study"]["manifests_sha256"] = {
        name: content_hash(manifest_dir / f"{name}.csv") for name in manifests
    }
    (root / "contract.yaml").write_text(yaml.safe_dump(contract, sort_keys=False))
    for name, subset in splits.items():
        print(f"{name}: {len(subset)} rows, {len({row['group_id'] for row in subset})} groups", flush=True)


def run(args):
    if args.batch_size < 2 or args.lora_epochs < 1 or args.fusion_epochs < 1:
        raise ValueError("Use at least one epoch and a batch size of at least two")
    root = args.run_dir.resolve()
    stages = args.stages or DEFAULT_STAGES[args.dataset]
    if len(set(stages)) != len(stages) or list(stages) != sorted(stages, key=STAGES.index):
        raise ValueError(f"Run each requested stage once in this order: {', '.join(STAGES)}")
    if args.balance_image_groups and (args.dataset != "clipsyntel" or "prepare" not in stages):
        raise ValueError("Image-group balancing is a CLIPSyntel preparation option")
    if args.dry_run and "prepare" in stages:
        raise ValueError("Prepare the manifests first, then use --dry-run to list later commands")
    if args.reuse_models_from and {"lora", "fusion"}.intersection(stages):
        raise ValueError("Omit lora and fusion when reusing source models")
    if "prepare" in stages:
        prepare(args, root)

    contract_path = root / "contract.yaml"
    contract = load_eval_contract(contract_path)
    if contract.get("study", {}).get("dataset") != args.dataset:
        raise ValueError("The dataset does not match the existing study contract")
    if contract["study"]["source_model_contract"] and {"lora", "fusion"}.intersection(stages):
        raise ValueError("This study reuses source checkpoints. Use a fresh run for training")
    paths = contract["paths"]
    for name, field in (("train", "train_split_csv"), ("dev", "dev_split_csv"), ("test", "eval_split_csv")):
        if content_hash(paths[field]) != contract["study"]["manifests_sha256"][name]:
            raise ValueError(f"The {name} manifest changed. Prepare a fresh study.")
    device = args.device or contract["environment"]["device"]
    lora = Path(paths["models"]["lora_dir"])
    fusion = Path(paths["models"]["fusion_model_file"])
    kb = Path(paths["kb_concept_dir"])
    train = ["--train-csv", paths["train_split_csv"], "--image-root", paths["image_root"], "--device", device]
    training = [
        *train, "--dev-csv", paths["dev_split_csv"], "--batch-size", args.batch_size,
        "--seed", contract["environment"]["seed"],
    ]
    eval_args = ["--contract", contract_path, "--device", device, "--batch-size", args.batch_size]
    masked = root / "models" / "masked_ranker.pt"
    suffix = "_masked" if args.masked_retriever else ""
    gate_file = root / f"gate{suffix}.json"
    gate_inputs = root / "evaluation" / f"gate_dev_input{suffix}"
    crossfit_root = root / f"crossfit{suffix}"
    gate_eval_args = [*eval_args, "--masked-retriever", masked] if args.masked_retriever else eval_args
    gate_retriever_file = masked if args.masked_retriever else kb / "concept_index.faiss"
    if args.eval_limit is not None:
        eval_args += ["--limit", args.eval_limit]

    def execute(module, options):
        command = [sys.executable, "-m", module, *map(str, options)]
        if args.dry_run:
            print(shlex.join(command), flush=True)
        else:
            subprocess.run(command, check=True)

    def launch(module, output, options, requires=()):
        if args.dry_run:
            execute(module, options)
            return
        if output.exists():
            raise FileExistsError(f"{output} already exists. Choose fresh output or skip its stage.")
        for path in requires:
            if not path.is_file():
                raise FileNotFoundError(f"Required input is missing: {path}")
        execute(module, options)

    for stage in stages:
        if stage == "lora":
            launch("scripts.training.train_lora", lora, [
                *training, "--epochs", args.lora_epochs, "--output-dir", lora,
                "--plots-dir", root / "training_plots" / "lora",
                *(["--min-clinical-length", 1] if args.dataset == "slake" else []),
            ])
        elif stage == "fusion":
            launch("scripts.training.train_fusion", fusion.parent, [
                *training, "--epochs", args.fusion_epochs, "--output-path", fusion,
                "--lora-dir", lora, "--plots-dir", root / "training_plots" / "fusion",
            ], requires=(lora / "adapter_model.safetensors",))
        elif stage in {"kb", "kb-flat"}:
            mode = "concept" if stage == "kb" else "flat"
            output = kb if mode == "concept" else root / "kb_flat"
            manifest = paths["train_split_csv"]
            if mode == "flat" and "flat_kb_train_csv" in paths:
                manifest = paths["flat_kb_train_csv"]
                if content_hash(manifest) != contract["study"]["manifests_sha256"]["flat_kb_train"]:
                    raise ValueError("The flat KB training manifest changed. Prepare a fresh study.")
            launch("scripts.kb.build_kb", output, [
                "--train-csv", manifest, "--image-root", paths["image_root"], "--device", device,
                "--output-dir", output, "--lora-dir", lora, "--fusion-file", fusion, "--mode", mode,
                *(["--group-by-category", "--aggregation", "mean"] if mode == "concept" else []),
            ], requires=(lora / "adapter_model.safetensors", fusion))
        elif stage in {"masked-ranker", "selective-ranker"}:
            output = masked if stage == "masked-ranker" else root / "models" / "selective_ranker.pt"
            launch("scripts.training.train_masked_retriever", output, [
                "--contract", contract_path, "--device", device, "--output", output, "--batch-size", args.batch_size,
                *(["--selective"] if stage == "selective-ranker" else []),
            ], requires=(lora / "adapter_model.safetensors",))
        elif stage == "gate-features":
            if args.eval_limit is not None:
                raise ValueError("Gate training requires the full development split")
            launch("scripts.evaluation.current_model", gate_inputs, [
                *gate_eval_args, "--split", "dev", "--output-dir", gate_inputs,
            ], requires=(gate_retriever_file,))
        elif stage == "crossfit":
            execute("scripts.pipeline.crossfit", [
                "--contract", contract_path, "--output", crossfit_root,
                "--device", device, "--batch-size", args.batch_size,
                "--lora-epochs", args.lora_epochs, "--fusion-epochs", args.fusion_epochs,
                *(["--masked-retriever"] if args.masked_retriever else []),
            ])
        elif stage == "train-gate":
            launch("scripts.training.train_reliability", gate_file, [
                "--contract", contract_path, "--crossfit", crossfit_root,
                "--development", gate_inputs, "--output", gate_file, "--device", device,
                "--seed", contract["environment"]["seed"],
            ])
        elif stage == "eval-gate":
            if args.eval_limit is not None:
                raise ValueError("Gate evaluation requires the full held-out split")
            output = root / "evaluation" / f"gate_test{suffix}"
            launch("scripts.evaluation.current_model", output, [
                *gate_eval_args, "--split", "test", "--output-dir", output,
                "--gate-bundle", gate_file,
            ], requires=(gate_retriever_file, gate_file))
        elif stage in {"eval-dev", "eval"}:
            split = "dev" if stage == "eval-dev" else "test"
            output = root / "evaluation" / (f"{split}_smoke" if args.eval_limit is not None else split)
            launch("scripts.evaluation.current_model", output, [
                *eval_args, "--split", split, "--output-dir", output,
            ], requires=(kb / "concept_index.faiss",))
