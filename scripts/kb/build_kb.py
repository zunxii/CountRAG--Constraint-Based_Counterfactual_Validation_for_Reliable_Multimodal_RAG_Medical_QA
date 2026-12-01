"""
Main KB builder - 
Usage:
    python scripts/kb/build_kb.py --mode flat      # Original flat KB
    python scripts/kb/build_kb.py --mode concept   # NEW concept KB
"""
import json
import torch
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from core.kb.builder import KBBuilder
from core.kb.image_loader import content_hash
from core.embeddings.biomedclip import BioMedCLIPEncoder
from core.fusion.adaptive_fusion import AdaptiveFusion
from configs.eval_contract import model_artifact_paths
from configs.kb_config import KB_BUILD_CONFIG


def main():
    parser = argparse.ArgumentParser(description="Build Knowledge Base")
    parser.add_argument(
        "--mode",
        choices=["flat", "concept"],
        default="concept",
        help="KB architecture: flat (original) or concept (new, recommended)"
    )
    parser.add_argument(
        "--aggregation",
        choices=["mean", "max", "weighted"],
        default="mean",
        help="Image aggregation method for concept mode"
    )
    parser.add_argument(
        "--output-suffix",
        default="",
        help="Suffix for output directory (e.g., '_v2')"
    )
    parser.add_argument("--train-csv", default=KB_BUILD_CONFIG["csv_path"])
    parser.add_argument("--image-root", default=KB_BUILD_CONFIG["image_root"])
    parser.add_argument("--output-dir")
    parser.add_argument("--device", default=KB_BUILD_CONFIG["device"])
    parser.add_argument("--lora-dir", default=KB_BUILD_CONFIG["lora_path"])
    parser.add_argument("--fusion-file", default=KB_BUILD_CONFIG["fusion_path"])
    parser.add_argument("--group-by-category", action="store_true")
    args = parser.parse_args()
    
    output_dir = args.output_dir or KB_BUILD_CONFIG["output_dir"]
    if args.output_dir is None and args.mode == "concept":
        output_dir = output_dir.replace("_v2", "_concept" + args.output_suffix)

    fusion = AdaptiveFusion()
    fusion.load_state_dict(torch.load(args.fusion_file, map_location=args.device, weights_only=True))
    fusion.eval()
    encoder = BioMedCLIPEncoder(device=args.device, lora_path=args.lora_dir)
    print("✓ Models loaded")
    
    # Build KB
    print(f"\n[2/3] Building {args.mode} KB...")
    builder = KBBuilder(
        image_encoder=encoder,
        text_encoder=encoder,
        fusion_model=fusion,
        output_dir=output_dir,
        image_root=args.image_root,
        device=args.device,
        mode=args.mode,
        aggregation_method=args.aggregation,
        group_by_category=args.group_by_category,
    )
    
    builder.build(args.train_csv)
    if args.group_by_category:
        model_files = model_artifact_paths(args.lora_dir, args.fusion_file)
        provenance = {
            "train_manifest_sha256": content_hash(args.train_csv),
            "model_sha256": {name: content_hash(path) for name, path in model_files.items()},
        }
        (Path(output_dir) / "build_inputs.json").write_text(json.dumps(provenance, indent=2) + "\n")
    
    # Verify
    print("\n[3/3] Verifying KB...")
    from core.retrieval.retriever import KBRetriever
    
    retriever = KBRetriever(output_dir)
    stats = retriever.get_statistics()
    
    print("\nKB Statistics:")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")
    
    print(f"\n✓ BUILD COMPLETE")
    print(f"✓ Saved to: {output_dir}")


if __name__ == "__main__":
    main()
