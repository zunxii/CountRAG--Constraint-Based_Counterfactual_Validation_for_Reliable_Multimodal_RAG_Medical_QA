import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from configs.eval_contract import load_eval_contract
from scripts.evaluation.retrieval.evaluator import RetrievalEvaluator


def main():
    parser = argparse.ArgumentParser(description="Retrieval evaluation using locked contract")
    parser.add_argument("--contract", default="configs/evaluation_contract.yaml")
    parser.add_argument("--kb-dir", type=Path)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    contract = load_eval_contract(args.contract)
    if args.kb_dir is not None:
        config = json.loads((args.kb_dir / "kb_config.json").read_text())
        mode = config.get("mode", "flat")
        if mode not in {"flat", "concept"}:
            parser.error(f"Unsupported knowledge-base mode: {mode}")
        contract["paths"][f"kb_{mode}_dir"] = str(args.kb_dir)
    output_dir = args.output_dir or contract["paths"]["retrieval_eval_dir"]
    device = args.device or contract["environment"]["device"]

    evaluator = RetrievalEvaluator(
        contract=contract,
        output_dir=output_dir,
        device=device,
    )
    evaluator.run_all_evaluations()
    evaluator.save_results()


if __name__ == "__main__":
    main()
