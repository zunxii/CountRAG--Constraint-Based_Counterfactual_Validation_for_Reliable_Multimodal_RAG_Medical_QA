"""Run the same calibrated concept predictor used by current-model evaluation."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from configs.eval_contract import load_eval_contract
from core.kb.image_loader import content_hash
from core.reasoning.counterfactuals.model_stack import (
    DEFAULT_CALIBRATION, ConceptModelStack,
)
from core.reasoning.counterfactuals.orchestrator import CounterfactualReasoner


def main(*, explain=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-text", required=True)
    parser.add_argument("--query-image", required=True)
    parser.add_argument("--contract", default="configs/evaluation_contract.yaml")
    parser.add_argument("--kb-dir")
    parser.add_argument("--device")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    args = parser.parse_args()
    if not args.calibration.is_file():
        parser.error(f"Calibration {args.calibration} is missing. Run eval-current first.")
    calibration = json.loads(args.calibration.read_text())

    contract = load_eval_contract(args.contract)
    stack = ConceptModelStack(contract, kb_dir=args.kb_dir, device=args.device)
    runner = stack.make_runner(calibration)
    explainer = None
    if explain:
        from core.reasoning.counterfactuals.explanation.gemini_explainer import (
            GeminiCounterfactualExplainer,
        )
        explainer = GeminiCounterfactualExplainer(api_key=os.getenv("GEMINI_API_KEY"))

    path = stack.resolve_image(args.query_image)
    question = args.query_text.strip()
    if not question:
        parser.error("Query text must be nonempty")
    with torch.inference_mode():
        image = stack.encoder.encode_image_batch([stack.image_loader.load(path)])
        text = stack.encoder.encode_text_batch([question])
    reasoner = CounterfactualReasoner(runner, explainer=explainer)
    output = reasoner.run(image, text, noise_seed=stack.noise_seed(content_hash(path), question))
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
