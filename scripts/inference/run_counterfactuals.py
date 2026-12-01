"""Run the same calibrated concept predictor used by current-model evaluation."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from PIL import UnidentifiedImageError

from configs.eval_contract import load_eval_contract
from core.kb.image_loader import content_hash
from core.reasoning.counterfactuals.model_stack import (
    DEFAULT_CALIBRATION, ConceptModelStack,
)
from core.reasoning.counterfactuals.orchestrator import CounterfactualReasoner
from core.reasoning.counterfactuals.reliability import (
    ReliabilityGate, decide_for_embeddings, evaluate_probes, reliability_features, score_input_probes,
)
from core.reasoning.counterfactuals.input_probes import IMAGE_PROBES, truncate_text
from core.reasoning.counterfactuals.stability.runner import gate_decision


class LearnedRunner:
    def __init__(self, stack, calibration, gate, replacements):
        self.stack = stack
        self.runner = stack.make_runner(calibration)
        self.zero_runner = stack.make_runner(calibration, perturbation_reference="zero")
        self.gate = gate
        self.replacements = replacements

    def run(self, image, text, *, noise_seed=None):
        if not torch.isfinite(image).all() or not torch.isfinite(text).all():
            decision = gate_decision(None, {"invalid_embedding": True})
            return {"decision": decision, "constraints": {}, "retrieved": []}
        result, zero, image_only, text_only = evaluate_probes(
            self.stack, self.runner, self.zero_runner, image, text, noise_seed,
        )
        extra = score_input_probes(self.stack, self.runner, image, text, self.replacements)
        features = reliability_features(result, zero, image_only, text_only, extra)
        candidate = result["baseline_distribution"]["top_label"]
        result["decision"] = decide_for_embeddings(self.gate, candidate, features, image, text)
        result["reliability_features"] = features
        return result


class LazyExplainer:
    def explain(self, output):
        from core.reasoning.counterfactuals.explanation.gemini_explainer import (
            GeminiCounterfactualExplainer,
        )
        return GeminiCounterfactualExplainer(api_key=os.getenv("GEMINI_API_KEY")).explain(output)


def main(*, explain=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-text", default="")
    parser.add_argument("--query-image")
    parser.add_argument("--contract", default="configs/evaluation_contract.yaml")
    parser.add_argument("--kb-dir")
    parser.add_argument("--device")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--gate-bundle", type=Path)
    parser.add_argument("--masked-retriever", type=Path)
    args = parser.parse_args()
    question = args.query_text.strip()
    if not question and not args.query_image:
        print(json.dumps({"decision": gate_decision(None, {"missing_modalities": True})}, indent=2))
        return
    if not (question and args.query_image) and not args.masked_retriever:
        parser.error("Both modalities are required with the legacy retriever")
    bundle = json.loads(args.gate_bundle.read_text()) if args.gate_bundle else None
    if args.calibration:
        calibration = json.loads(args.calibration.read_text())
    elif bundle:
        calibration = bundle["retrieval_calibration"]
    else:
        calibration = json.loads(DEFAULT_CALIBRATION.read_text())

    contract = load_eval_contract(args.contract)
    stack = ConceptModelStack(contract, kb_dir=args.kb_dir, device=args.device, masked_retriever=args.masked_retriever)
    replacements = {}
    if bundle:
        if bundle["contract_sha256"] != content_hash(args.contract):
            raise ValueError("Gate bundle belongs to a different study contract")
        gate = ReliabilityGate(bundle, stack.artifacts, contract.get("counterfactual", {}), calibration)
        runner = LearnedRunner(stack, calibration, gate, replacements)
    else:
        runner = stack.make_runner(calibration)
    explainer = LazyExplainer() if explain else None

    try:
        path = stack.resolve_image(args.query_image) if args.query_image else None
        raw = stack.image_loader.load(path) if path else None
    except (FileNotFoundError, UnidentifiedImageError, OSError):
        print(json.dumps({"decision": gate_decision(None, {"invalid_image": True})}, indent=2))
        return
    with torch.inference_mode():
        image = stack.encoder.encode_image_batch([raw]) if raw else None
        text = stack.encoder.encode_text_batch([question]) if question else None
        if bundle and stack.has_masked_retrieval and raw and question:
            for name, transform in IMAGE_PROBES.items():
                replacements[name] = stack.encoder.encode_image_batch([transform(raw)])
            replacements["text_truncation"] = stack.encoder.encode_text_batch([truncate_text(question)])
    if image is None:
        image = torch.zeros_like(text)
    if text is None:
        text = torch.zeros_like(image)
    reasoner = CounterfactualReasoner(runner, explainer=explainer)
    output = reasoner.run(image, text, noise_seed=stack.noise_seed(content_hash(path) if path else "", question))
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
