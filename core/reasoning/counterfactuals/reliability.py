"""Features and portable runtime for a supervised selective retrieval gate."""

import numpy as np
import torch

from .stability.runner import gate_decision
from .stability.stability_metrics import js_divergence


SCHEMA = 3
CONFIDENCE = ("max_probability", "probability_margin", "normalized_entropy")
STATIC = ("concentration", "modality_consistency", "boundary", "support", "distance",
          "log_raw_support", "image_dispersion", "raw_distance")
PROBES = (
    "prototype_text", "prototype_image", "zero_text", "zero_image",
    "image_only", "text_only", "noise_0.01", "noise_0.05", "noise_0.1",
    "image_blur", "image_compression", "text_truncation", "image_swap", "text_swap",
)
TOKEN_FIELDS = ("js", "top_probability_change", "margin_change", "rank_change", "top_flip")


def reliability_features(result, zero, image_only, text_only, extra=None):
    baseline = result["baseline_distribution"]["distribution"]
    candidate = result["baseline_distribution"]["top_label"]
    probabilities = sorted(baseline.values(), reverse=True)
    if len(probabilities) < 2:
        raise ValueError("Reliability scoring requires at least two candidate labels")
    entropy = -sum(value * np.log(value) for value in probabilities if value > 0)
    confidence = [probabilities[0], probabilities[0] - probabilities[1], entropy / np.log(len(probabilities))]
    scores = result["constraints"]["scores"]
    static = [scores[name] for name in (
        "evidence_concentration", "modality_consistency", "decision_boundary_proximity",
        "evidence_diversity", "ood_validity",
    )]
    metadata = result["retrieved"][0]["metadata"] if result["retrieved"] else {}
    support = max(0, metadata.get("unique_image_support", 0))
    static.extend([float(np.log1p(support)), float(metadata.get("image_dispersion", 0)),
                   float(result["query_distance"])])
    variants = {
        "prototype_text": result["no_text_distribution"],
        "prototype_image": result["no_image_distribution"],
        "zero_text": zero["no_text_distribution"],
        "zero_image": zero["no_image_distribution"],
        "image_only": image_only,
        "text_only": text_only,
        **{f"noise_{scale}": output for scale, output in result["noisy_by_scale"].items()},
        **(extra or {}),
    }

    def token(output):
        probabilities = output["distribution"]
        if probabilities.keys() != baseline.keys():
            raise ValueError("All probes must score the same label space")
        top = probabilities[candidate]
        competitor = max(value for label, value in probabilities.items() if label != candidate)
        rank = sum(value > top for value in probabilities.values())
        return [
            js_divergence(baseline, probabilities), top - baseline[candidate],
            top - competitor - confidence[1], rank / (len(probabilities) - 1),
            float(output["top_label"] != candidate),
        ]

    return {
        "confidence": confidence,
        "static": static,
        "tokens": {name: token(variants[name]) for name in PROBES if name in variants},
    }


def feature_vector(features, feature_set):
    vector = list(features["confidence"])
    if feature_set in ("static", "full"):
        static = features["static"]
        vector.extend(static)
        vector.extend([0.0] * (len(STATIC) - len(static)))
    if feature_set in ("probes", "full"):
        for name in PROBES:
            token = features["tokens"].get(name)
            vector.extend([1.0, *token] if token is not None else [0.0] * (1 + len(TOKEN_FIELDS)))
    return np.asarray(vector, dtype=np.float64)


def sigmoid(logits):
    return np.exp(-np.logaddexp(0, -np.asarray(logits)))


def gate_logits(model, vectors):
    values = (np.asarray(vectors) - model["mean"]) / model["scale"]
    if model.get("family") in {"attention", "mean_pool"}:
        baseline, flat_tokens = np.split(values, [len(CONFIDENCE) + len(STATIC)], axis=-1)
        shape = (*baseline.shape[:-1], len(PROBES), 1 + len(TOKEN_FIELDS))
        tokens = flat_tokens.reshape(shape)
        parameters = model["pool"]
        mask = np.asarray(vectors)[..., baseline.shape[-1]:].reshape(shape)[..., 0] > 0
        hidden = np.maximum(tokens[..., 1:] @ parameters["token_weight"]
                            + parameters["token_bias"] + parameters["type_embedding"], 0)
        attention = mask.astype(float)
        if model["family"] == "attention":
            query = baseline @ parameters["query_weight"] + parameters["query_bias"]
            logits = (hidden * query[..., None, :]).sum(axis=-1) / np.sqrt(hidden.shape[-1])
            logits = np.where(mask, logits, -1e30)
            attention *= np.exp(logits - logits.max(axis=-1, keepdims=True))
        attention /= np.maximum(attention.sum(axis=-1, keepdims=True), 1e-12)
        values = np.concatenate((baseline, (hidden * attention[..., None]).sum(axis=-2)), axis=-1)
    for index, (weights, intercept) in enumerate(zip(model["weights"], model["intercepts"], strict=True)):
        values = values @ np.asarray(weights) + intercept
        if index + 1 < len(model["weights"]):
            values = np.maximum(values, 0)
    return np.squeeze(values, axis=-1)


class ReliabilityGate:
    def __init__(self, bundle, artifacts, probe_contract=None, calibration=None):
        if bundle.get("schema") != SCHEMA or bundle.get("artifacts") != artifacts:
            raise ValueError("Gate model is incompatible with the retriever or knowledge base")
        if probe_contract is not None and bundle.get("probe_contract") != probe_contract:
            raise ValueError("Gate model was trained with a different probe configuration")
        if calibration is not None and bundle.get("retrieval_calibration") != calibration:
            raise ValueError("Gate model requires its bundled retrieval calibration")
        self.model = bundle["models"][bundle["selected_model"]]
        self.threshold = self.model["threshold"]
        scale = np.asarray(self.model["scale"])
        calibration = [self.model["calibration_slope"], self.model["calibration_intercept"]]
        if not (0 <= self.threshold <= 1 and np.isfinite(calibration).all()
                and np.isfinite(scale).all() and np.all(scale > 0)):
            raise ValueError("The learned gate has invalid normalization or calibration")


    def decide(self, candidate, features):
        excluded = self.model.get("excluded_probes", ())
        if excluded:
            features = {**features, "tokens": {key: value for key, value in features["tokens"].items()
                                                if key not in excluded}}
        vector = feature_vector(features, self.model["feature_set"])
        if not np.isfinite(vector).all():
            return gate_decision(candidate, {"invalid_reliability_features": True})
        logit = gate_logits(self.model, vector)
        risk = float(sigmoid(logit * self.model["calibration_slope"] + self.model["calibration_intercept"]))
        if not np.isfinite(risk):
            return gate_decision(candidate, {"invalid_reliability_score": True})
        decision = gate_decision(candidate, {"learned_error_risk": risk > self.threshold})
        decision["error_probability"] = risk
        return decision


def decide_for_embeddings(gate, candidate, features, image, text):
    if not torch.any(image) or not torch.any(text):
        return gate_decision(candidate, {"single_modality_gate_uncalibrated": True})
    return gate.decide(candidate, features)


def score_input_probes(stack, runner, image, text, replacements):
    if not getattr(stack, "has_masked_retrieval", False):
        return {}
    replacements = dict(replacements or {})
    for name, current in (("image_swap", image), ("text_swap", text)):
        donors = stack.donors.get(name)
        if donors is not None:
            value = current.to(donors)
            similarity = (value @ donors.T)[0]
            eligible = similarity < 0.999
            if eligible.any():
                index = similarity.masked_fill(~eligible, -2).argmax()
                replacements[name] = donors[index].unsqueeze(0)
    return {
        name: runner.score_pair(vector, text) if name.startswith("image_") else runner.score_pair(image, vector)
        for name, vector in replacements.items()
    }


def evaluate_probes(stack, runner, zero_runner, image, text, seed):
    result = runner.run(image, text, noise_seed=seed)
    zero = zero_runner.run(image, text, noise_seed=seed)
    image_only = stack.retrievers["image_only"].posterior_distribution(image)
    text_only = stack.retrievers["text_only"].posterior_distribution(text)
    return result, zero, image_only, text_only
