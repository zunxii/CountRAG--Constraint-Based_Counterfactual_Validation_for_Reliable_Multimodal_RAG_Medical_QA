"""Load the concept predictor used by both evaluation and reasoning."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch

from configs.eval_contract import model_artifact_paths
from core.embeddings.biomedclip import BioMedCLIPEncoder
from core.fusion.adaptive_fusion import AdaptiveFusion
from core.kb.image_loader import ImageLoader, content_hash, resolve_image_path
from core.retrieval.retriever import KBRetriever
from .stability.retrieval import StabilityRetriever
from .stability.runner import MaskedStabilityRunner, StabilityRunner


DEFAULT_CALIBRATION = Path("outputs/evaluation/current_model/calibration.json")


def unique_image_support(metadata, image_root):
    image_root = Path(image_root)
    hashes = {}
    supports = {}
    for entry in metadata:
        distinct = set()
        for image_path in set(entry["image_paths"]):
            path = resolve_image_path(image_root, image_path)
            if path not in hashes:
                hashes[path] = content_hash(path)
            distinct.add(hashes[path])
        supports[entry["diagnosis_label"]] = len(distinct)
    return supports


class ConceptModelStack:
    def __init__(self, contract, *, kb_dir=None, device=None, masked_retriever=None):
        self.contract = contract
        self.paths = contract["paths"]
        self.device = device or contract["environment"]["device"]
        self.image_root = Path(self.paths["image_root"])
        self.image_loader = ImageLoader(self.image_root)
        self.runner_class = StabilityRunner
        self.has_masked_retrieval = False
        if masked_retriever is not None:
            self.load_masked(Path(masked_retriever))
            return
        kb = KBRetriever(kb_dir or self.paths["kb_concept_dir"])
        if kb.kb_mode != "concept":
            raise ValueError("The shared predictor requires a concept knowledge base")
        labels = [entry["diagnosis_label"] for entry in kb.metadata]
        if len(set(labels)) != len(labels) or not labels:
            raise ValueError("The concept index must have exactly one entry per category")

        self.image_support = unique_image_support(kb.metadata, self.image_root)
        self.support_reference = float(np.median(list(self.image_support.values())))
        for entry in kb.metadata:
            entry["unique_image_support"] = self.image_support[entry["diagnosis_label"]]

        self.retrievers = {"adaptive_fusion": StabilityRetriever.from_kb(kb)}
        for mode in ("image", "text"):
            modal_kb = KBRetriever(kb.kb_dir, mode=mode)
            self.retrievers[f"{mode}_only"] = StabilityRetriever(modal_kb.index, modal_kb.metadata)
        self.labels = labels

        models = self.paths["models"]
        lora_dir = Path(models["lora_dir"])
        model_files = model_artifact_paths(lora_dir, models["fusion_model_file"])
        model_hashes = {name: content_hash(path) for name, path in model_files.items()}
        if "study" in contract:
            provenance = json.loads((kb.kb_dir / "build_inputs.json").read_text())
            if (provenance["model_sha256"] != model_hashes
                    or provenance["train_manifest_sha256"] != content_hash(self.paths["train_split_csv"])):
                raise ValueError("Rebuild the knowledge base for this checkpoint and training manifest")
        kb_files = ("metadata.json", "concept_index.faiss", "image_index.faiss",
                    "text_index.faiss", "image_embeddings.npy", "text_embeddings.npy")
        self.artifacts = {
            **model_hashes,
            **{name: content_hash(kb.kb_dir / name) for name in kb_files},
        }
        self.kb_dir = kb.kb_dir
        self.fused_dim = kb.index.d
        self.encoder = BioMedCLIPEncoder(device=self.device, lora_path=lora_dir)
        self.fusion = AdaptiveFusion().to(self.device)
        self.fusion.load_state_dict(
            torch.load(models["fusion_model_file"], map_location=self.device, weights_only=True)
        )
        self.fusion.eval()

    def load_masked(self, path):
        from core.retrieval.masked_prototypes import MaskedPrototypeRanker, PrototypeScores

        data = torch.load(path, map_location="cpu", weights_only=True)
        lora = Path(self.paths["models"]["lora_dir"])
        if (data["schema"] != 1 or data["train_sha256"] != content_hash(self.paths["train_split_csv"])
                or data["lora_sha256"] != content_hash(lora / "adapter_model.safetensors")
                or data["lora_config_sha256"] != content_hash(lora / "adapter_config.json")):
            raise ValueError("Masked retriever belongs to different training artifacts")
        self.labels = data["labels"]
        self.fused_dim = len(self.labels)
        metadata = data["metadata"]
        if len(set(self.labels)) != len(self.labels) or [entry["diagnosis_label"] for entry in metadata] != self.labels:
            raise ValueError("Masked retriever labels and prototype metadata disagree")
        self.image_support = {entry["diagnosis_label"]: entry["unique_image_support"] for entry in metadata}
        self.support_reference = float(np.median(list(self.image_support.values())))
        state = data["state"]
        if state["bank"].shape[1] != len(self.labels):
            raise ValueError("Masked retriever labels and prototype bank disagree")
        self.fusion = MaskedPrototypeRanker(
            state["bank"], state["active"], data.get("projection_rank"), data.get("selective", False),
            data.get("bounded_fusion", False),
        )
        self.fusion.load_state_dict(state)
        self.fusion.to(self.device).eval()
        self.retrievers = {
            name: PrototypeScores(self.fusion, self.labels, metadata, mode)
            for name, mode in (("adaptive_fusion", None), ("image_only", "image"), ("text_only", "text"))
        }
        self.runner_class = MaskedStabilityRunner
        self.has_masked_retrieval = True
        self.donors = {name: value.to(self.device) for name, value in data.get("donors", {}).items()}
        self.kb_dir = path
        self.artifacts = {"masked_retriever": content_hash(path), "lora_adapter": data["lora_sha256"],
                          "lora_config": data["lora_config_sha256"]}
        self.encoder = BioMedCLIPEncoder(device=self.device, lora_path=lora)

    def resolve_image(self, image_path):
        return resolve_image_path(self.image_root, image_path)

    def noise_seed(self, image_hash, question):
        seed = self.contract["environment"]["seed"]
        value = hashlib.sha256(f"{seed}:{image_hash}:{question}".encode()).digest()
        return int.from_bytes(value[:8], "big")

    def make_runner(self, calibration, *, perturbation_reference="prototype"):
        if calibration["artifacts"] != self.artifacts:
            raise ValueError("Calibration was generated for different model or KB artifacts")
        centroid = np.asarray(calibration["centroid"], dtype=np.float32)
        cutoff = float(calibration["distance_p95"])
        if (centroid.shape != (self.fused_dim,)
                or not np.isfinite(centroid).all() or not np.isfinite(cutoff) or cutoff <= 0):
            raise ValueError("Invalid query-distance calibration")
        return self.runner_class(
            self.retrievers["adaptive_fusion"], self.fusion, contract=self.contract,
            device=self.device, top_k=self.contract["retrieval"]["top_k_for_inference"],
            support_reference=self.support_reference, query_centroid=centroid,
            ood_threshold=cutoff, perturbation_reference=perturbation_reference,
        )
