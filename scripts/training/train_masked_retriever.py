"""Fit a supervised prototype retriever on a study's fixed LoRA encoder."""

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

from configs.eval_contract import load_eval_contract
from core.embeddings.biomedclip import BioMedCLIPEncoder
from core.kb.image_loader import ImageLoader, content_hash, resolve_image_path
from core.retrieval.masked_prototypes import MaskedPrototypeRanker, prototype_bank
from scripts.evaluation.current_model import encode_unique
from scripts.training.train_reliability import weights as group_weights
from scripts.utils.eval_query_loader import EvaluationQueryDataset


def label_contrastive(image, text, target):
    logits = F.normalize(image) @ F.normalize(text).T / 0.05
    positive = target[:, None] == target[None, :]
    match = positive / positive.sum(dim=-1, keepdim=True)
    return -(match * (logits.log_softmax(dim=1) + logits.T.log_softmax(dim=1))).sum(dim=1).mean() / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--bounded-fusion", action="store_true", help="Regularize the learned gate around mean fusion")
    parser.add_argument("--selective", action="store_true", help="Train a joint coverage-constrained baseline")
    parser.add_argument("--max-prototypes", type=int, choices=(1, 4), default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.epochs < 1 or args.batch_size < 2:
        raise ValueError("Use positive epochs and a batch size of at least two")
    torch.set_num_threads(4)
    contract = load_eval_contract(args.contract)
    paths = contract["paths"]
    seed = contract["environment"]["seed"]
    torch.manual_seed(seed)
    root = Path(paths["image_root"])
    loader = ImageLoader(root)
    lora = Path(paths["models"]["lora_dir"])
    encoder = BioMedCLIPEncoder(device=args.device, lora_path=lora)
    train, dev = [EvaluationQueryDataset(paths[name]).queries for name in ("train_split_csv", "dev_split_csv")]
    for rows in (train, dev):
        for row in rows:
            row["resolved"] = resolve_image_path(root, row["image_path"])
    if ({row["group_id"] for row in train} & {row["group_id"] for row in dev}
            or {content_hash(row["resolved"]) for row in train} & {content_hash(row["resolved"]) for row in dev}):
        raise ValueError("Ranker development rows overlap training")
    labels = sorted({row["diagnosis_label"] for row in train})
    if len(labels) < 2:
        raise ValueError("Training requires at least two labels")
    label_index = {label: index for index, label in enumerate(labels)}
    image = encode_unique((row["resolved"] for row in train + dev),
                          lambda keys: encoder.encode_image_batch([loader.load(key) for key in keys]),
                          min(args.batch_size, 32), "images")
    text = encode_unique((row["question"] for row in train + dev), encoder.encode_text_batch,
                         min(args.batch_size, 32), "questions")

    def tensors(rows):
        return (
            torch.stack([image[row["resolved"]] for row in rows]),
            torch.stack([text[row["question"]] for row in rows]),
            torch.tensor([label_index.get(row["diagnosis_label"], -1) for row in rows]),
        )

    train_image, train_text, targets = tensors(train)
    groups = np.array([row["group_id"] for row in train])
    bank, active = prototype_bank(train_image, train_text, targets.numpy(), groups, labels, args.max_prototypes, seed)
    projection_rank = 16
    model = MaskedPrototypeRanker(bank, active, projection_rank, args.selective, args.bounded_fusion).to(args.device)
    train_weight = torch.tensor(group_weights(groups), dtype=torch.float32, device=args.device)
    dev_weight = torch.tensor(group_weights([row["group_id"] for row in dev]),
                              dtype=torch.float32, device=args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    train_image, train_text, targets = [value.to(args.device) for value in (train_image, train_text, targets)]
    dev_image, dev_text, dev_target = [value.to(args.device) for value in tensors(dev)]
    known = dev_target >= 0
    if not known.any():
        raise ValueError("No development targets occur in the training vocabulary")
    best_loss = float("inf")
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        for batch in torch.randperm(len(train)).split(args.batch_size):
            img, txt, target = train_image[batch], train_text[batch], targets[batch]
            both = F.cross_entropy(model(img, txt), target, reduction="none")
            image_only = F.cross_entropy(model(img, torch.zeros_like(txt)), target, reduction="none")
            text_only = F.cross_entropy(model(torch.zeros_like(img), txt), target, reduction="none")
            losses = (both + image_only + text_only) / 3
            batch_weights = train_weight[batch]
            loss = (losses * batch_weights).sum() / batch_weights.sum()
            if args.selective:
                accepted = model.selection_probability(img, txt)
                accepted_mass = (accepted * batch_weights).sum()
                selective_risk = (accepted * batch_weights * both).sum() / accepted_mass.clamp_min(1e-6)
                coverage_penalty = F.relu(0.7 - accepted_mass / batch_weights.sum()).square()
                loss = 0.5 * loss + 0.5 * (selective_risk + 32 * coverage_penalty)
            loss = loss + 0.1 * label_contrastive(model.image_projection(img), model.text_projection(txt), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            logits = torch.cat([model(img, txt) for img, txt in zip(dev_image.split(args.batch_size),
                                                                   dev_text.split(args.batch_size), strict=True)])
            losses = F.cross_entropy(logits[known], dev_target[known], reduction="none")
            loss = ((losses * dev_weight[known]).sum() / dev_weight[known].sum()).item()
            if loss < best_loss:
                best_loss = loss
                best_state = {name: value.cpu().clone() for name, value in model.state_dict().items()}
            print(f"Epoch {epoch + 1}: development loss={loss:.4f}, top1={(logits.argmax(-1) == dev_target).float().mean().item():.4f}",
                  flush=True)
    metadata = []
    for index, label in enumerate(labels):
        label_groups = sorted(set(groups[targets.cpu().numpy() == index]))
        mask = targets == index
        vectors = F.normalize(torch.stack([
            train_image[mask & torch.as_tensor(groups == group, device=args.device)].mean(dim=0)
            for group in label_groups
        ]))
        centroid = F.normalize(vectors.mean(dim=0), dim=0)
        dispersion = (1 - (vectors @ centroid).mean()).clamp(0, 2).item()
        metadata.append({"diagnosis_label": label, "unique_image_support": len(label_groups),
                         "image_dispersion": dispersion})
    _, donor_indices = np.unique(groups, return_index=True)
    artifact = {
        "schema": 1, "labels": labels, "metadata": metadata, "state": best_state, "projection_rank": projection_rank,
        "donors": {"image_swap": F.normalize(train_image[donor_indices]).cpu(),
                   "text_swap": F.normalize(train_text[donor_indices]).cpu()},
        "train_sha256": content_hash(paths["train_split_csv"]),
        "selective": args.selective,
        "bounded_fusion": args.bounded_fusion,
        "lora_sha256": content_hash(lora / "adapter_model.safetensors"),
        "lora_config_sha256": content_hash(lora / "adapter_config.json"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent) as stream:
        torch.save(artifact, stream)
        stream.flush()
        os.link(stream.name, args.output)
    print(f"Saved masked retriever to {args.output}", flush=True)


if __name__ == "__main__":
    main()
