"""Normalize dataset inputs and split them by patient and exact image content."""

import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from core.kb.image_loader import content_hash, resolve_image_path


FIELDS = ("Question", "Question_summ", "image_path", "category", "context", "description", "group_id", "question_type", "source_id")
PAD_LABELS = {
    "ACK": "Actinic keratosis", "BCC": "Basal cell carcinoma", "MEL": "Melanoma",
    "NEV": "Melanocytic nevus", "SCC": "Squamous cell carcinoma", "SEK": "Seborrheic keratosis",
}
PAD_SYMPTOMS = {
    "itch": "Itching", "grew": "Recent growth", "hurt": "Pain",
    "changed": "Recent change", "bleed": "Bleeding", "elevation": "Raised lesion",
}


def pad_ufes_row(row):
    category = row["diagnostic"].upper()
    if category not in PAD_LABELS:
        raise ValueError(f"Unsupported PAD-UFES-20 category: {category}")
    if not row["patient_id"]:
        raise ValueError("PAD-UFES-20 row is missing its patient identifier")
    details = []
    if row.get("age", "").isdigit():
        details.append(f"Age: {row['age']} years.")
    region = row.get("region", "")
    if region and region.lower() not in {"unk", "unknown", "nan"}:
        details.append(f"Lesion location: {region.lower()}.")
    for column, label in PAD_SYMPTOMS.items():
        value = row.get(column, "").lower()
        if value in {"true", "false", "yes", "no", "1", "0"}:
            details.append(f"{label}: {'yes' if value in {'true', 'yes', '1'} else 'no'}.")
    return {
        "Question": " ".join(["What is the skin lesion category?", *details]),
        "Question_summ": PAD_LABELS[category],
        "image_path": row.get("img_id") or row.get("img_path", ""),
        "category": category,
        "context": "",
        "description": PAD_LABELS[category],
        "patient_id": row["patient_id"],
    }


def read_slake(directory):
    directory = Path(directory)
    for split, filename in (("train", "train.json"), ("dev", "validation.json"), ("test", "test.json")):
        path = directory / filename
        if split == "dev" and not path.exists():
            path = directory / "validate.json"
        for row in json.loads(path.read_text()):
            if row["q_lang"] != "en" or row["base_type"].casefold() != "vqa":
                continue
            answer = unicodedata.normalize("NFKC", row["answer"]).casefold()
            answer = re.sub(r"\s+", " ", answer).strip(" .")
            if not answer or not row["question"].strip():
                continue
            yield {
                "Question": row["question"].strip(), "Question_summ": answer,
                "image_path": row["img_name"], "category": answer, "description": answer,
                "source_split": split, "source_id": str(row["qid"]), "question_type": row["content_type"],
            }


def official_splits(rows):
    precedence = {"train": 0, "dev": 1, "test": 2}
    retained = {}
    for row in rows:
        group = row["group_id"]
        split = row["source_split"]
        if group not in retained or precedence[split] > precedence[retained[group]]:
            retained[group] = split
    result = {split: [] for split in precedence}
    for row in rows:
        split = row["source_split"]
        if retained[row["group_id"]] == split:
            result[split].append(row)
    if not all(result.values()):
        raise ValueError("Official splits are empty after image-overlap filtering")
    return result


def read_dataset(dataset, metadata, image_root, duplicate_pairs=None):
    if dataset == "slake":
        rows = list(read_slake(metadata))
    else:
        with Path(metadata).open(encoding="utf-8-sig", newline="") as stream:
            raw = [{key.strip(): (value or "").strip() for key, value in row.items()}
                   for row in csv.DictReader(stream)]
        rows = [pad_ufes_row(row) for row in raw] if dataset == "pad-ufes-20" else raw
    if not rows:
        raise ValueError("The source manifest has no records")

    image_root = Path(image_root).resolve()
    hashes = {}
    parents = {}

    def root(key):
        parents.setdefault(key, key)
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for row in rows:
        if not all(row.get(key) for key in ("Question", "image_path", "category")):
            raise ValueError("Every row needs a question, image and category")
        path = resolve_image_path(image_root, row["image_path"])
        row["image_path"] = str(path.relative_to(image_root))
        if path not in hashes:
            hashes[path] = content_hash(path)
        image_key = f"image:{hashes[path]}"
        row["image_hash"] = image_key
        if row.get("patient_id"):
            parents[root(image_key)] = root(f"patient:{row['patient_id']}")

    if duplicate_pairs is not None:
        with Path(duplicate_pairs).open(newline="", encoding="utf-8") as stream:
            for pair in csv.DictReader(stream):
                left, right = (resolve_image_path(image_root, pair[key]) for key in ("left", "right"))
                if left not in hashes or right not in hashes:
                    raise ValueError(f"Reviewed images must occur in the source manifest: {left}, {right}")
                parents[root(f"image:{hashes[left]}")] = root(f"image:{hashes[right]}")

    for row in rows:
        group = root(row["image_hash"])
        row["group_id"] = hashlib.sha256(group.encode()).hexdigest()
    return rows


def grouped_splits(rows, seed):
    labels = [row["category"] for row in rows]
    groups = [row["group_id"] for row in rows]
    categories = set(labels)
    if len(set(groups)) < 5:
        raise ValueError("At least five independent groups are needed")
    for attempt in range(12):
        folds = list(StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=seed + attempt
        ).split(labels, labels, groups))
        for _, test in folds:
            test_ids = set(test)
            for _, dev in folds:
                if test_ids.intersection(dev):
                    continue
                excluded = test_ids.union(dev)
                split = {
                    "train": [row for i, row in enumerate(rows) if i not in excluded],
                    "dev": [rows[i] for i in dev],
                    "test": [rows[i] for i in test],
                }
                if all({row["category"] for row in subset} == categories for subset in split.values()):
                    return split
    raise ValueError("Could not make group-disjoint train, dev and test splits covering every category")


def write_splits(directory, splits):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for name, rows in splits.items():
        with (directory / f"{name}.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
