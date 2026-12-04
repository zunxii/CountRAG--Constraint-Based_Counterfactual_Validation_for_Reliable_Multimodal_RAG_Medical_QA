import csv
from collections import Counter, defaultdict

from scripts.pipeline.crossfit import make_image_stratified_folds
from scripts.utils.study_data import balanced_image_splits, grouped_splits, read_dataset


def test_pad_inputs_keep_patients_and_image_aliases_in_one_split(tmp_path):
    rows = []
    for category in ("ACK", "MEL"):
        for patient in range(10):
            for view in range(2):
                image = f"{category}-{patient}-{view}.png"
                content = f"{category}-{patient}-{view}"
                if patient == 1 and view == 0:
                    content = f"{category}-0-0"
                (tmp_path / image).write_text(content)
                rows.append({
                    "patient_id": f"{category}-{patient}", "diagnostic": category,
                    "img_id": image, "region": "ARM", "itch": "yes", "biopsed": "true",
                })
    manifest = tmp_path / "metadata.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    normalized = read_dataset("pad-ufes-20", manifest, tmp_path)
    splits = grouped_splits(normalized, seed=42)
    assignments = defaultdict(set)
    for split, subset in splits.items():
        assert {row["category"] for row in subset} == {"ACK", "MEL"}
        for row in subset:
            assignments[row["patient_id"]].add(split)
            assert "biopsed" not in row["Question"]
            assert row["Question_summ"] not in row["Question"]
    assert all(len(values) == 1 for values in assignments.values())
    assert assignments["ACK-0"] == assignments["ACK-1"]
    assert assignments["MEL-0"] == assignments["MEL-1"]


def test_balanced_split_counts_image_groups_per_category():
    rows = [
        {"category": label, "group_id": f"{label}-{group}", "question_id": question}
        for label in ("common", "rare")
        for group in range(10)
        for question in range(100 if label == "common" and group == 0 else 1)
    ]
    splits = balanced_image_splits(rows, seed=42)
    assert len(rows) == sum(map(len, splits.values()))
    assigned = set()
    for split, expected in (("train", 6), ("dev", 2), ("test", 2)):
        labels = {row["group_id"]: row["category"] for row in splits[split]}
        assert Counter(labels.values()) == {"common": expected, "rare": expected}
        assert assigned.isdisjoint(labels)
        assigned.update(labels)
    assert sum(row["group_id"] == "common-0" for row in splits["train"]) == 100


def test_crossfit_stratifies_image_groups_before_expanding_queries():
    rows = [
        {"category": label, "group_id": f"{label}-{group}"}
        for label in ("common", "rare")
        for group in range(10)
        for _ in range(100 if group == 0 else 1)
    ]
    heldout = Counter()
    for fold in make_image_stratified_folds(rows, seed=42):
        groups = {name: {row["group_id"] for row in partition} for name, partition in fold.items()}
        assert len(groups["test"]) == 4
        assert not (groups["train"] & groups["dev"] or groups["test"] & (groups["train"] | groups["dev"]))
        assert all({row["category"] for row in partition} == {"common", "rare"}
                   for partition in fold.values())
        heldout.update(groups["test"])
    assert heldout == {row["group_id"]: 1 for row in rows}
