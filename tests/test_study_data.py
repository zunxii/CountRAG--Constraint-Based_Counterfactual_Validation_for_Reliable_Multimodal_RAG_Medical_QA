import csv
from collections import defaultdict

from scripts.utils.study_data import grouped_splits, read_dataset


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
