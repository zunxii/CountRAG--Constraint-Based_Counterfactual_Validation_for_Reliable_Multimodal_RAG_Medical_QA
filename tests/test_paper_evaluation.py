import numpy as np
import pytest

from scripts.evaluation.paper_flagging import choose_threshold, flagging_arrays, metrics
from scripts.evaluation.paper_probe_gate import PROBES, feature_matrix, neutrality, threshold_at, tpr_at_fpr
from scripts.evaluation.paper_probes import overlap, shift
from scripts.evaluation.paper_retrieval import full_rank_metrics


def test_retrieval_uses_full_relevance_and_handles_missing_answers():
    metrics = full_rank_metrics(["b", "a", "b", "a", "c"], "a")
    assert metrics["R@1"] == 0
    assert metrics["R@5"] == 1
    assert metrics["MRR"] == 0.5
    assert metrics["MAP"] == 0.5
    assert metrics["distinct_labels_at_5"] == 3
    assert full_rank_metrics(["a", "a"], "unseen")["NDCG@10"] == 0


def test_intervention_tracks_original_candidate_without_replacing_it():
    base = {"top_label": "a", "distribution": {"a": 0.8, "b": 0.2}}
    probe = {"top_label": "b", "distribution": {"a": 0.4, "b": 0.6}}
    js, score_change, rank_change, flipped = shift(base, probe)
    assert js > 0
    assert score_change == pytest.approx(-0.4)
    assert (rank_change, flipped) == (1, 1)
    assert overlap(list(base["distribution"]), list(probe["distribution"])) == 1


def test_gate_threshold_has_no_forced_flagging_rate():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    incorrect = np.array([False, False, True, True])
    assert choose_threshold(incorrect, scores, np.ones(4)) == 0.8
    report = metrics(incorrect, scores >= 0.8, np.ones(4), scores)
    assert report["wrong_flagged"] == 2
    assert report["correct_flagged"] == 0
    assert report["wrong_passed"] == 0
    assert report["error_detection_average_precision"] == 1

    rows = [{"confidence": [0.9, 0.5, 0.2]}]
    _, flags = flagging_arrays(rows, {"models": {}, "confidence_thresholds": {
        "maximum_probability": 0, "probability_margin": 0, "entropy": 1,
    }})
    assert not any(value[0] for value in flags.values())


def test_false_flag_budget_distinguishes_operating_cutoff_from_roc_interpolation():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.6, 0.3])
    wrong = np.array([True, False, True, False, True, False])
    weight = np.ones(len(scores))
    cutoff, false_flag_rate = threshold_at(wrong, scores, weight, budget=0.5)
    assert cutoff == 0.7
    assert false_flag_rate == pytest.approx(1 / 3)
    assert tpr_at_fpr(wrong, scores, weight, 1 / 6) == pytest.approx(1 / 3)
    assert tpr_at_fpr(wrong, scores, weight, 1 / 3) == pytest.approx(2 / 3)
    assert tpr_at_fpr(wrong, scores, weight, 0.5) == pytest.approx(5 / 6)


def test_probe_gate_excludes_baseline_confidence_and_prototype_features():
    probe_features = {name: [float(index)] * 4 for index, name in enumerate(PROBES)}
    row = {"probe_features": {**probe_features, "text_neutral": [99.0] * 4},
           "confidence": [9.0, 8.0, 7.0]}
    assert feature_matrix([row], PROBES).tolist() == [[value for name in PROBES for value in probe_features[name]]]
    assert feature_matrix([row], None).tolist() == [row["confidence"]]


def test_neutrality_requires_ordered_hypotheses_and_score_agreement():
    original = {"a": 0.6, "b": 0.3, "c": 0.1}
    shifted = {"a": 0.6, "b": 0.1, "c": 0.3}
    views = {"text_neutral": original, "zero_text": shifted,
             "image_neutral": original, "zero_image": original}
    result = neutrality([{"group_id": "image", "fused_top_prediction": "a", "reference_category": "a",
                          "scores": views, "probabilities": views}], tolerance=1e-6)
    assert result["text_neutral"]["top1_agreement"] == 1
    assert result["text_neutral"]["ordered_top5_agreement"] == 0
    assert result["text_neutral"]["queries_exceeding_repeatability"] == 1
    assert result["text_neutral"]["passes_no_effect_check"] is False
    assert result["image_neutral"]["passes_no_effect_check"] is True


def test_lora_can_include_short_radiology_answers(tmp_path):
    from scripts.training.train_lora import CycleTrainingDataset

    (tmp_path / "one.jpg").touch()
    (tmp_path / "two.jpg").touch()
    manifest = tmp_path / "train.csv"
    manifest.write_text("image_path,Question,Question_summ,category\n"
                        "one.jpg,Is an opacity visible?,yes,yes\n"
                        "two.jpg,What finding is visible?,opacity,opacity\n")
    original = CycleTrainingDataset(manifest, tmp_path, None)
    radiology = CycleTrainingDataset(manifest, tmp_path, None, min_clinical_length=1)
    assert len(original) == 1
    assert len(radiology) == 2
