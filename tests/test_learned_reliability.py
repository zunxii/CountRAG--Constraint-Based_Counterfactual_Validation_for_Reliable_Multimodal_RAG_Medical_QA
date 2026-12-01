import numpy as np
import pytest
import torch

from core.reasoning.counterfactuals.orchestrator import CounterfactualReasoner
from core.reasoning.counterfactuals.reliability import (
    CONFIDENCE, PROBES, SCHEMA, STATIC, TOKEN_FIELDS, ReliabilityGate, gate_logits,
)
from core.retrieval.masked_prototypes import MaskedPrototypeRanker, PrototypeScores
from scripts.pipeline.crossfit import make_folds
from scripts.training.probe_attention import ProbeAttention
from scripts.training.train_reliability import risk_at_coverage


def test_group_weighted_risk_ties_do_not_depend_on_row_order():
    errors = np.array([0, 1, 1])
    score = np.array([0.4, 0.4, 0.8])
    weights = np.array([0.75, 0.25, 1.0])
    assert risk_at_coverage(errors, score, weights, 0.5) == pytest.approx(0.25)
    assert risk_at_coverage(errors[::-1], score[::-1], weights[::-1], 0.5) == pytest.approx(0.25)


@pytest.mark.parametrize("family", ["attention", "mean_pool"])
def test_portable_probe_model_matches_torch(family):
    model = ProbeAttention(conditional=family == "attention")
    baseline_size = len(CONFIDENCE) + len(STATIC)
    data = torch.randn(3, baseline_size + len(PROBES) * (1 + len(TOKEN_FIELDS)))
    data[:, baseline_size::1 + len(TOKEN_FIELDS)] = torch.tensor([0.0, 1.0, 1.0])[:, None]
    mask = data[:, baseline_size::1 + len(TOKEN_FIELDS)] > 0
    export = model.export(family, 1.0, np.zeros(data.shape[1]), np.ones(data.shape[1]))
    np.testing.assert_allclose(gate_logits(export, data.numpy()), model(data, mask).detach(), atol=1e-6)


def test_gate_checks_artifact_and_abstention_skips_explanation():
    model = {
        "feature_set": "confidence", "mean": [0, 0, 0], "scale": [1, 1, 1],
        "weights": [[[0], [0], [0]]], "intercepts": [[0]],
        "calibration_slope": 1, "calibration_intercept": 0, "threshold": 0.49,
    }
    bundle = {"schema": SCHEMA, "artifacts": {"adapter": "a"}, "selected_model": "model",
              "models": {"model": model}}
    with pytest.raises(ValueError):
        ReliabilityGate(bundle, {"adapter": "different"})
    gate = ReliabilityGate(bundle, {"adapter": "a"})

    class Runner:
        def run(self, *_args, **_kwargs):
            return {"decision": gate.decide("A", {"confidence": [0.8, 0.6, 0.2]}),
                    "retrieved": [], "constraints": {}}

    class Explainer:
        def explain(self, _):
            pytest.fail("Abstained queries must not reach the explainer")

    result = CounterfactualReasoner(Runner(), explainer=Explainer()).run(None, None)
    assert result["decision"]["status"] == "abstain"
    assert result["decision"]["released_category"] is None


def test_masked_ranker_produces_same_scores_for_explicit_and_absent_text():
    prototypes = torch.eye(2).reshape(1, 2, 1, 2).expand(3, -1, -1, -1)
    ranker = MaskedPrototypeRanker(prototypes, torch.ones(3, 2, 1, dtype=torch.bool))
    image = torch.tensor([[1.0, 0.0]])
    missing = torch.zeros_like(image)
    actual = ranker(image, missing)
    explicit = ranker(image, torch.randn_like(image), torch.tensor([[True, False]]))
    torch.testing.assert_close(actual, explicit)
    scorer = PrototypeScores(ranker, ["A", "B"], [{}, {}])
    assert scorer.posterior_distribution(actual)["top_label"] == "A"


def test_crossfit_scores_each_group_once_without_training_or_dev_exposure():
    rows = [{"group_id": f"{label}-{index}", "category": label}
            for label in ("a", "b") for index in range(25) for _ in range(2)]
    covered = set()
    for split in make_folds(rows, 42):
        train, dev, test = ({row["group_id"] for row in split[key]} for key in ("train", "dev", "test"))
        assert not (train & test or dev & test or train & dev or covered & test)
        covered |= test
    assert covered == {row["group_id"] for row in rows}


def test_missing_modality_keeps_the_candidate_internal():
    from core.reasoning.counterfactuals.reliability import decide_for_embeddings

    class Gate:
        def decide(self, *_):
            pytest.fail("The paired gate has no calibration for missing modalities")

    result = decide_for_embeddings(Gate(), "A", {}, torch.zeros(1, 2), torch.ones(1, 2))
    assert result["status"] == "abstain"
    assert result["candidate_category"] == "A"
    assert result["released_category"] is None


def test_unseen_answer_counts_as_a_full_cohort_retrieval_miss():
    from scripts.evaluation.current_model import retrieval_metrics

    rows = [
        {"category_scores": {"adaptive_fusion": {"A": 1.0, "B": 0.0}},
         "reference_category": target, "image_group": str(index)}
        for index, target in enumerate(("A", "unseen"))
    ]
    metrics = retrieval_metrics(rows)["adaptive_fusion"]
    assert metrics["recall_at_1"] == 0.5
    assert metrics["recall_at_5"] == 0.5
    assert metrics["mean_reciprocal_rank"] == 0.5
    assert metrics["per_category"]["unseen"]["recall_at_1"] == 0.0


def test_radiology_image_groups_follow_official_split_precedence():
    from scripts.utils.study_data import official_splits

    rows = [{"source_split": split, "group_id": group}
            for split, group in (("train", "a"), ("dev", "a"), ("test", "a"),
                                 ("dev", "b"), ("train", "c"))]
    result = official_splits(rows)
    assert [row["group_id"] for row in result["test"]] == ["a"]
    assert [row["group_id"] for row in result["dev"]] == ["b"]
    assert [row["group_id"] for row in result["train"]] == ["c"]
