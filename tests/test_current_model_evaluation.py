from types import SimpleNamespace
from unittest.mock import Mock

import faiss
import numpy as np
import pytest
import torch

from core.reasoning.counterfactuals.orchestrator import CounterfactualReasoner
from core.reasoning.counterfactuals.model_stack import unique_image_support
from core.reasoning.counterfactuals.stability.retrieval import StabilityRetriever
from core.reasoning.counterfactuals.stability.runner import StabilityRunner
from scripts.evaluation.current_model import entropy_confidence, risk_prefix


def test_prototype_references_are_read_from_the_knowledge_base_arrays(tmp_path):
    image_vectors = np.array([[1, 0], [1, 0]], dtype=np.float32)
    text_vectors = np.array([[0, 1], [0, 1]], dtype=np.float32)
    np.save(tmp_path / "image_embeddings.npy", image_vectors)
    np.save(tmp_path / "text_embeddings.npy", text_vectors)
    index = faiss.IndexFlatIP(2)
    index.add(np.eye(2, dtype=np.float32))
    metadata = [{"diagnosis_label": "one"}, {"diagnosis_label": "two"}]
    kb = SimpleNamespace(kb_mode="concept", kb_dir=tmp_path, index=index, metadata=metadata)
    retriever = StabilityRetriever.from_kb(kb)
    runner = StabilityRunner(retriever, torch.add)
    embedding = torch.tensor([[1.0, 1.0]])
    torch.testing.assert_close(runner._neutral_text_emb(embedding), torch.tensor([[1., 0.]]))
    torch.testing.assert_close(runner._neutral_image_emb(embedding), torch.tensor([[0., 1.]]))
    with pytest.raises(ValueError, match="require image and text prototype arrays"):
        StabilityRunner(StabilityRetriever(index, metadata), torch.add)


@pytest.mark.parametrize("status", ["accept", "abstain"])
def test_explainer_runs_only_for_accepted_predictions(status):
    prediction = {"diagnosis_label": "one"}
    runner = Mock()
    runner.run.return_value = {
        "decision": {"status": status, "released_category": "one" if status == "accept" else None},
        "retrieved": [prediction],
        "constraints": {},
    }
    explainer = Mock()
    explainer.explain.return_value = SimpleNamespace(primary_hypothesis="one")
    output = CounterfactualReasoner(runner, explainer=explainer).run(None, None)
    assert output["ranked_hypotheses"][0] == prediction
    assert output["decision"]["status"] == status
    assert explainer.explain.call_count == int(status == "accept")


def test_matched_coverage_risk_averages_tied_scores():
    errors = np.array([False, True, True])
    confidence = np.array([0.8, 0.8, 0.2])
    np.testing.assert_allclose(risk_prefix(errors, confidence), [0.5, 0.5, 2 / 3])


def test_entropy_confidence_ranks_the_more_concentrated_distribution_higher():
    assert entropy_confidence([0.9, 0.1]) > entropy_confidence([0.5, 0.5])


def test_prototype_support_counts_distinct_contents(tmp_path):
    for name, content in (("a.jpg", b"same"), ("alias.jpg", b"same"), ("b.jpg", b"other")):
        (tmp_path / name).write_bytes(content)
    metadata = [{"diagnosis_label": "one", "image_paths": ["a.jpg", "a.jpg", "alias.jpg", "b.jpg"]}]
    assert unique_image_support(metadata, tmp_path) == {"one": 2}
