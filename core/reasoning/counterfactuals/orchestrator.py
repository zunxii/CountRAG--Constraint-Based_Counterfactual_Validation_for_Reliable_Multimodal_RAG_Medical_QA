"""Release the canonical retrieval result according to the shared gate."""


class CounterfactualReasoner:
    def __init__(self, stability_runner, scorer=None, explainer=None):
        self.stability_runner = stability_runner
        self.scorer = scorer
        self.explainer = explainer

    def run(self, img_emb, txt_emb, *, noise_seed=None):
        stability = self.stability_runner.run(img_emb, txt_emb, noise_seed=noise_seed)
        decision = stability["decision"]
        output = {
            "decision": decision,
            "stability": stability,
            "constraints": stability["constraints"],
            "retrieved_metadata": stability["retrieved"],
            "ranked_hypotheses": stability["retrieved"],
        }
        if self.scorer is not None:
            output["diagnostic_scores"] = [item.__dict__ for item in self.scorer.score(stability)]
        if self.explainer is not None and decision["status"] == "accept":
            try:
                output["explanation"] = self.explainer.explain(output).__dict__
            except Exception as exc:
                output["explanation_error"] = str(exc)
        return output
