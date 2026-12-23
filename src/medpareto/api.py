"""Public research API for the complete Methodology V2.1 decision pipeline."""

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

from numpy.typing import ArrayLike

from .benefit import BenchmarkProfile, BlockLatency
from .config import ProtocolConfig
from .decision import DecisionReport, make_decisions
from .evidence import FamilyEvidence, assemble_evidence
from .pareto import ModelCost
from .recommendation import Recommendation, recommend_model
from .validation import PredictionSet, validate_predictions

__all__ = [
    "BenchmarkProfile", "BlockLatency", "EvaluationResult", "ModelCost",
    "PredictionSet", "ProtocolConfig", "evaluate",
]


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Statistical evidence, decisions and computational recommendation."""

    config: ProtocolConfig
    n_positive: int
    n_negative: int
    evidence: FamilyEvidence
    decisions: DecisionReport
    recommendation: Recommendation

    def to_dict(self) -> dict:
        """Return JSON-ready aggregate results without unit IDs or predictions."""
        evidence = self.evidence
        report = self.decisions
        rec = self.recommendation
        violation = {model_id: {} for model_id in evidence.models}
        for (model_id, endpoint), hypothesis in evidence.violation.items():
            violation[model_id][endpoint] = asdict(hypothesis)
        return {
            "config": asdict(self.config),
            "config_fingerprint": evidence.config_fingerprint,
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "evidence": {
                "models": {
                    model_id: {
                        "is_reference": model.is_reference,
                        "endpoints": {
                            endpoint: asdict(value)
                            for endpoint, value in model.endpoints.items()
                        },
                    }
                    for model_id, model in evidence.models.items()
                },
                "acceptance": {
                    model_id: asdict(hypothesis)
                    for model_id, hypothesis in evidence.acceptance.items()
                },
                "violation": violation,
            },
            "decisions": {
                model_id: asdict(decision)
                for model_id, decision in report.decisions.items()
            },
            "recommendation": {
                "status": rec.status.value,
                "reason": rec.reason.value,
                "selected_model": rec.selected_model,
                "pareto": asdict(rec.pareto),
                "benefits": {
                    model_id: {**asdict(benefit), "eligible": benefit.eligible}
                    for model_id, benefit in rec.benefits.items()
                },
                "benefit_eligible_models": rec.benefit_eligible_models,
                "latency_shortlist": rec.latency_shortlist,
            },
        }


def evaluate(
    unit_ids: Sequence[str],
    labels: ArrayLike,
    reference: PredictionSet,
    candidates: Mapping[str, PredictionSet],
    profiles: Mapping[str, BenchmarkProfile],
    config: ProtocolConfig,
) -> EvaluationResult:
    """Evaluate a prespecified paired family with matched benchmark profiles.

    All input predictions must use the exact ground-truth unit order. Profiles
    must cover the reference (key ``reference``) and every candidate. The
    caller is responsible for a valid study design and prospectively fixed
    inputs, thresholds, protocol and comparable benchmark measurements.
    """
    data = validate_predictions(unit_ids, labels, reference, candidates, config)
    evidence = assemble_evidence(data, config)
    decisions = make_decisions(evidence, config)
    recommendation = recommend_model(decisions, profiles, config)
    return EvaluationResult(
        config, data.n_positive, data.n_negative, evidence, decisions, recommendation
    )
