
"""MedPareto V2.1 — Final model recommendation."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Mapping

from .config import ProtocolConfig
from .decision import DecisionReport

from .pareto import (
    ModelCost,
    ParetoResult,
    constrained_pareto,
)

from .benefit import (
    BenchmarkProfile,
    BenefitResult,
    evaluate_benefit_family,
)


class RecommendationStatus(StrEnum):

    SELECTED = "Selected"
    FALLBACK = "Reference fallback"
    ABSTAIN = "Abstain"


class RecommendationReason(StrEnum):

    COMPRESSED_MODEL_SELECTED = (
        "compressed_model_selected"
    )

    NO_ELIGIBLE_COMPRESSED_MODEL = (
        "no_eligible_compressed_model"
    )

    NO_CERTIFIED_MODEL = (
        "no_certified_model"
    )

    CONFLICTING_EVIDENCE = (
        "conflicting_statistical_evidence"
    )


@dataclass(frozen=True, slots=True)
class Recommendation:

    status: RecommendationStatus
    reason: RecommendationReason

    selected_model: str | None

    pareto: ParetoResult

    benefits: Mapping[str, BenefitResult]

    benefit_eligible_models: tuple[str, ...]

    latency_shortlist: tuple[str, ...]

    config_fingerprint: str


def latency_shortlist(
    costs: Mapping[str, ModelCost],
    tolerance: float,
) -> tuple[str, ...]:

    import math

    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(tolerance)
        or not 0 <= tolerance < 1
    ):
        raise ValueError("Invalid latency tolerance.")

    from .pareto import validate_cost_mapping

    validate_cost_mapping(costs)

    if not costs:
        return ()

    fastest = min(
        cost.p95_latency_ms
        for cost in costs.values()
    )

    limit = fastest * (1.0 + tolerance)

    if not math.isfinite(limit):
        raise ArithmeticError("Invalid latency limit.")

    return tuple(sorted(
        model_id
        for model_id, cost in costs.items()
        if (
            cost.p95_latency_ms <= limit
            or math.isclose(
                cost.p95_latency_ms,
                limit,
                rel_tol=1e-12,
                abs_tol=0.0,
            )
        )
    ))


def recommend_model(
    report: DecisionReport,
    profiles: Mapping[str, BenchmarkProfile],
    config: ProtocolConfig,
) -> Recommendation:

    if (
        report.config_fingerprint
        != config.fingerprint()
    ):
        raise ValueError(
            "Configuration fingerprint mismatch."
        )

    if set(profiles) != set(report.decisions):
        raise ValueError(
            "Benchmark and decision families differ."
        )

    if len(profiles) != config.acceptance_family_size:
        raise ValueError("Incomplete model family.")

    if any(
        not isinstance(p, BenchmarkProfile)
        for p in profiles.values()
    ):
        raise ValueError("Invalid benchmark profile.")

    costs = {
        model_id: profile.cost
        for model_id, profile in profiles.items()
    }

    pareto = constrained_pareto(
        report,
        costs,
    )

    benefits = evaluate_benefit_family(
        profiles,
        costs,
        config,
    )

    if report.selection_blocked:

        return Recommendation(
            status=RecommendationStatus.ABSTAIN,
            reason=(
                RecommendationReason.CONFLICTING_EVIDENCE
            ),
            selected_model=None,
            pareto=pareto,
            benefits=benefits,
            benefit_eligible_models=(),
            latency_shortlist=(),
            config_fingerprint=config.fingerprint(),
        )

    eligible = tuple(sorted(
        model_id
        for model_id in pareto.frontier
        if benefits[model_id].eligible
    ))

    eligible_costs = {
        model_id: costs[model_id]
        for model_id in eligible
    }

    shortlist = latency_shortlist(
        eligible_costs,
        config.latency_tolerance,
    )

    if shortlist:

        selected = min(
            shortlist,
            key=lambda model_id: (
                costs[model_id].size_bytes,
                model_id,
            ),
        )

        return Recommendation(
            status=RecommendationStatus.SELECTED,
            reason=(
                RecommendationReason
                .COMPRESSED_MODEL_SELECTED
            ),
            selected_model=selected,
            pareto=pareto,
            benefits=benefits,
            benefit_eligible_models=eligible,
            latency_shortlist=shortlist,
            config_fingerprint=config.fingerprint(),
        )

    if report.reference_accepted:

        return Recommendation(
            status=RecommendationStatus.FALLBACK,
            reason=(
                RecommendationReason
                .NO_ELIGIBLE_COMPRESSED_MODEL
            ),
            selected_model="reference",
            pareto=pareto,
            benefits=benefits,
            benefit_eligible_models=eligible,
            latency_shortlist=shortlist,
            config_fingerprint=config.fingerprint(),
        )

    return Recommendation(
        status=RecommendationStatus.ABSTAIN,
        reason=RecommendationReason.NO_CERTIFIED_MODEL,
        selected_model=None,
        pareto=pareto,
        benefits=benefits,
        benefit_eligible_models=eligible,
        latency_shortlist=shortlist,
        config_fingerprint=config.fingerprint(),
    )
