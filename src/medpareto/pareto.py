
"""MedPareto V2.1 — Statistically constrained Pareto optimization."""

import math

from dataclasses import dataclass
from typing import Mapping

from .decision import DecisionReport


@dataclass(frozen=True, slots=True)
class ModelCost:
    """Computational objectives to minimize."""

    model_id: str
    size_bytes: int
    p95_latency_ms: float

    def __post_init__(self):

        if (
            not isinstance(self.model_id, str)
            or not self.model_id.strip()
        ):
            raise ValueError(
                "Invalid model identifier."
            )

        if (
            type(self.size_bytes) is not int
            or self.size_bytes <= 0
        ):
            raise ValueError(
                "Model size must be a positive integer."
            )

        if (
            isinstance(self.p95_latency_ms, bool)
            or not isinstance(
                self.p95_latency_ms, (int, float)
            )
            or not math.isfinite(
                self.p95_latency_ms
            )
            or self.p95_latency_ms <= 0
        ):
            raise ValueError(
                "P95 latency must be finite and positive."
            )


@dataclass(frozen=True, slots=True)
class ParetoResult:

    eligible_models: tuple[str, ...]

    frontier: tuple[str, ...]

    dominated_models: tuple[str, ...]

    excluded_models: tuple[str, ...]

    selection_blocked: bool

    config_fingerprint: str


def dominates(
    a: ModelCost,
    b: ModelCost,
) -> bool:
    """Return True if a strictly Pareto-dominates b."""

    no_worse = (
        a.size_bytes <= b.size_bytes
        and a.p95_latency_ms <= b.p95_latency_ms
    )

    strictly_better = (
        a.size_bytes < b.size_bytes
        or a.p95_latency_ms < b.p95_latency_ms
    )

    return no_worse and strictly_better


def validate_cost_mapping(
    costs: Mapping[str, ModelCost],
) -> None:

    for model_id, cost in costs.items():

        if not isinstance(cost, ModelCost):
            raise ValueError(
                "Invalid model cost object."
            )

        if model_id != cost.model_id:
            raise ValueError(
                "Cost identifier mismatch."
            )


def pareto_frontier(
    costs: Mapping[str, ModelCost],
) -> tuple[str, ...]:
    """Return nondominated model IDs."""

    validate_cost_mapping(costs)

    frontier = []

    for model_id, cost in costs.items():

        is_dominated = any(
            dominates(other_cost, cost)
            for other_id, other_cost
            in costs.items()
            if other_id != model_id
        )

        if not is_dominated:
            frontier.append(model_id)

    return tuple(sorted(frontier))


def constrained_pareto(
    report: DecisionReport,
    costs: Mapping[str, ModelCost],
) -> ParetoResult:
    """Restrict Pareto analysis to accepted candidates."""

    validate_cost_mapping(costs)

    expected_ids = set(report.decisions)

    if set(costs) != expected_ids:
        raise ValueError(
            "Cost mapping must match the complete model family."
        )

    if "reference" not in expected_ids:
        raise ValueError(
            "Reference model is missing."
        )

    candidate_ids = expected_ids - {"reference"}

    if report.selection_blocked:

        return ParetoResult(
            eligible_models=(),
            frontier=(),
            dominated_models=(),
            excluded_models=tuple(
                sorted(candidate_ids)
            ),
            selection_blocked=True,
            config_fingerprint=(
                report.config_fingerprint
            ),
        )

    eligible_ids = set(
        report.accepted_candidates
    )

    eligible_costs = {
        model_id: costs[model_id]
        for model_id in eligible_ids
    }

    frontier = pareto_frontier(
        eligible_costs
    )

    dominated_ids = (
        eligible_ids - set(frontier)
    )

    excluded_ids = (
        candidate_ids - eligible_ids
    )

    return ParetoResult(
        eligible_models=tuple(
            sorted(eligible_ids)
        ),
        frontier=frontier,
        dominated_models=tuple(
            sorted(dominated_ids)
        ),
        excluded_models=tuple(
            sorted(excluded_ids)
        ),
        selection_blocked=False,
        config_fingerprint=(
            report.config_fingerprint
        ),
    )
