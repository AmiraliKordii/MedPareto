
"""MedPareto V2.1 — Computational benefit and stability."""

import math

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .config import ProtocolConfig
from .pareto import ModelCost, validate_cost_mapping


NUMERICAL_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class BlockLatency:

    block_id: int
    p95_latency_ms: float

    def __post_init__(self):

        if (
            type(self.block_id) is not int
            or self.block_id < 1
        ):
            raise ValueError(
                "Block ID must be a positive integer."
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
                "Block latency must be finite and positive."
            )


@dataclass(frozen=True, slots=True)
class BenchmarkProfile:

    cost: ModelCost
    blocks: tuple[BlockLatency, ...]

    def __post_init__(self):

        if not isinstance(self.cost, ModelCost):
            raise ValueError("Invalid model cost.")

        blocks = tuple(self.blocks)

        if not blocks:
            raise ValueError("Benchmark blocks are missing.")

        if any(
            not isinstance(b, BlockLatency)
            for b in blocks
        ):
            raise ValueError("Invalid benchmark block.")

        ids = tuple(b.block_id for b in blocks)

        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate benchmark block IDs.")

        object.__setattr__(self, "blocks", blocks)


@dataclass(frozen=True, slots=True)
class BenefitCheck:

    size_reduction: float
    latency_reduction: float

    minimum_gain_met: bool
    worsening_limit_met: bool

    @property
    def passed(self) -> bool:

        return (
            self.minimum_gain_met
            and self.worsening_limit_met
        )


@dataclass(frozen=True, slots=True)
class BlockBenefit:

    block_id: int
    evidence: BenefitCheck


@dataclass(frozen=True, slots=True)
class BenefitResult:

    model_id: str

    pooled: BenefitCheck

    blocks: tuple[BlockBenefit, ...]

    successful_blocks: int
    required_blocks: int

    config_fingerprint: str

    @property
    def stability_met(self) -> bool:

        return (
            self.successful_blocks
            >= self.required_blocks
        )

    @property
    def eligible(self) -> bool:

        return (
            self.pooled.passed
            and self.stability_met
        )


def relative_reduction(
    candidate: float,
    reference: float,
) -> float:

    for value in (candidate, reference):

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(
                "Costs must be finite and positive."
            )

    reduction = 1.0 - candidate / reference

    if not math.isfinite(reduction):
        raise ArithmeticError("Nonfinite cost reduction.")

    return reduction


def evaluate_benefit(
    candidate: ModelCost,
    reference: ModelCost,
    config: ProtocolConfig,
) -> BenefitCheck:

    gs = relative_reduction(
        candidate.size_bytes,
        reference.size_bytes,
    )

    gl = relative_reduction(
        candidate.p95_latency_ms,
        reference.p95_latency_ms,
    )

    eps = NUMERICAL_TOLERANCE

    minimum_gain = (
        gs >= config.min_size_reduction - eps
        or gl >= config.min_p95_reduction - eps
    )

    worsening_limit = (
        gs >= -config.max_objective_worsening - eps
        and gl >= -config.max_objective_worsening - eps
    )

    return BenefitCheck(
        size_reduction=gs,
        latency_reduction=gl,
        minimum_gain_met=minimum_gain,
        worsening_limit_met=worsening_limit,
    )


def validate_profile(
    profile: BenchmarkProfile,
    config: ProtocolConfig,
) -> None:

    if not isinstance(profile, BenchmarkProfile):
        raise ValueError("Invalid benchmark profile.")

    if len(profile.blocks) != config.n_blocks:
        raise ValueError(
            "Incorrect number of benchmark blocks."
        )

    actual_ids = {
        block.block_id
        for block in profile.blocks
    }

    expected_ids = set(
        range(1, config.n_blocks + 1)
    )

    if actual_ids != expected_ids:
        raise ValueError(
            "Incomplete or invalid benchmark block IDs."
        )


def evaluate_stable_benefit(
    candidate: BenchmarkProfile,
    reference: BenchmarkProfile,
    config: ProtocolConfig,
) -> BenefitResult:

    validate_profile(candidate, config)
    validate_profile(reference, config)

    if reference.cost.model_id != "reference":
        raise ValueError("Invalid reference profile.")

    if candidate.cost.model_id == "reference":
        raise ValueError(
            "Reference cannot be its own candidate."
        )

    pooled = evaluate_benefit(
        candidate.cost,
        reference.cost,
        config,
    )

    candidate_blocks = {
        b.block_id: b
        for b in candidate.blocks
    }

    reference_blocks = {
        b.block_id: b
        for b in reference.blocks
    }

    results = []

    for block_id in sorted(reference_blocks):

        candidate_cost = ModelCost(
            model_id=candidate.cost.model_id,
            size_bytes=candidate.cost.size_bytes,
            p95_latency_ms=(
                candidate_blocks[
                    block_id
                ].p95_latency_ms
            ),
        )

        reference_cost = ModelCost(
            model_id=reference.cost.model_id,
            size_bytes=reference.cost.size_bytes,
            p95_latency_ms=(
                reference_blocks[
                    block_id
                ].p95_latency_ms
            ),
        )

        evidence = evaluate_benefit(
            candidate_cost,
            reference_cost,
            config,
        )

        results.append(
            BlockBenefit(
                block_id=block_id,
                evidence=evidence,
            )
        )

    successful = sum(
        result.evidence.passed
        for result in results
    )

    return BenefitResult(
        model_id=candidate.cost.model_id,
        pooled=pooled,
        blocks=tuple(results),
        successful_blocks=successful,
        required_blocks=config.min_stable_blocks,
        config_fingerprint=config.fingerprint(),
    )


def evaluate_benefit_family(
    profiles: Mapping[str, BenchmarkProfile],
    costs: Mapping[str, ModelCost],
    config: ProtocolConfig,
) -> Mapping[str, BenefitResult]:

    validate_cost_mapping(costs)

    if set(profiles) != set(costs):
        raise ValueError(
            "Benchmark profiles and costs do not match."
        )

    if "reference" not in profiles:
        raise ValueError("Reference profile is missing.")

    if len(profiles) != config.acceptance_family_size:
        raise ValueError("Incomplete benchmark family.")

    for model_id, profile in profiles.items():

        validate_profile(profile, config)

        if profile.cost != costs[model_id]:
            raise ValueError(
                "Benchmark cost mismatch."
            )

    reference = profiles["reference"]

    results = {
        model_id: evaluate_stable_benefit(
            profile,
            reference,
            config,
        )
        for model_id, profile in sorted(
            profiles.items()
        )
        if model_id != "reference"
    }

    return MappingProxyType(results)
