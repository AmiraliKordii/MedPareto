
"""MedPareto V2.1 — Statistical evidence assembly."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .config import ProtocolConfig

from .validation import (
    ValidatedPredictions,
)

from .stats import (
    PairedCounts,
    summarize_candidates,
    clopper_pearson_lower,
    clopper_pearson_upper,
    paired_difference_lower,
    paired_difference_upper,
    paired_noninferiority_pvalue,
    paired_violation_pvalue,
    absolute_acceptance_pvalue,
    absolute_violation_pvalue,
)

from .select import (
    HypothesisResult,
    intersection_union_pvalue,
    holm_correction,
)


@dataclass(frozen=True, slots=True)
class EndpointEvidence:

    endpoint: str
    estimate: float
    boundary: float
    n: int

    lower_bound: float
    upper_bound: float
    bound_alpha: float

    p_accept: float
    p_violate: float

    successes: int | None = None
    paired_counts: PairedCounts | None = None


@dataclass(frozen=True, slots=True)
class ModelEvidence:

    model_id: str
    is_reference: bool

    endpoints: Mapping[str, EndpointEvidence]

    @property
    def acceptance_pvalue(self) -> float:

        return intersection_union_pvalue({
            name: evidence.p_accept
            for name, evidence
            in self.endpoints.items()
        })


@dataclass(frozen=True, slots=True)
class FamilyEvidence:

    models: Mapping[str, ModelEvidence]

    acceptance: Mapping[str, HypothesisResult]

    violation: Mapping[
        tuple[str, str],
        HypothesisResult,
    ]

    config_fingerprint: str


def relative_endpoint_evidence(
    endpoint: str,
    counts: PairedCounts,
    margin: float,
    alpha: float,
    tolerance: float = 1e-12,
) -> EndpointEvidence:

    return EndpointEvidence(
        endpoint=endpoint,
        estimate=counts.delta,
        boundary=-margin,
        n=counts.n,

        lower_bound=paired_difference_lower(
            counts, alpha
        ),

        upper_bound=paired_difference_upper(
            counts, alpha
        ),

        bound_alpha=alpha,

        p_accept=paired_noninferiority_pvalue(
            counts,
            margin,
            tolerance,
        ),

        p_violate=paired_violation_pvalue(
            counts,
            margin,
            tolerance,
        ),

        paired_counts=counts,
    )


def absolute_endpoint_evidence(
    endpoint: str,
    successes: int,
    n: int,
    floor: float,
    alpha: float,
) -> EndpointEvidence:

    p_accept = absolute_acceptance_pvalue(
        successes, n, floor
    )

    p_violate = absolute_violation_pvalue(
        successes, n, floor
    )

    return EndpointEvidence(
        endpoint=endpoint,
        estimate=successes / n,
        boundary=floor,
        n=n,

        lower_bound=clopper_pearson_lower(
            successes, n, alpha
        ),

        upper_bound=clopper_pearson_upper(
            successes, n, alpha
        ),

        bound_alpha=alpha,

        p_accept=p_accept,
        p_violate=p_violate,

        successes=successes,
    )


def assemble_evidence(
    data: ValidatedPredictions,
    config: ProtocolConfig,
) -> FamilyEvidence:

    if len(data.candidates) != config.n_candidates:
        raise ValueError(
            "Candidate family size mismatch."
        )

    models = {}

    alpha = config.alpha_accept

    # Reference: absolute endpoints only.

    positive = data.labels == 1
    negative = data.labels == 0

    reference_correct = (
        data.reference == data.labels
    )

    reference_endpoints = {

        "absolute_se": absolute_endpoint_evidence(
            endpoint="absolute_se",
            successes=int(np.count_nonzero(
                reference_correct[positive]
            )),
            n=data.n_positive,
            floor=config.min_sensitivity,
            alpha=alpha,
        ),

        "absolute_sp": absolute_endpoint_evidence(
            endpoint="absolute_sp",
            successes=int(np.count_nonzero(
                reference_correct[negative]
            )),
            n=data.n_negative,
            floor=config.min_specificity,
            alpha=alpha,
        ),
    }

    models["reference"] = ModelEvidence(
        model_id="reference",
        is_reference=True,
        endpoints=MappingProxyType(
            reference_endpoints
        ),
    )

    # Candidates: all four endpoints.

    summaries = summarize_candidates(data)

    for model_id, summary in summaries.items():

        se = summary.sensitivity
        sp = summary.specificity

        endpoints = {

            "relative_se": relative_endpoint_evidence(
                endpoint="relative_se",
                counts=se,
                margin=config.delta_se,
                alpha=alpha,
                tolerance=config.inversion_tolerance,
            ),

            "relative_sp": relative_endpoint_evidence(
                endpoint="relative_sp",
                counts=sp,
                margin=config.delta_sp,
                alpha=alpha,
                tolerance=config.inversion_tolerance,
            ),

            "absolute_se": absolute_endpoint_evidence(
                endpoint="absolute_se",
                successes=se.candidate_correct,
                n=se.n,
                floor=config.min_sensitivity,
                alpha=alpha,
            ),

            "absolute_sp": absolute_endpoint_evidence(
                endpoint="absolute_sp",
                successes=sp.candidate_correct,
                n=sp.n,
                floor=config.min_specificity,
                alpha=alpha,
            ),
        }

        models[model_id] = ModelEvidence(
            model_id=model_id,
            is_reference=False,
            endpoints=MappingProxyType(endpoints),
        )

    # Acceptance: one IUT hypothesis per model.

    acceptance_raw = {
        model_id: evidence.acceptance_pvalue
        for model_id, evidence in models.items()
    }

    # Violation: one hypothesis per endpoint.

    violation_raw = {
        (model_id, endpoint): evidence.p_violate
        for model_id, model in models.items()
        for endpoint, evidence
        in model.endpoints.items()
    }

    # Fail closed if either family is incomplete.

    if (
        len(acceptance_raw)
        != config.acceptance_family_size
    ):
        raise ValueError(
            "Incomplete acceptance family."
        )

    if (
        len(violation_raw)
        != config.rejection_family_size
    ):
        raise ValueError(
            "Incomplete violation family."
        )

    acceptance = holm_correction(
        acceptance_raw,
        alpha=config.alpha_accept,
    )

    # Use collision-free temporary string IDs
    # because holm_correction expects string keys.

    violation_keys = tuple(violation_raw)

    indexed_violation = {
        str(i): violation_raw[key]
        for i, key in enumerate(violation_keys)
    }

    adjusted_violation = holm_correction(
        indexed_violation,
        alpha=config.alpha_reject,
    )

    violation = {
        key: adjusted_violation[str(i)]
        for i, key in enumerate(violation_keys)
    }

    return FamilyEvidence(
        models=MappingProxyType(models),
        acceptance=MappingProxyType(acceptance),
        violation=MappingProxyType(violation),
        config_fingerprint=config.fingerprint(),
    )
