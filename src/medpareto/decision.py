
"""MedPareto V2.1 — Three-state statistical decision engine."""

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Mapping

from .config import ProtocolConfig
from .evidence import FamilyEvidence
from .select import holm_correction


class DecisionStatus(StrEnum):

    ACCEPTED = "Accepted"
    REJECTED = "Rejected"
    INCONCLUSIVE = "Inconclusive"


class DecisionReason(StrEnum):

    ALL_CONSTRAINTS_CERTIFIED = (
        "all_constraints_certified"
    )

    CERTIFIED_VIOLATION = (
        "certified_constraint_violation"
    )

    INSUFFICIENT_EVIDENCE = (
        "insufficient_statistical_evidence"
    )

    CONFLICTING_EVIDENCE = (
        "conflicting_statistical_evidence"
    )


@dataclass(frozen=True, slots=True)
class ModelDecision:

    model_id: str
    is_reference: bool

    status: DecisionStatus
    reason: DecisionReason

    acceptance_certified: bool

    acceptance_raw_pvalue: float
    acceptance_adjusted_pvalue: float

    violated_endpoints: tuple[str, ...]

    uncertified_endpoints: tuple[str, ...]

    conflict: bool


@dataclass(frozen=True, slots=True)
class DecisionReport:

    decisions: Mapping[str, ModelDecision]

    config_fingerprint: str

    @property
    def has_conflict(self) -> bool:

        return any(
            d.conflict
            for d in self.decisions.values()
        )

    @property
    def selection_blocked(self) -> bool:

        return self.has_conflict

    @property
    def accepted_candidates(self) -> tuple[str, ...]:

        if self.selection_blocked:
            return ()

        return tuple(sorted(
            model_id
            for model_id, decision
            in self.decisions.items()
            if not decision.is_reference
            and decision.status
            == DecisionStatus.ACCEPTED
        ))

    @property
    def reference_accepted(self) -> bool:

        if self.selection_blocked:
            return False

        return (
            self.decisions["reference"].status
            == DecisionStatus.ACCEPTED
        )


def resolve_status(
    acceptance_certified: bool,
    violation_certified: bool,
) -> tuple[DecisionStatus, DecisionReason]:

    if (
        type(acceptance_certified) is not bool
        or type(violation_certified) is not bool
    ):
        raise ValueError(
            "Decision signals must be boolean."
        )

    if acceptance_certified and violation_certified:

        return (
            DecisionStatus.INCONCLUSIVE,
            DecisionReason.CONFLICTING_EVIDENCE,
        )

    if acceptance_certified:

        return (
            DecisionStatus.ACCEPTED,
            DecisionReason.ALL_CONSTRAINTS_CERTIFIED,
        )

    if violation_certified:

        return (
            DecisionStatus.REJECTED,
            DecisionReason.CERTIFIED_VIOLATION,
        )

    return (
        DecisionStatus.INCONCLUSIVE,
        DecisionReason.INSUFFICIENT_EVIDENCE,
    )


def validate_family_evidence(
    evidence: FamilyEvidence,
    config: ProtocolConfig,
) -> None:

    if (
        evidence.config_fingerprint
        != config.fingerprint()
    ):
        raise ValueError(
            "Configuration fingerprint mismatch."
        )

    if "reference" not in evidence.models:
        raise ValueError("Reference is missing.")

    if len(evidence.models) != (
        config.acceptance_family_size
    ):
        raise ValueError(
            "Incomplete model family."
        )

    if set(evidence.acceptance) != set(evidence.models):
        raise ValueError(
            "Acceptance hypothesis IDs mismatch."
        )

    expected_violation_keys = set()

    for model_id, model in evidence.models.items():

        if model.model_id != model_id:
            raise ValueError("Model identifier mismatch.")

        if model.is_reference != (
            model_id == "reference"
        ):
            raise ValueError(
                "Invalid reference designation."
            )

        expected_endpoints = {
            "absolute_se",
            "absolute_sp",
        }

        if not model.is_reference:

            expected_endpoints.update({
                "relative_se",
                "relative_sp",
            })

        if set(model.endpoints) != expected_endpoints:

            raise ValueError(
                f"Incomplete endpoints: {model_id}"
            )

        for name, endpoint in model.endpoints.items():

            if endpoint.endpoint != name:
                raise ValueError(
                    "Endpoint identifier mismatch."
                )

            expected_violation_keys.add(
                (model_id, name)
            )

    if set(evidence.violation) != (
        expected_violation_keys
    ):
        raise ValueError(
            "Violation hypothesis IDs mismatch."
        )

    if len(evidence.violation) != (
        config.rejection_family_size
    ):
        raise ValueError(
            "Incomplete violation family."
        )

    # Recompute Holm results from raw evidence
    # to detect inconsistent adjusted results.

    acceptance_raw = {
        model_id: model.acceptance_pvalue
        for model_id, model
        in evidence.models.items()
    }

    expected_acceptance = holm_correction(
        acceptance_raw,
        alpha=config.alpha_accept,
    )

    if dict(evidence.acceptance) != expected_acceptance:

        raise ValueError(
            "Inconsistent acceptance evidence."
        )

    violation_raw = {
        (model_id, name): endpoint.p_violate
        for model_id, model
        in evidence.models.items()
        for name, endpoint
        in model.endpoints.items()
    }

    keys = tuple(violation_raw)

    indexed = {
        str(i): violation_raw[key]
        for i, key in enumerate(keys)
    }

    corrected = holm_correction(
        indexed,
        alpha=config.alpha_reject,
    )

    expected_violation = {
        key: corrected[str(i)]
        for i, key in enumerate(keys)
    }

    if dict(evidence.violation) != expected_violation:

        raise ValueError(
            "Inconsistent violation evidence."
        )


def make_decisions(
    evidence: FamilyEvidence,
    config: ProtocolConfig,
) -> DecisionReport:

    validate_family_evidence(
        evidence,
        config,
    )

    decisions = {}

    for model_id, model in evidence.models.items():

        acceptance = evidence.acceptance[
            model_id
        ]

        violated = tuple(sorted(
            endpoint
            for endpoint in model.endpoints
            if evidence.violation[
                (model_id, endpoint)
            ].significant
        ))

        # Descriptive diagnostic:
        # endpoints failing even the unadjusted
        # acceptance threshold.
        uncertified = tuple(sorted(
            name
            for name, endpoint
            in model.endpoints.items()
            if endpoint.p_accept
            > config.alpha_accept
        ))

        violation_certified = bool(violated)

        status, reason = resolve_status(
            acceptance.significant,
            violation_certified,
        )

        decisions[model_id] = ModelDecision(
            model_id=model_id,
            is_reference=model.is_reference,

            status=status,
            reason=reason,

            acceptance_certified=(
                acceptance.significant
            ),

            acceptance_raw_pvalue=(
                acceptance.raw_pvalue
            ),

            acceptance_adjusted_pvalue=(
                acceptance.adjusted_pvalue
            ),

            violated_endpoints=violated,

            uncertified_endpoints=uncertified,

            conflict=(
                acceptance.significant
                and violation_certified
            ),
        )

    return DecisionReport(
        decisions=MappingProxyType(decisions),
        config_fingerprint=config.fingerprint(),
    )
