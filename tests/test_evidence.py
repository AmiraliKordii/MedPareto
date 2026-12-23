
import numpy as np
import pytest

from medpareto.config import ProtocolConfig

from medpareto.validation import (
    PredictionSet,
    validate_predictions,
)

from medpareto.stats import PairedCounts

from medpareto.evidence import (
    assemble_evidence,
    relative_endpoint_evidence,
    absolute_endpoint_evidence,
)


@pytest.fixture
def config():
    return ProtocolConfig(n_candidates=3)


@pytest.fixture
def validated_data(config):

    n = 500

    labels = np.concatenate([
        np.ones(n, dtype=np.int8),
        np.zeros(n, dtype=np.int8),
    ])

    ids = tuple(
        f"P{i:04d}"
        for i in range(2 * n)
    )

    reference = labels.copy()

    # Reference: Se = 94%, Sp = 92%.
    reference[:30] = 0
    reference[n:n + 40] = 1

    candidate_a = reference.copy()

    # Candidate B: additional 1% loss
    # in each diagnostic class.
    candidate_b = reference.copy()

    candidate_b[30:35] = 0
    candidate_b[n + 40:n + 45] = 1

    # Candidate C: additional 20% loss
    # in each diagnostic class.
    candidate_c = reference.copy()

    candidate_c[30:130] = 0
    candidate_c[n + 40:n + 140] = 1

    return validate_predictions(
        unit_ids=ids,
        labels=labels,
        reference=PredictionSet(
            ids, reference
        ),
        candidates={
            "INT8-A": PredictionSet(
                ids, candidate_a
            ),
            "INT8-B": PredictionSet(
                ids, candidate_b
            ),
            "INT8-C": PredictionSet(
                ids, candidate_c
            ),
        },
        config=config,
    )


@pytest.fixture
def evidence(validated_data, config):

    return assemble_evidence(
        validated_data,
        config,
    )


def test_relative_endpoint_estimate():

    counts = PairedCounts(
        80, 5, 10, 5
    )

    result = relative_endpoint_evidence(
        endpoint="relative_se",
        counts=counts,
        margin=0.03,
        alpha=0.05,
    )

    assert result.estimate == pytest.approx(
        0.05
    )

    assert result.boundary == -0.03
    assert result.n == 100
    assert result.paired_counts == counts


def test_absolute_endpoint_estimate():

    result = absolute_endpoint_evidence(
        endpoint="absolute_se",
        successes=94,
        n=100,
        floor=0.85,
        alpha=0.05,
    )

    assert result.estimate == 0.94
    assert result.successes == 94
    assert result.boundary == 0.85


def test_complete_model_family(evidence):

    assert set(evidence.models) == {
        "reference",
        "INT8-A",
        "INT8-B",
        "INT8-C",
    }


def test_reference_has_two_endpoints(evidence):

    reference = evidence.models["reference"]

    assert reference.is_reference

    assert set(reference.endpoints) == {
        "absolute_se",
        "absolute_sp",
    }


@pytest.mark.parametrize(
    "model_id",
    ["INT8-A", "INT8-B", "INT8-C"],
)
def test_candidate_has_four_endpoints(
    evidence, model_id
):

    model = evidence.models[model_id]

    assert not model.is_reference

    assert set(model.endpoints) == {
        "relative_se",
        "relative_sp",
        "absolute_se",
        "absolute_sp",
    }


def test_acceptance_family_size(
    evidence, config
):

    assert len(evidence.acceptance) == (
        config.acceptance_family_size
    )

    assert len(evidence.acceptance) == 4


def test_violation_family_size(
    evidence, config
):

    assert len(evidence.violation) == (
        config.rejection_family_size
    )

    assert len(evidence.violation) == 14


def test_reference_performance(evidence):

    endpoints = evidence.models[
        "reference"
    ].endpoints

    assert endpoints[
        "absolute_se"
    ].estimate == pytest.approx(0.94)

    assert endpoints[
        "absolute_sp"
    ].estimate == pytest.approx(0.92)


def test_identical_candidate(evidence):

    endpoints = evidence.models[
        "INT8-A"
    ].endpoints

    assert endpoints[
        "relative_se"
    ].estimate == 0

    assert endpoints[
        "relative_sp"
    ].estimate == 0

    assert endpoints[
        "relative_se"
    ].paired_counts.discordance == 0


def test_mild_deterioration(evidence):

    endpoints = evidence.models[
        "INT8-B"
    ].endpoints

    assert endpoints[
        "relative_se"
    ].estimate == pytest.approx(-0.01)

    assert endpoints[
        "relative_sp"
    ].estimate == pytest.approx(-0.01)


def test_severe_deterioration(evidence):

    endpoints = evidence.models[
        "INT8-C"
    ].endpoints

    assert endpoints[
        "relative_se"
    ].estimate == pytest.approx(-0.20)

    assert endpoints[
        "relative_sp"
    ].estimate == pytest.approx(-0.20)

    assert endpoints[
        "absolute_se"
    ].estimate == pytest.approx(0.74)

    assert endpoints[
        "absolute_sp"
    ].estimate == pytest.approx(0.72)


def test_iut_consistency(evidence):

    for model_id, model in evidence.models.items():

        expected = max(
            endpoint.p_accept
            for endpoint in model.endpoints.values()
        )

        assert evidence.acceptance[
            model_id
        ].raw_pvalue == expected


def test_violation_mapping_consistency(evidence):

    for model_id, model in evidence.models.items():

        for name, endpoint in model.endpoints.items():

            result = evidence.violation[
                (model_id, name)
            ]

            assert result.raw_pvalue == (
                endpoint.p_violate
            )


def test_reference_certification(evidence):

    assert evidence.acceptance[
        "reference"
    ].significant


def test_identical_candidate_certification(evidence):

    assert evidence.acceptance[
        "INT8-A"
    ].significant


def test_bad_candidate_not_certified(evidence):

    assert not evidence.acceptance[
        "INT8-C"
    ].significant


def test_bad_candidate_violation(evidence):

    for endpoint in [
        "relative_se",
        "relative_sp",
        "absolute_se",
        "absolute_sp",
    ]:

        assert evidence.violation[
            ("INT8-C", endpoint)
        ].significant


def test_all_probability_values_valid(evidence):

    for model in evidence.models.values():

        for endpoint in model.endpoints.values():

            assert 0 <= endpoint.p_accept <= 1
            assert 0 <= endpoint.p_violate <= 1

    for family in [
        evidence.acceptance,
        evidence.violation,
    ]:

        for result in family.values():

            assert (
                0 <= result.raw_pvalue
                <= result.adjusted_pvalue
                <= 1
            )


def test_bounds_contain_point_estimates(evidence):

    for model in evidence.models.values():

        for endpoint in model.endpoints.values():

            assert (
                endpoint.lower_bound
                <= endpoint.estimate
                <= endpoint.upper_bound
            )


def test_config_fingerprint(evidence, config):

    assert evidence.config_fingerprint == (
        config.fingerprint()
    )


def test_family_is_immutable(evidence):

    with pytest.raises(TypeError):

        evidence.models["new"] = None

    with pytest.raises(TypeError):

        evidence.acceptance["new"] = None

    with pytest.raises(TypeError):

        evidence.violation[
            ("new", "endpoint")
        ] = None


def test_endpoints_are_immutable(evidence):

    with pytest.raises(TypeError):

        evidence.models[
            "INT8-A"
        ].endpoints["new"] = None


def test_mismatched_configuration(validated_data):

    wrong_config = ProtocolConfig(
        n_candidates=4
    )

    with pytest.raises(ValueError):

        assemble_evidence(
            validated_data,
            wrong_config,
        )


def test_deterministic_evidence(
    validated_data, config
):

    first = assemble_evidence(
        validated_data, config
    )

    second = assemble_evidence(
        validated_data, config
    )

    assert first == second


from dataclasses import replace
from types import MappingProxyType

from medpareto.decision import (
    DecisionStatus,
    DecisionReason,
    resolve_status,
    make_decisions,
)

from medpareto.select import holm_correction


@pytest.mark.parametrize(
    "accept,violate,status,reason",
    [
        (
            True, False,
            DecisionStatus.ACCEPTED,
            DecisionReason.ALL_CONSTRAINTS_CERTIFIED,
        ),
        (
            False, True,
            DecisionStatus.REJECTED,
            DecisionReason.CERTIFIED_VIOLATION,
        ),
        (
            False, False,
            DecisionStatus.INCONCLUSIVE,
            DecisionReason.INSUFFICIENT_EVIDENCE,
        ),
        (
            True, True,
            DecisionStatus.INCONCLUSIVE,
            DecisionReason.CONFLICTING_EVIDENCE,
        ),
    ],
)
def test_decision_truth_table(
    accept, violate, status, reason
):

    assert resolve_status(
        accept, violate
    ) == (status, reason)


@pytest.mark.parametrize(
    "accept,violate",
    [
        (1, False),
        (False, 0),
        ("True", False),
        (None, True),
    ],
)
def test_invalid_decision_signals(
    accept, violate
):

    with pytest.raises(ValueError):

        resolve_status(accept, violate)


@pytest.fixture
def decision_report(evidence, config):

    return make_decisions(
        evidence,
        config,
    )


def test_reference_accepted(decision_report):

    assert decision_report.reference_accepted

    assert decision_report.decisions[
        "reference"
    ].status == DecisionStatus.ACCEPTED


def test_identical_candidate_accepted(
    decision_report
):

    assert decision_report.decisions[
        "INT8-A"
    ].status == DecisionStatus.ACCEPTED


def test_severe_deterioration_rejected(
    decision_report
):

    result = decision_report.decisions[
        "INT8-C"
    ]

    assert result.status == (
        DecisionStatus.REJECTED
    )

    assert len(result.violated_endpoints) == 4


def test_accepted_candidates_only(
    decision_report
):

    assert "INT8-A" in (
        decision_report.accepted_candidates
    )

    assert "INT8-C" not in (
        decision_report.accepted_candidates
    )

    assert "reference" not in (
        decision_report.accepted_candidates
    )


def test_no_conflict_in_valid_fixture(
    decision_report
):

    assert not decision_report.has_conflict
    assert not decision_report.selection_blocked


def test_decision_report_immutable(
    decision_report
):

    with pytest.raises(TypeError):

        decision_report.decisions["new"] = None


def test_decision_deterministic(
    evidence, config
):

    assert make_decisions(
        evidence, config
    ) == make_decisions(
        evidence, config
    )


def test_wrong_config_rejected(
    evidence, config
):

    modified = replace(
        config,
        delta_se=0.04,
    )

    with pytest.raises(ValueError):

        make_decisions(evidence, modified)


def test_missing_acceptance_hypothesis(
    evidence, config
):

    incomplete = dict(evidence.acceptance)

    del incomplete["INT8-A"]

    modified = replace(
        evidence,
        acceptance=incomplete,
    )

    with pytest.raises(ValueError):

        make_decisions(modified, config)


def test_missing_violation_hypothesis(
    evidence, config
):

    incomplete = dict(evidence.violation)

    del incomplete[
        ("INT8-A", "relative_se")
    ]

    modified = replace(
        evidence,
        violation=incomplete,
    )

    with pytest.raises(ValueError):

        make_decisions(modified, config)


def test_missing_endpoint(
    evidence, config
):

    models = dict(evidence.models)

    model = models["INT8-A"]

    endpoints = dict(model.endpoints)

    del endpoints["relative_se"]

    models["INT8-A"] = replace(
        model,
        endpoints=endpoints,
    )

    modified = replace(
        evidence,
        models=models,
    )

    with pytest.raises(ValueError):

        make_decisions(modified, config)


def test_inconsistent_adjusted_pvalue(
    evidence, config
):

    acceptance = dict(evidence.acceptance)

    original = acceptance["INT8-A"]

    acceptance["INT8-A"] = replace(
        original,
        adjusted_pvalue=1.0,
    )

    modified = replace(
        evidence,
        acceptance=acceptance,
    )

    with pytest.raises(ValueError):

        make_decisions(modified, config)


def test_conflict_blocks_entire_selection(
    evidence, config
):

    # Deliberately inject contradictory raw evidence.
    # This is a fault-injection test, not a plausible
    # result from the statistical inference module.

    models = dict(evidence.models)

    model = models["INT8-A"]

    endpoints = dict(model.endpoints)

    endpoints["relative_se"] = replace(
        endpoints["relative_se"],
        p_violate=0.0,
    )

    models["INT8-A"] = replace(
        model,
        endpoints=MappingProxyType(endpoints),
    )

    keys = tuple(evidence.violation)

    raw = {
        str(i): models[model_id].endpoints[
            endpoint
        ].p_violate
        for i, (model_id, endpoint)
        in enumerate(keys)
    }

    corrected = holm_correction(
        raw,
        config.alpha_reject,
    )

    violation = {
        key: corrected[str(i)]
        for i, key in enumerate(keys)
    }

    modified = replace(
        evidence,
        models=models,
        violation=violation,
    )

    report = make_decisions(
        modified, config
    )

    result = report.decisions["INT8-A"]

    assert result.conflict

    assert result.status == (
        DecisionStatus.INCONCLUSIVE
    )

    assert report.selection_blocked

    assert report.accepted_candidates == ()

    assert not report.reference_accepted


from medpareto.pareto import (
    ModelCost,
    constrained_pareto,
)


@pytest.fixture
def computational_costs():

    return {
        "reference": ModelCost(
            "reference", 40_000_000, 40.0
        ),

        "INT8-A": ModelCost(
            "INT8-A", 12_000_000, 25.0
        ),

        "INT8-B": ModelCost(
            "INT8-B", 10_000_000, 20.0
        ),

        "INT8-C": ModelCost(
            "INT8-C", 5_000_000, 8.0
        ),
    }


def test_statistically_constrained_frontier(
    decision_report,
    computational_costs,
):

    result = constrained_pareto(
        decision_report,
        computational_costs,
    )

    assert "INT8-A" in result.eligible_models

    assert "INT8-C" in result.excluded_models

    assert "INT8-C" not in result.frontier

    assert "reference" not in result.frontier

    assert set(result.frontier).issubset(
        decision_report.accepted_candidates
    )


def test_fastest_invalid_model_excluded(
    decision_report,
    computational_costs,
):

    fastest = min(
        computational_costs.values(),
        key=lambda c: c.p95_latency_ms,
    )

    assert fastest.model_id == "INT8-C"

    result = constrained_pareto(
        decision_report,
        computational_costs,
    )

    assert fastest.model_id not in result.frontier


def test_missing_cost_rejected(
    decision_report,
    computational_costs,
):

    incomplete = dict(computational_costs)

    del incomplete["INT8-A"]

    with pytest.raises(ValueError):

        constrained_pareto(
            decision_report,
            incomplete,
        )


def test_extra_cost_rejected(
    decision_report,
    computational_costs,
):

    modified = dict(computational_costs)

    modified["extra"] = ModelCost(
        "extra", 100, 1.0
    )

    with pytest.raises(ValueError):

        constrained_pareto(
            decision_report,
            modified,
        )


def test_no_accepted_candidates(
    decision_report,
    computational_costs,
):

    decisions = {
        model_id: (
            decision
            if decision.is_reference
            else replace(
                decision,
                status=DecisionStatus.INCONCLUSIVE,
                reason=DecisionReason.INSUFFICIENT_EVIDENCE,
                acceptance_certified=False,
                violated_endpoints=(),
                conflict=False,
            )
        )
        for model_id, decision
        in decision_report.decisions.items()
    }

    modified = replace(
        decision_report,
        decisions=MappingProxyType(decisions),
    )

    result = constrained_pareto(
        modified,
        computational_costs,
    )

    assert result.frontier == ()
    assert result.eligible_models == ()

    assert set(result.excluded_models) == {
        "INT8-A",
        "INT8-B",
        "INT8-C",
    }


def test_conflict_blocks_pareto(
    decision_report,
    computational_costs,
):

    decisions = dict(
        decision_report.decisions
    )

    decisions["INT8-A"] = replace(
        decisions["INT8-A"],
        status=DecisionStatus.INCONCLUSIVE,
        reason=DecisionReason.CONFLICTING_EVIDENCE,
        acceptance_certified=True,
        violated_endpoints=("relative_se",),
        conflict=True,
    )

    modified = replace(
        decision_report,
        decisions=MappingProxyType(decisions),
    )

    result = constrained_pareto(
        modified,
        computational_costs,
    )

    assert result.selection_blocked
    assert result.frontier == ()
    assert result.eligible_models == ()


def test_pareto_partition(
    decision_report,
    computational_costs,
):

    result = constrained_pareto(
        decision_report,
        computational_costs,
    )

    frontier = set(result.frontier)
    dominated = set(result.dominated_models)
    excluded = set(result.excluded_models)

    assert not frontier & dominated
    assert not frontier & excluded
    assert not dominated & excluded

    assert frontier | dominated | excluded == {
        "INT8-A",
        "INT8-B",
        "INT8-C",
    }
