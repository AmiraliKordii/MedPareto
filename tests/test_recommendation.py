
from dataclasses import replace
from types import MappingProxyType

import pytest

from medpareto.config import ProtocolConfig

from medpareto.decision import (
    DecisionStatus,
    DecisionReason,
    ModelDecision,
    DecisionReport,
)

from medpareto.pareto import ModelCost

from medpareto.benefit import (
    BlockLatency,
    BenchmarkProfile,
)

from medpareto.recommendation import (
    RecommendationStatus,
    RecommendationReason,
    latency_shortlist,
    recommend_model,
)


@pytest.fixture
def config():
    return ProtocolConfig()


def decision(model_id, status):

    accepted = status == DecisionStatus.ACCEPTED
    rejected = status == DecisionStatus.REJECTED

    if accepted:
        reason = (
            DecisionReason.ALL_CONSTRAINTS_CERTIFIED
        )
    elif rejected:
        reason = DecisionReason.CERTIFIED_VIOLATION
    else:
        reason = DecisionReason.INSUFFICIENT_EVIDENCE

    return ModelDecision(
        model_id=model_id,
        is_reference=model_id == "reference",
        status=status,
        reason=reason,
        acceptance_certified=accepted,
        acceptance_raw_pvalue=(
            0.001 if accepted else 0.5
        ),
        acceptance_adjusted_pvalue=(
            0.004 if accepted else 1.0
        ),
        violated_endpoints=(
            ("absolute_se",) if rejected else ()
        ),
        uncertified_endpoints=(
            () if accepted else ("absolute_se",)
        ),
        conflict=False,
    )


def report(config, statuses):

    return DecisionReport(
        decisions=MappingProxyType({
            model_id: decision(model_id, status)
            for model_id, status in statuses.items()
        }),
        config_fingerprint=config.fingerprint(),
    )


def profile(
    model_id,
    size,
    latency,
    block_latencies=None,
):

    if block_latencies is None:
        block_latencies = [latency] * 10

    return BenchmarkProfile(
        cost=ModelCost(
            model_id, size, latency
        ),
        blocks=tuple(
            BlockLatency(i, value)
            for i, value in enumerate(
                block_latencies, start=1
            )
        ),
    )


@pytest.fixture
def profiles():

    return {
        "reference": profile(
            "reference", 4000, 40.0
        ),
        "A": profile(
            "A", 1200, 20.0
        ),
        "B": profile(
            "B", 900, 20.8
        ),
        "C": profile(
            "C", 600, 24.0
        ),
    }


@pytest.fixture
def all_accepted(config):

    return report(config, {
        "reference": DecisionStatus.ACCEPTED,
        "A": DecisionStatus.ACCEPTED,
        "B": DecisionStatus.ACCEPTED,
        "C": DecisionStatus.ACCEPTED,
    })


def test_latency_shortlist_empty():

    assert latency_shortlist({}, 0.05) == ()


def test_latency_shortlist_exact_boundary():

    costs = {
        "A": ModelCost("A", 100, 20.0),
        "B": ModelCost("B", 90, 21.0),
        "C": ModelCost("C", 80, 21.001),
    }

    assert latency_shortlist(
        costs, 0.05
    ) == ("A", "B")


def test_zero_latency_tolerance():

    costs = {
        "A": ModelCost("A", 100, 20.0),
        "B": ModelCost("B", 90, 20.0),
        "C": ModelCost("C", 80, 20.1),
    }

    assert latency_shortlist(
        costs, 0.0
    ) == ("A", "B")


@pytest.mark.parametrize(
    "tolerance",
    [-0.01, 1.0, float("nan"), float("inf"), True],
)
def test_invalid_tolerance(tolerance):

    with pytest.raises(ValueError):
        latency_shortlist({}, tolerance)


def test_select_smallest_within_latency_tolerance(
    all_accepted, profiles, config
):

    result = recommend_model(
        all_accepted, profiles, config
    )

    assert result.status == (
        RecommendationStatus.SELECTED
    )

    assert result.selected_model == "B"

    assert result.latency_shortlist == ("A", "B")

    assert result.pareto.frontier == (
        "A", "B", "C"
    )


def test_fastest_model_selected_with_zero_tolerance(
    profiles, config
):

    modified_config = replace(
        config, latency_tolerance=0.0
    )

    decisions = report(modified_config, {
        model_id: DecisionStatus.ACCEPTED
        for model_id in profiles
    })

    result = recommend_model(
        decisions, profiles, modified_config
    )

    assert result.selected_model == "A"


def test_deterministic_model_id_tie(
    all_accepted, profiles, config
):

    modified = dict(profiles)

    modified["B"] = profile(
        "B", 1200, 20.0
    )

    result = recommend_model(
        all_accepted, modified, config
    )

    assert result.selected_model == "A"


@pytest.mark.parametrize(
    "status",
    [
        DecisionStatus.REJECTED,
        DecisionStatus.INCONCLUSIVE,
    ],
)
def test_ineligible_fast_model_never_selected(
    profiles, config, status
):

    modified = dict(profiles)

    modified["C"] = profile(
        "C", 100, 1.0
    )

    decisions = report(config, {
        "reference": DecisionStatus.ACCEPTED,
        "A": DecisionStatus.ACCEPTED,
        "B": DecisionStatus.ACCEPTED,
        "C": status,
    })

    result = recommend_model(
        decisions, modified, config
    )

    assert result.selected_model != "C"
    assert "C" not in result.pareto.frontier


def test_reference_fallback(
    profiles, config
):

    decisions = report(config, {
        "reference": DecisionStatus.ACCEPTED,
        "A": DecisionStatus.INCONCLUSIVE,
        "B": DecisionStatus.REJECTED,
        "C": DecisionStatus.INCONCLUSIVE,
    })

    result = recommend_model(
        decisions, profiles, config
    )

    assert result.status == (
        RecommendationStatus.FALLBACK
    )

    assert result.selected_model == "reference"


@pytest.mark.parametrize(
    "reference_status",
    [
        DecisionStatus.REJECTED,
        DecisionStatus.INCONCLUSIVE,
    ],
)
def test_abstain_without_certified_model(
    profiles, config, reference_status
):

    decisions = report(config, {
        "reference": reference_status,
        "A": DecisionStatus.REJECTED,
        "B": DecisionStatus.INCONCLUSIVE,
        "C": DecisionStatus.REJECTED,
    })

    result = recommend_model(
        decisions, profiles, config
    )

    assert result.status == (
        RecommendationStatus.ABSTAIN
    )

    assert result.selected_model is None


def test_candidate_can_be_selected_without_reference_acceptance(
    profiles, config
):

    decisions = report(config, {
        "reference": DecisionStatus.REJECTED,
        "A": DecisionStatus.ACCEPTED,
        "B": DecisionStatus.INCONCLUSIVE,
        "C": DecisionStatus.REJECTED,
    })

    result = recommend_model(
        decisions, profiles, config
    )

    assert result.selected_model == "A"


def test_no_meaningful_benefit_fallback(
    all_accepted, profiles, config
):

    modified = dict(profiles)

    for model_id in ("A", "B", "C"):

        modified[model_id] = profile(
            model_id, 3900, 39.0
        )

    result = recommend_model(
        all_accepted, modified, config
    )

    assert result.status == (
        RecommendationStatus.FALLBACK
    )

    assert result.benefit_eligible_models == ()


def test_unstable_model_excluded(
    all_accepted, profiles, config
):

    modified = dict(profiles)

    modified["B"] = profile(
        "B", 900, 20.8,
        [20.0] * 7 + [50.0] * 3,
    )

    result = recommend_model(
        all_accepted, modified, config
    )

    assert not result.benefits["B"].eligible
    assert result.selected_model == "A"


def test_dominated_model_not_selected(
    all_accepted, profiles, config
):

    modified = dict(profiles)

    modified["C"] = profile(
        "C", 1500, 30.0
    )

    result = recommend_model(
        all_accepted, modified, config
    )

    assert "C" in result.pareto.dominated_models
    assert result.selected_model != "C"


def test_conflict_forces_abstention(
    all_accepted, profiles, config
):

    decisions = dict(all_accepted.decisions)

    decisions["A"] = replace(
        decisions["A"],
        status=DecisionStatus.INCONCLUSIVE,
        reason=DecisionReason.CONFLICTING_EVIDENCE,
        conflict=True,
        violated_endpoints=("relative_se",),
    )

    modified = replace(
        all_accepted,
        decisions=MappingProxyType(decisions),
    )

    result = recommend_model(
        modified, profiles, config
    )

    assert result.status == (
        RecommendationStatus.ABSTAIN
    )

    assert result.reason == (
        RecommendationReason.CONFLICTING_EVIDENCE
    )

    assert result.selected_model is None


def test_configuration_mismatch(
    all_accepted, profiles, config
):

    modified_config = replace(
        config, delta_se=0.04
    )

    with pytest.raises(ValueError):

        recommend_model(
            all_accepted,
            profiles,
            modified_config,
        )


def test_missing_profile(
    all_accepted, profiles, config
):

    modified = dict(profiles)
    del modified["A"]

    with pytest.raises(ValueError):

        recommend_model(
            all_accepted, modified, config
        )


def test_order_invariance(
    all_accepted, profiles, config
):

    first = recommend_model(
        all_accepted, profiles, config
    )

    reversed_profiles = dict(
        reversed(tuple(profiles.items()))
    )

    second = recommend_model(
        all_accepted,
        reversed_profiles,
        config,
    )

    assert first == second


def test_recommendation_fingerprint(
    all_accepted, profiles, config
):

    result = recommend_model(
        all_accepted, profiles, config
    )

    assert result.config_fingerprint == (
        config.fingerprint()
    )
