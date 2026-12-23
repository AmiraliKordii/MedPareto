
import pytest

from medpareto.config import ProtocolConfig

from medpareto.pareto import ModelCost

from medpareto.benefit import (
    BlockLatency,
    BenchmarkProfile,
    relative_reduction,
    evaluate_benefit,
    evaluate_stable_benefit,
    evaluate_benefit_family,
)


@pytest.fixture
def config():
    return ProtocolConfig()


@pytest.fixture
def reference_cost():
    return ModelCost("reference", 1000, 100.0)


def profile(
    model_id,
    size,
    pooled_latency,
    block_latencies,
):

    return BenchmarkProfile(
        cost=ModelCost(
            model_id,
            size,
            pooled_latency,
        ),
        blocks=tuple(
            BlockLatency(i, latency)
            for i, latency in enumerate(
                block_latencies, start=1
            )
        ),
    )


@pytest.fixture
def reference_profile():

    return profile(
        "reference",
        1000,
        100.0,
        [100.0] * 10,
    )


@pytest.mark.parametrize(
    "candidate,reference,expected",
    [
        (80, 100, 0.20),
        (90, 100, 0.10),
        (100, 100, 0.0),
        (105, 100, -0.05),
        (50, 100, 0.50),
    ],
)
def test_relative_reduction(
    candidate, reference, expected
):

    assert relative_reduction(
        candidate, reference
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "size,latency,expected",
    [
        (800, 100, True),
        (1000, 90, True),
        (800, 105, True),
        (1050, 90, True),
        (799, 106, False),
        (1051, 80, False),
        (900, 95, False),
        (801, 91, False),
        (1000, 100, False),
        (500, 50, True),
        (1000, 91, False),
        (800, 106, False),
    ],
)
def test_benefit_thresholds(
    size,
    latency,
    expected,
    reference_cost,
    config,
):

    candidate = ModelCost(
        "A", size, latency
    )

    result = evaluate_benefit(
        candidate,
        reference_cost,
        config,
    )

    assert result.passed == expected


@pytest.mark.parametrize(
    "successful,expected",
    [
        (0, False),
        (7, False),
        (8, True),
        (9, True),
        (10, True),
    ],
)
def test_stability_threshold(
    successful,
    expected,
    reference_profile,
    config,
):

    candidate = profile(
        "A",
        1000,
        85.0,
        [85.0] * successful
        + [98.0] * (10 - successful),
    )

    result = evaluate_stable_benefit(
        candidate,
        reference_profile,
        config,
    )

    assert result.successful_blocks == successful
    assert result.stability_met == expected
    assert result.eligible == expected


def test_pooled_failure_blocks_eligibility(
    reference_profile, config
):

    candidate = profile(
        "A", 1000, 95.0,
        [85.0] * 8 + [95.0] * 2,
    )

    result = evaluate_stable_benefit(
        candidate,
        reference_profile,
        config,
    )

    assert result.stability_met
    assert not result.pooled.passed
    assert not result.eligible


def test_size_only_benefit(
    reference_profile, config
):

    candidate = profile(
        "A", 700, 102.0,
        [102.0] * 10,
    )

    result = evaluate_stable_benefit(
        candidate,
        reference_profile,
        config,
    )

    assert result.successful_blocks == 10
    assert result.eligible


def test_size_benefit_with_unstable_latency(
    reference_profile, config
):

    candidate = profile(
        "A", 700, 104.0,
        [102.0] * 7 + [110.0] * 3,
    )

    result = evaluate_stable_benefit(
        candidate,
        reference_profile,
        config,
    )

    assert result.pooled.passed
    assert result.successful_blocks == 7
    assert not result.eligible


def test_matched_block_ids(config):

    reference = profile(
        "reference",
        1000,
        100.0,
        [50.0, 150.0] * 5,
    )

    candidate = profile(
        "A",
        1000,
        85.0,
        [40.0, 120.0] * 5,
    )

    reversed_candidate = BenchmarkProfile(
        cost=candidate.cost,
        blocks=tuple(reversed(candidate.blocks)),
    )

    result = evaluate_stable_benefit(
        reversed_candidate,
        reference,
        config,
    )

    assert result.successful_blocks == 10

    for block in result.blocks:

        assert block.evidence.latency_reduction == (
            pytest.approx(0.20)
        )


def test_missing_blocks(
    reference_profile, config
):

    candidate = profile(
        "A", 500, 50.0,
        [50.0] * 9,
    )

    with pytest.raises(ValueError):

        evaluate_stable_benefit(
            candidate,
            reference_profile,
            config,
        )


def test_duplicate_blocks():

    with pytest.raises(ValueError):

        BenchmarkProfile(
            cost=ModelCost("A", 500, 50),
            blocks=(
                BlockLatency(1, 50),
                BlockLatency(1, 60),
            ),
        )


def test_invalid_block_ids(
    reference_profile, config
):

    candidate = BenchmarkProfile(
        cost=ModelCost("A", 500, 50),
        blocks=tuple(
            BlockLatency(i, 50)
            for i in range(2, 12)
        ),
    )

    with pytest.raises(ValueError):

        evaluate_stable_benefit(
            candidate,
            reference_profile,
            config,
        )


@pytest.mark.parametrize(
    "latency",
    [
        0, -1, float("nan"),
        float("inf"), True, "50",
    ],
)
def test_invalid_block_latency(latency):

    with pytest.raises(ValueError):

        BlockLatency(1, latency)


@pytest.mark.parametrize(
    "block_id",
    [0, -1, 1.5, True, "1"],
)
def test_invalid_block_identifier(block_id):

    with pytest.raises(ValueError):

        BlockLatency(block_id, 50)


@pytest.mark.parametrize(
    "candidate,reference",
    [
        (0, 100),
        (100, 0),
        (-1, 100),
        (100, float("nan")),
        (float("inf"), 100),
        (True, 100),
    ],
)
def test_invalid_relative_reduction(
    candidate, reference
):

    with pytest.raises(ValueError):

        relative_reduction(
            candidate, reference
        )


@pytest.fixture
def profiles(reference_profile):

    return {
        "reference": reference_profile,

        "A": profile(
            "A", 300, 70.0,
            [70.0] * 10,
        ),

        "B": profile(
            "B", 950, 95.0,
            [95.0] * 10,
        ),

        "C": profile(
            "C", 200, 80.0,
            [80.0] * 10,
        ),
    }


@pytest.fixture
def costs(profiles):

    return {
        model_id: p.cost
        for model_id, p in profiles.items()
    }


def test_complete_benefit_family(
    profiles, costs, config
):

    results = evaluate_benefit_family(
        profiles, costs, config
    )

    assert set(results) == {"A", "B", "C"}

    assert results["A"].eligible
    assert not results["B"].eligible
    assert results["C"].eligible


def test_family_immutable(
    profiles, costs, config
):

    results = evaluate_benefit_family(
        profiles, costs, config
    )

    with pytest.raises(TypeError):

        results["D"] = None


def test_missing_profile(
    profiles, costs, config
):

    modified = dict(profiles)
    del modified["A"]

    with pytest.raises(ValueError):

        evaluate_benefit_family(
            modified, costs, config
        )


def test_cost_profile_mismatch(
    profiles, costs, config
):

    modified = dict(costs)

    modified["A"] = ModelCost(
        "A", 999, 99.0
    )

    with pytest.raises(ValueError):

        evaluate_benefit_family(
            profiles, modified, config
        )


def test_incomplete_family(
    profiles, costs, config
):

    modified_profiles = dict(profiles)
    modified_costs = dict(costs)

    del modified_profiles["A"]
    del modified_costs["A"]

    with pytest.raises(ValueError):

        evaluate_benefit_family(
            modified_profiles,
            modified_costs,
            config,
        )


def test_benefit_config_fingerprint(
    reference_profile, config
):

    candidate = profile(
        "A", 500, 50.0,
        [50.0] * 10,
    )

    result = evaluate_stable_benefit(
        candidate,
        reference_profile,
        config,
    )

    assert result.config_fingerprint == (
        config.fingerprint()
    )
