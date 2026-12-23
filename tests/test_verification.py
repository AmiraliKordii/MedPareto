
import math

import pytest

from medpareto.verification import (
    DiscordanceDistribution,
    enumerate_outcomes,
    multinomial_probability,
    exact_rejection_probability,
)


def test_distribution_parameterization():
    dist = DiscordanceDistribution(
        delta=-0.03,
        q=0.10,
    )

    assert dist.pi_plus == pytest.approx(0.035)
    assert dist.pi_minus == pytest.approx(0.065)
    assert dist.pi_zero == pytest.approx(0.90)


@pytest.mark.parametrize(
    "delta,q",
    [
        (0.2, 0.1),
        (-0.2, 0.1),
        (0, -0.1),
        (0, 1.1),
        (float("nan"), 0.1),
        (0, float("inf")),
    ],
)
def test_infeasible_distribution(delta, q):
    with pytest.raises(ValueError):
        DiscordanceDistribution(delta, q)


@pytest.mark.parametrize("n", [1, 5, 10, 20])
def test_number_of_outcomes(n):

    outcomes = list(enumerate_outcomes(n))

    assert len(outcomes) == math.comb(n + 2, 2)
    assert len(set(outcomes)) == len(outcomes)

    assert all(
        sum(outcome) == n
        for outcome in outcomes
    )


@pytest.mark.parametrize(
    "delta,q",
    [
        (0, 0),
        (-0.03, 0.03),
        (-0.03, 0.10),
        (0, 0.20),
        (0, 1),
        (1, 1),
        (-1, 1),
    ],
)
def test_probability_mass_normalization(delta, q):

    dist = DiscordanceDistribution(delta, q)

    total = math.fsum(
        multinomial_probability(*outcome, dist)
        for outcome in enumerate_outcomes(20)
    )

    assert total == pytest.approx(
        1.0,
        abs=1e-12,
        rel=0,
    )


@pytest.mark.parametrize("n", [10, 20, 50])
@pytest.mark.parametrize("alpha", [0.01, 0.05])
def test_type_one_error_at_null_boundary(n, alpha):

    boundary = -0.03

    for q in [0.03, 0.05, 0.10, 0.20, 0.50, 1.0]:

        dist = DiscordanceDistribution(
            delta=boundary,
            q=q,
        )

        error = exact_rejection_probability(
            n=n,
            distribution=dist,
            boundary=boundary,
            alpha=alpha,
        )

        assert error <= alpha + 1e-12, (
            f"Type I error inflation: "
            f"n={n}, q={q}, alpha={alpha}, "
            f"error={error}"
        )


@pytest.mark.parametrize("n", [10, 20])
def test_type_one_error_inside_null(n):

    boundary = -0.03
    alpha = 0.05

    for delta in [-0.06, -0.10, -0.20, -0.50, -1.0]:
        for q in [0.10, 0.20, 0.50, 1.0]:

            if abs(delta) > q:
                continue

            dist = DiscordanceDistribution(
                delta=delta,
                q=q,
            )

            error = exact_rejection_probability(
                n=n,
                distribution=dist,
                boundary=boundary,
                alpha=alpha,
            )

            assert error <= alpha + 1e-12


@pytest.mark.parametrize("n", [10, 20, 50])
def test_reverse_null_boundary(n):

    alpha = 0.05
    boundary = 0.03

    # Distribution of -D for the reverse test.
    for q in [0.03, 0.10, 0.20, 0.50, 1.0]:

        dist = DiscordanceDistribution(
            delta=boundary,
            q=q,
        )

        error = exact_rejection_probability(
            n=n,
            distribution=dist,
            boundary=boundary,
            alpha=alpha,
        )

        assert error <= alpha + 1e-12


def test_reverse_null_interior():

    for delta in [-0.20, -0.03, 0, 0.015]:
        for q in [0.03, 0.20, 0.50, 1.0]:

            if abs(delta) > q:
                continue

            dist = DiscordanceDistribution(delta, q)

            error = exact_rejection_probability(
                n=20,
                distribution=dist,
                boundary=0.03,
                alpha=0.05,
            )

            assert error <= 0.05 + 1e-12


def test_complete_deterioration_never_accepted():

    dist = DiscordanceDistribution(
        delta=-1,
        q=1,
    )

    probability = exact_rejection_probability(
        n=20,
        distribution=dist,
        boundary=-0.03,
        alpha=0.05,
    )

    assert probability == 0


def test_complete_improvement_detected():

    dist = DiscordanceDistribution(
        delta=1,
        q=1,
    )

    probability = exact_rejection_probability(
        n=20,
        distribution=dist,
        boundary=-0.03,
        alpha=0.05,
    )

    assert probability == pytest.approx(1.0)
