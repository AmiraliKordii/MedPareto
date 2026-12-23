
import math

import pytest

from medpareto.stats import (
    absolute_acceptance_pvalue,
    absolute_violation_pvalue,
)


def independent_binomial_pmf(k, n, p):
    """Independent probability calculation."""

    return (
        math.comb(n, k)
        * p**k
        * (1 - p)**(n - k)
    )


@pytest.mark.parametrize(
    "n",
    [1, 2, 5, 10, 20, 50],
)
@pytest.mark.parametrize(
    "floor",
    [0.2, 0.5, 0.8, 0.85],
)
def test_independent_tail_enumeration(n, floor):

    for x in range(n + 1):

        expected_accept = math.fsum(
            independent_binomial_pmf(
                k, n, floor
            )
            for k in range(x, n + 1)
        )

        expected_reject = math.fsum(
            independent_binomial_pmf(
                k, n, floor
            )
            for k in range(x + 1)
        )

        actual_accept = absolute_acceptance_pvalue(
            x, n, floor
        )

        actual_reject = absolute_violation_pvalue(
            x, n, floor
        )

        assert actual_accept == pytest.approx(
            expected_accept,
            abs=1e-14,
            rel=1e-10,
        )

        assert actual_reject == pytest.approx(
            expected_reject,
            abs=1e-14,
            rel=1e-10,
        )


def test_zero_successes_acceptance():
    assert absolute_acceptance_pvalue(
        0, 100, 0.85
    ) == 1.0


def test_all_successes_violation():
    assert absolute_violation_pvalue(
        100, 100, 0.85
    ) == 1.0


def test_all_successes_closed_form():
    actual = absolute_acceptance_pvalue(
        100, 100, 0.85
    )

    assert actual == pytest.approx(
        0.85**100
    )


def test_zero_successes_closed_form():
    actual = absolute_violation_pvalue(
        0, 100, 0.85
    )

    assert actual == pytest.approx(
        0.15**100,
        abs=0,
        rel=1e-10,
    )


def test_boundary_not_certified():
    # Observed sensitivity exactly equals floor.
    p_accept = absolute_acceptance_pvalue(
        85, 100, 0.85
    )

    p_reject = absolute_violation_pvalue(
        85, 100, 0.85
    )

    assert p_accept > 0.05
    assert p_reject > 0.05


def test_high_performance():
    assert absolute_acceptance_pvalue(
        98, 100, 0.85
    ) < 0.05


def test_low_performance():
    assert absolute_violation_pvalue(
        60, 100, 0.85
    ) < 0.05


def test_acceptance_monotonicity():
    values = [
        absolute_acceptance_pvalue(
            x, 100, 0.85
        )
        for x in range(101)
    ]

    assert all(
        a >= b
        for a, b in zip(values, values[1:])
    )


def test_violation_monotonicity():
    values = [
        absolute_violation_pvalue(
            x, 100, 0.85
        )
        for x in range(101)
    ]

    assert all(
        a <= b
        for a, b in zip(values, values[1:])
    )


@pytest.mark.parametrize(
    "floor",
    [
        0,
        1,
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        True,
    ],
)
def test_invalid_floor(floor):

    with pytest.raises(ValueError):
        absolute_acceptance_pvalue(
            90, 100, floor
        )

    with pytest.raises(ValueError):
        absolute_violation_pvalue(
            90, 100, floor
        )


@pytest.mark.parametrize(
    "x,n",
    [
        (-1, 100),
        (101, 100),
        (0, 0),
        (1.5, 100),
        (True, 100),
    ],
)
def test_invalid_counts(x, n):

    with pytest.raises(ValueError):
        absolute_acceptance_pvalue(
            x, n, 0.85
        )

    with pytest.raises(ValueError):
        absolute_violation_pvalue(
            x, n, 0.85
        )


@pytest.mark.parametrize(
    "n",
    [10, 20, 50, 100],
)
@pytest.mark.parametrize(
    "floor",
    [0.8, 0.85],
)
def test_exact_type_one_error_at_boundary(
    n, floor
):
    """Enumerate null rejection probabilities."""

    alpha = 0.05

    acceptance_error = math.fsum(
        independent_binomial_pmf(
            x, n, floor
        )
        for x in range(n + 1)
        if absolute_acceptance_pvalue(
            x, n, floor
        ) <= alpha
    )

    rejection_error = math.fsum(
        independent_binomial_pmf(
            x, n, floor
        )
        for x in range(n + 1)
        if absolute_violation_pvalue(
            x, n, floor
        ) <= alpha
    )

    assert acceptance_error <= alpha + 1e-12
    assert rejection_error <= alpha + 1e-12
