
import math

import numpy as np
import pytest
from scipy.stats import binom

from medpareto.stats import (
    PairedCounts,
    clopper_pearson_lower,
    clopper_pearson_upper,
    paired_difference_lower,
    paired_difference_upper,
)


def test_lower_zero_successes():
    assert clopper_pearson_lower(0, 100, 0.05) == 0


def test_upper_all_successes():
    assert clopper_pearson_upper(100, 100, 0.05) == 1


def test_lower_all_successes_closed_form():
    n = 100
    alpha = 0.05

    expected = alpha ** (1 / n)

    assert clopper_pearson_lower(
        n, n, alpha
    ) == pytest.approx(expected)


def test_upper_zero_successes_closed_form():
    n = 100
    alpha = 0.05

    expected = 1 - alpha ** (1 / n)

    assert clopper_pearson_upper(
        0, n, alpha
    ) == pytest.approx(expected)


def test_lower_bound_binomial_tail_identity():
    x, n, alpha = 80, 100, 0.025

    lower = clopper_pearson_lower(x, n, alpha)

    assert binom.sf(
        x - 1, n, lower
    ) == pytest.approx(alpha, abs=1e-12)


def test_upper_bound_binomial_tail_identity():
    x, n, alpha = 80, 100, 0.025

    upper = clopper_pearson_upper(x, n, alpha)

    assert binom.cdf(
        x, n, upper
    ) == pytest.approx(alpha, abs=1e-12)


def test_protocol_zero_discordance_example():
    counts = PairedCounts(120, 15, 0, 0)

    lower = paired_difference_lower(
        counts, alpha=0.01
    )

    expected = (0.01 / 2) ** (1 / 135) - 1

    assert lower == pytest.approx(
        expected, abs=1e-12
    )

    assert lower < -0.03


def test_zero_discordance_large_sample():
    counts = PairedCounts(450, 50, 0, 0)

    lower = paired_difference_lower(
        counts, alpha=0.01
    )

    assert lower > -0.03


def test_zero_discordance_symmetry():
    counts = PairedCounts(90, 10, 0, 0)

    lower = paired_difference_lower(counts, 0.05)
    upper = paired_difference_upper(counts, 0.05)

    assert lower == pytest.approx(-upper)


def test_reverse_bound_identity():
    counts = PairedCounts(80, 5, 10, 5)

    assert paired_difference_upper(
        counts, 0.05
    ) == pytest.approx(
        -paired_difference_lower(
            counts.reversed(), 0.05
        )
    )


def test_complete_improvement():
    counts = PairedCounts(0, 0, 100, 0)

    lower = paired_difference_lower(counts, 0.05)
    upper = paired_difference_upper(counts, 0.05)

    assert 0 < lower <= 1
    assert upper == 1


def test_complete_deterioration():
    counts = PairedCounts(0, 0, 0, 100)

    lower = paired_difference_lower(counts, 0.05)
    upper = paired_difference_upper(counts, 0.05)

    assert lower == -1
    assert -1 <= upper < 0


def test_lower_bound_monotonicity():
    counts = PairedCounts(80, 5, 10, 5)

    alphas = np.linspace(0.001, 0.99, 100)

    bounds = [
        paired_difference_lower(counts, float(a))
        for a in alphas
    ]

    assert np.all(np.diff(bounds) >= -1e-12)


def test_upper_bound_monotonicity():
    counts = PairedCounts(80, 5, 10, 5)

    alphas = np.linspace(0.001, 0.99, 100)

    bounds = [
        paired_difference_upper(counts, float(a))
        for a in alphas
    ]

    assert np.all(np.diff(bounds) <= 1e-12)


@pytest.mark.parametrize(
    "alpha",
    [
        0,
        1,
        -0.05,
        float("nan"),
        float("inf"),
        True,
    ],
)
def test_invalid_alpha(alpha):
    counts = PairedCounts(80, 5, 10, 5)

    with pytest.raises(ValueError):
        paired_difference_lower(counts, alpha)


@pytest.mark.parametrize(
    "x,n",
    [
        (-1, 100),
        (101, 100),
        (0, 0),
        (0.5, 100),
        (True, 100),
    ],
)
def test_invalid_binomial_counts(x, n):
    with pytest.raises(ValueError):
        clopper_pearson_lower(x, n, 0.05)

    with pytest.raises(ValueError):
        clopper_pearson_upper(x, n, 0.05)


def test_exhaustive_small_n_bound_properties():
    for n in range(1, 21):
        for x_plus in range(n + 1):
            for x_minus in range(n - x_plus + 1):

                counts = PairedCounts(
                    n11=n - x_plus - x_minus,
                    n00=0,
                    x_plus=x_plus,
                    x_minus=x_minus,
                )

                lower = paired_difference_lower(
                    counts, 0.05
                )

                upper = paired_difference_upper(
                    counts, 0.05
                )

                assert math.isfinite(lower)
                assert math.isfinite(upper)

                assert -1 <= lower <= upper <= 1

                assert lower <= counts.delta + 1e-12
                assert upper >= counts.delta - 1e-12
