
import math

import pytest

from medpareto.stats import (
    PairedCounts,
    paired_difference_lower,
    paired_difference_pvalue,
    paired_noninferiority_pvalue,
    paired_violation_pvalue,
)


@pytest.mark.parametrize(
    "n,margin",
    [
        (50, 0.03),
        (135, 0.03),
        (250, 0.03),
        (500, 0.03),
        (1000, 0.03),
        (135, 0.01),
        (135, 0.05),
        (50, 0.001),
    ],
)
def test_zero_discordance_analytical_solution(
    n, margin
):
    counts = PairedCounts(n, 0, 0, 0)

    expected = min(
        1.0,
        2 * math.exp(
            n * math.log1p(-margin)
        ),
    )

    actual = paired_noninferiority_pvalue(
        counts,
        margin,
    )

    assert actual >= expected - 1e-14

    assert actual == pytest.approx(
        expected,
        abs=2e-12,
        rel=0,
    )


def test_protocol_example_not_certified():
    counts = PairedCounts(120, 15, 0, 0)

    p = paired_noninferiority_pvalue(
        counts, 0.03
    )

    assert p > 0.01


def test_large_identical_sample_certified():
    counts = PairedCounts(450, 50, 0, 0)

    p = paired_noninferiority_pvalue(
        counts, 0.03
    )

    assert p < 0.01


def test_complete_improvement():
    counts = PairedCounts(0, 0, 100, 0)

    p_accept = paired_noninferiority_pvalue(
        counts, 0.03
    )

    p_reject = paired_violation_pvalue(
        counts, 0.03
    )

    assert p_accept < 0.05
    assert p_reject == 1.0


def test_complete_deterioration():
    counts = PairedCounts(0, 0, 0, 100)

    p_accept = paired_noninferiority_pvalue(
        counts, 0.03
    )

    p_reject = paired_violation_pvalue(
        counts, 0.03
    )

    assert p_accept == 1.0
    assert p_reject < 0.05


def test_identical_models_not_proven_inferior():
    counts = PairedCounts(90, 10, 0, 0)

    assert paired_violation_pvalue(
        counts, 0.03
    ) == 1.0


def test_reverse_test_identity():
    counts = PairedCounts(80, 5, 10, 5)

    actual = paired_violation_pvalue(
        counts, 0.03
    )

    expected = paired_difference_pvalue(
        counts.reversed(),
        null_boundary=0.03,
    )

    assert actual == expected


def test_acceptance_monotonicity_in_margin():
    counts = PairedCounts(450, 50, 0, 0)

    p_small = paired_noninferiority_pvalue(
        counts, 0.01
    )

    p_large = paired_noninferiority_pvalue(
        counts, 0.05
    )

    assert p_large <= p_small


def test_rejection_monotonicity_in_margin():
    counts = PairedCounts(300, 100, 10, 90)

    p_small = paired_violation_pvalue(
        counts, 0.01
    )

    p_large = paired_violation_pvalue(
        counts, 0.05
    )

    assert p_large >= p_small


def test_bound_inversion_consistency():
    counts = PairedCounts(450, 50, 0, 0)

    p = paired_noninferiority_pvalue(
        counts, 0.03
    )

    assert 0 < p < 1

    assert paired_difference_lower(
        counts, p
    ) > -0.03

    below = p - 2e-12

    assert below > 0

    assert paired_difference_lower(
        counts, below
    ) <= -0.03


def test_never_rejected_returns_one():
    counts = PairedCounts(0, 0, 0, 100)

    assert paired_difference_pvalue(
        counts, -0.03
    ) == 1.0


@pytest.mark.parametrize(
    "boundary",
    [
        -1.1,
        1.1,
        float("nan"),
        float("inf"),
        True,
    ],
)
def test_invalid_null_boundary(boundary):
    counts = PairedCounts(80, 5, 10, 5)

    with pytest.raises(ValueError):
        paired_difference_pvalue(
            counts, boundary
        )


@pytest.mark.parametrize(
    "margin",
    [
        0,
        -0.03,
        1,
        float("nan"),
        float("inf"),
        True,
    ],
)
def test_invalid_margin(margin):
    counts = PairedCounts(80, 5, 10, 5)

    with pytest.raises(ValueError):
        paired_noninferiority_pvalue(
            counts, margin
        )

    with pytest.raises(ValueError):
        paired_violation_pvalue(
            counts, margin
        )


@pytest.mark.parametrize(
    "tolerance",
    [
        0,
        -1e-12,
        1e-6,
        float("nan"),
        True,
    ],
)
def test_invalid_tolerance(tolerance):
    counts = PairedCounts(80, 5, 10, 5)

    with pytest.raises(ValueError):
        paired_difference_pvalue(
            counts,
            null_boundary=-0.03,
            tolerance=tolerance,
        )


def test_pvalue_deterministic():
    counts = PairedCounts(450, 50, 0, 0)

    first = paired_noninferiority_pvalue(
        counts, 0.03
    )

    second = paired_noninferiority_pvalue(
        counts, 0.03
    )

    assert first == second


def test_no_certification_at_upper_boundary():
    counts = PairedCounts(0, 0, 100, 0)

    assert paired_difference_pvalue(
        counts, 1.0
    ) == 1.0


def test_small_n_pvalue_range():
    for n in range(1, 7):
        for x_plus in range(n + 1):
            for x_minus in range(
                n - x_plus + 1
            ):
                counts = PairedCounts(
                    n - x_plus - x_minus,
                    0,
                    x_plus,
                    x_minus,
                )

                p_accept = (
                    paired_noninferiority_pvalue(
                        counts, 0.03
                    )
                )

                p_reject = paired_violation_pvalue(
                    counts, 0.03
                )

                assert 0 <= p_accept <= 1
                assert 0 <= p_reject <= 1
