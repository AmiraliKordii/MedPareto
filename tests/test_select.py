
import itertools

import pytest

from medpareto.select import (
    intersection_union_pvalue,
    holm_correction,
)


def independent_holm(pvalues):

    ordered = sorted(
        pvalues.items(),
        key=lambda item: item[1],
    )

    m = len(ordered)
    running_max = 0.0
    adjusted = {}

    for i, (name, p) in enumerate(ordered):

        running_max = max(
            running_max,
            (m - i) * p,
        )

        adjusted[name] = min(
            1.0,
            running_max,
        )

    return adjusted


def test_candidate_iut():

    p = intersection_union_pvalue({
        "relative_se": 0.001,
        "relative_sp": 0.002,
        "absolute_se": 0.003,
        "absolute_sp": 0.04,
    })

    assert p == 0.04


def test_reference_iut():

    p = intersection_union_pvalue({
        "absolute_se": 0.001,
        "absolute_sp": 0.008,
    })

    assert p == 0.008


def test_iut_weakest_endpoint():

    assert intersection_union_pvalue({
        "a": 0,
        "b": 0,
        "c": 0,
        "d": 1,
    }) == 1


def test_empty_iut():

    with pytest.raises(ValueError):
        intersection_union_pvalue({})


@pytest.mark.parametrize(
    "p",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        True,
        "0.01",
    ],
)
def test_invalid_pvalues(p):

    with pytest.raises(ValueError):
        intersection_union_pvalue({"a": p})

    with pytest.raises(ValueError):
        holm_correction({"a": p})


def test_known_holm_example():

    results = holm_correction({
        "reference": 0.002,
        "A": 0.01,
        "B": 0.018,
        "C": 0.08,
    })

    expected = {
        "reference": 0.008,
        "A": 0.03,
        "B": 0.036,
        "C": 0.08,
    }

    for name, value in expected.items():

        assert results[
            name
        ].adjusted_pvalue == pytest.approx(value)

    assert results["reference"].significant
    assert results["A"].significant
    assert results["B"].significant
    assert not results["C"].significant


def test_holm_step_down():

    results = holm_correction({
        "A": 0.02,
        "B": 0.021,
        "C": 0.022,
    })

    assert not any(
        r.significant
        for r in results.values()
    )


def test_holm_ties():

    results = holm_correction({
        "A": 0.01,
        "B": 0.01,
        "C": 0.01,
        "D": 0.01,
    })

    for result in results.values():

        assert result.adjusted_pvalue == pytest.approx(
            0.04
        )

        assert result.significant


def test_holm_all_zero():

    results = holm_correction({
        "A": 0.0,
        "B": 0.0,
    })

    assert all(
        r.significant
        for r in results.values()
    )


def test_holm_all_one():

    results = holm_correction({
        "A": 1.0,
        "B": 1.0,
    })

    assert not any(
        r.significant
        for r in results.values()
    )


def test_holm_single_hypothesis():

    result = holm_correction(
        {"A": 0.03}
    )["A"]

    assert result.adjusted_pvalue == 0.03
    assert result.significant


def test_holm_exact_alpha_boundary():

    result = holm_correction(
        {"A": 0.05}
    )["A"]

    assert result.significant


def test_empty_holm():

    with pytest.raises(ValueError):
        holm_correction({})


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

    with pytest.raises(ValueError):
        holm_correction(
            {"A": 0.01},
            alpha,
        )


def test_holm_order_invariance():

    original = {
        "A": 0.001,
        "B": 0.02,
        "C": 0.02,
        "D": 0.1,
    }

    expected = holm_correction(original)

    for order in itertools.permutations(original):

        reordered = {
            key: original[key]
            for key in order
        }

        assert holm_correction(
            reordered
        ) == expected


def test_exhaustive_independent_holm():

    grid = [
        0.0,
        0.001,
        0.01,
        0.025,
        0.05,
        0.2,
        1.0,
    ]

    for values in itertools.product(
        grid,
        repeat=4,
    ):

        pvalues = {
            str(i): p
            for i, p in enumerate(values)
        }

        expected = independent_holm(
            pvalues
        )

        actual = holm_correction(
            pvalues
        )

        for name, p in expected.items():

            assert actual[
                name
            ].adjusted_pvalue == pytest.approx(
                p,
                abs=1e-14,
                rel=0,
            )

            assert actual[
                name
            ].significant == (p <= 0.05)


@pytest.mark.parametrize(
    "m",
    [4, 6, 14, 22],
)
def test_protocol_family_sizes(m):

    pvalues = {
        str(i): 0.001 * (i + 1)
        for i in range(m)
    }

    expected = independent_holm(pvalues)
    actual = holm_correction(pvalues)

    assert len(actual) == m

    for name in pvalues:

        assert actual[
            name
        ].adjusted_pvalue == pytest.approx(
            expected[name]
        )
