
import itertools

import numpy as np
import pytest

from medpareto.config import ProtocolConfig

from medpareto.validation import (
    PredictionSet,
    validate_predictions,
)

from medpareto.stats import (
    PairedCounts,
    paired_correctness_counts,
    diagnostic_paired_counts,
    summarize_candidates,
)


def test_known_contingency_table():
    counts = paired_correctness_counts(
        reference_correct=[1, 1, 0, 0, 1, 0],
        candidate_correct=[1, 0, 1, 0, 1, 1],
    )

    assert counts.n11 == 2
    assert counts.n00 == 1
    assert counts.x_plus == 2
    assert counts.x_minus == 1
    assert counts.n == 6


def test_known_performance_values():
    counts = PairedCounts(
        n11=80,
        n00=5,
        x_plus=10,
        x_minus=5,
    )

    assert counts.reference_performance == pytest.approx(
        0.85
    )
    assert counts.candidate_performance == pytest.approx(
        0.90
    )
    assert counts.delta == pytest.approx(0.05)
    assert counts.discordance == pytest.approx(0.15)
    assert counts.variance_d == pytest.approx(0.1475)


def test_risk_difference_identity():
    counts = PairedCounts(80, 5, 10, 5)

    assert counts.delta == pytest.approx(
        counts.candidate_performance
        - counts.reference_performance
    )


def test_identical_models():
    counts = paired_correctness_counts(
        [1, 0, 1, 0],
        [1, 0, 1, 0],
    )

    assert counts.x_plus == 0
    assert counts.x_minus == 0
    assert counts.delta == 0
    assert counts.discordance == 0
    assert counts.variance_d == 0


def test_complete_improvement():
    counts = paired_correctness_counts(
        [0, 0, 0],
        [1, 1, 1],
    )

    assert counts.delta == 1
    assert counts.discordance == 1
    assert counts.variance_d == 0


def test_complete_deterioration():
    counts = paired_correctness_counts(
        [1, 1, 1],
        [0, 0, 0],
    )

    assert counts.delta == -1
    assert counts.discordance == 1
    assert counts.variance_d == 0


def test_complete_balanced_discordance():
    counts = paired_correctness_counts(
        [1, 0],
        [0, 1],
    )

    assert counts.delta == 0
    assert counts.discordance == 1
    assert counts.variance_d == 1


def test_reverse_direction():
    original = PairedCounts(80, 5, 10, 5)
    reverse = original.reversed()

    assert reverse.delta == pytest.approx(
        -original.delta
    )
    assert reverse.discordance == original.discordance
    assert reverse.variance_d == pytest.approx(
        original.variance_d
    )
    assert reverse.reversed() == original


def test_class_specific_counts():
    result = diagnostic_paired_counts(
        labels=[1, 1, 1, 0, 0, 0],
        reference=[1, 0, 1, 0, 1, 0],
        candidate=[1, 1, 1, 0, 0, 1],
    )

    assert result.sensitivity.n == 3
    assert result.sensitivity.x_plus == 1
    assert result.sensitivity.x_minus == 0
    assert result.sensitivity.delta == pytest.approx(
        1 / 3
    )

    assert result.specificity.n == 3
    assert result.specificity.x_plus == 1
    assert result.specificity.x_minus == 1
    assert result.specificity.delta == 0


@pytest.mark.parametrize(
    "values",
    [
        (0, 0, 0, 0),
        (-1, 2, 1, 0),
        (1, 2, 0.5, 0),
        (True, 1, 1, 0),
    ],
)
def test_invalid_counts(values):
    with pytest.raises(ValueError):
        PairedCounts(*values)


def test_mismatched_correctness_lengths():
    with pytest.raises(ValueError):
        paired_correctness_counts(
            [1, 0],
            [1, 0, 1],
        )


def test_missing_diagnostic_class():
    with pytest.raises(ValueError):
        diagnostic_paired_counts(
            [1, 1],
            [1, 0],
            [1, 1],
        )


def test_mismatched_diagnostic_lengths():
    with pytest.raises(ValueError):
        diagnostic_paired_counts(
            [1, 0],
            [1, 0, 1],
            [1, 0],
        )


def test_invalid_correctness_values():
    with pytest.raises(ValueError):
        paired_correctness_counts(
            [1, 0],
            [1, 2],
        )


def test_exhaustive_small_array_verification():
    """Check all paired binary arrays of length 1 to 5."""

    for n in range(1, 6):
        patterns = list(
            itertools.product([0, 1], repeat=n)
        )

        for reference in patterns:
            for candidate in patterns:

                counts = paired_correctness_counts(
                    reference,
                    candidate,
                )

                d = (
                    np.array(candidate, dtype=int)
                    - np.array(reference, dtype=int)
                )

                assert counts.n == n

                assert counts.delta == pytest.approx(
                    np.mean(d)
                )

                assert counts.discordance == pytest.approx(
                    np.mean(d != 0)
                )

                assert counts.variance_d == pytest.approx(
                    np.var(d)
                )

                assert counts.standard_error == pytest.approx(
                    np.std(d) / np.sqrt(n)
                )


def test_candidate_family_integration():
    ids = ("P1", "P2", "P3", "P4")

    data = validate_predictions(
        unit_ids=ids,
        labels=[1, 1, 0, 0],
        reference=PredictionSet(
            ids, [1, 0, 0, 1]
        ),
        candidates={
            "A": PredictionSet(ids, [1, 1, 0, 1]),
            "B": PredictionSet(ids, [1, 0, 0, 0]),
            "C": PredictionSet(ids, [1, 1, 0, 0]),
        },
        config=ProtocolConfig(n_candidates=3),
    )

    results = summarize_candidates(data)

    assert set(results) == {"A", "B", "C"}

    assert results["A"].sensitivity.delta == 0.5
    assert results["A"].specificity.delta == 0

    assert results["B"].sensitivity.delta == 0
    assert results["B"].specificity.delta == 0.5

    assert results["C"].sensitivity.delta == 0.5
    assert results["C"].specificity.delta == 0.5
