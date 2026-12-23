
"""MedPareto V2.1 — Statistical inference core."""

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike

from .validation import (
    ValidatedPredictions,
    validate_binary_array,
)

import math
from scipy.stats import beta, binom

@dataclass(frozen=True, slots=True)
class PairedCounts:
    """Joint correctness counts for one diagnostic class.

    n11: both models correct
    n00: both models incorrect
    x_plus: candidate correct, reference incorrect
    x_minus: candidate incorrect, reference correct
    """

    n11: int
    n00: int
    x_plus: int
    x_minus: int

    def __post_init__(self) -> None:
        for name in (
            "n11", "n00", "x_plus", "x_minus"
        ):
            value = getattr(self, name)

            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{name} must be a nonnegative integer."
                )

        if self.n == 0:
            raise ValueError(
                "Paired counts cannot have zero total units."
            )

    @property
    def n(self) -> int:
        return (
            self.n11
            + self.n00
            + self.x_plus
            + self.x_minus
        )

    @property
    def reference_correct(self) -> int:
        return self.n11 + self.x_minus

    @property
    def candidate_correct(self) -> int:
        return self.n11 + self.x_plus

    @property
    def reference_performance(self) -> float:
        return self.reference_correct / self.n

    @property
    def candidate_performance(self) -> float:
        return self.candidate_correct / self.n

    @property
    def delta(self) -> float:
        """Candidate minus reference performance."""
        return (self.x_plus - self.x_minus) / self.n

    @property
    def discordance(self) -> float:
        return (self.x_plus + self.x_minus) / self.n

    @property
    def variance_d(self) -> float:
        """Plug-in estimate of Var(D)."""
        return self.discordance - self.delta**2

    @property
    def standard_error(self) -> float:
        """Descriptive plug-in standard error."""
        return float(
            np.sqrt(max(0.0, self.variance_d) / self.n)
        )

    def reversed(self) -> "PairedCounts":
        """Swap reference and candidate: D becomes -D."""
        return PairedCounts(
            n11=self.n11,
            n00=self.n00,
            x_plus=self.x_minus,
            x_minus=self.x_plus,
        )


@dataclass(frozen=True, slots=True)
class DiagnosticPairedCounts:
    """Class-specific paired counts."""

    sensitivity: PairedCounts
    specificity: PairedCounts


def paired_correctness_counts(
    reference_correct: ArrayLike,
    candidate_correct: ArrayLike,
) -> PairedCounts:
    """Construct paired counts from binary correctness."""

    ref = validate_binary_array(
        reference_correct,
        "reference correctness",
    )

    cand = validate_binary_array(
        candidate_correct,
        "candidate correctness",
    )

    if ref.shape != cand.shape:
        raise ValueError(
            "Correctness arrays must have equal lengths."
        )

    return PairedCounts(
        n11=int(np.count_nonzero(
            (ref == 1) & (cand == 1)
        )),
        n00=int(np.count_nonzero(
            (ref == 0) & (cand == 0)
        )),
        x_plus=int(np.count_nonzero(
            (ref == 0) & (cand == 1)
        )),
        x_minus=int(np.count_nonzero(
            (ref == 1) & (cand == 0)
        )),
    )


def diagnostic_paired_counts(
    labels: ArrayLike,
    reference: ArrayLike,
    candidate: ArrayLike,
) -> DiagnosticPairedCounts:
    """Calculate paired counts separately for Se and Sp.

    Inputs must already refer to the same aligned units.
    """

    y = validate_binary_array(labels, "labels")
    ref = validate_binary_array(reference, "reference")
    cand = validate_binary_array(candidate, "candidate")

    if not (y.shape == ref.shape == cand.shape):
        raise ValueError(
            "Labels and predictions must have equal lengths."
        )

    positive = y == 1
    negative = y == 0

    if not positive.any() or not negative.any():
        raise ValueError(
            "Both diagnostic classes are required."
        )

    ref_correct = ref == y
    cand_correct = cand == y

    return DiagnosticPairedCounts(
        sensitivity=paired_correctness_counts(
            ref_correct[positive],
            cand_correct[positive],
        ),
        specificity=paired_correctness_counts(
            ref_correct[negative],
            cand_correct[negative],
        ),
    )


def summarize_candidates(
    data: ValidatedPredictions,
) -> Mapping[str, DiagnosticPairedCounts]:
    """Summarize every candidate against the reference."""

    return {
        name: diagnostic_paired_counts(
            labels=data.labels,
            reference=data.reference,
            candidate=predictions,
        )
        for name, predictions in data.candidates.items()
    }


def _validate_binomial_counts(
    x: int,
    n: int,
) -> None:
    """Validate binomial observation counts."""

    if type(n) is not int or n <= 0:
        raise ValueError("n must be a positive integer.")

    if type(x) is not int or not 0 <= x <= n:
        raise ValueError("x must be an integer in [0, n].")


def _validate_alpha(alpha: float) -> None:
    """Validate a one-sided tail probability."""

    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or not 0 < alpha < 1
    ):
        raise ValueError("alpha must be finite and in (0, 1).")


def clopper_pearson_lower(
    x: int,
    n: int,
    alpha: float,
) -> float:
    """One-sided Clopper-Pearson lower bound."""

    _validate_binomial_counts(x, n)
    _validate_alpha(alpha)

    if x == 0:
        return 0.0

    result = float(
        beta.ppf(alpha, x, n - x + 1)
    )

    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ArithmeticError("Invalid lower beta quantile.")

    return result


def clopper_pearson_upper(
    x: int,
    n: int,
    alpha: float,
) -> float:
    """One-sided Clopper-Pearson upper bound."""

    _validate_binomial_counts(x, n)
    _validate_alpha(alpha)

    if x == n:
        return 1.0

    result = float(
        beta.isf(alpha, x + 1, n - x)
    )

    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ArithmeticError("Invalid upper beta quantile.")

    return result


def paired_difference_lower(
    counts: PairedCounts,
    alpha: float,
) -> float:
    """Conservative one-sided lower bound for Delta.

    Uses Bonferroni allocation alpha/2 to each
    marginal discordance probability.
    """

    _validate_alpha(alpha)

    tail = alpha / 2

    lower_plus = clopper_pearson_lower(
        x=counts.x_plus,
        n=counts.n,
        alpha=tail,
    )

    upper_minus = clopper_pearson_upper(
        x=counts.x_minus,
        n=counts.n,
        alpha=tail,
    )

    return lower_plus - upper_minus


def paired_difference_upper(
    counts: PairedCounts,
    alpha: float,
) -> float:
    """Conservative one-sided upper bound for Delta."""

    return -paired_difference_lower(
        counts.reversed(),
        alpha,
    )


def _validate_null_boundary(boundary: float) -> None:
    """Validate a paired risk-difference null boundary."""

    if (
        isinstance(boundary, bool)
        or not isinstance(boundary, (int, float))
        or not math.isfinite(boundary)
        or not -1 <= boundary <= 1
    ):
        raise ValueError(
            "Null boundary must be finite and in [-1, 1]."
        )


def _validate_inversion_tolerance(
    tolerance: float,
) -> None:
    """Validate the numerical inversion tolerance."""

    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(tolerance)
        or not 0 < tolerance <= 1e-12
    ):
        raise ValueError(
            "Tolerance must be in (0, 1e-12]."
        )


def paired_difference_pvalue(
    counts: PairedCounts,
    null_boundary: float,
    tolerance: float = 1e-12,
) -> float:
    """Conservative one-sided p-value by bound inversion.

    H0: Delta <= null_boundary
    H1: Delta > null_boundary

    Returns the upper bracket of monotone bisection.
    """

    _validate_null_boundary(null_boundary)
    _validate_inversion_tolerance(tolerance)

    # Numerical guard: avoid rejecting when the
    # computed bound is indistinguishable from
    # the null boundary at floating-point precision.
    numerical_guard = 8 * np.finfo(float).eps

    def rejects(alpha: float) -> bool:
        lower = paired_difference_lower(
            counts,
            alpha,
        )

        return (
            lower > null_boundary + numerical_guard
        )

    # Largest representable float strictly below one.
    max_alpha = math.nextafter(1.0, 0.0)

    if not rejects(max_alpha):
        return 1.0

    low = 0.0
    high = max_alpha

    while high - low > tolerance:

        mid = low + (high - low) / 2

        # Floating-point stagnation safeguard.
        if mid == low or mid == high:
            break

        if rejects(mid):
            high = mid
        else:
            low = mid

    # Return the conservative upper bracket.
    return float(high)


def _validate_margin(margin: float) -> None:
    """Validate a noninferiority margin."""

    if (
        isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not math.isfinite(margin)
        or not 0 < margin < 1
    ):
        raise ValueError(
            "Margin must be finite and in (0, 1)."
        )


def paired_noninferiority_pvalue(
    counts: PairedCounts,
    margin: float,
    tolerance: float = 1e-12,
) -> float:
    """Test whether Delta is greater than -margin.

    H0: Delta <= -margin
    H1: Delta > -margin
    """

    _validate_margin(margin)

    return paired_difference_pvalue(
        counts=counts,
        null_boundary=-margin,
        tolerance=tolerance,
    )


def paired_violation_pvalue(
    counts: PairedCounts,
    margin: float,
    tolerance: float = 1e-12,
) -> float:
    """Test for a strict noninferiority violation.

    H0: Delta >= -margin
    H1: Delta < -margin

    Equivalent to testing -Delta > margin.
    """

    _validate_margin(margin)

    return paired_difference_pvalue(
        counts=counts.reversed(),
        null_boundary=margin,
        tolerance=tolerance,
    )


def _validate_performance_floor(
    floor: float,
) -> None:
    """Validate an absolute diagnostic threshold."""

    if (
        isinstance(floor, bool)
        or not isinstance(floor, (int, float))
        or not math.isfinite(floor)
        or not 0 < floor < 1
    ):
        raise ValueError(
            "Performance floor must be in (0, 1)."
        )


def absolute_acceptance_pvalue(
    x: int,
    n: int,
    floor: float,
) -> float:
    """Exact one-sided binomial acceptance test.

    H0: theta <= floor
    H1: theta > floor
    """

    _validate_binomial_counts(x, n)
    _validate_performance_floor(floor)

    p = float(binom.sf(x - 1, n, floor))

    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ArithmeticError(
            "Invalid binomial acceptance p-value."
        )

    return p


def absolute_violation_pvalue(
    x: int,
    n: int,
    floor: float,
) -> float:
    """Exact one-sided binomial violation test.

    H0: theta >= floor
    H1: theta < floor
    """

    _validate_binomial_counts(x, n)
    _validate_performance_floor(floor)

    p = float(binom.cdf(x, n, floor))

    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ArithmeticError(
            "Invalid binomial violation p-value."
        )

    return p
