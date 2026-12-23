
"""Independent probability enumeration for MedPareto."""

import math

from dataclasses import dataclass
from functools import lru_cache

from .stats import (
    PairedCounts,
    paired_difference_pvalue,
)


@dataclass(frozen=True, slots=True)
class DiscordanceDistribution:
    """Population distribution of paired differences."""

    delta: float
    q: float

    def __post_init__(self):
        if not math.isfinite(self.delta):
            raise ValueError("Delta must be finite.")

        if not math.isfinite(self.q):
            raise ValueError("q must be finite.")

        if not -1 <= self.delta <= 1:
            raise ValueError("Delta must be in [-1, 1].")

        if not 0 <= self.q <= 1:
            raise ValueError("q must be in [0, 1].")

        if abs(self.delta) > self.q:
            raise ValueError("Infeasible delta and q.")

    @property
    def pi_plus(self) -> float:
        return (self.q + self.delta) / 2

    @property
    def pi_minus(self) -> float:
        return (self.q - self.delta) / 2

    @property
    def pi_zero(self) -> float:
        return 1 - self.q


def enumerate_outcomes(n: int):
    """Enumerate all possible discordance count vectors."""

    if type(n) is not int or n <= 0:
        raise ValueError("n must be a positive integer.")

    for x_plus in range(n + 1):
        for x_minus in range(n - x_plus + 1):

            x_zero = n - x_plus - x_minus

            yield x_plus, x_minus, x_zero


def multinomial_probability(
    x_plus: int,
    x_minus: int,
    x_zero: int,
    distribution: DiscordanceDistribution,
) -> float:
    """Independent multinomial PMF.

    Intended for small-n verification, not large-n
    production probability calculations.
    """

    counts = (x_plus, x_minus, x_zero)

    if any(
        type(x) is not int or x < 0
        for x in counts
    ):
        raise ValueError("Invalid multinomial counts.")

    n = sum(counts)

    coefficient = (
        math.comb(n, x_plus)
        * math.comb(n - x_plus, x_minus)
    )

    return (
        coefficient
        * distribution.pi_plus**x_plus
        * distribution.pi_minus**x_minus
        * distribution.pi_zero**x_zero
    )


@lru_cache(maxsize=128)
def rejection_region(
    n: int,
    boundary: float,
    alpha: float,
) -> tuple:
    """Enumerate the rejection region of the implemented test."""

    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("Invalid alpha.")

    if not math.isfinite(boundary) or not -1 <= boundary <= 1:
        raise ValueError("Invalid null boundary.")

    rejected = []

    for x_plus, x_minus, x_zero in enumerate_outcomes(n):

        counts = PairedCounts(
            n11=x_zero,
            n00=0,
            x_plus=x_plus,
            x_minus=x_minus,
        )

        p = paired_difference_pvalue(
            counts,
            null_boundary=boundary,
        )

        if p <= alpha:
            rejected.append(
                (x_plus, x_minus, x_zero)
            )

    return tuple(rejected)


def exact_rejection_probability(
    n: int,
    distribution: DiscordanceDistribution,
    boundary: float,
    alpha: float,
) -> float:
    """Compute rejection probability without Monte Carlo."""

    region = rejection_region(
        n=n,
        boundary=boundary,
        alpha=alpha,
    )

    probability = math.fsum(
        multinomial_probability(
            x_plus,
            x_minus,
            x_zero,
            distribution,
        )
        for x_plus, x_minus, x_zero in region
    )

    if not 0 <= probability <= 1 + 1e-12:
        raise ArithmeticError(
            "Invalid rejection probability."
        )

    return probability
