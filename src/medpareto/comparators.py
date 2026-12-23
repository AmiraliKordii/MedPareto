"""Relative-inference comparators for the V2.1 section 7.3 simulation."""

from fractions import Fraction
from functools import lru_cache
import math

import numpy as np
from numpy.typing import NDArray

from .config import ProtocolConfig
from .stats import PairedCounts, paired_noninferiority_pvalue, paired_violation_pvalue
from .validation import ValidatedPredictions


@lru_cache(maxsize=65_536)
def primary_relative_pvalues(
    n: int, x_plus: int, x_minus: int, margin: float, tolerance: float,
) -> tuple[float, float]:
    """Reuse WP1 inference on its sufficient discordance counts."""
    counts = PairedCounts(n - x_plus - x_minus, 0, x_plus, x_minus)
    return (
        paired_noninferiority_pvalue(counts, margin, tolerance),
        paired_violation_pvalue(counts, margin, tolerance),
    )


def hoeffding_relative_pvalues(counts: PairedCounts, margin: float) -> tuple[float, float]:
    """Directional bounded-loss p-values for D in [-1, 1]."""
    return (
        math.exp(-counts.n * max(0.0, counts.delta + margin) ** 2 / 2),
        math.exp(-counts.n * max(0.0, -counts.delta - margin) ** 2 / 2),
    )


def paired_bootstrap_totals(
    differences: NDArray[np.int8], rng: np.random.Generator, resamples: int,
) -> NDArray[np.int64]:
    """Bootstrap aligned units jointly across all candidates within a class.

    Grouping identical row vectors and drawing multinomial frequencies is
    equivalent to resampling the original rows. It retains the shared draw
    across candidates and avoids a resamples-by-units index array.
    """
    if differences.ndim != 2 or not differences.shape[0] or not differences.shape[1]:
        raise ValueError("A nonempty matrix of paired differences is required.")
    if not np.all(np.isin(differences, [-1, 0, 1])):
        raise ValueError("Paired differences must be -1, 0 or 1.")
    if type(resamples) is not int or resamples <= 0:
        raise ValueError("Resample count must be a positive integer.")
    rows, counts = np.unique(differences, axis=0, return_counts=True)
    frequencies = rng.multinomial(len(differences), counts / len(differences), size=resamples)
    return frequencies @ rows.astype(np.int64)


def percentile_inversion_pvalue(totals: NDArray[np.int64], n: int, boundary: float) -> float:
    """Invert empirical inverse-CDF percentile bounds using strict rejection.

    At tail a, the lower bound is the ceil(B*a)-th ordered bootstrap mean.
    It exceeds the boundary iff a exceeds the fraction of means at or below
    it. Return the next representable float above that fraction, capped at
    one, preserving the strict inequality at a discrete boundary.
    """
    if totals.ndim != 1 or not len(totals) or n <= 0:
        raise ValueError("Nonempty bootstrap totals and positive class size required.")
    cutoff = math.floor(n * Fraction(str(boundary)))
    count = int(np.count_nonzero(totals <= cutoff))
    if count == len(totals):
        return 1.0
    return math.nextafter(count / len(totals), 1.0)


def bootstrap_relative_pvalues(
    data: ValidatedPredictions,
    config: ProtocolConfig,
    rng: np.random.Generator,
    resamples: int,
    sensitivity_resamples: int | None = None,
) -> dict[int, dict[tuple[str, str], tuple[float, float]]]:
    """Use shared aligned resamples for all candidates and both directions.

    A sensitivity analysis uses the same data and the first B draws of the
    larger bootstrap sample for the primary bootstrap comparison.
    """
    sizes = (resamples,) if sensitivity_resamples is None else (resamples, sensitivity_resamples)
    if any(type(size) is not int or size <= 0 for size in sizes) or len(set(sizes)) != len(sizes):
        raise ValueError("Bootstrap sizes must be distinct positive integers.")
    result = {size: {} for size in sizes}
    names = tuple(data.candidates)
    for label, endpoint, margin in ((1, "relative_se", config.delta_se), (0, "relative_sp", config.delta_sp)):
        mask = data.labels == label
        reference = (data.reference[mask] == label).astype(np.int8)
        differences = np.column_stack([
            (data.candidates[name][mask] == label).astype(np.int8) - reference
            for name in names
        ])
        draws = paired_bootstrap_totals(differences, rng, max(sizes))
        for size in sizes:
            for index, name in enumerate(names):
                totals = draws[:size, index]
                result[size][name, endpoint] = (
                    percentile_inversion_pvalue(totals, len(reference), -margin),
                    percentile_inversion_pvalue(-totals, len(reference), margin),
                )
    return result
