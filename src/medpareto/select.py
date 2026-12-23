
"""MedPareto V2.1 — Multiple testing and selection."""

import math

from dataclasses import dataclass
from typing import Mapping

from statsmodels.stats.multitest import multipletests


@dataclass(frozen=True, slots=True)
class HypothesisResult:
    raw_pvalue: float
    adjusted_pvalue: float
    significant: bool


def _validate_pvalue(value: float) -> None:

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(
            "P-values must be finite and in [0, 1]."
        )


def intersection_union_pvalue(
    endpoint_pvalues: Mapping[str, float],
) -> float:
    """Combine endpoint p-values using IUT."""

    if not endpoint_pvalues:
        raise ValueError(
            "IUT requires at least one endpoint."
        )

    for name, pvalue in endpoint_pvalues.items():

        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "Invalid endpoint identifier."
            )

        _validate_pvalue(pvalue)

    return float(max(endpoint_pvalues.values()))


def holm_correction(
    pvalues: Mapping[str, float],
    alpha: float = 0.05,
) -> dict[str, HypothesisResult]:
    """Apply Holm correction to a complete family."""

    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or not 0 < alpha < 1
    ):
        raise ValueError(
            "Alpha must be in (0, 1)."
        )

    if not pvalues:
        raise ValueError(
            "Hypothesis family cannot be empty."
        )

    names = list(pvalues)

    for name in names:

        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "Invalid hypothesis identifier."
            )

        _validate_pvalue(pvalues[name])

    raw = [
        float(pvalues[name])
        for name in names
    ]

    rejected, adjusted, _, _ = multipletests(
        raw,
        alpha=alpha,
        method="holm",
        is_sorted=False,
    )

    results = {}

    for name, p, adj, decision in zip(
        names, raw, adjusted, rejected,
        strict=True,
    ):

        adj = float(adj)

        if not math.isfinite(adj) or not 0 <= adj <= 1:
            raise ArithmeticError(
                "Invalid adjusted p-value."
            )

        results[name] = HypothesisResult(
            raw_pvalue=p,
            adjusted_pvalue=adj,
            significant=bool(decision),
        )

    return results
