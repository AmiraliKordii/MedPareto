"""Aligned synthetic predictions under Methodology V2.1, section 7.1."""

from dataclasses import dataclass, field
from fractions import Fraction
import math
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from .config import ProtocolConfig
from .validation import PredictionSet, ValidatedPredictions, validate_predictions
from .verification import DiscordanceDistribution


@dataclass(frozen=True, slots=True)
class ClassScenario:
    """Population parameters and sample size for one diagnostic class."""

    n: int
    reference_rate: float
    candidates: Mapping[str, DiscordanceDistribution]
    # Conditional candidate correctness given reference incorrect/correct.
    conditional_rates: Mapping[str, tuple[float, float]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.n) is not int or self.n <= 0:
            raise ValueError("Class size must be a positive integer.")
        if not math.isfinite(self.reference_rate) or not 0 <= self.reference_rate <= 1:
            raise ValueError("Reference correctness must be in [0, 1].")
        if not 1 <= len(self.candidates) <= 5:
            raise ValueError("A class scenario must include one to five candidates.")

        rates = {}
        # Exact arithmetic on decimal input representations avoids rounding a
        # feasible boundary into a negative cell or clipping an infeasible cell.
        r = Fraction(str(self.reference_rate))
        for name, distribution in self.candidates.items():
            if not isinstance(name, str) or not name.strip() or name.strip().casefold() == "reference":
                raise ValueError("Invalid candidate identifier.")
            if not isinstance(distribution, DiscordanceDistribution):
                raise ValueError("Candidates require a DiscordanceDistribution.")
            delta = Fraction(str(distribution.delta))
            q = Fraction(str(distribution.q))
            pi_plus = (q + delta) / 2
            pi_minus = (q - delta) / 2
            if pi_minus > r or pi_plus > 1 - r:
                raise ValueError(f"{name}: infeasible joint correctness probabilities.")

            # Zero-probability reference outcomes are never sampled.
            rates[name] = (
                float(pi_plus / (1 - r)) if r < 1 else 0.0,
                float(1 - pi_minus / r) if r > 0 else 0.0,
            )

        object.__setattr__(self, "candidates", MappingProxyType(dict(sorted(self.candidates.items()))))
        object.__setattr__(self, "conditional_rates", MappingProxyType(dict(sorted(rates.items()))))


def _sample_class(
    scenario: ClassScenario,
    rng: np.random.Generator,
    shared_fraction: float,
) -> tuple[NDArray[np.bool_], dict[str, NDArray[np.bool_]]]:
    reference = rng.random(scenario.n) < scenario.reference_rate
    # Select a shared or independent uniform per unit. Both components have
    # uniform marginals, so dependence changes without altering paired risks.
    shared_mask = rng.random(scenario.n) < shared_fraction
    shared_uniform = rng.random(scenario.n)
    candidates = {}
    for name, (p_incorrect, p_correct) in scenario.conditional_rates.items():
        probability = np.where(reference, p_correct, p_incorrect)
        uniform = np.where(shared_mask, shared_uniform, rng.random(scenario.n))
        candidates[name] = uniform < probability
    return reference, candidates


def generate_predictions(
    positive: ClassScenario,
    negative: ClassScenario,
    config: ProtocolConfig,
    rng: np.random.Generator,
    *,
    shared_fraction: float = 0.0,
) -> ValidatedPredictions:
    """Generate matched binary predictions with a common reference per unit.

    shared_fraction is the probability of using a common conditional uniform
    draw across candidates on a unit. Zero gives conditional independence,
    one gives shared uniforms, and intermediate values mix both mechanisms.
    The caller owns the RNG and may spawn independent replicate streams from
    the protocol master seed. Candidate IDs are sorted for reproducibility.
    """
    if positive.candidates.keys() != negative.candidates.keys():
        raise ValueError("Positive and negative classes must use the same candidates.")
    if len(positive.candidates) != config.n_candidates:
        raise ValueError("Candidate count does not match configuration.")
    if not math.isfinite(shared_fraction) or not 0 <= shared_fraction <= 1:
        raise ValueError("Shared fraction must be in [0, 1].")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator.")

    ref_pos, cand_pos = _sample_class(positive, rng, shared_fraction)
    ref_neg, cand_neg = _sample_class(negative, rng, shared_fraction)
    labels = np.concatenate((np.ones(positive.n, dtype=np.int8), np.zeros(negative.n, dtype=np.int8)))
    ids = tuple(f"P{i}" for i in range(positive.n)) + tuple(f"N{i}" for i in range(negative.n))
    reference = PredictionSet(ids, np.concatenate((ref_pos, ~ref_neg)))
    candidates = {
        name: PredictionSet(ids, np.concatenate((cand_pos[name], ~cand_neg[name])))
        for name in positive.candidates
    }
    return validate_predictions(ids, labels, reference, candidates, config)
