
"""Input integrity checks for paired diagnostic inference."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .config import ProtocolConfig


def validate_binary_array(
    values: ArrayLike,
    name: str,
) -> NDArray[np.int8]:
    """Validate a nonempty one-dimensional binary array."""

    array = np.asarray(values)

    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if array.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain numeric values.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains nonfinite values.")

    if not np.all(np.isin(array, [0, 1])):
        raise ValueError(f"{name} must contain only 0 and 1.")

    # Immutable backing buffer prevents accidental modification.
    return np.frombuffer(
        array.astype(np.int8).tobytes(),
        dtype=np.int8,
    )


def validate_unit_ids(
    unit_ids: Sequence[str],
    expected_length: int,
    name: str,
) -> tuple[str, ...]:
    """Validate unique and nonempty evaluation-unit IDs."""

    if isinstance(unit_ids, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of IDs.")

    ids = tuple(unit_ids)

    if len(ids) != expected_length:
        raise ValueError(f"{name} has an incorrect length.")

    if any(
        not isinstance(value, str) or not value.strip()
        for value in ids
    ):
        raise ValueError(f"{name} contains invalid IDs.")

    if len(set(ids)) != len(ids):
        raise ValueError(f"{name} contains duplicate IDs.")

    return ids


@dataclass(frozen=True, slots=True)
class PredictionSet:
    """Binary predictions with explicit evaluation-unit IDs."""

    unit_ids: Sequence[str]
    predictions: ArrayLike


@dataclass(frozen=True, slots=True)
class ValidatedPredictions:
    """Validated and aligned model predictions."""

    unit_ids: tuple[str, ...]
    labels: NDArray[np.int8]
    reference: NDArray[np.int8]
    candidates: Mapping[str, NDArray[np.int8]]

    @property
    def n_units(self) -> int:
        return len(self.labels)

    @property
    def n_positive(self) -> int:
        return int(np.count_nonzero(self.labels == 1))

    @property
    def n_negative(self) -> int:
        return int(np.count_nonzero(self.labels == 0))


def validate_predictions(
    unit_ids: Sequence[str],
    labels: ArrayLike,
    reference: PredictionSet,
    candidates: Mapping[str, PredictionSet],
    config: ProtocolConfig,
) -> ValidatedPredictions:
    """Fail closed on invalid or misaligned predictions."""

    y = validate_binary_array(labels, "labels")

    ids = validate_unit_ids(
        unit_ids,
        len(y),
        "ground-truth IDs",
    )

    if not np.any(y == 1) or not np.any(y == 0):
        raise ValueError(
            "Both positive and negative classes are required."
        )

    if len(candidates) != config.n_candidates:
        raise ValueError(
            "Candidate count does not match configuration."
        )

    def validate_model(
        model: PredictionSet,
        name: str,
    ) -> NDArray[np.int8]:

        predictions = validate_binary_array(
            model.predictions,
            name,
        )

        model_ids = validate_unit_ids(
            model.unit_ids,
            len(predictions),
            f"{name} IDs",
        )

        if model_ids != ids:
            raise ValueError(
                f"{name}: evaluation-unit IDs are not aligned."
            )

        return predictions

    ref = validate_model(reference, "reference")

    validated_candidates = {}

    for name, model in candidates.items():

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Invalid candidate identifier.")

        if name.casefold().strip() == "reference":
            raise ValueError("Reserved candidate identifier.")

        validated_candidates[name] = validate_model(
            model,
            name,
        )

    return ValidatedPredictions(
        unit_ids=ids,
        labels=y,
        reference=ref,
        candidates=MappingProxyType(validated_candidates),
    )
