
import numpy as np
import pytest

from medpareto.config import ProtocolConfig
from medpareto.validation import (
    PredictionSet,
    validate_binary_array,
    validate_predictions,
)


IDS = ("P001", "P002", "P003", "P004")
LABELS = [1, 1, 0, 0]

CONFIG = ProtocolConfig(n_candidates=3)


def make_inputs():
    return {
        "unit_ids": IDS,
        "labels": LABELS,
        "reference": PredictionSet(IDS, [1, 0, 0, 1]),
        "candidates": {
            "INT8_A": PredictionSet(IDS, [1, 1, 0, 1]),
            "INT8_B": PredictionSet(IDS, [1, 0, 0, 0]),
            "INT8_C": PredictionSet(IDS, [1, 1, 0, 0]),
        },
        "config": CONFIG,
    }


def test_valid_predictions():
    data = validate_predictions(**make_inputs())

    assert data.n_units == 4
    assert data.n_positive == 2
    assert data.n_negative == 2
    assert len(data.candidates) == 3


@pytest.mark.parametrize(
    "values",
    [
        [],
        [[0, 1]],
        [0, 2],
        [0, -1],
        [0, 0.5],
        [0, np.nan],
        [0, np.inf],
        ["0", "1"],
        [0, 1j],
    ],
)
def test_invalid_binary_values(values):
    with pytest.raises(ValueError):
        validate_binary_array(values, "test")


@pytest.mark.parametrize(
    "labels",
    [
        [1, 1, 1, 1],
        [0, 0, 0, 0],
    ],
)
def test_missing_class(labels):
    inputs = make_inputs()
    inputs["labels"] = labels

    with pytest.raises(ValueError):
        validate_predictions(**inputs)


def test_duplicate_ids():
    inputs = make_inputs()
    inputs["unit_ids"] = (
        "P001", "P001", "P003", "P004"
    )

    with pytest.raises(ValueError):
        validate_predictions(**inputs)


def test_misaligned_reference():
    inputs = make_inputs()
    inputs["reference"] = PredictionSet(
        IDS[::-1],
        [1, 0, 0, 1],
    )

    with pytest.raises(ValueError):
        validate_predictions(**inputs)


def test_misaligned_candidate():
    inputs = make_inputs()
    inputs["candidates"]["INT8_A"] = PredictionSet(
        IDS[::-1],
        [1, 1, 0, 1],
    )

    with pytest.raises(ValueError):
        validate_predictions(**inputs)


def test_prediction_length_mismatch():
    inputs = make_inputs()
    inputs["reference"] = PredictionSet(
        IDS,
        [1, 0, 0],
    )

    with pytest.raises(ValueError):
        validate_predictions(**inputs)


def test_candidate_count_mismatch():
    inputs = make_inputs()
    del inputs["candidates"]["INT8_C"]

    with pytest.raises(ValueError):
        validate_predictions(**inputs)


def test_immutable_arrays():
    data = validate_predictions(**make_inputs())

    with pytest.raises(ValueError):
        data.labels[0] = 0

    with pytest.raises(ValueError):
        data.reference.setflags(write=True)


def test_immutable_candidate_mapping():
    data = validate_predictions(**make_inputs())

    with pytest.raises(TypeError):
        data.candidates["NEW"] = np.array([1, 0, 0, 1])


def test_original_input_mutation():
    inputs = make_inputs()

    original = np.array([1, 1, 0, 0])
    inputs["labels"] = original

    data = validate_predictions(**inputs)

    original[0] = 0

    assert data.labels[0] == 1


def test_identical_model_predictions_allowed():
    inputs = make_inputs()

    inputs["candidates"]["INT8_A"] = inputs["reference"]

    data = validate_predictions(**inputs)

    assert np.array_equal(
        data.reference,
        data.candidates["INT8_A"],
    )
