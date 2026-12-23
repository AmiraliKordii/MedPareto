import json

import pytest

from medpareto.api import (
    BenchmarkProfile, BlockLatency, ModelCost, PredictionSet, ProtocolConfig,
    evaluate,
)
from medpareto.decision import make_decisions
from medpareto.evidence import assemble_evidence
from medpareto.recommendation import recommend_model
from medpareto.validation import validate_predictions


@pytest.fixture
def inputs():
    config = ProtocolConfig(n_candidates=1)
    ids = tuple(f"unit-{index}" for index in range(1000))
    labels = [0] * 500 + [1] * 500
    prediction = PredictionSet(ids, labels)
    profiles = {
        name: BenchmarkProfile(
            ModelCost(name, size, latency),
            tuple(BlockLatency(i, latency) for i in range(1, 11)),
        )
        for name, size, latency in [("reference", 1000, 10.0), ("A", 500, 8.0)]
    }
    return ids, labels, prediction, {"A": prediction}, profiles, config


def test_evaluate_matches_pipeline_and_serializes(inputs):
    ids, labels, reference, candidates, profiles, config = inputs
    data = validate_predictions(ids, labels, reference, candidates, config)
    evidence = assemble_evidence(data, config)
    decisions = make_decisions(evidence, config)
    recommendation = recommend_model(decisions, profiles, config)
    result = evaluate(*inputs)
    assert result.evidence == evidence
    assert result.decisions == decisions
    assert result.recommendation == recommendation
    assert result.recommendation.selected_model == "A"
    exported = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert exported["n_positive"] == exported["n_negative"] == 500
    assert exported["config_fingerprint"] == config.fingerprint()
    assert exported["recommendation"]["selected_model"] == "A"
    assert exported["recommendation"]["benefits"]["A"]["eligible"]
    assert "unit-0" not in json.dumps(exported)
    assert set(exported["evidence"]["violation"]["A"]) == {
        endpoint for model, endpoint in evidence.violation if model == "A"
    }


def test_evaluate_rejects_misaligned_predictions(inputs):
    ids, labels, reference, candidates, profiles, config = inputs
    candidates = {"A": PredictionSet(ids[::-1], labels)}
    with pytest.raises(ValueError):
        evaluate(ids, labels, reference, candidates, profiles, config)


def test_evaluate_rejects_incomplete_benchmark(inputs):
    ids, labels, reference, candidates, profiles, config = inputs
    with pytest.raises(ValueError, match="Benchmark and decision families differ"):
        evaluate(ids, labels, reference, candidates, {"reference": profiles["reference"]}, config)


def test_evaluate_preserves_reference_fallback(inputs):
    ids, labels, reference, candidates, profiles, config = inputs
    profiles["A"] = BenchmarkProfile(
        ModelCost("A", 500, 11.0),
        tuple(BlockLatency(i, 11.0) for i in range(1, 11)),
    )
    result = evaluate(ids, labels, reference, candidates, profiles, config)
    assert result.recommendation.selected_model == "reference"
    assert result.decisions.decisions["A"].status == "Accepted"
    assert not result.recommendation.benefits["A"].eligible
