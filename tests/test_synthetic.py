import numpy as np
import pytest

from medpareto.config import ProtocolConfig
from medpareto.decision import make_decisions
from medpareto.evidence import assemble_evidence
from medpareto.stats import paired_correctness_counts
from medpareto.synthetic import ClassScenario, generate_predictions
from medpareto.verification import DiscordanceDistribution


CONFIG = ProtocolConfig(n_candidates=2)


def scenario(n, r, delta, q):
    distribution = DiscordanceDistribution(delta, q)
    return ClassScenario(n, r, {"A": distribution, "B": distribution})


@pytest.mark.parametrize("shared_fraction", [0.0, 0.4, 1.0])
def test_joint_correctness_marginals(shared_fraction):
    positive = scenario(50_000, 0.9, -0.03, 0.1)
    negative = scenario(70_000, 0.85, 0.015, 0.2)
    data = generate_predictions(
        positive, negative, CONFIG, np.random.default_rng(20261218),
        shared_fraction=shared_fraction,
    )
    assert data.n_positive == positive.n
    assert data.n_negative == negative.n
    for label, spec in [(1, positive), (0, negative)]:
        mask = data.labels == label
        ref = data.reference[mask] == label
        for name, predictions in data.candidates.items():
            distribution = spec.candidates[name]
            counts = paired_correctness_counts(ref, predictions[mask] == label)
            expected = (
                spec.reference_rate - distribution.pi_minus,
                1 - spec.reference_rate - distribution.pi_plus,
                distribution.pi_plus,
                distribution.pi_minus,
            )
            observed = np.array([counts.n11, counts.n00, counts.x_plus, counts.x_minus]) / spec.n
            np.testing.assert_allclose(observed, expected, atol=0.008, rtol=0)


@pytest.mark.parametrize("shared_fraction", [0.0, 0.4, 1.0])
def test_conditional_dependence(shared_fraction):
    # With a constant reference and identical 0.5 candidate probabilities,
    # independent uniforms disagree half the time and shared ones never do.
    spec = scenario(30_000, 1, -0.5, 0.5)
    data = generate_predictions(spec, spec, CONFIG, np.random.default_rng(31), shared_fraction=shared_fraction)
    expected = (1 - shared_fraction) / 2
    actual = np.mean(data.candidates["A"] != data.candidates["B"])
    assert actual == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("r,delta,q,reference_correct,candidate_correct", [
    (0, 1, 1, False, True),
    (1, -1, 1, True, False),
    (0, 0, 0, False, False),
    (1, 0, 0, True, True),
])
def test_structural_zeros(r, delta, q, reference_correct, candidate_correct):
    spec = scenario(20, r, delta, q)
    data = generate_predictions(spec, spec, CONFIG, np.random.default_rng(9))
    assert np.all((data.reference == data.labels) == reference_correct)
    for predictions in data.candidates.values():
        assert np.all((predictions == data.labels) == candidate_correct)


def test_zero_discordance_identical_predictions():
    spec = scenario(125, 0.85, 0, 0)
    data = generate_predictions(spec, spec, CONFIG, np.random.default_rng(4))
    for predictions in data.candidates.values():
        np.testing.assert_array_equal(predictions, data.reference)


def test_distinct_candidates_and_class_parameters():
    correct = DiscordanceDistribution(1, 1)
    incorrect = DiscordanceDistribution(-1, 1)
    identical = DiscordanceDistribution(0, 0)
    positive = ClassScenario(10, 0, {"A": correct, "B": identical})
    negative = ClassScenario(15, 1, {"A": incorrect, "B": identical})
    data = generate_predictions(positive, negative, CONFIG, np.random.default_rng(42))
    np.testing.assert_array_equal(data.candidates["A"], np.ones(25))
    np.testing.assert_array_equal(data.candidates["B"], data.reference)
    np.testing.assert_array_equal(data.reference, np.zeros(25))


def test_feasible_decimal_boundary():
    spec = scenario(100, 0.9, 0, 0.2)
    assert spec.conditional_rates["A"][0] == 1
    assert spec.conditional_rates["A"][1] == pytest.approx(8 / 9)


@pytest.mark.parametrize("r,delta,q", [
    (0.9, 0.2, 0.2), (0.1, -0.2, 0.2), (0, 0, 0.01), (1, 0, 0.01),
    (0.9, 0, 0.200000000000001), (float("nan"), 0, 0), (1.1, 0, 0),
])
def test_infeasible_joint_distribution(r, delta, q):
    with pytest.raises(ValueError):
        scenario(50, r, delta, q)


@pytest.mark.parametrize("n", [0, -1, 1.5, True])
def test_invalid_class_size(n):
    with pytest.raises(ValueError):
        scenario(n, 0.9, 0, 0)


def test_invalid_family_and_shared_fraction():
    spec = scenario(20, 0.9, 0, 0)
    other = ClassScenario(20, 0.9, {"C": DiscordanceDistribution(0, 0)})
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="same candidates"):
        generate_predictions(spec, other, CONFIG, rng)
    with pytest.raises(ValueError, match="count"):
        generate_predictions(spec, spec, ProtocolConfig(n_candidates=3), rng)
    for fraction in [-0.1, 1.1, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="Shared fraction"):
            generate_predictions(spec, spec, CONFIG, rng, shared_fraction=fraction)


def test_reproducibility_and_independent_spawned_streams():
    spec = scenario(400, 0.9, 0, 0.1)
    reversed_spec = ClassScenario(400, 0.9, dict(reversed(list(spec.candidates.items()))))
    spawn_a = np.random.SeedSequence(CONFIG.master_seed).spawn(2)
    spawn_b = np.random.SeedSequence(CONFIG.master_seed).spawn(2)
    first = generate_predictions(spec, spec, CONFIG, np.random.default_rng(spawn_a[0]))
    repeated = generate_predictions(reversed_spec, reversed_spec, CONFIG, np.random.default_rng(spawn_b[0]))
    second = generate_predictions(spec, spec, CONFIG, np.random.default_rng(spawn_a[1]))
    np.testing.assert_array_equal(first.reference, repeated.reference)
    for name in first.candidates:
        np.testing.assert_array_equal(first.candidates[name], repeated.candidates[name])
    assert not np.array_equal(first.reference, second.reference)


def test_generated_predictions_integrate_with_wp1():
    spec = scenario(135, 0.9, -0.03, 0.1)
    data = generate_predictions(spec, spec, CONFIG, np.random.default_rng(20261218))
    evidence = assemble_evidence(data, CONFIG)
    decisions = make_decisions(evidence, CONFIG)
    assert set(decisions.decisions) == {"reference", "A", "B"}
    assert len(evidence.acceptance) == CONFIG.acceptance_family_size
    assert len(evidence.violation) == CONFIG.rejection_family_size
    assert decisions.config_fingerprint == CONFIG.fingerprint()
