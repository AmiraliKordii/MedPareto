
from dataclasses import FrozenInstanceError, replace

import pytest

from medpareto.config import ProtocolConfig


def test_default_configuration():
    config = ProtocolConfig()

    assert config.protocol_version == "2.1"
    assert config.delta_se == 0.03
    assert config.delta_sp == 0.03
    assert config.min_sensitivity == 0.85
    assert config.min_specificity == 0.80


@pytest.mark.parametrize(
    "k, expected_accept, expected_reject",
    [
        (3, 4, 14),
        (4, 5, 18),
        (5, 6, 22),
    ],
)
def test_family_sizes(k, expected_accept, expected_reject):
    config = ProtocolConfig(n_candidates=k)

    assert config.acceptance_family_size == expected_accept
    assert config.rejection_family_size == expected_reject


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_candidates": 0},
        {"n_candidates": 6},
        {"n_candidates": 3.5},
        {"alpha_accept": -0.05},
        {"alpha_reject": 1.0},
        {"min_sensitivity": 1.2},
        {"delta_se": float("nan")},
        {"min_stable_blocks": 11},
        {"n_replicates": 0},
        {"batch_size": 2},
        {"inversion_tolerance": 1e-6},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ProtocolConfig(**kwargs)


def test_configuration_is_immutable():
    config = ProtocolConfig()

    with pytest.raises(FrozenInstanceError):
        config.delta_se = 0.10


def test_fingerprint_is_deterministic():
    first = ProtocolConfig()
    second = ProtocolConfig()

    assert first.fingerprint() == second.fingerprint()
    assert len(first.fingerprint()) == 64


def test_fingerprint_changes_with_parameters():
    first = ProtocolConfig()
    second = replace(first, delta_se=0.04)

    assert first.fingerprint() != second.fingerprint()
