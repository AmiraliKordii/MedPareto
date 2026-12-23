"""Prospective scenario coverage and exact boundary labels for WP3."""

import json
from pathlib import Path

import pytest

from medpareto.benefit import evaluate_stable_benefit
from medpareto.scenarios import load_manifest, manifest_fingerprint


MANIFEST = Path(__file__).resolve().parents[1] / "configs" / "wp3_scenarios.json"


@pytest.fixture(scope="module")
def scenarios():
    return load_manifest(MANIFEST)


def test_pilot_dimension_coverage(scenarios):
    assert {s.config.n_candidates for s in scenarios} == {3, 5}
    assert {min(s.positive.n, s.negative.n) for s in scenarios} == {50, 135, 250, 500, 1000}
    assert {s.negative.n / s.positive.n for s in scenarios} == {1, 3}
    assert {s.shared_fraction for s in scenarios} == {0.0, 0.4, 1.0}
    assert set(s.stream_key for s in scenarios) == set(range(len(scenarios)))
    distributions = [
        distribution
        for scenario in scenarios
        for group in (scenario.positive, scenario.negative)
        for distribution in group.candidates.values()
    ]
    assert {d.q for d in distributions} == {0.0, 0.02, 0.05, 0.10, 0.20}
    assert {d.delta for d in distributions} == {-0.06, -0.03, -0.015, 0.0, 0.015}


def test_exact_truth_labels(scenarios):
    by_id = {s.scenario_id: s for s in scenarios}
    relative = by_id["relative_boundary_n50_k3"]
    assert relative.truly_eligible == {"reference"}
    assert relative.truly_ineligible == {"A", "B", "C"}
    assert relative.truly_violating == {"C"}
    assert relative.boundary_models == {"A", "B"}

    absolute = by_id["absolute_boundary_n135_k3"]
    assert absolute.truly_eligible == {"C"}
    assert absolute.truly_ineligible == {"reference", "A", "B"}
    assert absolute.truly_violating == set()
    assert absolute.boundary_models == {"reference", "A", "B"}

    four = by_id["four_boundaries_n250_k3"]
    assert four.truly_eligible == {"reference", "B"}
    assert four.truly_violating == {"C"}
    assert four.boundary_models == {"A"}

    valid = by_id["all_valid_n500_k5"]
    assert valid.truly_eligible == set(valid.profiles)
    assert valid.truly_ineligible == set()
    assert valid.truly_violating == set()

    weak = by_id["weak_reference_n135_405_k5"]
    assert weak.truly_eligible == set()
    assert weak.truly_ineligible == set(weak.profiles)
    assert weak.truly_violating == set(weak.profiles)


def test_configuration_profiles_and_resampling_are_fixed(scenarios):
    assert sum(s.bootstrap_sensitivity_resamples == 9999 for s in scenarios) == 3
    for scenario in scenarios:
        assert scenario.config.n_replicates == 10000
        assert scenario.config.master_seed == 20261218
        assert scenario.bootstrap_resamples == 999
        assert set(scenario.profiles) == {"reference", *scenario.positive.candidates}
        if scenario.bootstrap_sensitivity_resamples is not None:
            assert scenario.boundary_models
        for profile in scenario.profiles.values():
            assert len(profile.blocks) == 10
            assert {b.p95_latency_ms for b in profile.blocks} == {profile.cost.p95_latency_ms}

    scenario = scenarios[-1]
    reference = scenario.profiles["reference"]
    assert scenario.truly_eligible == set(scenario.profiles)
    assert all(
        not evaluate_stable_benefit(profile, reference, scenario.config).eligible
        for name, profile in scenario.profiles.items()
        if name != "reference"
    )


def test_canonical_manifest_fingerprint(tmp_path):
    copy = tmp_path / "manifest.json"
    manifest = json.loads(MANIFEST.read_text())
    copy.write_text(json.dumps(manifest, sort_keys=True, indent=4))
    assert manifest_fingerprint(copy) == manifest_fingerprint(MANIFEST)
    manifest["scenarios"][0]["stream_key"] = 71
    copy.write_text(json.dumps(manifest))
    assert manifest_fingerprint(copy) != manifest_fingerprint(MANIFEST)


@pytest.mark.parametrize("problem", ["duplicate_id", "duplicate_stream", "infeasible", "protocol", "resamples"])
def test_manifest_rejects_bad_design(tmp_path, problem):
    manifest = json.loads(MANIFEST.read_text())
    if problem == "duplicate_id":
        manifest["scenarios"][1]["id"] = manifest["scenarios"][0]["id"]
    elif problem == "duplicate_stream":
        manifest["scenarios"][1]["stream_key"] = manifest["scenarios"][0]["stream_key"]
    elif problem == "infeasible":
        manifest["scenarios"][0]["candidates"]["A"]["positive"]["q"] = 0.0
    elif problem == "protocol":
        manifest["protocol"]["delta_se"] = 0.04
    else:
        manifest["bootstrap_resamples"] = 1000
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_manifest(path)
