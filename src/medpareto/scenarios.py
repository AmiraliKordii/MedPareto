"""Prospective scenario manifests and population truth for V2.1 WP3."""

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from .benefit import BenchmarkProfile, BlockLatency
from .config import ProtocolConfig
from .pareto import ModelCost
from .synthetic import ClassScenario
from .verification import DiscordanceDistribution


@dataclass(frozen=True, slots=True)
class Scenario:
    scenario_id: str
    positive: ClassScenario
    negative: ClassScenario
    config: ProtocolConfig
    shared_fraction: float
    profiles: Mapping[str, BenchmarkProfile]
    stream_key: int
    bootstrap_resamples: int
    bootstrap_sensitivity_resamples: int | None
    truly_eligible: frozenset[str]
    truly_ineligible: frozenset[str]
    truly_violating: frozenset[str]
    boundary_models: frozenset[str]


def _population_slacks(
    positive: ClassScenario,
    negative: ClassScenario,
    config: ProtocolConfig,
    model_id: str,
) -> tuple[Fraction, ...]:
    """Signed distances to all applicable constraints, on exact decimal inputs."""
    reference_se = Fraction(str(positive.reference_rate))
    reference_sp = Fraction(str(negative.reference_rate))
    floor_se = Fraction(str(config.min_sensitivity))
    floor_sp = Fraction(str(config.min_specificity))
    if model_id == "reference":
        return reference_se - floor_se, reference_sp - floor_sp

    delta_se = Fraction(str(positive.candidates[model_id].delta))
    delta_sp = Fraction(str(negative.candidates[model_id].delta))
    return (
        delta_se + Fraction(str(config.delta_se)),
        delta_sp + Fraction(str(config.delta_sp)),
        reference_se + delta_se - floor_se,
        reference_sp + delta_sp - floor_sp,
    )


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate JSON key in scenario manifest.")
    return values


def _read_manifest(path: str | Path) -> dict:
    def reject_constant(value: str) -> None:
        raise ValueError(f"Invalid JSON constant: {value}")

    with Path(path).open(encoding="utf-8") as source:
        manifest = json.load(
            source,
            object_pairs_hook=_unique_json_object,
            parse_constant=reject_constant,
        )
    if not isinstance(manifest, dict):
        raise ValueError("Scenario manifest must be a JSON object.")
    return manifest


def manifest_fingerprint(path: str | Path) -> str:
    """SHA-256 of canonical JSON, independent of whitespace and object order."""
    canonical = json.dumps(
        _read_manifest(path), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_scenario(item: dict, protocol: dict, n_bootstrap: int) -> Scenario:
    scenario_id = item["id"]
    stream_key = item["stream_key"]
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise ValueError("Scenario identifier must be nonempty.")
    if type(stream_key) is not int or stream_key < 0:
        raise ValueError("Stream key must be a nonnegative integer.")
    candidates = item["candidates"]
    if len(candidates) not in (3, 5):
        raise ValueError("WP3 specifies K=3 or K=5 candidates.")
    config = ProtocolConfig(n_candidates=len(candidates), **protocol)
    positive = ClassScenario(
        item["n_positive"], item["reference_se"],
        {
            model_id: DiscordanceDistribution(**candidate["positive"])
            for model_id, candidate in candidates.items()
        },
    )
    negative = ClassScenario(
        item["n_negative"], item["reference_sp"],
        {
            model_id: DiscordanceDistribution(**candidate["negative"])
            for model_id, candidate in candidates.items()
        },
    )
    base_sizes = (50, 135, 250, 500, 1000)
    if min(positive.n, negative.n) not in base_sizes or max(positive.n, negative.n) not in (
        min(positive.n, negative.n), 3 * min(positive.n, negative.n),
    ):
        raise ValueError("Class sizes must use a pilot size and a 1:1 or 1:3 ratio.")

    shared = item["shared_fraction"]
    if isinstance(shared, bool) or not math.isfinite(shared) or not 0 <= shared <= 1:
        raise ValueError("Shared fraction must be in [0, 1].")
    sensitivity_resamples = item["bootstrap_sensitivity_resamples"]
    if sensitivity_resamples is not None and (
        type(sensitivity_resamples) is not int or sensitivity_resamples != 9999
    ):
        raise ValueError("Bootstrap sensitivity must specify 9999 resamples or null.")

    # WP3 uses fixed hypothetical costs, with identical pooled and block P95s.
    costs = {"reference": item["reference_cost"]}
    costs.update({model_id: candidate["cost"] for model_id, candidate in candidates.items()})
    profiles = {}
    for model_id, cost in costs.items():
        model_cost = ModelCost(model_id=model_id, **cost)
        profiles[model_id] = BenchmarkProfile(
            model_cost,
            tuple(BlockLatency(i, model_cost.p95_latency_ms) for i in range(1, config.n_blocks + 1)),
        )

    slacks = {
        model_id: _population_slacks(positive, negative, config, model_id)
        for model_id in profiles
    }
    eligible = frozenset(model_id for model_id, values in slacks.items() if min(values) > 0)
    violating = frozenset(model_id for model_id, values in slacks.items() if min(values) < 0)
    boundary = frozenset(model_id for model_id, values in slacks.items() if 0 in values)
    if sensitivity_resamples is not None and not boundary:
        raise ValueError("Bootstrap sensitivity scenarios must contain a boundary endpoint.")
    return Scenario(
        scenario_id, positive, negative, config, shared,
        MappingProxyType(profiles), stream_key, n_bootstrap, sensitivity_resamples,
        eligible, frozenset(profiles) - eligible, violating, boundary,
    )


def load_manifest(path: str | Path) -> tuple[Scenario, ...]:
    """Load and validate the proposed, versioned V2.1 simulation panel."""
    manifest = _read_manifest(path)
    if manifest["manifest_version"] != 1 or manifest["protocol_version"] != "2.1":
        raise ValueError("Unsupported scenario manifest version.")
    if manifest["benchmark_profile"] != "synthetic_constant_blocks":
        raise ValueError("Unknown scenario benchmark profile.")
    protocol = manifest["protocol"]
    defaults = ProtocolConfig().to_dict()
    del defaults["n_candidates"]
    if protocol != defaults or type(manifest["bootstrap_resamples"]) is not int or manifest["bootstrap_resamples"] != 999:
        raise ValueError("WP3 manifest must preserve V2.1 proposed protocol settings.")

    scenarios = tuple(
        _load_scenario(item, protocol, manifest["bootstrap_resamples"])
        for item in manifest["scenarios"]
    )
    if not scenarios:
        raise ValueError("Scenario manifest has no core scenarios.")
    if len({s.scenario_id for s in scenarios}) != len(scenarios):
        raise ValueError("Scenario IDs must be unique.")
    if len({s.stream_key for s in scenarios}) != len(scenarios):
        raise ValueError("Scenario RNG stream keys must be unique.")
    return scenarios
