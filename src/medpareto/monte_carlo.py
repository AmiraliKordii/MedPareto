"""Comparative simulation under Methodology V2.1, sections 7.2–7.3."""

from functools import lru_cache
from fractions import Fraction
from itertools import combinations
import math
from types import MappingProxyType

import numpy as np
from scipy.stats import binomtest

from .comparators import (
    bootstrap_relative_pvalues,
    hoeffding_relative_pvalues,
    primary_relative_pvalues,
)
from .config import ProtocolConfig
from .decision import DecisionReport, DecisionStatus, ModelDecision, resolve_status
from .recommendation import recommend_model
from .scenarios import Scenario
from .select import HypothesisResult, holm_correction, intersection_union_pvalue
from .stats import absolute_acceptance_pvalue, absolute_violation_pvalue, summarize_candidates
from .synthetic import generate_predictions
from .validation import ValidatedPredictions


@lru_cache(maxsize=32_768)
def _absolute_pvalues(successes: int, n: int, floor: float) -> tuple[float, float]:
    return absolute_acceptance_pvalue(successes, n, floor), absolute_violation_pvalue(successes, n, floor)


def _model_decision(
    name: str,
    accepted: bool,
    violated: tuple[str, ...],
    uncertified: tuple[str, ...] = (),
    acceptance: HypothesisResult | None = None,
) -> ModelDecision:
    status, reason = resolve_status(accepted, bool(violated))
    # The point-estimate and oracle policies have no inferential p-values.
    # These internal decision objects are used for the common cost rule only.
    return ModelDecision(
        name, name == "reference", status, reason, accepted,
        acceptance.raw_pvalue if acceptance is not None else math.nan,
        acceptance.adjusted_pvalue if acceptance is not None else math.nan,
        violated, uncertified, accepted and bool(violated),
    )


def _decision_report(decisions: dict[str, ModelDecision], config: ProtocolConfig) -> DecisionReport:
    return DecisionReport(MappingProxyType(decisions), config.fingerprint())


def _inferential_report(
    endpoints: dict[str, dict[str, tuple[float, float]]],
    config: ProtocolConfig,
    *,
    bonferroni: bool = False,
) -> DecisionReport:
    """Apply the same IUT, complete families and three-state policy as WP1."""
    acceptance_raw = {
        name: intersection_union_pvalue({endpoint: values[0] for endpoint, values in model.items()})
        for name, model in endpoints.items()
    }
    violation_keys = [(name, endpoint) for name, model in endpoints.items() for endpoint in model]
    if len(acceptance_raw) != config.acceptance_family_size or len(violation_keys) != config.rejection_family_size:
        raise ValueError("Incomplete simulation family.")
    if bonferroni:
        m = config.acceptance_family_size
        acceptance = {
            name: HypothesisResult(p, min(1.0, m * p), p <= config.alpha_accept / m)
            for name, p in acceptance_raw.items()
        }
    else:
        acceptance = holm_correction(acceptance_raw, config.alpha_accept)
    violation = holm_correction(
        {str(i): endpoints[name][endpoint][1] for i, (name, endpoint) in enumerate(violation_keys)},
        config.alpha_reject,
    )
    rejected = {key for i, key in enumerate(violation_keys) if violation[str(i)].significant}
    decisions = {
        name: _model_decision(
            name, acceptance[name].significant,
            tuple(sorted(endpoint for endpoint in model if (name, endpoint) in rejected)),
            tuple(sorted(endpoint for endpoint, values in model.items() if values[0] > config.alpha_accept)),
            acceptance[name],
        )
        for name, model in endpoints.items()
    }
    return _decision_report(decisions, config)


def _point_report(
    slacks: dict[str, dict[str, Fraction]], config: ProtocolConfig,
) -> DecisionReport:
    return _decision_report({
        name: _model_decision(
            name, all(value > 0 for value in model.values()),
            tuple(sorted(endpoint for endpoint, value in model.items() if value < 0)),
            tuple(sorted(endpoint for endpoint, value in model.items() if value <= 0)),
        )
        for name, model in slacks.items()
    }, config)


def comparative_decisions(
    data: ValidatedPredictions,
    config: ProtocolConfig,
    bootstrap_rng: np.random.Generator,
    resamples: int = 999,
    sensitivity_resamples: int | None = None,
) -> dict[str, DecisionReport]:
    """Evaluate every comparator on the same aligned replicate."""
    absolute = {"reference": {}}
    slacks = {"reference": {}}
    summaries = summarize_candidates(data)
    primary = {}
    hoeffding = {}
    for label, suffix, floor, margin in (
        (1, "se", config.min_sensitivity, config.delta_se),
        (0, "sp", config.min_specificity, config.delta_sp),
    ):
        mask = data.labels == label
        n = int(np.count_nonzero(mask))
        successes = int(np.count_nonzero(data.reference[mask] == label))
        endpoint = f"absolute_{suffix}"
        absolute["reference"][endpoint] = _absolute_pvalues(successes, n, floor)
        slacks["reference"][endpoint] = Fraction(successes, n) - Fraction(str(floor))
        for name, summary in summaries.items():
            counts = summary.sensitivity if label == 1 else summary.specificity
            absolute.setdefault(name, {})[endpoint] = _absolute_pvalues(counts.candidate_correct, n, floor)
            model_slacks = slacks.setdefault(name, {})
            model_slacks[endpoint] = Fraction(counts.candidate_correct, n) - Fraction(str(floor))
            relative = f"relative_{suffix}"
            model_slacks[relative] = Fraction(counts.x_plus - counts.x_minus, n) + Fraction(str(margin))
            primary[name, relative] = primary_relative_pvalues(n, counts.x_plus, counts.x_minus, margin, config.inversion_tolerance)
            hoeffding[name, relative] = hoeffding_relative_pvalues(counts, margin)

    def complete(relative):
        models = {name: dict(endpoints) for name, endpoints in absolute.items()}
        for (name, endpoint), values in relative.items():
            models[name][endpoint] = values
        return models

    primary_endpoints = complete(primary)
    reports = {
        "primary": _inferential_report(primary_endpoints, config),
        "point_estimate": _point_report(slacks, config),
        "hoeffding": _inferential_report(complete(hoeffding), config),
        "primary_bonferroni": _inferential_report(primary_endpoints, config, bonferroni=True),
    }
    for size, relative in bootstrap_relative_pvalues(data, config, bootstrap_rng, resamples, sensitivity_resamples).items():
        reports[f"bootstrap_{size}"] = _inferential_report(complete(relative), config)
    return reports


def _oracle_report(scenario: Scenario) -> DecisionReport:
    decisions = {
        name: _model_decision(name, name in scenario.truly_eligible, ("population_violation",) if name in scenario.truly_violating else ())
        for name in scenario.profiles
    }
    return _decision_report(decisions, scenario.config)


def _replicate_metrics(report: DecisionReport, selected: str | None, oracle: str | None, scenario: Scenario) -> dict:
    accepted = {name for name, decision in report.decisions.items() if decision.status == DecisionStatus.ACCEPTED}
    rejected = {name for name, decision in report.decisions.items() if decision.status == DecisionStatus.REJECTED}
    eligible = scenario.truly_eligible
    valid_selection = selected in eligible
    eligible_candidates = eligible - {"reference"}
    rates = {
        "false_acceptance_fwer": bool(accepted - eligible),
        "false_rejection_fwer": bool(rejected - scenario.truly_violating),
        "valid_selection": valid_selection,
        "invalid_selection": selected is not None and not valid_selection,
        "abstention": selected is None,
        "oracle_agreement": selected == oracle,
        "joint_abstention": selected is None and oracle is None,
        "conflict": report.has_conflict,
    }
    if eligible_candidates:
        rates["any_eligible_candidate_accepted"] = bool(accepted & eligible_candidates)
    for name in sorted(eligible):
        rates[f"power:{name}"] = name in accepted

    size_gap = latency_gap = None
    if valid_selection and oracle is not None:
        actual = scenario.profiles[selected].cost
        optimal = scenario.profiles[oracle].cost
        size_gap = actual.size_bytes - optimal.size_bytes
        latency_gap = actual.p95_latency_ms - optimal.p95_latency_ms
    return {
        "accepted": sorted(accepted), "rejected": sorted(rejected),
        "selected": selected, "rates": rates,
        "size_regret_bytes": size_gap, "p95_regret_ms": latency_gap,
    }


def summarize_replicates(rows: dict[str, list[dict]], alpha_accept: float) -> dict:
    """Aggregate binary Monte Carlo rates, exact 95% CIs and paired contrasts."""
    methods = {}
    for method, records in rows.items():
        n = len(records)
        if not n:
            raise ValueError("No replicates to summarize.")
        rate_names = records[0]["rates"].keys()
        rates = {}
        for name in rate_names:
            count = sum(record["rates"][name] for record in records)
            interval = binomtest(count, n).proportion_ci(confidence_level=0.95, method="exact")
            rates[name] = {
                "count": count, "n": n, "estimate": count / n,
                "ci95": [float(interval.low), float(interval.high)],
            }
        regret = {}
        for key in ("size_regret_bytes", "p95_regret_ms"):
            observed = [record[key] for record in records if record[key] is not None]
            regret[key] = {"n": len(observed), "mean": sum(observed) / len(observed) if observed else None}
        methods[method] = {
            "rates": rates, "conditional_regret": regret,
            "false_acceptance_lower_ci_exceeds_alpha": rates["false_acceptance_fwer"]["ci95"][0] > alpha_accept,
        }

    contrasts = []
    for left, right in combinations(rows, 2):
        left_rows, right_rows = rows[left], rows[right]
        if len(left_rows) != len(right_rows):
            raise ValueError("Paired comparisons require the same replicates.")
        n = len(left_rows)
        for metric in left_rows[0]["rates"]:
            diff = np.array([int(a["rates"][metric]) - int(b["rates"][metric]) for a, b in zip(left_rows, right_rows, strict=True)])
            contrasts.append({
                "left": left, "right": right, "metric": metric, "n": n,
                "difference": float(diff.mean()),
                "left_only": int(np.count_nonzero(diff == 1)),
                "right_only": int(np.count_nonzero(diff == -1)),
                "mcse": float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else None,
            })
    return {"methods": methods, "paired_differences": contrasts}


def run_scenario(scenario: Scenario, *, n_replicates: int | None = None) -> tuple[dict, dict[str, list[dict]]]:
    """Run one scenario using independent data and bootstrap streams per replicate.

    A replicate override is for software verification only. The locked study
    uses scenario.config.n_replicates.
    """
    config = scenario.config
    n = config.n_replicates if n_replicates is None else n_replicates
    if type(n) is not int or n <= 0:
        raise ValueError("Replicate count must be a positive integer.")
    oracle = recommend_model(_oracle_report(scenario), scenario.profiles, config).selected_model
    recommendation_cache = {}
    rows = {}
    scenario_seed = np.random.SeedSequence(config.master_seed, spawn_key=(scenario.stream_key,))
    for replicate_seed in scenario_seed.spawn(n):
        data_seed, bootstrap_seed = replicate_seed.spawn(2)
        data = generate_predictions(
            scenario.positive, scenario.negative, config, np.random.default_rng(data_seed),
            shared_fraction=scenario.shared_fraction,
        )
        reports = comparative_decisions(
            data, config, np.random.default_rng(bootstrap_seed),
            scenario.bootstrap_resamples, scenario.bootstrap_sensitivity_resamples,
        )
        for method, report in reports.items():
            cache_key = (report.accepted_candidates, report.reference_accepted, report.has_conflict)
            if cache_key not in recommendation_cache:
                recommendation_cache[cache_key] = recommend_model(report, scenario.profiles, config).selected_model
            selected = recommendation_cache[cache_key]
            rows.setdefault(method, []).append(_replicate_metrics(report, selected, oracle, scenario))
    summary = summarize_replicates(rows, config.alpha_accept)
    summary.update({
        "scenario_id": scenario.scenario_id, "replicates": n,
        "config_fingerprint": config.fingerprint(), "oracle_selected": oracle,
        "software_verification_only": n_replicates is not None,
    })
    return summary, rows
