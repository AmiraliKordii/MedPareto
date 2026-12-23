import csv
from dataclasses import replace
import json
import math
from types import MappingProxyType

import numpy as np
import pytest

from medpareto.benefit import BenchmarkProfile, BlockLatency
from medpareto.comparators import (
    hoeffding_relative_pvalues,
    paired_bootstrap_totals,
    percentile_inversion_pvalue,
)
from medpareto.config import ProtocolConfig
from medpareto.decision import DecisionStatus, make_decisions
from medpareto.evidence import assemble_evidence
from medpareto.monte_carlo import _replicate_metrics, comparative_decisions, run_scenario, summarize_replicates
from medpareto.pareto import ModelCost
from medpareto.scenarios import Scenario
from medpareto.stats import PairedCounts
from medpareto.synthetic import ClassScenario
from medpareto.validation import PredictionSet, validate_predictions
from medpareto.verification import DiscordanceDistribution


def test_hoeffding_signs_and_zero_slack():
    counts = PairedCounts(n11=90, n00=0, x_plus=8, x_minus=2)
    accept, violate = hoeffding_relative_pvalues(counts, 0.03)
    assert accept == pytest.approx(math.exp(-100 * 0.09**2 / 2))
    assert violate == 1
    accept, violate = hoeffding_relative_pvalues(counts.reversed(), 0.03)
    assert accept == 1
    assert violate == pytest.approx(math.exp(-100 * 0.03**2 / 2))


def test_bootstrap_shared_rows_and_constant_differences():
    differences = np.array([[-1, 1, 0], [1, -1, 0], [0, 0, 0]], dtype=np.int8)
    draws = paired_bootstrap_totals(differences, np.random.default_rng(42), 999)
    assert draws.shape == (999, 3)
    np.testing.assert_array_equal(draws[:, 0], -draws[:, 1])
    np.testing.assert_array_equal(draws[:, 2], 0)
    assert np.min(draws[:, 0]) == -3
    assert np.max(draws[:, 0]) == 3


def test_bootstrap_strict_boundary_inversion():
    totals = np.array([-4, -3, -3, 0, 2], dtype=np.int64)
    assert percentile_inversion_pvalue(totals, 100, -0.03) == math.nextafter(3 / 5, 1)
    assert percentile_inversion_pvalue(-totals, 100, 0.03) == math.nextafter(4 / 5, 1)
    assert percentile_inversion_pvalue(np.zeros(999, dtype=np.int64), 100, -0.03) == math.nextafter(0, 1)
    assert percentile_inversion_pvalue(np.zeros(999, dtype=np.int64), 100, 0.03) == 1


def test_percentile_inversion_matches_empirical_quantile():
    # Compare every attainable empirical quantile and both directions with
    # the explicit order-statistic rule, including exact threshold ties.
    totals = np.array([-6, -3, -3, -1, 0, 1, 4], dtype=np.int64)
    for signed, boundary in ((totals, -0.03), (-totals, 0.03)):
        p = percentile_inversion_pvalue(signed, 100, boundary)
        for alpha in (0.01, *[i / len(totals) for i in range(1, len(totals))], 0.99):
            quantile = np.sort(signed)[math.ceil(len(totals) * alpha) - 1] / 100
            assert (p <= alpha) == (quantile > boundary)


def fixed_predictions():
    config = ProtocolConfig(n_candidates=3)
    labels = np.repeat([1, 0], 100)
    ids = tuple(f"U{i}" for i in range(len(labels)))
    reference = np.concatenate((np.repeat([1, 0], [88, 12]), np.repeat([0, 1], [83, 17])))
    boundary = reference.copy()
    boundary[:3] = 0
    boundary[100:103] = 1
    violation = boundary.copy()
    violation[3] = 0
    data = validate_predictions(ids, labels, PredictionSet(ids, reference), {
        "A": PredictionSet(ids, boundary), "B": PredictionSet(ids, violation),
        "C": PredictionSet(ids, reference),
    }, config)
    return data, config


def test_primary_matches_wp1_and_point_decisions_are_strict():
    data, config = fixed_predictions()
    reports = comparative_decisions(data, config, np.random.default_rng(4), 31, 99)
    expected = make_decisions(assemble_evidence(data, config), config)
    assert reports["primary"] == expected
    point = reports["point_estimate"].decisions
    assert point["A"].status == DecisionStatus.INCONCLUSIVE
    assert point["B"].status == DecisionStatus.REJECTED
    assert point["C"].status == DecisionStatus.ACCEPTED
    assert math.isnan(point["A"].acceptance_raw_pvalue)
    assert set(reports["primary_bonferroni"].accepted_candidates) <= set(expected.accepted_candidates)
    for name in expected.decisions:
        assert reports["primary_bonferroni"].decisions[name].violated_endpoints == expected.decisions[name].violated_endpoints
    assert set(reports) == {"primary", "point_estimate", "hoeffding", "primary_bonferroni", "bootstrap_31", "bootstrap_99"}


def fixture_scenario():
    config = ProtocolConfig(n_candidates=3)
    distributions = {"A": DiscordanceDistribution(0, 0), "B": DiscordanceDistribution(-0.06, 0.1), "C": DiscordanceDistribution(0, 0)}
    positive = ClassScenario(20, 0.95, distributions)
    negative = ClassScenario(30, 0.90, distributions)
    costs = {"reference": (1000, 10.0), "A": (400, 6.0), "B": (100, 2.0), "C": (900, 10.0)}
    profiles = {
        name: BenchmarkProfile(ModelCost(name, size, latency), tuple(BlockLatency(i, latency) for i in range(1, 11)))
        for name, (size, latency) in costs.items()
    }
    eligible = frozenset({"reference", "A", "C"})
    return Scenario("software_fixture", positive, negative, config, 0.4, MappingProxyType(profiles), 100, 31, 99, eligible, frozenset({"B"}), frozenset({"B"}), frozenset())


def test_replicates_reproduce_oracle_and_partition_selection_states():
    scenario = fixture_scenario()
    summary, rows = run_scenario(scenario, n_replicates=3)
    repeated, repeated_rows = run_scenario(scenario, n_replicates=3)
    assert rows == repeated_rows
    assert summary == repeated
    assert summary["software_verification_only"]
    assert summary["oracle_selected"] == "A"
    for method, records in rows.items():
        assert len(records) == 3
        for row in records:
            rates = row["rates"]
            assert sum(rates[key] for key in ("valid_selection", "invalid_selection", "abstention")) == 1
            if row["selected"] == "B":
                assert rates["invalid_selection"] and rates["false_acceptance_fwer"]
                assert row["size_regret_bytes"] is None
            if row["selected"] == "A":
                assert row["size_regret_bytes"] == 0


def test_summary_conditioning_and_paired_differences():
    def row(flag, regret=None):
        return {"rates": {"false_acceptance_fwer": flag}, "size_regret_bytes": regret, "p95_regret_ms": regret}

    summary = summarize_replicates({"primary": [row(True, 10), row(False)], "other": [row(False), row(True)]}, 0.05)
    primary = summary["methods"]["primary"]
    assert primary["rates"]["false_acceptance_fwer"]["estimate"] == 0.5
    assert primary["conditional_regret"]["size_regret_bytes"] == {"n": 1, "mean": 10}
    assert summary["methods"]["other"]["conditional_regret"]["size_regret_bytes"] == {"n": 0, "mean": None}
    contrast = summary["paired_differences"][0]
    assert contrast["difference"] == 0
    assert contrast["left_only"] == contrast["right_only"] == 1


def test_boundary_population_counts_as_ineligible_and_nonviolating():
    data, config = fixed_predictions()
    report = comparative_decisions(data, config, np.random.default_rng(42), 31)["point_estimate"]
    scenario = replace(
        fixture_scenario(), truly_eligible=frozenset({"reference"}),
        truly_ineligible=frozenset({"A", "B", "C"}), truly_violating=frozenset(),
        boundary_models=frozenset({"A", "B", "C"}),
    )
    row = _replicate_metrics(report, "C", "reference", scenario)
    assert row["rates"]["false_acceptance_fwer"]  # C accepted at a true boundary.
    assert row["rates"]["false_rejection_fwer"]  # B rejected at a true boundary.
    assert row["rates"]["invalid_selection"]
    assert "any_eligible_candidate_accepted" not in row["rates"]
    assert row["size_regret_bytes"] is None


def test_export_readback(tmp_path):
    from experiments.wp3_monte_carlo import write_scenario

    summary, rows = run_scenario(fixture_scenario(), n_replicates=2)
    write_scenario(tmp_path, summary, rows)
    persisted = json.loads((tmp_path / "software_fixture.json").read_text(encoding="utf-8"))
    assert persisted == summary
    with (tmp_path / "software_fixture_replicates.csv").open(encoding="utf-8", newline="") as source:
        records = list(csv.DictReader(source))
    assert len(records) == 2 * len(rows)
    assert json.loads(records[0]["rates"]) == rows["primary"][0]["rates"]


def test_parallel_ranges_reproduce_sequential_rows_exactly():
    import gc
    from experiments.wp3_parallel import run_replicate_range

    scenario = fixture_scenario()
    _, sequential = run_scenario(scenario, n_replicates=5)
    first = run_replicate_range(scenario, 0, 2)
    gc.collect()
    gc.freeze()
    try:
        second = run_replicate_range(scenario, 2, 5)
    finally:
        gc.unfreeze()
    combined = {method: first[method] + second[method] for method in first}
    assert combined == sequential
