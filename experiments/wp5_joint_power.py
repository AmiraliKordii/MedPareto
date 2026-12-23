"""Development-informed joint certification power planning (V2.1 §6)."""

import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

from medpareto.config import ProtocolConfig
from medpareto.medical_reference import sha256_file


def bound_pass(plus, minus, n, alpha, boundary, tolerance):
    # A crossing at alpha - inversion_tolerance suffices for the conservative
    # upper-bracket inversion to reject at alpha. Used only for planning.
    tail = (alpha - tolerance) / 2
    lower = np.zeros_like(plus, dtype=float)
    upper = np.ones_like(minus, dtype=float)
    mask = plus > 0
    lower[mask] = beta.ppf(tail, plus[mask], n - plus[mask] + 1)
    mask = minus < n
    upper[mask] = beta.isf(tail, minus[mask] + 1, n - minus[mask])
    return lower - upper > boundary + 8 * np.finfo(float).eps


def holm_signals(passes):
    """Step down by rejecting all remaining tests passing each local level."""
    m = passes.shape[1]
    rejected = np.zeros(passes.shape[:2], dtype=bool)
    for _ in range(m):
        already = rejected.sum(axis=1)
        eligible = passes[np.arange(len(rejected)), :, np.minimum(already, m - 1)]
        next_rejected = rejected | eligible
        if np.array_equal(next_rejected, rejected):
            break
        rejected = next_rejected
    return rejected


def population_correctness(q, r, k):
    patterns = np.array(list(product((0, 1), repeat=k + 1)))
    probabilities = []
    for pattern in patterns:
        reference = pattern[0]
        candidate_rate = 1 - q / (2 * r) if reference else q / (2 * (1 - r))
        probabilities.append((r if reference else 1 - r) * np.prod(np.where(pattern[1:], candidate_rate, 1 - candidate_rate)))
    return patterns, np.array(probabilities)


def joint_planning(populations, sizes, config, seed, replicates=10000):
    k = config.n_candidates
    m = k + 1
    accept_passes = np.ones((replicates, m, m), dtype=bool)
    reverse_passes = []
    truth = np.ones(m, dtype=bool)
    for class_index, ((patterns, probabilities), n, margin, floor) in enumerate(zip(populations, sizes, (config.delta_se, config.delta_sp), (config.min_sensitivity, config.min_specificity), strict=True)):
        rng = np.random.default_rng(np.random.SeedSequence(config.master_seed, spawn_key=(seed, class_index)))
        draws = rng.multinomial(n, probabilities, size=replicates)
        successes = draws @ patterns
        plus = draws @ ((patterns[:, 1:] == 1) & (patterns[:, :1] == 0)).astype(int)
        minus = draws @ ((patterns[:, 1:] == 0) & (patterns[:, :1] == 1)).astype(int)
        perf = probabilities @ patterns
        truth &= perf > floor + 1e-14
        truth[1:] &= perf[1:] - perf[0] > -margin + 1e-14
        for rank in range(m):
            alpha = config.alpha_accept / (m - rank)
            absolute = binom.sf(successes - 1, n, floor) <= alpha
            absolute[:, 1:] &= bound_pass(plus, minus, n, alpha, -margin, config.inversion_tolerance)
            accept_passes[:, :, rank] &= absolute
        reverse_m = config.rejection_family_size
        reverse = np.empty((replicates, m + k, reverse_m), dtype=bool)
        for rank in range(reverse_m):
            alpha = config.alpha_reject / (reverse_m - rank)
            reverse[:, :m, rank] = binom.cdf(successes, n, floor) <= alpha
            reverse[:, m:, rank] = bound_pass(minus, plus, n, alpha, margin, config.inversion_tolerance)
        reverse_passes.append(reverse)
    acceptance = holm_signals(accept_passes)
    reverse = holm_signals(np.concatenate(reverse_passes, axis=1))
    violations = reverse[:, :m] | reverse[:, m + k:m + k + m]
    violations[:, 1:] |= reverse[:, m:m + k] | reverse[:, 2 * m + k:]
    accepted = acceptance & ~violations
    conflict = (acceptance & violations).any(axis=1)
    accepted_for_selection = accepted[:, 1:] & ~conflict[:, None]
    return {
        "acceptance_probability": accepted.mean(axis=0).tolist(),
        "eligible_under_planning_population": truth.tolist(),
        "any_eligible_candidate_certified_probability": float((accepted_for_selection & truth[None, 1:]).any(axis=1).mean()) if truth[1:].any() else None,
        "any_candidate_certified_probability": float(accepted_for_selection.any(axis=1).mean()),
        "conflict_probability": float(conflict.mean()),
    }


def main():
    root = Path("results/wp5_models_v1")
    scores_path = root / "development_scores.json"
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    manifest = json.loads((root / "model_manifest.json").read_text(encoding="utf-8"))
    partition = json.loads(Path("data/wp4_partition_v1/partition_manifest.json").read_text(encoding="utf-8"))
    models = ("reference", "A", "B", "C")
    config = ProtocolConfig()
    labels = np.concatenate([scores[s]["labels"] for s in ("monitor", "threshold")])
    ids = [unit for s in ("monitor", "threshold") for unit in scores[s]["unit_ids"]]
    assert ids == partition["subsets"]["monitor"]["unit_ids"] + partition["subsets"]["threshold"]["unit_ids"]
    assert not set(ids) & set(partition["subsets"]["selection"]["unit_ids"])
    values = np.column_stack([np.concatenate([scores[s][model] for s in ("monitor", "threshold")]) for model in models])
    correctness = ((values >= manifest["threshold"]) == labels[:, None]).astype(int)
    populations = []
    observed = {}
    for label in (1, 0):
        rows = correctness[labels == label]
        patterns, counts = np.unique(rows, axis=0, return_counts=True)
        populations.append((patterns, counts / len(rows)))
        observed[str(label)] = {"n": len(rows), "performance": rows.mean(axis=0).tolist(), "discordance_vs_reference": (rows[:, 1:] != rows[:, :1]).mean(axis=0).tolist(), "delta_vs_reference": (rows[:, 1:] - rows[:, :1]).mean(axis=0).tolist()}
    sizes = tuple(partition["subsets"]["selection"]["class_counts"][str(label)] for label in (1, 0))
    scenarios = {"empirical_development_joint": joint_planning(populations, sizes, config, 0)}
    for seed, q in enumerate((0.02, 0.05, 0.10), 1):
        scenarios[f"hypothetical_q_{q}"] = joint_planning([population_correctness(q, r, 3) for r in (.90, .85)], sizes, config, seed)
    result = {"protocol_version": "2.1", "replicates_per_scenario": 10000, "seed": config.master_seed, "models": models, "selection_class_sizes_positive_negative": sizes, "development_scores_sha256": sha256_file(scores_path), "observed_development": observed, "scenarios": scenarios, "interpretation": "Development-informed planning only. Uses joint empirical correctness patterns and hypothetical conditionally independent zero-delta scenarios. Conservative bound crossings at local alpha minus inversion tolerance approximate WP1 upper-bracket inversion; no selection predictions used."}
    (root / "joint_power.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
