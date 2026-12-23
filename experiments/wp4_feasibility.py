"""Class-count and hypothetical power planning before WP4 partition approval (§6)."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

from medpareto.config import ProtocolConfig
from medpareto.stats import PairedCounts, paired_difference_lower, paired_difference_pvalue


def hypothetical_class_success(n, reference_rate, discordance, margin, floor, alpha, rng, replicates):
    # Δ=0, with class-specific candidate/reference correctness as in §7.1.
    probabilities = [reference_rate - discordance / 2, 1 - reference_rate - discordance / 2, discordance / 2, discordance / 2]
    if min(probabilities) < 0:
        raise ValueError("Infeasible planning distribution.")
    n11, _, plus, minus = rng.multinomial(n, probabilities, size=replicates).T
    lower_plus = np.zeros(replicates)
    upper_minus = np.ones(replicates)
    nonzero = plus > 0
    lower_plus[nonzero] = beta.ppf(alpha / 2, plus[nonzero], n - plus[nonzero] + 1)
    noncomplete = minus < n
    upper_minus[noncomplete] = beta.isf(alpha / 2, minus[noncomplete] + 1, n - minus[noncomplete])
    relative = lower_plus - upper_minus > -margin + 8 * np.finfo(float).eps
    absolute = binom.sf(n11 + plus - 1, n, floor) <= alpha
    return relative & absolute


def plan_feasibility(audit: dict, replicates=100_000) -> dict:
    config = ProtocolConfig()
    validation = audit["non_test_split_integrity"]["val"]["class_counts"]
    training = audit["non_test_split_integrity"]["train"]["class_counts"]
    alpha = config.alpha_accept / config.acceptance_family_size
    options = [("official", int(validation["0"]), int(validation["1"])), ("prospective_500_1000", 500, 1000), ("prospective_750_1500", 750, 1500)]
    data = []
    for option_index, (name, n_negative, n_positive) in enumerate(options):
        counts = PairedCounts(n_negative, 0, 0, 0)
        row = {
            "option": name,
            "selection_counts_before_duplicate_resolution": {"0": n_negative, "1": n_positive},
            "remaining_non_test_counts_before_duplicate_resolution": {"0": training["0"] + validation["0"] - n_negative, "1": training["1"] + validation["1"] - n_positive},
            "identical_specificity_pvalue": paired_difference_pvalue(counts, -config.delta_sp),
            "identical_specificity_lower_bound_first_holm": paired_difference_lower(counts, alpha),
            "hypothetical_power": [],
        }
        for q_index, q in enumerate((0.0, 0.02, 0.05, 0.10)):
            pos_rng = np.random.default_rng(np.random.SeedSequence(config.master_seed, spawn_key=(option_index, q_index, 0)))
            neg_rng = np.random.default_rng(np.random.SeedSequence(config.master_seed, spawn_key=(option_index, q_index, 1)))
            positive = hypothetical_class_success(n_positive, 0.90, q, config.delta_se, config.min_sensitivity, alpha, pos_rng, replicates)
            negative = hypothetical_class_success(n_negative, 0.85, q, config.delta_sp, config.min_specificity, alpha, neg_rng, replicates)
            count = int(np.count_nonzero(positive & negative))
            estimate = count / replicates
            row["hypothetical_power"].append({"q_both_classes": q, "count": count, "estimate": estimate, "mcse": math.sqrt(estimate * (1 - estimate) / replicates)})
        data.append(row)
    return {
        "protocol_version": "2.1",
        "purpose": "Preliminary per-candidate planning at the conservative first Holm threshold. This is hypothetical, before training and candidate discordance estimates.",
        "archive_sha256": audit["archive_checksums"]["sha256"],
        "reference_sensitivity": .90, "reference_specificity": .85,
        "true_delta_both_classes": 0, "first_holm_alpha": alpha,
        "master_seed": config.master_seed, "replicates_per_option_q": replicates,
        "minimum_n_for_identical_relative_endpoint_first_holm": math.floor(math.log(alpha / 2) / math.log1p(-config.delta_sp)) + 1,
        "options": data,
        "final_joint_family_power_pending_development_discordance": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=Path("results/wp4_data_audit.json"))
    parser.add_argument("--output", type=Path, default=Path("results/wp4_feasibility.json"))
    args = parser.parse_args()
    report = plan_feasibility(json.loads(args.audit.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for option in report["options"]:
        print(option["option"], "power", [round(p["estimate"] * 100, 3) for p in option["hypothetical_power"]])


if __name__ == "__main__":
    main()
