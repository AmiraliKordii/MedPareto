
"""WP1-E: integrated statistical evidence demo."""
from medpareto.decision import make_decisions

from pathlib import Path

import numpy as np
import pandas as pd

from medpareto.config import ProtocolConfig

from medpareto.validation import (
    PredictionSet,
    validate_predictions,
)

from medpareto.evidence import assemble_evidence


def main():

    config = ProtocolConfig()

    n = 500

    labels = np.concatenate([
        np.ones(n, dtype=np.int8),
        np.zeros(n, dtype=np.int8),
    ])

    ids = tuple(
        f"P{i:04d}"
        for i in range(2 * n)
    )

    reference = labels.copy()

    reference[:30] = 0
    reference[n:n + 40] = 1

    a = reference.copy()

    b = reference.copy()
    b[30:35] = 0
    b[n + 40:n + 45] = 1

    c = reference.copy()
    c[30:130] = 0
    c[n + 40:n + 140] = 1

    data = validate_predictions(
        unit_ids=ids,
        labels=labels,
        reference=PredictionSet(
            ids, reference
        ),
        candidates={
            "INT8-A": PredictionSet(ids, a),
            "INT8-B": PredictionSet(ids, b),
            "INT8-C": PredictionSet(ids, c),
        },
        config=config,
    )

    evidence = assemble_evidence(
        data, config
    )


    report = make_decisions(
        evidence,
        config,
    )

    decision_rows = []

    for model_id, decision in report.decisions.items():

        decision_rows.append({
            "model": model_id,
            "status": decision.status.value,
            "reason": decision.reason.value,
            "p_iut": decision.acceptance_raw_pvalue,
            "p_holm": decision.acceptance_adjusted_pvalue,
            "violated_endpoints": ";".join(
                decision.violated_endpoints
            ),
            "uncertified_endpoints": ";".join(
                decision.uncertified_endpoints
            ),
            "conflict": decision.conflict,
            "pareto_eligible": (
                model_id in report.accepted_candidates
            ),
            "selection_blocked": (
                report.selection_blocked
            ),
        })

    decision_df = pd.DataFrame(decision_rows)

    decision_output = Path("results")

    decision_output.mkdir(
        parents=True,
        exist_ok=True,
    )

    decision_df.to_csv(
        decision_output / "wp1e_decisions.csv",
        index=False,
    )

    print("\nFINAL STATISTICAL DECISIONS\n")

    print(decision_df[[
        "model",
        "status",
        "p_holm",
        "pareto_eligible",
    ]].to_string(index=False))

    print(
        "\nAccepted candidates:",
        report.accepted_candidates,
    )

    print(
        "Reference fallback available:",
        report.reference_accepted,
    )

    print(
        "Selection blocked:",
        report.selection_blocked,
    )


    endpoint_rows = []
    model_rows = []

    for model_id, model in evidence.models.items():

        acceptance = evidence.acceptance[
            model_id
        ]

        significant_violations = []

        for name, endpoint in model.endpoints.items():

            violation = evidence.violation[
                (model_id, name)
            ]

            if violation.significant:
                significant_violations.append(name)

            counts = endpoint.paired_counts

            endpoint_rows.append({
                "model": model_id,
                "endpoint": name,
                "n": endpoint.n,
                "estimate": endpoint.estimate,
                "boundary": endpoint.boundary,
                "successes": endpoint.successes,

                "n11": counts.n11 if counts else None,
                "n00": counts.n00 if counts else None,
                "x_plus": counts.x_plus if counts else None,
                "x_minus": counts.x_minus if counts else None,

                "discordance": (
                    counts.discordance
                    if counts else None
                ),

                "lower_bound": endpoint.lower_bound,
                "upper_bound": endpoint.upper_bound,
                "bound_alpha": endpoint.bound_alpha,

                "p_accept": endpoint.p_accept,
                "p_violate": endpoint.p_violate,

                "p_violate_holm": (
                    violation.adjusted_pvalue
                ),

                "violation_significant": (
                    violation.significant
                ),
            })

        model_rows.append({
            "model": model_id,
            "p_iut": acceptance.raw_pvalue,
            "p_holm": acceptance.adjusted_pvalue,
            "acceptance_certified": (
                acceptance.significant
            ),
            "n_significant_violations": len(
                significant_violations
            ),
            "violated_endpoints": ";".join(
                significant_violations
            ),
        })

    endpoints = pd.DataFrame(endpoint_rows)
    models = pd.DataFrame(model_rows)

    output = Path("results")
    output.mkdir(parents=True, exist_ok=True)

    endpoints.to_csv(
        output / "wp1e_endpoint_evidence.csv",
        index=False,
    )

    models.to_csv(
        output / "wp1e_model_evidence.csv",
        index=False,
    )

    (
        output / "wp1e_config.json"
    ).write_text(
        config.to_json(),
        encoding="utf-8",
    )

    print("\nMEDPARETO — INTEGRATED EVIDENCE")
    print("=" * 60)

    print("Evaluation units:", data.n_units)
    print("Acceptance hypotheses:", len(
        evidence.acceptance
    ))
    print("Violation hypotheses:", len(
        evidence.violation
    ))

    print("\nMODEL-LEVEL EVIDENCE\n")
    print(models.to_string(index=False))

    print("\nENDPOINT-LEVEL EVIDENCE\n")

    print(endpoints[[
        "model",
        "endpoint",
        "estimate",
        "boundary",
        "p_accept",
        "p_violate_holm",
    ]].to_string(index=False))

    print("\nConfig SHA256:")
    print(evidence.config_fingerprint)

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
