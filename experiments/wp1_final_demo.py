
"""MedPareto — WP1 end-to-end synthetic demonstration."""

from pathlib import Path
import json

import numpy as np

from medpareto.config import ProtocolConfig

from medpareto.validation import (
    PredictionSet,
    validate_predictions,
)

from medpareto.evidence import assemble_evidence
from medpareto.decision import make_decisions
from medpareto.pareto import ModelCost

from medpareto.benefit import (
    BenchmarkProfile,
    BlockLatency,
)

from medpareto.recommendation import recommend_model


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
        reference=PredictionSet(ids, reference),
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

    decisions = make_decisions(
        evidence, config
    )

    # Synthetic benchmark profiles.
    # These are NOT measured ONNX runtimes.

    synthetic_costs = {
        "reference": (40_000_000, 40.0),
        "INT8-A": (12_000_000, 25.0),
        "INT8-B": (10_000_000, 20.0),
        "INT8-C": (5_000_000, 8.0),
    }

    profiles = {}

    for model_id, (size, latency) in (
        synthetic_costs.items()
    ):

        profiles[model_id] = BenchmarkProfile(
            cost=ModelCost(
                model_id, size, latency
            ),
            blocks=tuple(
                BlockLatency(i, latency)
                for i in range(
                    1, config.n_blocks + 1
                )
            ),
        )

    result = recommend_model(
        decisions,
        profiles,
        config,
    )

    print("\nMEDPARETO — WP1 END-TO-END DEMO")
    print("=" * 65)

    print("Data source: SYNTHETIC")
    print("Evaluation units:", data.n_units)

    print("\nMODEL DECISIONS")

    for model_id, d in decisions.decisions.items():

        print(
            f"{model_id:12s} "
            f"{d.status.value:15s} "
            f"Holm p={d.acceptance_adjusted_pvalue:.6g}"
        )

    print("\nPARETO FRONTIER:")
    print(result.pareto.frontier)

    print("\nCOMPUTATIONAL BENEFIT")

    for model_id, b in result.benefits.items():

        print(
            f"{model_id:12s} "
            f"Size gain={100*b.pooled.size_reduction:.1f}% "
            f"Latency gain={100*b.pooled.latency_reduction:.1f}% "
            f"Stable blocks={b.successful_blocks}/10 "
            f"Benefit eligible={b.eligible}"
        )

    print("\nFINAL RECOMMENDATION")
    print("Status:", result.status.value)
    print("Selected model:", result.selected_model)
    print("Reason:", result.reason.value)
    print("Config:", result.config_fingerprint)

    payload = {
        "data_source": "synthetic",
        "benchmark_source": "synthetic",
        "protocol_version": config.protocol_version,
        "config_fingerprint": result.config_fingerprint,
        "status": result.status.value,
        "selected_model": result.selected_model,
        "reason": result.reason.value,
        "statistical_decisions": {
            model_id: d.status.value
            for model_id, d in decisions.decisions.items()
        },
        "pareto_frontier": list(
            result.pareto.frontier
        ),
        "benefit_eligible_models": list(
            result.benefit_eligible_models
        ),
        "latency_shortlist": list(
            result.latency_shortlist
        ),
        "benefits": {
            model_id: {
                "size_reduction": b.pooled.size_reduction,
                "latency_reduction": b.pooled.latency_reduction,
                "successful_blocks": b.successful_blocks,
                "eligible": b.eligible,
            }
            for model_id, b in result.benefits.items()
        },
    }

    output = Path("results")
    output.mkdir(parents=True, exist_ok=True)

    path = output / "wp1_final_recommendation.json"

    path.write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nSaved:", path)


if __name__ == "__main__":
    main()
