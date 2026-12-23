# User guide

MedPareto evaluates a prospectively specified reference and candidate family for binary outcomes. The public entry point and input types are provided by `medpareto.api`.

## Evaluation inputs

Call `evaluate(unit_ids, labels, reference, candidates, profiles, config)` with:

| Input | Requirement |
|---|---|
| `unit_ids` | Unique, nonempty string identifiers in a fixed evaluation order. |
| `labels` | One-dimensional binary ground truth, containing both classes (1 = positive, 0 = negative). |
| `reference` | A `PredictionSet` containing the same IDs in the same order and the reference's binary predictions. |
| `candidates` | A mapping from unique model names to aligned `PredictionSet` objects. The count must equal `config.n_candidates` (1–5). The name `reference` is reserved. |
| `profiles` | A mapping with exactly the reference and candidate model IDs, each with a `BenchmarkProfile`. |
| `config` | The prospectively declared `ProtocolConfig` with Methodology V2.1 defaults. |

Freeze the candidate family, class definition, operating threshold and evaluation set before selection. Convert probabilities to binary predictions at the fixed threshold outside this API. Use distinct development data for fitting, calibration and threshold choice. Prediction alignment is explicitly validated, including identifier uniqueness and ordering. The investigator is responsible for representative sampling, patient-level independence and separation between development, selection and testing.

## Statistical decisions

The historical V2.1 protocol specifies both a maximum 0.03 paired loss in sensitivity and specificity relative to the reference, and absolute floors of 0.85 sensitivity and 0.80 specificity. It uses exact binomial Clopper–Pearson inference and paired bound inversion. The candidate's model-level acceptance p-value is the maximum of four component p-values (intersection–union test). The reference has two absolute components. Holm correction controls the model-level acceptance family of size K+1 and separately controls the reverse endpoint rejection family of size 4K+2, each at 0.05. Strict boundary decisions and the separate error budgets are retained.

| State | Interpretation |
|---|---|
| Accepted | The corrected evidence certifies the required statistical constraints. |
| Rejected | Corrected reverse evidence establishes violation of at least one constraint. |
| Inconclusive | Evidence is insufficient to establish either state. |

Inspect `result.evidence` for endpoint estimates, bounds, p-values and multiplicity corrections, and `result.decisions` for statistical decisions. Conflicting evidence triggers abstention. Statistical certification is specific to the design, assumptions, thresholds and evaluation population.

## Computational benefit and recommendation

For each model provide a `ModelCost(model_id, size_bytes, p95_latency_ms)` and `BenchmarkProfile(cost, blocks)`. Size is the complete deployment artifact in bytes. P95 is the pooled inference latency in milliseconds. Each `BlockLatency(block_id, p95_latency_ms)` is from a matched benchmark block. All costs must be positive and all models must share the declared block identifiers.

The frozen research benchmark uses the same ONNX Runtime CPU environment, batch size one, ten matched blocks, 30 warm-up runs and 100 timed inferences per model per block. Record hardware, backend, execution configuration, artifact hashes and input policy. Exclude loading and preprocessing from inference timing, and compare under matching conditions.

Practical benefit requires a size reduction of at least 20% or pooled P95 reduction of at least 10%, with no objective worsening by more than 5%. At least eight of ten matched blocks must pass the same benefit rule. Only statistically accepted candidates enter constrained Pareto selection. Benefit-eligible Pareto candidates within 5% of the fastest P95 are shortlisted, with smallest artifact size and deterministic model-ID tie-breaking used for the recommendation.

If no eligible compressed candidate exists, the certified reference is retained. If the reference lacks certification and no candidate qualifies, the method abstains. Keep `result.to_dict()` together with the declared protocol, input provenance, measurement records and artifact identifiers for review. The report contains aggregate evidence and omits unit IDs and individual predictions.
