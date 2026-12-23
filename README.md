# MedPareto

MedPareto V0.1.0 is a Python research toolkit for statistically constrained model selection in binary medical AI. It combines paired non-inferiority inference, absolute diagnostic constraints, multiplicity control and computational benchmarking to support reproducible decisions under Methodology V2.1 (18 December 2026).

The software is intended for research and exploratory evaluation. The medical proof of concept retained the FP32 reference because all INT8 candidates exceeded the permitted latency deterioration. The reference's held-out specificity was 76.50%, below the experimental 80% floor. Clinical readiness has not been established.

## Install
### Install from GitHub Release

Download the wheel from the [latest release](https://github.com/AmiraliKordii/MedPareto/releases/latest).

Install the package:

python -m pip install medpareto-0.1.0-py3-none-any.whl

Verify the installation:

python -c "from medpareto.api import evaluate; print('Installation successful')"



From the repository root in an isolated Python 3.11 or newer environment:

```bash
pip install .
```


## Quick start

This example uses 500 synthetic observations per class and one prospectively declared candidate. The predictions and benchmark costs are simulated.

```python
import numpy as np
from medpareto.api import (
    evaluate, ProtocolConfig, PredictionSet, ModelCost,
    BenchmarkProfile, BlockLatency,
)

config = ProtocolConfig(n_candidates=1)
unit_ids = tuple(f"unit-{i}" for i in range(1000))
labels = np.repeat([0, 1], 500)
reference_predictions = labels.copy()
reference_predictions[:10] = 1
reference_predictions[500:510] = 0
reference = PredictionSet(unit_ids, reference_predictions)
candidates = {
    "compressed": PredictionSet(unit_ids, reference_predictions.copy()),
}
profiles = {
    "reference": BenchmarkProfile(
        ModelCost("reference", 40_000_000, 10.0),
        tuple(BlockLatency(i, 10.0) for i in range(1, 11)),
    ),
    "compressed": BenchmarkProfile(
        ModelCost("compressed", 10_000_000, 8.0),
        tuple(BlockLatency(i, 8.0) for i in range(1, 11)),
    ),
}
result = evaluate(unit_ids, labels, reference, candidates, profiles, config)
print(result.recommendation.selected_model)
```

Expected output: `compressed`.

The result includes endpoint and multiplicity evidence (`result.evidence`), decisions (`result.decisions`), the final recommendation (`result.recommendation`) and a serializable report (`result.to_dict()`).

## Documentation

- [User guide](docs/USER_GUIDE.md) — evaluation inputs, statistical decisions and recommendation rules.
- [Research results](docs/RESEARCH_RESULTS.md) — the simulation and medical proof of concept, including negative findings and limitations.
- [Aggregate research evidence](results/public/README.md) — machine-readable simulation, selection, benchmark and locked-test summaries.
- [Reproducibility](docs/REPRODUCIBILITY.md) — environments, provenance and research execution safeguards.
- [Changelog](CHANGELOG.md) — release scope.

Code is distributed under the MIT license. Medical images, trained weights and private evaluation records are excluded from this release. Third-party resources retain their own terms.
