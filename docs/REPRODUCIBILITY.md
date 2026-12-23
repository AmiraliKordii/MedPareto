# Reproducibility

The experimental record follows Methodology V2.1 §§10–12. Preserve the protocol, seed, environment, manifest, artifact hashes and evaluation boundaries when reproducing a study. The release includes the scientific code, tests, research scripts, configurations and aggregate results. The historical clinical image archive, private partition membership, raw clinical scores, trained weights, full run logs and ONNX artifacts are maintained separately and excluded from the public snapshot.

## Software verification

Install the package in an isolated environment and run the statistical regression suite from the repository root.

```bash
pip install .
pip install pytest
python -m pytest
```

The original statistical environment used Python 3.14.5, NumPy 2.5.5, SciPy 1.18.1 and statsmodels 0.15.0 (`requirements-lock.txt`). The separate medical environment used Python 3.11.4, PyTorch 2.11.0 CPU and Torchvision 0.26.0 (`requirements-medical-lock.txt`). The ONNX environment additionally used ONNX 1.24.0 and ONNX Runtime 1.32.0 (`requirements-onnx-lock.txt`). Use the respective versioned lock files and the [official PyTorch CPU installation instructions](https://pytorch.org/get-started/previous-versions/) when reconstructing the research environments. Platform-specific wheel availability may vary.

## Synthetic studies

The source includes `experiments/wp1_final_demo.py`, `experiments/wp1d_exact_verification.py` and `experiments/wp1e_evidence_demo.py` for targeted scientific demonstrations. The prospective WP3 scenario specification is `configs/wp3_scenarios.json`. Its canonical approved SHA-256 was `ba00863efec9ac30dd8ee3ea7a710cc1fb1885fffbbef5ba45c857684f1a694b`. The original simulations used seed 20261218 and 10,000 replicates per scenario.

For the full core simulation, create a new output directory through the runner. This can take significant time.

```bash
python experiments/wp3_monte_carlo.py --manifest configs/wp3_scenarios.json --approved-manifest-sha256 ba00863efec9ac30dd8ee3ea7a710cc1fb1885fffbbef5ba45c857684f1a694b --output results/wp3_reproduction
```

`experiments/wp3_parallel.py` provides deterministic checkpointed parallel execution for an initialized study. See the `--help` options for execution controls. Keep the approved scenario panel, seeds and method settings fixed for a reproduction.

## Medical study provenance

The data source was the official [MedMNIST v2 Zenodo release 10519652](https://zenodo.org/records/10519652). The historical source file was [pneumoniamnist_128.npz](https://zenodo.org/records/10519652/files/pneumoniamnist_128.npz?download=1) (75,506,212 bytes). Verify the published MD5 `05b46931834c231683c68f40c47b2971` before any authorized study. Its recorded SHA-256 was `a03c2ecea389a0ee449ebffe1e07171ca3dab488f6e04919f94ac83f5e7af25b`. Consult the dataset's own licensing and institutional requirements before use or redistribution.

The historical execution order is documented below. The private configuration and artifact paths required by the medical runners may need investigator-supplied records. Reconstructing the historical frozen run requires its original private artifacts and manifests. A new run must have its own dated prospective configuration and approvals.

| Step | Source runner |
|---|---|
| Non-test archive audit and feasibility | `experiments/wp4_data_audit.py`, `experiments/wp4_feasibility.py` |
| Approved prospective partition | `experiments/wp4_prepare_development.py` |
| Reference training and fixed threshold | `experiments/wp4_train_reference.py` |
| FP32 export, parity checks and INT8 candidates | `experiments/wp5_build_models.py` (reference, compress) |
| Matched CPU benchmark | `experiments/wp5_benchmark.py` |
| Development-only joint power assessment | `experiments/wp5_joint_power.py` |
| Optional, development-only latency diagnosis | `experiments/wp5_root_cause.py` |
| Approved once-only selection | `experiments/wp5_select.py` (predict, decide) |
| Approved once-only locked test | `experiments/wp5_locked_test.py` (audit, predict, report) |

The reference and ONNX specifications are included as `configs/wp4_reference.json` and `configs/wp5_onnx.json`. The historical selection lock and locked-test plan contain private approval and artifact references, so the public release provides aggregate verification evidence. For a new study, prepare the prospective selection lock with the final partition, model, source, benchmark, feasibility and configuration hashes and record dated investigator approval before opening selection. Prepare a separate prospective locked-test plan binding the final recommendation, frozen artifacts and test analysis rules before opening test data. Follow the input validation in the respective runners when constructing these records. Medical selection and test execution are gated by explicit investigator approval, matching hashes and once-only run records. Do not execute these stages as part of routine package verification. Preserve the original partition, fixed thresholds, candidate family and inferential rules for a reproduction. Timing variation across hardware and software environments is expected and must be documented. See [research results](RESEARCH_RESULTS.md) for the recorded aggregate outcomes and limitations.
