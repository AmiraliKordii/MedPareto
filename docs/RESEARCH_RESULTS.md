# Research results

This report summarizes the completed, prospectively recorded V0.1.0 research program using Methodology V2.1 (18 December 2026). Statistical calculations, frozen provenance and stored outputs were checked at the scientific validation gates. The public repository contains aggregate findings. Full private run evidence is maintained separately.

## Gate 1 — simulation (20 December 2026)

The six-scenario core panel used 10,000 independent replicates per scenario (60,000 total), including boundary, all-valid, weak-reference and high-performance regimes. The largest observed primary-method false acceptance familywise error rate was 0.02% (pointwise exact 95% Monte Carlo interval 0.00242–0.07223%). The maximum observed false rejection FWER was 0.66%. The prespecified audit-and-halt criterion was not triggered.

Conservative inference produced substantial abstention near boundaries (93.18%, 99.98% and 98.48% in the three boundary scenarios). In the all-valid and high-performance scenarios, valid selection including certified fallback occurred in 89.98% and 100% of replicates. The point-estimate, Hoeffding and bootstrap comparisons were scenario-specific, with synthetic costs. The Tango comparator was deferred pending directional non-inferiority validation. Gate 1 authorized preparation of the medical proof of concept.

## WP4 — medical development

The PneumoniaMNIST128 archive was checksum-verified and audited for exact and perceptual similarity. The prospective non-test partition removed 26 redundant exact records, grouped potential perceptual matches together and reserved 2,250 images for selection (750 normal, 1,500 pneumonia). Remaining non-test data supported fitting, monitor-based checkpoint choice and threshold selection. A randomly initialized ResNet-18 reference was trained on CPU. Its frozen probability threshold was 0.8463851809501648. Patient identities were unavailable, limiting inference to an exploratory image-level working independence assumption.

## WP5 — selection and computational benchmark

Three static INT8 quantization configurations and the FP32 reference were frozen. All four models were evaluated once on the same selection cohort. Size uses decimal MB; P95 is pooled single-image CPU inference latency.

| Model | Selection sensitivity | Selection specificity | Statistical state | Size (MB) | P95 (ms) | P95 worsening | Benefit-stable blocks |
|---|---:|---:|---|---:|---:|---:|---:|
| FP32 | 95.87% | 96.67% | Accepted | 44.68 | 20.68 | — | — |
| INT8-A | 95.67% | 96.80% | Accepted | 11.23 | 30.87 | 49.23% | 1/10 |
| INT8-B | 95.40% | 96.67% | Accepted | 11.30 | 33.77 | 63.25% | 1/10 |
| INT8-C | 95.80% | 96.80% | Accepted | 13.24 | 25.03 | 21.02% | 2/10 |

The measurements used an Intel Core i7-12650H, ONNX Runtime 1.32.0 CPUExecutionProvider, four intra-op threads and one inter-op thread. The three candidates were statistically accepted, and A and C formed the feasible Pareto front. All failed the frozen practical-benefit criterion despite size reductions of more than 70%. The decision engine recommended **Reference fallback**. Development-only profiling identified repeated constant-weight dequantization and incomplete INT8 fusion, with nine of twenty convolution operators quantized in A/B and four in C. The original model family and benchmark remained frozen.

## Locked test and Gate 2 (23 December 2026)

The official locked test evaluated the frozen FP32 fallback once on 624 images for descriptive performance.

| Metric | Official test |
|---|---:|
| Sensitivity | 97.44% |
| Specificity | 76.50% |
| Accuracy | 89.58% |
| AUROC | 0.950438 |

Specificity declined by approximately 20.17 percentage points from selection and fell 3.50 points below the 80% experimental floor. Three redundant within-test images were excluded in the prespecified supplementary sensitivity analysis, which produced the same specificity, with a marginal one-sided 95% upper bound of approximately 81.00%. Exact matches across test and non-test pools were absent, but 42 potential perceptual cross-pairs and unverified patient independence remain important limitations. Full-cohort inferential bounds were withheld due to repeated images. No new statistical decision, threshold adjustment or reselection was made.

Gate 2 authorized research software packaging under V2.1 §11. The frozen selection and test-plan provenance checks matched 40/40 and 45/45 hashes, respectively, and independent calculations reproduced stored metrics and decisions. The pre-WP6 full statistical regression suite passed 478 tests with one optional ONNX skip. Real ONNX verification was performed separately in the medical environment.

Clinical deployment, external validation, ethics approval or waiver, and patient-level generalizability have not been established. The latency outcome is specific to the measured models, hardware and backend. Both negative findings are retained as part of the proof of concept.
