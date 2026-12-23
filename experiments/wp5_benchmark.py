"""Run the frozen WP5 computational benchmark on CPU against development inputs."""

import argparse
from pathlib import Path

from medpareto.onnx_bench import run_cpu_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--development-package", type=Path, default=Path("data/wp4_partition_v1/development_only.npz"))
    parser.add_argument("--partition-manifest", type=Path, default=Path("data/wp4_partition_v1/partition_manifest.json"))
    parser.add_argument("--reference-run", type=Path, default=Path("results/wp4_reference_v1/reference_run.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/wp5_onnx.json"))
    args = parser.parse_args()
    result = run_cpu_benchmark(args.models_dir, args.output_dir, args.development_package,
                               args.partition_manifest, args.reference_run, args.config)
    for model_id, profile in result["profiles"].items():
        print(f"{model_id}: {profile['size_bytes']} bytes, median={profile['median_latency_ms']:.3f} ms, "
              f"P95={profile['p95_latency_ms']:.3f} ms, P95 speedup={profile['p95_speedup']:.3f}x")


if __name__ == "__main__":
    main()
