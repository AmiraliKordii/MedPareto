"""Checkpoint independent WP3 replicate ranges without changing locked inference."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path

import numpy as np

from medpareto.monte_carlo import (
    _oracle_report,
    _replicate_metrics,
    comparative_decisions,
    summarize_replicates,
)
from medpareto.recommendation import recommend_model
from medpareto.scenarios import Scenario, load_manifest, manifest_fingerprint
from medpareto.synthetic import generate_predictions
from experiments.wp3_monte_carlo import write_scenario


def run_replicate_range(scenario: Scenario, start: int, stop: int) -> dict[str, list[dict]]:
    """Use exactly the SeedSequence children of the original sequential runner."""
    config = scenario.config
    if not 0 <= start < stop <= config.n_replicates:
        raise ValueError("Invalid replicate range.")
    oracle = recommend_model(_oracle_report(scenario), scenario.profiles, config).selected_model
    cache = {}
    rows = {}
    for index in range(start, stop):
        seed = np.random.SeedSequence(config.master_seed, spawn_key=(scenario.stream_key, index))
        data_seed, bootstrap_seed = seed.spawn(2)
        data = generate_predictions(
            scenario.positive, scenario.negative, config, np.random.default_rng(data_seed),
            shared_fraction=scenario.shared_fraction,
        )
        reports = comparative_decisions(
            data, config, np.random.default_rng(bootstrap_seed),
            scenario.bootstrap_resamples, scenario.bootstrap_sensitivity_resamples,
        )
        for method, report in reports.items():
            key = (report.accepted_candidates, report.reference_accepted, report.has_conflict)
            if key not in cache:
                cache[key] = recommend_model(report, scenario.profiles, config).selected_model
            rows.setdefault(method, []).append(_replicate_metrics(report, cache[key], oracle, scenario))
    return rows


def write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)


def _worker(manifest: str, scenario_id: str, start: int, stop: int, destination: str) -> tuple[int, int]:
    scenario = next(s for s in load_manifest(manifest) if s.scenario_id == scenario_id)
    # statsmodels performs a full GC for each Holm call. Freeze the existing
    # long-lived objects for this range so GC still collects new objects but
    # does not repeatedly scan the imported scientific libraries.
    gc.collect()
    gc.freeze()
    try:
        rows = run_replicate_range(scenario, start, stop)
    finally:
        gc.unfreeze()
    write_json_atomic(Path(destination), {"start": start, "stop": stop, "rows": rows})
    return start, stop


def verify_original_code(run: dict, root: Path) -> None:
    for name, expected in run["code_sha256"].items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Locked study source changed: {name}")


def run_parallel_scenario(scenario: Scenario, manifest: Path, output: Path, workers: int, chunk_size: int) -> dict:
    directory = output / "checkpoints" / scenario.scenario_id
    directory.mkdir(parents=True, exist_ok=True)
    n = scenario.config.n_replicates
    ranges = [(start, min(start + chunk_size, n)) for start in range(0, n, chunk_size)]
    paths = {(start, stop): directory / f"{start:05d}_{stop:05d}.json" for start, stop in ranges}
    pending = [(start, stop, path) for (start, stop), path in paths.items() if not path.exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker, str(manifest), scenario.scenario_id, start, stop, str(path)) for start, stop, path in pending]
        completed = len(ranges) - len(pending)
        for future in as_completed(futures):
            future.result()
            completed += 1
            print(f"{scenario.scenario_id}: {completed}/{len(ranges)} replicate ranges completed", flush=True)
    rows = {}
    for (start, stop), path in paths.items():
        shard = json.loads(path.read_text(encoding="utf-8"))
        if (shard["start"], shard["stop"]) != (start, stop):
            raise RuntimeError(f"Checkpoint range mismatch: {path.name}")
        for method, records in shard["rows"].items():
            if len(records) != stop - start:
                raise RuntimeError(f"Checkpoint replicate count mismatch: {path.name}")
            rows.setdefault(method, []).extend(records)
    if any(len(records) != n for records in rows.values()):
        raise RuntimeError("Incomplete scenario after checkpoint merge.")
    summary = summarize_replicates(rows, scenario.config.alpha_accept)
    oracle = recommend_model(_oracle_report(scenario), scenario.profiles, scenario.config).selected_model
    summary.update({
        "scenario_id": scenario.scenario_id, "replicates": n,
        "config_fingerprint": scenario.config.fingerprint(), "oracle_selected": oracle,
        "software_verification_only": False, "manifest_sha256": manifest_fingerprint(manifest),
    })
    write_scenario(output, summary, rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--scenarios", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--staging-name", default="parallel_staging")
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_size < 1:
        parser.error("Workers and chunk size must be positive.")
    if not args.staging_name.isidentifier():
        parser.error("Staging name must be a single identifier.")
    study = args.study.resolve()
    manifest = study / "manifest.json"
    run = json.loads((study / "run.json").read_text(encoding="utf-8"))
    if manifest_fingerprint(manifest) != run["approved_manifest_sha256"]:
        raise RuntimeError("Study manifest fingerprint mismatch.")
    verify_original_code(run, Path(__file__).resolve().parents[1])
    scenarios = {s.scenario_id: s for s in load_manifest(manifest)}
    if len(set(args.scenarios)) != len(args.scenarios) or not set(args.scenarios) <= scenarios.keys():
        parser.error("Scenario IDs must be unique and in the locked manifest.")
    output = study / args.staging_name
    output.mkdir(exist_ok=True)
    record_path = output / "parallel_run.json"
    identity = {
        "approved_manifest_sha256": run["approved_manifest_sha256"],
        "parallel_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "chunk_size": args.chunk_size,
        "planned_scenarios": args.scenarios,
    }
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if any(record[key] != value for key, value in identity.items()):
            raise RuntimeError("Parallel checkpoint provenance mismatch.")
    else:
        record = {**identity, "started_utc": datetime.now(timezone.utc).isoformat(), "completed_scenarios": [], "status": "running"}
    write_json_atomic(record_path, record)
    for scenario_id in args.scenarios:
        if scenario_id in record["completed_scenarios"]:
            continue
        summary = run_parallel_scenario(scenarios[scenario_id], manifest, output, args.workers, args.chunk_size)
        record["completed_scenarios"].append(scenario_id)
        write_json_atomic(record_path, record)
        print(f"Completed staged {scenario_id}", flush=True)
        if summary["methods"]["primary"]["false_acceptance_lower_ci_exceeds_alpha"]:
            record["status"] = "halted_for_audit"
            record["gate_1_audit_trigger"] = scenario_id
            break
    if record["status"] == "running":
        record["status"] = "completed"
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json_atomic(record_path, record)


if __name__ == "__main__":
    main()
