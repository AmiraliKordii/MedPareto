"""Run the locked V2.1 WP3 panel and export reproducible simulation results."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
import scipy
import statsmodels

from medpareto.monte_carlo import run_scenario
from medpareto.scenarios import load_manifest, manifest_fingerprint


def write_scenario(output: Path, summary: dict, rows: dict) -> None:
    scenario_id = summary["scenario_id"]
    (output / f"{scenario_id}.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    with (output / f"{scenario_id}_replicates.csv").open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=[
            "replicate", "method", "accepted", "rejected", "selected", "rates",
            "size_regret_bytes", "p95_regret_ms",
        ])
        writer.writeheader()
        for method, records in rows.items():
            for replicate, row in enumerate(records):
                writer.writerow({
                    **row, "replicate": replicate, "method": method,
                    "accepted": json.dumps(row["accepted"]), "rejected": json.dumps(row["rejected"]),
                    "rates": json.dumps(row["rates"], sort_keys=True),
                })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/wp3_scenarios.json"))
    parser.add_argument("--approved-manifest-sha256", required=True, help="Fingerprint of the investigator-approved prospective specification.")
    parser.add_argument("--output", type=Path, required=True, help="New output directory for this study run.")
    args = parser.parse_args()
    fingerprint = manifest_fingerprint(args.manifest)
    if fingerprint != args.approved_manifest_sha256:
        parser.error("The manifest fingerprint differs from the approved specification.")
    scenarios = load_manifest(args.manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.manifest, args.output / "manifest.json")
    root = Path(__file__).resolve().parents[1]
    code_files = [*sorted((root / "src" / "medpareto").glob("*.py")), Path(__file__).resolve()]
    run_record = {
        "approved_manifest_sha256": fingerprint,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "scipy": scipy.__version__, "statsmodels": statsmodels.__version__,
        },
        "code_sha256": {
            path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in code_files
        },
        "planned_scenarios": [scenario.scenario_id for scenario in scenarios],
        "completed_scenarios": [], "gate_1_audit_trigger": None,
        "status": "running",
    }
    run_path = args.output / "run.json"

    def save_record():
        run_path.write_text(json.dumps(run_record, indent=2), encoding="utf-8")

    save_record()
    for scenario in scenarios:
        print(f"Running {scenario.scenario_id}: {scenario.config.n_replicates} replicates", flush=True)
        summary, rows = run_scenario(scenario)
        summary["manifest_sha256"] = fingerprint
        write_scenario(args.output, summary, rows)
        run_record["completed_scenarios"].append(scenario.scenario_id)
        trigger = summary["methods"]["primary"]["false_acceptance_lower_ci_exceeds_alpha"]
        if trigger:
            run_record["gate_1_audit_trigger"] = scenario.scenario_id
            run_record["status"] = "halted_for_audit"
            break
        save_record()
        print(f"Completed {scenario.scenario_id}", flush=True)
    if run_record["status"] == "running":
        run_record["status"] = "completed"
    run_record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save_record()


if __name__ == "__main__":
    main()
