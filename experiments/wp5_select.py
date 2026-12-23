"""One locked medical selection under V2.1 §§2.2, 5 and 8.2."""

import argparse
from dataclasses import asdict
from datetime import date, datetime, timezone
import json
from pathlib import Path

import numpy as np

from medpareto.medical_reference import normalize_images, sha256_file


def read_lock(path, approved_hash):
    if sha256_file(path) != approved_hash:
        raise ValueError("Selection lock differs from the investigator-approved hash.")
    lock = json.loads(path.read_text(encoding="utf-8"))
    for filename, digest in lock["files"].items():
        if sha256_file(Path(filename)) != digest:
            raise ValueError(f"Frozen selection input changed: {filename}")
    return lock


def verify_output_path(lock, output):
    if output.resolve() != Path(lock["selection_output_dir"]).resolve():
        raise ValueError("Selection output must match the one-time directory in the approved lock.")


def predict(lock, approved_hash, output, approval_date):
    from medpareto.medical_data import load_official_non_test
    from medpareto.onnx_bench import make_cpu_session

    verify_output_path(lock, output)
    date.fromisoformat(approval_date)
    output.mkdir(parents=True, exist_ok=False)
    record = {"status": "started", "approval_sha256": approved_hash, "investigator_approval_date": approval_date, "started_utc": datetime.now(timezone.utc).isoformat()}
    (output / "selection_run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    partition = json.loads(Path(lock["partition_manifest"]).read_text(encoding="utf-8"))
    model_info = json.loads(Path(lock["model_manifest"]).read_text(encoding="utf-8"))
    reference = json.loads(Path(lock["reference_run"]).read_text(encoding="utf-8"))
    source = load_official_non_test(lock["dataset"])
    ids = partition["subsets"]["selection"]["unit_ids"]
    records = [unit.split(":") for unit in ids]
    images = np.stack([source[split][0][int(index)] for split, index in records])
    labels = [int(source[split][1][int(index)]) for split, index in records]
    if {str(y): labels.count(y) for y in (0, 1)} != partition["subsets"]["selection"]["class_counts"]:
        raise ValueError("Selection class counts do not match partition.")
    norm = reference["fit_preprocessing"]
    inputs = normalize_images(images, norm["mean"], norm["std"])
    scores = {}
    for model_id, artifact in model_info["artifacts"].items():
        session = make_cpu_session(Path(lock["model_manifest"]).parent / artifact["filename"])
        values = np.array([session.run(["probability"], {"image": image[None]})[0].item() for image in inputs])
        if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
            raise ValueError("Invalid selection probabilities.")
        scores[model_id] = values.tolist()
        print(f"Frozen selection predictions completed for {model_id}", flush=True)
    path = output / "selection_predictions.json"
    path.write_text(json.dumps({"lock_sha256": approved_hash, "unit_ids": ids, "labels": labels, "scores": scores}, allow_nan=False), encoding="utf-8")
    record.update(status="predictions_completed", predictions_sha256=sha256_file(path))
    (output / "selection_run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def decide(lock, approved_hash, output):
    from medpareto.config import ProtocolConfig
    from medpareto.validation import PredictionSet, validate_predictions
    from medpareto.evidence import assemble_evidence
    from medpareto.decision import make_decisions
    from medpareto.benefit import BenchmarkProfile, BlockLatency
    from medpareto.pareto import ModelCost
    from medpareto.recommendation import recommend_model

    record_path = output / "selection_run.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    path = output / "selection_predictions.json"
    if record["status"] != "predictions_completed" or record["approval_sha256"] != approved_hash or record["predictions_sha256"] != sha256_file(path):
        raise ValueError("Selection prediction provenance mismatch or selection already decided.")
    config = ProtocolConfig(**lock["protocol_config"])
    prediction = json.loads(path.read_text(encoding="utf-8"))
    partition = json.loads(Path(lock["partition_manifest"]).read_text(encoding="utf-8"))
    ids = prediction["unit_ids"]
    if prediction["lock_sha256"] != approved_hash or ids != partition["subsets"]["selection"]["unit_ids"] or set(prediction["scores"]) != {"reference", "A", "B", "C"}:
        raise ValueError("Selection model or unit family mismatch.")
    threshold = lock["threshold"]
    predictions = {name: PredictionSet(ids, np.asarray(values) >= threshold) for name, values in prediction["scores"].items()}
    aligned = validate_predictions(ids, prediction["labels"], predictions.pop("reference"), predictions, config)
    evidence = assemble_evidence(aligned, config)
    decisions = make_decisions(evidence, config)
    benchmark = json.loads(Path(lock["benchmark_report"]).read_text(encoding="utf-8"))
    profiles = {name: BenchmarkProfile(ModelCost(name, value["size_bytes"], value["p95_latency_ms"]), tuple(BlockLatency(block["block_id"], block["p95_latency_ms"]) for block in value["blocks"])) for name, value in benchmark["profiles"].items()}
    recommendation = recommend_model(decisions, profiles, config)
    result = {
        "approved_lock_sha256": approved_hash, "config_fingerprint": config.fingerprint(),
        "analysis_designation": "image-level exploratory under working independence", "n_units": aligned.n_units,
        "models": {name: {"decision": asdict(decisions.decisions[name]), "endpoints": {endpoint: {**asdict(value), "reverse_holm": asdict(evidence.violation[name, endpoint])} for endpoint, value in model.endpoints.items()}} for name, model in evidence.models.items()},
        "recommendation": {"status": recommendation.status.value, "reason": recommendation.reason.value, "selected_model": recommendation.selected_model, "pareto": asdict(recommendation.pareto), "benefits": {name: {**asdict(value), "eligible": value.eligible} for name, value in recommendation.benefits.items()}, "benefit_eligible_models": recommendation.benefit_eligible_models, "latency_shortlist": recommendation.latency_shortlist},
        "test_arrays_decoded": False,
    }
    result_path = output / "selection_result.json"
    result_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    record.update(status="completed", result_sha256=sha256_file(result_path), finished_utc=datetime.now(timezone.utc).isoformat())
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(result["recommendation"]["status"], result["recommendation"]["selected_model"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "decide"))
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--approved-sha256", required=True)
    parser.add_argument("--approval-date", help="Investigator approval date (YYYY-MM-DD), required for prediction.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lock = read_lock(args.lock, args.approved_sha256)
    verify_output_path(lock, args.output)
    if args.stage == "predict":
        if not args.approval_date:
            parser.error("--approval-date is required for the one-time prediction run.")
        predict(lock, args.approved_sha256, args.output, args.approval_date)
    else:
        decide(lock, args.approved_sha256, args.output)


if __name__ == "__main__":
    main()
