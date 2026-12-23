"""One prospective locked-test evaluation of the certified FP32 fallback (V2.1 §9)."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from collections import defaultdict

import numpy as np

from medpareto.medical_reference import binary_auc, normalize_images, sha256_file
from medpareto.validation import validate_binary_array


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def verify_plan(path, digest, output):
    if sha256_file(path) != digest:
        raise ValueError("Locked-test plan hash mismatch.")
    plan = json.loads(path.read_text(encoding="utf-8"))
    if Path(plan["output_dir"]).resolve() != output.resolve():
        raise ValueError("Use the one-time output directory in the plan.")
    if any(sha256_file(Path(filename)) != expected for filename, expected in plan["files"].items()):
        raise ValueError("Frozen test provenance mismatch.")
    result = json.loads(Path(plan["selection_result"]).read_text(encoding="utf-8"))
    if result["recommendation"]["status"] != "Reference fallback" or result["recommendation"]["selected_model"] != "reference":
        raise ValueError("Plan requires the previously recorded FP32 fallback.")
    return plan


def load_test(path):
    from medpareto.medical_data import SPLIT_SIZES, IMAGE_SIZE
    with np.load(path, allow_pickle=False) as archive:
        images = archive["test_images"]
        labels = validate_binary_array(archive["test_labels"].reshape(-1), "test labels")
    if images.dtype != np.uint8 or images.shape != (SPLIT_SIZES["test"], IMAGE_SIZE, IMAGE_SIZE) or len(labels) != len(images) or np.unique(labels).size != 2:
        raise ValueError("Invalid official test arrays.")
    return images, labels


def duplicate_audit(non_test, images, labels):
    from medpareto.medical_data import _perceptual_hashes, NEAR_DUPLICATE_DISTANCE
    source = defaultdict(list)
    source_ids, source_labels, source_hashes, source_phashes = [], [], [], []
    for split, (data, y) in non_test.items():
        source_phashes.append(_perceptual_hashes(data))
        for i, image in enumerate(data):
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            unit = f"{split}:{i:04d}"
            source[digest].append((unit, int(y[i])))
            source_ids.append(unit); source_labels.append(int(y[i])); source_hashes.append(digest)
    phashes = np.concatenate(source_phashes)
    test_phashes = _perceptual_hashes(images)
    test_hashes = [hashlib.sha256(image.tobytes()).hexdigest() for image in images]
    test_groups = defaultdict(list)
    for i, digest in enumerate(test_hashes):
        test_groups[digest].append(i)
    exact_cross, exact_within, near_cross, near_within = [], [], [], []
    excluded = {}
    for digest, indices in test_groups.items():
        matching = source.get(digest, [])
        if matching:
            for i in indices:
                excluded[i] = "exact_match_non_test"
                for unit, y in matching:
                    exact_cross.append({"test_index": i, "source_unit_id": unit, "label_conflict": int(labels[i]) != y})
        if len(indices) > 1:
            conflict = len({int(labels[i]) for i in indices}) > 1
            exact_within.append({"test_indices": indices, "label_conflict": conflict})
            for i in indices if conflict else indices[1:]:
                excluded.setdefault(i, "within_test_conflicting_exact_labels" if conflict else "within_test_exact_duplicate")
    source_hashes = np.asarray(source_hashes)
    test_hash_array = np.asarray(test_hashes)
    for i, phash in enumerate(test_phashes):
        matches = np.flatnonzero((np.bitwise_count(phashes ^ phash) <= NEAR_DUPLICATE_DISTANCE) & (source_hashes != test_hashes[i]))
        for j in matches:
            near_cross.append({"test_index": i, "source_unit_id": source_ids[j], "label_conflict": int(labels[i]) != source_labels[j]})
        matches = np.flatnonzero((np.bitwise_count(test_phashes[i+1:] ^ phash) <= NEAR_DUPLICATE_DISTANCE) & (test_hash_array[i+1:] != test_hashes[i]))
        for offset in matches:
            j = i + int(offset) + 1
            near_within.append({"test_indices": [i, j], "label_conflict": int(labels[i]) != int(labels[j])})
    return {"cross_exact_pairs": exact_cross, "within_exact_groups": exact_within, "cross_potential_phash_pairs": near_cross, "within_potential_phash_pairs": near_within, "integrity_sensitivity_exclusions": [{"test_index": i, "reason": reason} for i, reason in sorted(excluded.items())], "near_duplicate_flags_are_heuristic": True}


def audit(plan, digest, output):
    from medpareto.medical_data import load_official_non_test, _split_summary
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "test_run.json", {"status": "audit_started", "plan_sha256": digest, "started_utc": datetime.now(timezone.utc).isoformat()})
    non_test = load_official_non_test(plan["dataset"])
    images, labels = load_test(plan["dataset"])
    report = {"test_split": _split_summary(images, labels), "duplicate_audit": duplicate_audit(non_test, images, labels), "patient_independence_verified": False}
    write_json(output / "test_data_audit.json", report)
    record = json.loads((output / "test_run.json").read_text())
    record.update(status="audit_completed", audit_sha256=sha256_file(output / "test_data_audit.json"))
    write_json(output / "test_run.json", record)
    print("Audit completed; official class counts", report["test_split"]["class_counts"])


def predict(plan, digest, output):
    from medpareto.medical_data import _split_summary
    from medpareto.onnx_bench import make_cpu_session
    record_path = output / "test_run.json"
    record = json.loads(record_path.read_text())
    audit_path = output / "test_data_audit.json"
    if record["status"] != "audit_completed" or record["plan_sha256"] != digest or sha256_file(audit_path) != record["audit_sha256"]:
        raise ValueError("Locked test has already been opened for prediction or audit provenance is invalid.")
    images, labels = load_test(plan["dataset"])
    if _split_summary(images, labels) != json.loads(audit_path.read_text())["test_split"]:
        raise ValueError("Test split changed after audit.")
    record["status"] = "prediction_started"
    write_json(record_path, record)
    reference = json.loads(Path(plan["reference_run"]).read_text())
    norm = reference["fit_preprocessing"]
    inputs = normalize_images(images, norm["mean"], norm["std"])
    session = make_cpu_session(Path(plan["selected_model_file"]))
    scores = np.array([session.run(["probability"], {"image": image[None]})[0].item() for image in inputs])
    if not np.all(np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Invalid test probabilities.")
    path = output / "test_predictions.json"
    write_json(path, {"plan_sha256": digest, "unit_ids": [f"test:{i:04d}" for i in range(len(images))], "labels": labels.tolist(), "probabilities": scores.tolist()})
    record.update(status="predictions_completed", predictions_sha256=sha256_file(path))
    write_json(record_path, record)
    print("Frozen reference predicted", len(scores), "official test records.")


def descriptive_metrics(labels, scores, threshold, *, include_bounds=True):
    from medpareto.stats import clopper_pearson_lower, clopper_pearson_upper
    pred = scores >= threshold
    tp = int(np.count_nonzero(pred & (labels == 1))); fn = int(np.count_nonzero(~pred & (labels == 1)))
    tn = int(np.count_nonzero(~pred & (labels == 0))); fp = int(np.count_nonzero(pred & (labels == 0)))
    positive = tp + fn; negative = tn + fp
    if not positive or not negative:
        return {"n": len(labels), "status": "insufficient_class_counts", "confusion": {"tp": tp, "fn": fn, "tn": tn, "fp": fp}}
    result = {"n": len(labels), "status": "descriptive", "confusion": {"tp": tp, "fn": fn, "tn": tn, "fp": fp}, "sensitivity": tp / positive, "specificity": tn / negative, "accuracy": (tp + tn) / len(labels), "auroc": binary_auc(labels, scores), "false_negative_rate": fn / positive}
    if include_bounds:
        result.update(sensitivity_one_sided_95_lower=clopper_pearson_lower(tp, positive, .05), sensitivity_one_sided_95_upper=clopper_pearson_upper(tp, positive, .05), specificity_one_sided_95_lower=clopper_pearson_lower(tn, negative, .05), specificity_one_sided_95_upper=clopper_pearson_upper(tn, negative, .05))
    return result


def report(plan, digest, output):
    record_path = output / "test_run.json"; record = json.loads(record_path.read_text())
    prediction_path = output / "test_predictions.json"; audit_path = output / "test_data_audit.json"
    if record["status"] != "predictions_completed" or record["plan_sha256"] != digest or sha256_file(prediction_path) != record["predictions_sha256"] or sha256_file(audit_path) != record["audit_sha256"]:
        raise ValueError("Test prediction or audit provenance mismatch.")
    raw = json.loads(prediction_path.read_text()); audit = json.loads(audit_path.read_text())
    labels = np.asarray(raw["labels"]); scores = np.asarray(raw["probabilities"])
    if raw["plan_sha256"] != digest or raw["unit_ids"] != [f"test:{i:04d}" for i in range(len(labels))] or len(scores) != len(labels):
        raise ValueError("Test predictions not aligned.")
    excluded = audit["duplicate_audit"]["integrity_sensitivity_exclusions"]
    mask = np.ones(len(labels), dtype=bool)
    mask[[item["test_index"] for item in excluded]] = False
    result = {"plan_sha256": digest, "selected_model": "reference", "analysis_designation": "image-level exploratory under working independence", "threshold": plan["threshold"], "official_full_descriptive": descriptive_metrics(labels, scores, plan["threshold"], include_bounds=not excluded), "exact_duplicate_integrity_sensitivity": descriptive_metrics(labels[mask], scores[mask], plan["threshold"]), "excluded_exact_duplicate_records": len(excluded), "statistical_replication_claimed": False, "reselection_performed": False}
    path = output / "test_result.json"; write_json(path, result)
    record.update(status="completed", result_sha256=sha256_file(path), finished_utc=datetime.now(timezone.utc).isoformat());write_json(record_path, record)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "predict", "report"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--approved-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = verify_plan(args.plan, args.approved_sha256, args.output)
    {"audit": audit, "predict": predict, "report": report}[args.stage](plan, args.approved_sha256, args.output)


if __name__ == "__main__":
    main()
