import json

import pytest

from experiments.wp5_select import decide, read_lock, verify_output_path
from medpareto.config import ProtocolConfig
from medpareto.medical_reference import sha256_file


def test_locked_selection_decision_on_software_fixture(tmp_path):
    n = 500
    labels = [1] * n + [0] * n
    ids = [f"fixture:{i}" for i in range(2 * n)]
    manifest = tmp_path / "partition.json"
    manifest.write_text(json.dumps({"subsets": {"selection": {"unit_ids": ids}}}))
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text(json.dumps({"profiles": {name: {"size_bytes": size, "p95_latency_ms": latency, "blocks": [{"block_id": i, "p95_latency_ms": latency} for i in range(1, 11)]} for name, size, latency in [("reference", 100, 10), ("A", 25, 5), ("B", 40, 6), ("C", 80, 8)]}}))
    lock = {"protocol_config": ProtocolConfig().to_dict(), "threshold": .5, "partition_manifest": str(manifest), "benchmark_report": str(benchmark), "files": {str(manifest): sha256_file(manifest), str(benchmark): sha256_file(benchmark)}}
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(lock))
    digest = sha256_file(lock_path)
    assert read_lock(lock_path, digest) == lock
    scores = [float(y) for y in labels]
    path = tmp_path / "selection_predictions.json"
    path.write_text(json.dumps({"lock_sha256": digest, "unit_ids": ids, "labels": labels, "scores": {name: scores for name in ("reference", "A", "B", "C")}}))
    (tmp_path / "selection_run.json").write_text(json.dumps({"status": "predictions_completed", "approval_sha256": digest, "predictions_sha256": sha256_file(path)}))
    decide(lock, digest, tmp_path)
    result = json.loads((tmp_path / "selection_result.json").read_text())
    assert result["recommendation"]["selected_model"] == "A"
    assert len(result["models"]) == 4
    assert all(value["decision"]["status"] == "Accepted" for value in result["models"].values())


def test_frozen_selection_rejects_alternate_output(tmp_path):
    lock = {"selection_output_dir": str(tmp_path / "approved")}
    verify_output_path(lock, tmp_path / "approved")
    with pytest.raises(ValueError, match="one-time directory"):
        verify_output_path(lock, tmp_path / "different")
