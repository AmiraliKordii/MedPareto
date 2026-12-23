import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from medpareto import onnx_bench as bench
from medpareto.medical_reference import sha256_file


def test_block_summary_pools_samples_and_resamples_complete_blocks():
    latencies = np.repeat(np.arange(1., 11.)[:, None], 100, axis=1)
    indices = np.array([np.zeros(10, dtype=int), np.full(10, 9, dtype=int)])
    summary, resamples = bench.summarize_latency(latencies, indices)
    assert summary["median_latency_ms"] == 5.5
    assert summary["p95_latency_ms"] == 10.
    assert summary["blocks"][0]["p95_latency_ms"] == 1.
    assert summary["blocks"][-1]["block_id"] == 10
    assert resamples.tolist() == [[1., 10.], [1., 10.]]
    assert summary["p95_block_resampling_95_interval_ms"] == pytest.approx([1.225, 9.775])
    with pytest.raises(ValueError):
        bench.summarize_latency(latencies[:-1], indices)


def test_mock_benchmark_fixed_order_and_raw_rows(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    artifacts = {}
    for model_id in bench.MODEL_IDS:
        path = models_dir / f"{model_id}.onnx"
        path.write_bytes(model_id.encode())
        artifacts[model_id] = {"filename": path.name, "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "protocol_version": "2.1", "seed": bench.SEED, "batch_size": 1,
        "input_name": "image", "output_name": "probability", "intra_op_threads": 4,
        "inter_op_threads": 1, "execution_mode": "sequential", "graph_optimization": "all",
        "idle_thread_spinning": False, "benchmark_blocks": 10, "benchmark_runs_per_block": 100,
        "benchmark_warmups": 30, "benchmark_subset": "monitor", "benchmark_block_bootstrap_resamples": 5,
    }), encoding="utf-8")
    (models_dir / "model_manifest.json").write_text(json.dumps({"artifacts": artifacts, "protocol_version": "2.1", "plan_sha256": sha256_file(config)}), encoding="utf-8")
    prepared = np.broadcast_to(np.arange(100, dtype=np.float32)[:, None, None, None], (100, 1, 128, 128)).copy()
    units = [f"dev_{i}" for i in range(100)]
    monkeypatch.setattr(bench, "benchmark_inputs", lambda *_: (prepared, units, {}))
    monkeypatch.setattr(bench, "environment_metadata", lambda: {})
    monkeypatch.setattr(bench, "N_RESAMPLES", 5)
    monkeypatch.setattr(bench, "artifact_files", lambda path: {path.name: {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}})
    calls = []

    class FakeSession:
        def __init__(self, path):
            self.name = path.stem

        def get_inputs(self):
            return [SimpleNamespace(name="image", shape=[1, 1, 128, 128], type="tensor(float)")]

        def get_outputs(self):
            return [SimpleNamespace(name="probability")]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _, feed):
            calls.append((self.name, int(feed["image"][0, 0, 0, 0])))

    monkeypatch.setattr(bench, "make_cpu_session", FakeSession)
    ticks = iter(range(0, 20_000_000_000, 1_000_000))
    monkeypatch.setattr(bench.time, "perf_counter_ns", lambda: next(ticks))
    output = tmp_path / "results"
    result = bench.run_cpu_benchmark(models_dir, output, None, None, None, config)
    expected_order = [model_id for order in result["block_model_orders"] for model_id in order]
    expected_calls = [(model_id, i) for model_id in expected_order for i in (*range(30), *range(100))]
    assert calls == expected_calls
    assert all(profile["p95_latency_ms"] == 1 for profile in result["profiles"].values())
    with (output / "timed_inferences.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 4000
    assert rows[0]["unit_id"] == "dev_0"
    assert rows[99]["unit_id"] == "dev_99"
    assert result["timed_inferences_sha256"] == sha256_file(output / "timed_inferences.csv")
    assert json.loads((output / "benchmark.json").read_text(encoding="utf-8"))["profiles"] == result["profiles"]


def test_external_weight_sizes_and_directory_validation(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import helper, numpy_helper
    path = tmp_path / "model.onnx"
    initializer = numpy_helper.from_array(np.ones(1024, dtype=np.float32), name="weight")
    graph = helper.make_graph([], "external_graph", [], [], [initializer])
    model = helper.make_model(graph)
    onnx.save_model(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                    location="weights.bin", size_threshold=0)
    files = bench.artifact_files(path)
    assert set(files) == {"model.onnx", "weights.bin"}
    assert files["weights.bin"]["size_bytes"] == 4096
    assert files["model.onnx"]["sha256"] == sha256_file(path)
    loaded = onnx.load_model(str(path), load_external_data=False)
    next(entry for entry in loaded.graph.initializer[0].external_data if entry.key == "location").value = "../outside.bin"
    onnx.save_model(loaded, str(path))
    with pytest.raises(ValueError, match="inside the model directory"):
        bench.artifact_files(path)
