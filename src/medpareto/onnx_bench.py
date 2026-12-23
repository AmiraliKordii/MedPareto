"""CPU-only ONNX benchmarking under Methodology V2.1 §8.1."""

import csv
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .medical_reference import load_development_package, normalize_images, sha256_file


SEED = 20261218
MODEL_IDS = ("reference", "A", "B", "C")
N_BLOCKS = 10
N_TIMED = 100
N_WARMUP = 30
INTRA_THREADS = 4
INTER_THREADS = 1
N_RESAMPLES = 10_000


def make_cpu_session(path: Path, optimized_model_path: Path | None = None):
    """Use identical inference settings for FP32 and each INT8 candidate."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = INTRA_THREADS
    options.inter_op_num_threads = INTER_THREADS
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    if optimized_model_path is not None:
        options.optimized_model_filepath = str(optimized_model_path)
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def _external_locations(message, tensor_type, external_value):
    """Walk tensor messages, including tensors inside nested graphs and attributes."""
    if isinstance(message, tensor_type):
        if message.data_location == external_value:
            locations = [entry.value for entry in message.external_data if entry.key == "location"]
            if len(locations) != 1 or not locations[0]:
                raise ValueError("An external ONNX tensor must specify one file location.")
            yield locations[0]
        return
    for descriptor, value in message.ListFields():
        if descriptor.message_type is not None:
            if descriptor.is_repeated:
                for child in value:
                    yield from _external_locations(child, tensor_type, external_value)
            else:
                yield from _external_locations(value, tensor_type, external_value)


def artifact_files(model_path: Path) -> dict:
    """Measure the actual model and each distinct required external tensor file."""
    import onnx

    model_path = Path(model_path).resolve()
    directory = model_path.parent
    model = onnx.load_model(str(model_path), load_external_data=False)
    files = {model_path}
    for location in _external_locations(model, onnx.TensorProto, onnx.TensorProto.EXTERNAL):
        relative = Path(location)
        if relative.is_absolute() or relative.drive:
            raise ValueError("External ONNX weights must be relative to the model directory.")
        external_path = (directory / relative).resolve()
        if not external_path.is_relative_to(directory) or external_path == model_path:
            raise ValueError("External ONNX weights must stay inside the model directory.")
        files.add(external_path)
    result = {}
    for path in sorted(files):
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"Missing or empty deployment artifact: {path.name}")
        result[path.relative_to(directory).as_posix()] = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return result


def environment_metadata() -> dict:
    """Record hardware, current Windows power scheme, runtime and process settings."""
    import onnxruntime as ort

    cpu = platform.processor() or platform.machine()
    ram_bytes = None
    power_scheme = {"value": None, "status": "unavailable"}
    if os.name == "nt":
        import ctypes
        import winreg

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *[(name, ctypes.c_ulonglong) for name in (
                "total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_extended_virtual",
            )]]

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
        memory = MemoryStatus()
        memory.length = ctypes.sizeof(memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            ram_bytes = int(memory.total_phys)
        try:
            active = subprocess.run(["powercfg", "/GETACTIVESCHEME"], capture_output=True, text=True, timeout=10, check=True)
            power_scheme = {"value": active.stdout.strip(), "status": "active_windows_power_scheme"}
        except (OSError, subprocess.SubprocessError) as error:
            power_scheme["reason"] = str(error)
    elif hasattr(os, "sysconf"):
        try:
            ram_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError):
            pass
    return {
        "cpu_model": cpu, "logical_processors": os.cpu_count(), "ram_bytes": ram_bytes,
        "operating_system": platform.platform(), "power_mode": power_scheme,
        "onnxruntime_version": ort.__version__, "numpy_version": np.__version__,
        "execution_provider": "CPUExecutionProvider", "execution_mode": "ORT_SEQUENTIAL",
        "graph_optimization_level": "ORT_ENABLE_ALL", "intra_op_num_threads": INTRA_THREADS,
        "inter_op_num_threads": INTER_THREADS, "intra_op_allow_spinning": False, "inter_op_allow_spinning": False,
    }


def benchmark_inputs(package_path: Path, manifest_path: Path, reference_run_path: Path) -> tuple[np.ndarray, list[str], dict]:
    """Prepare a fixed, development-monitor-only sequence and verify WP4 provenance."""
    reference_run = json.loads(reference_run_path.read_text(encoding="utf-8"))
    if reference_run.get("status") != "completed" or reference_run["training_plan"]["protocol_version"] != "2.1":
        raise ValueError("A completed V2.1 reference training run is required.")
    paths = {
        "partition_manifest_sha256": manifest_path,
        "development_package_sha256": package_path,
        "reference_weights_sha256": reference_run_path.parent / "reference_weights.pt",
    }
    for key, path in paths.items():
        if sha256_file(path) != reference_run[key]:
            raise ValueError(f"Reference provenance mismatch: {key}.")
    data, manifest = load_development_package(package_path, manifest_path)
    images, _ = data["monitor"]
    indices = np.random.default_rng(SEED).choice(len(images), N_TIMED, replace=False)
    preprocessing = reference_run["fit_preprocessing"]
    prepared = normalize_images(images[indices], preprocessing["mean"], preprocessing["std"])
    unit_ids = [manifest["subsets"]["monitor"]["unit_ids"][int(index)] for index in indices]
    provenance = {key: reference_run[key] for key in paths}
    provenance["reference_run_sha256"] = sha256_file(reference_run_path)
    return np.ascontiguousarray(prepared), unit_ids, provenance


def summarize_latency(latencies_ms: np.ndarray, resampling_indices: np.ndarray) -> tuple[dict, np.ndarray]:
    """Pool raw timed samples and bootstrap entire blocks for descriptive intervals."""
    if latencies_ms.shape != (N_BLOCKS, N_TIMED) or not np.all(np.isfinite(latencies_ms)) or np.any(latencies_ms <= 0):
        raise ValueError("A complete matrix of positive timed latencies is required.")
    pooled_median, pooled_p95 = np.percentile(latencies_ms, [50, 95])
    block_medians, block_p95s = np.percentile(latencies_ms, [50, 95], axis=1)
    # One common block index matrix preserves matched reference/candidate resamples.
    samples = latencies_ms[resampling_indices].reshape(len(resampling_indices), -1)
    sampled_quantiles = np.percentile(samples, [50, 95], axis=1)
    intervals = np.percentile(sampled_quantiles, [2.5, 97.5], axis=1).T
    blocks = [
        {"block_id": i + 1, "median_latency_ms": float(block_medians[i]), "p95_latency_ms": float(block_p95s[i])}
        for i in range(N_BLOCKS)
    ]
    return {
        "median_latency_ms": float(pooled_median), "p95_latency_ms": float(pooled_p95), "blocks": blocks,
        "block_median_std_ms": float(np.std(block_medians, ddof=1)), "block_p95_std_ms": float(np.std(block_p95s, ddof=1)),
        "median_block_resampling_95_interval_ms": intervals[0].tolist(),
        "p95_block_resampling_95_interval_ms": intervals[1].tolist(),
    }, sampled_quantiles


def run_cpu_benchmark(models_dir: Path, output_dir: Path, package_path: Path, manifest_path: Path,
                      reference_run_path: Path, config_path: Path) -> dict:
    """Benchmark the frozen four-model family on identical batch-one input streams."""
    models_dir, output_dir = Path(models_dir), Path(output_dir)
    if output_dir.exists():
        raise ValueError("Benchmark output directory must be new.")
    config_hash = sha256_file(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_settings = {
        "protocol_version": "2.1", "seed": SEED, "batch_size": 1,
        "input_name": "image", "output_name": "probability", "intra_op_threads": INTRA_THREADS,
        "inter_op_threads": INTER_THREADS, "execution_mode": "sequential", "graph_optimization": "all",
        "idle_thread_spinning": False, "benchmark_blocks": N_BLOCKS, "benchmark_runs_per_block": N_TIMED,
        "benchmark_warmups": N_WARMUP, "benchmark_subset": "monitor", "benchmark_block_bootstrap_resamples": N_RESAMPLES,
    }
    if any(config.get(key) != value for key, value in expected_settings.items()):
        raise ValueError("Benchmark configuration does not match the fixed V2.1 execution plan.")
    model_manifest_path = models_dir / "model_manifest.json"
    model_manifest_hash = sha256_file(model_manifest_path)
    model_manifest = json.loads(model_manifest_path.read_text(encoding="utf-8"))
    artifacts = model_manifest["artifacts"]
    if set(artifacts) != set(MODEL_IDS):
        raise ValueError("Expected the locked reference, A, B and C model family.")
    prepared, unit_ids, provenance = benchmark_inputs(package_path, manifest_path, reference_run_path)
    if model_manifest.get("protocol_version") != "2.1" or model_manifest.get("plan_sha256") != config_hash:
        raise ValueError("Model manifest and benchmark configuration provenance mismatch.")
    if any(model_manifest.get(key) != digest for key, digest in provenance.items()):
        raise ValueError("Model manifest and reference provenance mismatch.")
    file_records, sessions = {}, {}
    for model_id in MODEL_IDS:
        filename = artifacts[model_id]["filename"]
        if filename != f"{model_id}.onnx":
            raise ValueError(f"Unexpected locked model filename: {filename}.")
        path = models_dir / filename
        file_records[model_id] = artifact_files(path)
        if file_records[model_id][filename]["sha256"] != artifacts[model_id]["sha256"]:
            raise ValueError(f"Locked model digest mismatch: {model_id}.")
        if sum(record["size_bytes"] for record in file_records[model_id].values()) != artifacts[model_id]["size_bytes"]:
            raise ValueError(f"Locked model artifact byte count mismatch: {model_id}.")
        session = make_cpu_session(path)
        input_info = session.get_inputs()
        output_info = session.get_outputs()
        if (len(input_info) != 1 or input_info[0].name != "image" or input_info[0].shape != [1, 1, 128, 128]
                or input_info[0].type != "tensor(float)" or len(output_info) != 1 or output_info[0].name != "probability"):
            raise ValueError(f"Invalid batch-one model interface: {model_id}.")
        if session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError(f"Unexpected execution provider: {model_id}.")
        sessions[model_id] = session

    environment = environment_metadata()
    feeds = [{"image": prepared[i:i + 1]} for i in range(N_TIMED)]
    order_rng = np.random.default_rng(SEED)
    block_orders = [order_rng.permutation(MODEL_IDS).tolist() for _ in range(N_BLOCKS)]
    latencies = {model_id: np.empty((N_BLOCKS, N_TIMED)) for model_id in MODEL_IDS}
    started_utc = datetime.now(timezone.utc).isoformat()
    for block, order in enumerate(block_orders):
        for model_id in order:
            session = sessions[model_id]
            for feed in feeds[:N_WARMUP]:
                session.run(None, feed)
            for i, feed in enumerate(feeds):
                start = time.perf_counter_ns()
                session.run(None, feed)
                latencies[model_id][block, i] = (time.perf_counter_ns() - start) / 1e6
        print(f"Completed benchmark block {block + 1}/{N_BLOCKS}", flush=True)

    # Re-check files after execution before accepting measurements.
    for model_id in MODEL_IDS:
        if artifact_files(models_dir / f"{model_id}.onnx") != file_records[model_id]:
            raise ValueError(f"Deployment artifacts changed during benchmarking: {model_id}.")
    if sha256_file(model_manifest_path) != model_manifest_hash or sha256_file(config_path) != config_hash:
        raise ValueError("Benchmark provenance changed during execution.")
    resampling_indices = np.random.default_rng(SEED).integers(0, N_BLOCKS, size=(N_RESAMPLES, N_BLOCKS))
    profiles, bootstraps = {}, {}
    for model_id in MODEL_IDS:
        summary, bootstraps[model_id] = summarize_latency(latencies[model_id], resampling_indices)
        profiles[model_id] = {
            "model_id": model_id, "size_bytes": sum(record["size_bytes"] for record in file_records[model_id].values()),
            "artifact_files": file_records[model_id], **summary,
        }
    reference = profiles["reference"]
    for model_id, profile in profiles.items():
        profile.update({
            "size_reduction_percent": 100 * (1 - profile["size_bytes"] / reference["size_bytes"]),
            "p95_speedup": reference["p95_latency_ms"] / profile["p95_latency_ms"],
            "median_speedup": reference["median_latency_ms"] / profile["median_latency_ms"],
            "p95_speedup_block_resampling_95_interval": np.percentile(bootstraps["reference"][1] / bootstraps[model_id][1], [2.5, 97.5]).tolist(),
        })
    result = {
        "protocol_version": "2.1", "methodology_section": "8.1", "status": "completed",
        "started_utc": started_utc, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "settings": {"seed": SEED, "batch_size": 1, "n_blocks": N_BLOCKS, "timed_per_block": N_TIMED,
                     "warmup_per_block": N_WARMUP, "block_resamples": N_RESAMPLES, "timing_clock": "perf_counter_ns"},
        "environment": environment, "input_unit_ids": unit_ids, "input_subset": "development monitor",
        "block_model_orders": block_orders, "model_manifest_sha256": model_manifest_hash,
        "wp5_config_sha256": config_hash, "provenance": provenance, "profiles": profiles,
        "benchmark_module_sha256": sha256_file(Path(__file__)),
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    csv_path = output_dir / "timed_inferences.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(["block_id", "model_order", "model_id", "inference_index", "unit_id", "latency_ms"])
        for block, order in enumerate(block_orders):
            for position, model_id in enumerate(order):
                for i, unit_id in enumerate(unit_ids):
                    writer.writerow([block + 1, position + 1, model_id, i + 1, unit_id, latencies[model_id][block, i]])
    result["timed_inferences_sha256"] = sha256_file(csv_path)
    temporary = output_dir / "benchmark.json.tmp"
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(output_dir / "benchmark.json")
    return result
