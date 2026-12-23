"""Export and statically quantize the verified development reference (V2.1 §3)."""

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch

from medpareto.medical_reference import build_reference, load_development_package, normalize_images, sha256_file
from medpareto.onnx_bench import make_cpu_session


class CalibrationReader(CalibrationDataReader):
    def __init__(self, images):
        self.images = images
        self.rewind()

    def get_next(self):
        return next(self.iterator, None)

    def rewind(self):
        self.iterator = ({"image": image[None]} for image in self.images)


def probabilities(session, images):
    scores = np.array([session.run(["probability"], {"image": image[None]})[0].item() for image in images], dtype=np.float64)
    if not np.all(np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ArithmeticError("Invalid probability output.")
    return scores


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def inputs():
    reference_dir = Path("results/wp4_reference_v1")
    run_path = reference_dir / "reference_run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    plan_path = Path("configs/wp5_onnx.json")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    partition_path = Path("data/wp4_partition_v1/partition_manifest.json")
    package_path = Path("data/wp4_partition_v1/development_only.npz")
    weights = reference_dir / "reference_weights.pt"
    if run["status"] != "completed" or any(sha256_file(path) != run[key] for path, key in (
        (partition_path, "partition_manifest_sha256"), (package_path, "development_package_sha256"),
        (weights, "reference_weights_sha256"),
    )):
        raise ValueError("Reference training provenance mismatch.")
    data, partition = load_development_package(package_path, partition_path)
    normalization = run["fit_preprocessing"]
    return run, plan, partition, data, weights, normalization, {
        "reference_run_sha256": sha256_file(run_path), "plan_sha256": sha256_file(plan_path),
        "partition_manifest_sha256": sha256_file(partition_path), "development_package_sha256": sha256_file(package_path),
        "reference_weights_sha256": sha256_file(weights),
    }


def export_reference(output):
    run, plan, partition, data, weights, norm, provenance = inputs()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    model = build_reference()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model = torch.nn.Sequential(model, torch.nn.Sigmoid()).eval()
    path = output / "reference.onnx"
    with tempfile.TemporaryDirectory(dir=output) as temp:
        exported = Path(temp) / "exported.onnx"
        torch.onnx.export(model, torch.zeros((1, 1, 128, 128), dtype=torch.float32), str(exported), input_names=["image"], output_names=["probability"], opset_version=plan["opset"], dynamo=False, external_data=False)
        quant_pre_process(str(exported), str(path), skip_optimization=True, save_as_external_data=False)
    onnx.checker.check_model(str(path))
    session = make_cpu_session(path)
    threshold = run["threshold_result"]["threshold"]
    tolerance = plan["parity_absolute_probability_tolerance"]
    results = {}
    for subset in plan["parity_subsets"]:
        images = normalize_images(data[subset][0], norm["mean"], norm["std"])
        with torch.inference_mode():
            expected = np.array([model(torch.from_numpy(image[None])).item() for image in images])
        actual = probabilities(session, images)
        errors = abs(expected - actual)
        disagreements = np.flatnonzero((expected >= threshold) != (actual >= threshold))
        details = [{"unit_id": partition["subsets"][subset]["unit_ids"][int(i)], "pytorch": float(expected[i]), "onnx": float(actual[i]), "absolute_error": float(errors[i])} for i in disagreements]
        results[subset] = {
            "n": len(images), "max_absolute_error": float(errors.max()), "mean_absolute_error": float(errors.mean()),
            "binary_disagreements": details,
            "unexpected_disagreements": sum(abs(row["pytorch"] - threshold) > tolerance or abs(row["onnx"] - threshold) > tolerance for row in details),
        }
    passed = all(row["max_absolute_error"] <= tolerance and row["unexpected_disagreements"] == 0 for row in results.values())
    report = {**provenance, "reference_onnx_sha256": sha256_file(path), "threshold": threshold, "absolute_tolerance": tolerance, "subsets": results, "status": "pass" if passed else "fail", "boundary_review_needed": any(row["binary_disagreements"] for row in results.values()), "versions": {"torch": torch.__version__, "onnx": onnx.__version__, "ort": ort.__version__}}
    write_json(output / "parity.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise RuntimeError("Unexpected FP32 parity discrepancy.")


def inspect_quantized(path):
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    stored = Counter(node.op_type for node in graph.graph.node)
    integer_weights = sum(tensor.data_type in (onnx.TensorProto.INT8, onnx.TensorProto.UINT8) for tensor in graph.graph.initializer)
    with tempfile.TemporaryDirectory() as temp:
        optimized = Path(temp) / "optimized.onnx"
        session = make_cpu_session(path, optimized_model_path=optimized)
        probabilities(session, np.zeros((1, 1, 128, 128), dtype=np.float32))
        ops = Counter(node.op_type for node in onnx.load(optimized).graph.node)
        del session
    kernels = {op: count for op, count in ops.items() if op.startswith("QLinear") or op in ("QGemm", "MatMulInteger", "ConvInteger")}
    if not integer_weights or not kernels:
        raise RuntimeError(f"No executable quantized operators in {path.name}.")
    return {"stored_operator_counts": dict(stored), "integer_initializers": integer_weights, "optimized_operator_counts": dict(ops), "quantized_kernels": kernels}


def compress(output):
    run, plan, partition, data, weights, norm, provenance = inputs()
    parity = json.loads((output / "parity.json").read_text(encoding="utf-8"))
    ref = output / "reference.onnx"
    if parity["status"] != "pass" or parity["reference_onnx_sha256"] != sha256_file(ref) or any(parity[k] != v for k, v in provenance.items()):
        raise ValueError("FP32 parity or source provenance mismatch.")
    if parity["boundary_review_needed"] and not (output / "parity_boundary_review.json").exists():
        raise ValueError("Resolve boundary parity discrepancies before compression.")
    rng = np.random.default_rng(plan["seed"])
    images, labels = data["fit"]
    chosen = np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == label), plan["calibration_per_class"], replace=False) for label in (0, 1)]))
    calibration = normalize_images(images[chosen], norm["mean"], norm["std"])
    calibration_ids = [partition["subsets"]["fit"]["unit_ids"][int(i)] for i in chosen]
    artifacts = {"reference": {"filename": ref.name, "sha256": sha256_file(ref), "size_bytes": ref.stat().st_size}}
    for name, spec in plan["candidates"].items():
        path = output / f"{name}.onnx"
        nodes = None
        if spec["restriction"] == "layer3_and_layer4":
            nodes = [node.name for node in onnx.load(ref).graph.node if node.op_type == "Conv" and ("/layer3/" in node.name or "/layer4/" in node.name)]
            if not nodes:
                raise RuntimeError("No matching late-stage convolution nodes.")
        quantize_static(str(ref), str(path), CalibrationReader(calibration), quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=spec["per_channel"], op_types_to_quantize=spec["operator_types"], nodes_to_quantize=nodes, calibrate_method=CalibrationMethod.MinMax)
        inspection = inspect_quantized(path)
        artifacts[name] = {"filename": path.name, "sha256": sha256_file(path), "size_bytes": path.stat().st_size, "specification": spec, "restricted_nodes": nodes, **inspection}
        print(f"{name}: {artifacts[name]['size_bytes']} bytes; {inspection['quantized_kernels']}", flush=True)
    if len({model["sha256"] for model in artifacts.values()}) != len(artifacts):
        raise RuntimeError("Duplicate model artifacts.")
    manifest = {**provenance, "protocol_version": "2.1", "threshold": run["threshold_result"]["threshold"], "artifacts": artifacts, "calibration_unit_ids": calibration_ids, "calibration_class_counts": {"0": plan["calibration_per_class"], "1": plan["calibration_per_class"]}, "selection_predictions_generated": False, "test_arrays_decoded": False, "onnx_version": onnx.__version__, "onnxruntime_version": ort.__version__}
    write_json(output / "model_manifest.json", manifest)
    scores = {}
    for subset in ("monitor", "threshold"):
        images = normalize_images(data[subset][0], norm["mean"], norm["std"])
        scores[subset] = {"unit_ids": partition["subsets"][subset]["unit_ids"], "labels": data[subset][1].tolist()}
        for name, artifact in artifacts.items():
            scores[subset][name] = probabilities(make_cpu_session(output / artifact["filename"]), images).tolist()
    write_json(output / "development_scores.json", scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reference", "compress"))
    parser.add_argument("--output", type=Path, default=Path("results/wp5_models_v1"))
    args = parser.parse_args()
    (export_reference if args.stage == "reference" else compress)(args.output)


if __name__ == "__main__":
    main()
