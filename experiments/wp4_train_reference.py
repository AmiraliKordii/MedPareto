"""Train the V2.1 ResNet-18 reference using the separate development package."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import sys

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, TensorDataset

from medpareto.medical_reference import (
    binary_auc, build_reference, choose_youden_threshold, fit_normalization,
    load_development_package, normalize_images, sha256_file,
)


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def save_weights(path: Path, model: torch.nn.Module) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(model.state_dict(), temporary)
    temporary.replace(path)


def make_loader(images, labels, mean, std, batch_size, *, shuffle=False, generator=None):
    inputs = torch.from_numpy(normalize_images(images, mean, std))
    targets = torch.from_numpy(labels.astype(np.float32)).reshape(-1, 1)
    return DataLoader(TensorDataset(inputs, targets), batch_size=batch_size, shuffle=shuffle, generator=generator, num_workers=0)


def predict_development(model, loader) -> np.ndarray:
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for inputs, _ in loader:
            logits = model(inputs.contiguous(memory_format=torch.channels_last))
            probabilities.append(torch.sigmoid(logits).reshape(-1).cpu().numpy())
    return np.concatenate(probabilities)


def write_scores(path, unit_ids, labels, scores):
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(["unit_id", "label", "probability"])
        writer.writerows((unit, int(label), float(score)) for unit, label, score in zip(unit_ids, labels, scores, strict=True))


def train_reference(development_package: Path, partition_manifest: Path, config_path: Path, output: Path) -> dict:
    plan = json.loads(config_path.read_text(encoding="utf-8"))
    expected = {
        "protocol_version": "2.1", "architecture": "resnet18_grayscale_single_logit",
        "initialization": "random_no_pretrained_checkpoint", "image_size": 128,
        "device": "cpu", "optimizer": "AdamW", "augmentation": "none",
        "deterministic_algorithms": True, "memory_format": "channels_last",
    }
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError("Training configuration is incompatible with the implemented reference plan.")
    for key in ("seed", "threads", "batch_size", "epochs"):
        if type(plan[key]) is not int or plan[key] <= 0:
            raise ValueError(f"Invalid training configuration: {key}")
    if not np.isfinite(plan["learning_rate"]) or plan["learning_rate"] <= 0 or not np.isfinite(plan["weight_decay"]) or plan["weight_decay"] < 0:
        raise ValueError("Invalid optimizer configuration.")
    data, split = load_development_package(development_package, partition_manifest)
    output.mkdir(parents=True, exist_ok=False)
    seed = plan["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(plan["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator().manual_seed(seed)
    fit_images, fit_labels = data["fit"]
    mean, std = fit_normalization(fit_images)
    loaders = {
        name: make_loader(images, labels, mean, std, plan["batch_size"], shuffle=name == "fit", generator=generator if name == "fit" else None)
        for name, (images, labels) in data.items()
    }
    model = build_reference().to(memory_format=torch.channels_last)
    n_negative = int(np.count_nonzero(fit_labels == 0))
    n_positive = int(np.count_nonzero(fit_labels == 1))
    positive_weight = n_negative / n_positive
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([positive_weight], dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["learning_rate"], weight_decay=plan["weight_decay"])
    weights = output / "reference_weights.pt"
    run_path = output / "reference_run.json"
    root = Path(__file__).resolve().parents[1]
    run = {
        "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "training_plan": plan, "training_plan_sha256": sha256_file(config_path),
        "partition_manifest_sha256": sha256_file(partition_manifest),
        "development_package_sha256": sha256_file(development_package),
        "source_sha256": {name: sha256_file(root / name) for name in ("experiments/wp4_train_reference.py", "src/medpareto/medical_reference.py")},
        "environment": {"python": sys.version, "torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": np.__version__, "platform": platform.platform(), "processor": platform.processor()},
        "fit_preprocessing": {"mean": mean, "std": std, "pos_weight": positive_weight},
        "development_counts": {name: split["subsets"][name]["class_counts"] for name in data},
        "history": [], "best_epoch": None, "best_monitor_auc": None,
        "analysis_designation": "image-level exploratory demonstration",
    }
    write_json(run_path, run)
    best_auc = -1.0
    for epoch in range(1, plan["epochs"] + 1):
        model.train()
        running_loss = 0.0
        for inputs, targets in loaders["fit"]:
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs.contiguous(memory_format=torch.channels_last))
            loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite reference training loss.")
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach()) * len(inputs)
        scores = predict_development(model, loaders["monitor"])
        auc = binary_auc(data["monitor"][1], scores)
        run["history"].append({"epoch": epoch, "fit_weighted_bce": running_loss / len(fit_labels), "monitor_auc": auc})
        if auc > best_auc:
            best_auc = auc
            save_weights(weights, model)
            run["best_epoch"] = epoch
            run["best_monitor_auc"] = auc
        write_json(run_path, run)
        print(f"Epoch {epoch}/{plan['epochs']}: monitor AUROC={auc:.6f}", flush=True)

    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    monitor_scores = predict_development(model, loaders["monitor"])
    threshold_scores = predict_development(model, loaders["threshold"])
    run["threshold_result"] = choose_youden_threshold(data["threshold"][1], threshold_scores)
    run["threshold_subset_auc"] = binary_auc(data["threshold"][1], threshold_scores)
    run["reference_weights_sha256"] = sha256_file(weights)
    write_scores(output / "development_monitor_scores.csv", split["subsets"]["monitor"]["unit_ids"], data["monitor"][1], monitor_scores)
    write_scores(output / "development_threshold_scores.csv", split["subsets"]["threshold"]["unit_ids"], data["threshold"][1], threshold_scores)
    run["status"] = "completed"
    run["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(run_path, run)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-package", type=Path, required=True)
    parser.add_argument("--partition-manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/wp4_reference.json"))
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = train_reference(arguments.development_package, arguments.partition_manifest, arguments.config, arguments.output)
    print(f"Reference checkpoint epoch {result['best_epoch']}, development threshold {result['threshold_result']['threshold']:.8f}")


if __name__ == "__main__":
    main()
