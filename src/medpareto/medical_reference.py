"""Development-only reference model utilities (Methodology V2.1, §3)."""

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .validation import validate_binary_array


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _group_scores(labels: ArrayLike, probabilities: ArrayLike) -> tuple:
    y = validate_binary_array(labels, "development labels")
    scores = np.asarray(probabilities, dtype=np.float64)
    if scores.ndim != 1 or scores.shape != y.shape:
        raise ValueError("Development scores and labels must be aligned vectors.")
    if not np.all(np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Scores must be finite probabilities in [0, 1].")
    if np.unique(y).size != 2:
        raise ValueError("Both diagnostic classes are required.")
    levels, inverse = np.unique(scores, return_inverse=True)
    positive = np.bincount(inverse[y == 1], minlength=len(levels))
    negative = np.bincount(inverse[y == 0], minlength=len(levels))
    return levels, positive, negative


def binary_auc(labels: ArrayLike, probabilities: ArrayLike) -> float:
    """Empirical AUROC using half credit for equal score pairs."""
    _, positive, negative = _group_scores(labels, probabilities)
    negatives_below = np.cumsum(negative) - negative
    wins = np.dot(positive, negatives_below + negative / 2)
    return float(wins / (positive.sum() * negative.sum()))


def choose_youden_threshold(labels: ArrayLike, probabilities: ArrayLike) -> dict:
    """Development-only Youden maximization with the exact V2.1 tie rule.

    Use probability zero and observed scores as candidate thresholds, with
    prediction positive when score >= threshold. Compare the integer
    numerator of Youden's J to avoid floating-point tie artifacts.
    """
    levels, positive, negative = _group_scores(labels, probabilities)
    n_positive, n_negative = int(positive.sum()), int(negative.sum())
    tp = np.cumsum(positive[::-1])[::-1]
    fp = np.cumsum(negative[::-1])[::-1]
    if levels[0] > 0:
        levels = np.concatenate(([0.0], levels))
        tp = np.concatenate(([n_positive], tp))
        fp = np.concatenate(([n_negative], fp))
    youden_numerator = tp * n_negative - fp * n_positive
    winner = int(np.lexsort((levels, -tp, -youden_numerator))[0])
    true_positive, false_positive = int(tp[winner]), int(fp[winner])
    sensitivity = true_positive / n_positive
    specificity = (n_negative - false_positive) / n_negative
    return {
        "threshold": float(levels[winner]),
        "sensitivity": sensitivity, "specificity": specificity,
        "youden_j": float(youden_numerator[winner] / (n_positive * n_negative)),
        "tp": true_positive, "fn": n_positive - true_positive,
        "fp": false_positive, "tn": n_negative - false_positive,
    }


def load_development_package(package_path: Path, manifest_path: Path) -> tuple[dict, dict]:
    """Train exclusively on the approved, separate development-only archive."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["protocol_version"] != "2.1" or sha256_file(package_path) != manifest["development_package_sha256"]:
        raise ValueError("Development package does not match the partition manifest.")
    if manifest.get("partition_mode") not in ("official", "prospective") or not manifest.get("investigator_choice_date"):
        raise ValueError("A dated investigator partition choice is required.")
    date.fromisoformat(manifest["investigator_choice_date"])
    if manifest.get("locked_test", {}).get("arrays_decoded") is not False or manifest.get("potential_duplicate_grouping", {}).get("cross_used_subset_group_count") != 0:
        raise ValueError("Partition integrity or locked-test status has not been verified.")
    subsets = manifest["subsets"]
    names = ("fit", "monitor", "threshold")
    required_keys = {f"{name}_{kind}" for name in names for kind in ("images", "labels")}
    memberships = [unit for subset in (*names, "selection") for unit in subsets[subset]["unit_ids"]]
    if len(set(memberships)) != len(memberships) or any(not unit.startswith(("train:", "val:")) for unit in memberships):
        raise ValueError("Development/selection memberships must be non-test and disjoint.")
    data = {}
    with np.load(package_path, allow_pickle=False) as archive:
        if set(archive.files) != required_keys:
            raise ValueError("Development package must contain only fit, monitor and threshold arrays.")
        for name in names:
            images = archive[f"{name}_images"]
            labels = validate_binary_array(archive[f"{name}_labels"].reshape(-1), f"{name} labels")
            if images.dtype != np.uint8 or images.shape != (len(labels), 128, 128):
                raise ValueError(f"Invalid {name} image shape or dtype.")
            counts = {str(label): int(np.count_nonzero(labels == label)) for label in (0, 1)}
            if counts != subsets[name]["class_counts"] or min(counts.values()) == 0 or len(labels) != len(subsets[name]["unit_ids"]):
                raise ValueError(f"Invalid {name} class counts or membership.")
            data[name] = images, labels
    return data, manifest


def fit_normalization(images: NDArray[np.uint8]) -> tuple[float, float]:
    """Compute a single grayscale mean and standard deviation from fitting images."""
    mean = float(np.mean(images, dtype=np.float64) / 255)
    std = float(np.std(images, dtype=np.float64) / 255)
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid normalization statistics.")
    return mean, std


def normalize_images(images: NDArray[np.uint8], mean: float, std: float) -> NDArray[np.float32]:
    return ((images.astype(np.float32) / np.float32(255) - np.float32(mean)) / np.float32(std))[:, None, :, :]


def build_reference():
    """Standard ResNet-18 adapted to one grayscale channel and one binary logit."""
    from torch import nn
    from torchvision.models import resnet18

    model = resnet18(weights=None, num_classes=1)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
    return model
