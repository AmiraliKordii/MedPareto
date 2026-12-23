"""Development and data-integrity access for PneumoniaMNIST V2.1 (§§2, 9, 10)."""

import hashlib
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray

from .validation import validate_binary_array


DATASET_MD5 = "05b46931834c231683c68f40c47b2971"
DATASET_RELEASE = "https://zenodo.org/records/10519652"
DATASET_SOURCE = "https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py"
SPLIT_SIZES = {"train": 4708, "val": 524, "test": 624}
IMAGE_SIZE = 128
NEAR_DUPLICATE_DISTANCE = 4
MAX_SAMPLE_PAIRS = 20


def _file_hashes(path: Path) -> dict[str, str]:
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            md5.update(block)
            sha256.update(block)
    hashes = {"md5": md5.hexdigest(), "sha256": sha256.hexdigest()}
    if hashes["md5"] != DATASET_MD5:
        raise ValueError("PneumoniaMNIST archive does not match the published MD5.")
    return hashes


def _archive_members(path: Path) -> dict:
    """Use the ZIP central directory, without decoding any test member."""
    with ZipFile(path) as archive:
        members = archive.infolist()
    names = [member.filename for member in members]
    required = {f"{name}_{kind}.npy" for name in SPLIT_SIZES for kind in ("images", "labels")}
    if len(set(names)) != len(names) or not required.issubset(names):
        raise ValueError("Archive contains duplicate names or is missing an official split.")
    return {
        member.filename: {
            "uncompressed_bytes": member.file_size,
            "compressed_bytes": member.compress_size,
            "crc32": f"{member.CRC:08x}",
        }
        for member in members
    }


def _load_split(archive, split: str) -> tuple[NDArray[np.uint8], NDArray[np.int8]]:
    if split not in ("train", "val"):
        raise ValueError("Only the official non-test partitions are available here.")
    images = archive[f"{split}_images"]
    labels = archive[f"{split}_labels"]
    if images.dtype != np.uint8 or images.shape != (SPLIT_SIZES[split], IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Invalid {split} image shape or dtype.")
    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels[:, 0]
    labels = validate_binary_array(labels, f"{split} labels")
    if len(labels) != len(images) or np.unique(labels).size != 2:
        raise ValueError(f"Invalid {split} label count or missing diagnostic class.")
    return images, labels


def load_official_train(path: str | Path) -> tuple[NDArray[np.uint8], NDArray[np.int8]]:
    """Verify the archive and load only the official development partition."""
    path = Path(path)
    _file_hashes(path)
    _archive_members(path)
    with np.load(path, allow_pickle=False) as archive:
        return _load_split(archive, "train")


def load_official_non_test(path: str | Path) -> dict[str, tuple[NDArray[np.uint8], NDArray[np.int8]]]:
    """Load both verified non-test partitions for integrity checks and approved repartitioning."""
    path = Path(path)
    _file_hashes(path)
    _archive_members(path)
    with np.load(path, allow_pickle=False) as archive:
        return {split: _load_split(archive, split) for split in ("train", "val")}


def _array_hash(array: NDArray) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps({"dtype": array.dtype.str, "shape": array.shape}, sort_keys=True).encode("ascii"))
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _split_summary(images: NDArray, labels: NDArray) -> dict:
    image_hash = _array_hash(images)
    label_hash = _array_hash(labels)
    return {
        "image_shape": list(images.shape),
        "image_dtype": str(images.dtype),
        "class_counts": {"0": int(np.count_nonzero(labels == 0)), "1": int(np.count_nonzero(labels == 1))},
        "image_sha256": image_hash,
        "label_sha256": label_hash,
        "split_sha256": hashlib.sha256((image_hash + label_hash).encode("ascii")).hexdigest(),
    }


def _perceptual_hashes(images: NDArray) -> NDArray[np.uint64]:
    """63-bit pHash using 4x4 area means and the lowest-frequency 8x8 2D DCT.

    Each non-DC coefficient is compared strictly with the median of those
    63 coefficients. Ties are false. This is a screening heuristic only.
    """
    from scipy.fft import dctn

    hashes = np.empty(len(images), dtype=np.uint64)
    weights = np.left_shift(np.uint64(1), np.arange(63, dtype=np.uint64))
    for start in range(0, len(images), 128):
        batch = images[start:start + 128]
        downsampled = batch.reshape(-1, 32, 4, 32, 4).mean(axis=(2, 4))
        coefficients = dctn(downsampled, axes=(-2, -1), norm="ortho", workers=1)
        low_frequency = coefficients[:, :8, :8].reshape(-1, 64)[:, 1:]
        bits = low_frequency > np.median(low_frequency, axis=1, keepdims=True)
        hashes[start:start + len(batch)] = np.sum(bits * weights, axis=1, dtype=np.uint64)
    return hashes


def _record_pair(report: dict, split: str, i: int, j: int, units: list, labels: NDArray, distance: int | None = None) -> None:
    entry = report[split]
    conflict = bool(labels[i] != labels[j])
    entry["pair_count"] += 1
    entry["label_conflict_pair_count"] += conflict
    if len(entry["sample_pairs"]) < MAX_SAMPLE_PAIRS:
        sample = {"left": units[i], "right": units[j], "label_conflict": conflict}
        if distance is not None:
            sample["hamming_distance"] = distance
        entry["sample_pairs"].append(sample)


def _screen_duplicates(splits: dict) -> dict:
    groups = {}
    units = []
    pixel_hashes = []
    perceptual_hashes = []
    for split, (images, _) in splits.items():
        perceptual_hashes.append(_perceptual_hashes(images))
        for index, image in enumerate(images):
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            groups.setdefault(digest, []).append(len(units))
            units.append({"split": split, "index": index})
            pixel_hashes.append(digest)
    pixel_hashes = np.asarray(pixel_hashes)
    labels = np.concatenate([labels for _, labels in splits.values()])
    phashes = np.concatenate(perceptual_hashes)
    exact = {key: {"pair_count": 0, "label_conflict_pair_count": 0, "sample_pairs": []} for key in ("train/train", "train/val", "val/val")}
    near = {key: {"pair_count": 0, "label_conflict_pair_count": 0, "sample_pairs": []} for key in exact}

    for indices in groups.values():
        for i, j in combinations(indices, 2):
            key = f"{units[i]['split']}/{units[j]['split']}"
            _record_pair(exact, key, i, j, units, labels)

    for i, phash in enumerate(phashes):
        distances = np.bitwise_count(phashes[i + 1:] ^ phash)
        # Exact pixel matches are separately counted, so these pair sets are disjoint.
        matches = np.flatnonzero((distances <= NEAR_DUPLICATE_DISTANCE) & (pixel_hashes[i + 1:] != pixel_hashes[i]))
        for offset in matches:
            j = i + int(offset) + 1
            key = f"{units[i]['split']}/{units[j]['split']}"
            _record_pair(near, key, i, j, units, labels, int(distances[offset]))
    return {
        "exact_pixel_hash": "SHA-256 of C-order uint8 image bytes",
        "exact_pixel_pairs": exact,
        "near_duplicate_method": "63-bit perceptual hash, low-frequency DCT on 32x32 area-mean image, median threshold excluding DC, Hamming distance <= 4",
        "near_duplicate_pairs_excluding_exact_matches": near,
        "sample_pair_limit_per_partition_pair": MAX_SAMPLE_PAIRS,
        "near_duplicates_are_potential_flags": True,
        "automatic_removal_performed": False,
        "test_screen": "Deferred until the locked-test analysis is authorized and opened.",
    }


def audit_pneumoniamnist(path: str | Path) -> dict:
    """Verify the published archive and audit train/validation integrity (§2.1)."""
    path = Path(path)
    checksums = _file_hashes(path)
    members = _archive_members(path)
    with np.load(path, allow_pickle=False) as archive:
        splits = {split: _load_split(archive, split) for split in ("train", "val")}
    identifier_keys = [name for name in members if any(text in name.casefold() for text in ("patient", "subject"))]
    return {
        "methodology_version": "2.1",
        "dataset": "PneumoniaMNIST",
        "resolution": IMAGE_SIZE,
        "release": DATASET_RELEASE,
        "official_metadata_source": DATASET_SOURCE,
        "license": "CC BY 4.0",
        "label_mapping": {"0": "normal", "1": "pneumonia"},
        "archive_filename": path.name,
        "archive_checksums": checksums,
        "published_md5_verified": True,
        "archive_member_names": sorted(members),
        "official_split_roles": {"train": "development", "val": "selection", "test": "locked test"},
        "non_test_split_integrity": {split: _split_summary(*data) for split, data in splits.items()},
        "locked_test": {
            "official_sample_count": SPLIT_SIZES["test"],
            "archive_directory_metadata": {name: members[name] for name in ("test_images.npy", "test_labels.npy")},
            "arrays_decoded": False,
            "class_counts_verified": False,
        },
        "patient_identifier_member_names": identifier_keys,
        "patient_independence_verified": False,
        "analysis_designation": "image-level exploratory demonstration",
        "duplicate_screening": _screen_duplicates(splits),
    }
