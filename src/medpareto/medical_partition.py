"""Prospective duplicate-aware non-test partitions under Methodology V2.1 (§2.2)."""

from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np

from .medical_data import (
    NEAR_DUPLICATE_DISTANCE,
    SPLIT_SIZES,
    _file_hashes,
    _perceptual_hashes,
    _split_summary,
    load_official_non_test,
)


SEED = 20261218


def _class_counts(unit_ids, labels):
    normal = sum(labels[unit_id] == 0 for unit_id in unit_ids)
    return int(normal), len(unit_ids) - int(normal)


def _deduplicate(splits):
    """Keep the validation representative first, then the lower source index."""
    units = {}
    labels = {}
    seen = {}
    exclusions = []
    for split in ("val", "train"):
        images, targets = splits[split]
        for index, (image, label) in enumerate(zip(images, targets, strict=True)):
            unit_id = f"{split}:{index:04d}"
            pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
            if pixel_hash in seen:
                representative = seen[pixel_hash]
                if labels[representative] != int(label):
                    raise ValueError(f"Conflicting labels for exact duplicate {representative}, {unit_id}.")
                exclusions.append({"unit_id": unit_id, "retained_unit_id": representative, "reason": "exact_pixel_duplicate"})
            else:
                units[unit_id] = (split, index)
                labels[unit_id] = int(label)
                seen[pixel_hash] = unit_id
    return units, labels, exclusions


def _connected_groups(splits, units):
    """Connect every potential perceptual duplicate, including indirect links."""
    ids = sorted(units)
    by_split = {split: _perceptual_hashes(splits[split][0]) for split in ("train", "val")}
    hashes = np.array([by_split[split][index] for split, index in (units[unit_id] for unit_id in ids)], dtype=np.uint64)
    parent = list(range(len(ids)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    edge_count = 0
    for i, phash in enumerate(hashes):
        offsets = np.flatnonzero(np.bitwise_count(hashes[i + 1:] ^ phash) <= NEAR_DUPLICATE_DISTANCE)
        edge_count += len(offsets)
        for offset in offsets:
            j = i + int(offset) + 1
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
    groups = {}
    for i, unit_id in enumerate(ids):
        groups.setdefault(find(i), []).append(unit_id)
    return [tuple(group) for group in groups.values()], edge_count


def _take_exact(groups, labels, quota, rng):
    """Choose randomly ordered whole groups, with an exact feasibility fallback.

    A two-dimensional subset-sum search over nonsingleton counts and the
    available singleton counts fills exact quotas even when greedy ordering
    fails. It never rounds or truncates the requested class counts.
    """
    if any(value < 0 for value in quota):
        raise ValueError("Mandatory groups exceed the requested class quotas.")
    ordered = [groups[i] for i in rng.permutation(len(groups))]
    counts = [_class_counts(group, labels) for group in ordered]
    remaining = list(quota)
    chosen = set()
    for i, (normal, positive) in enumerate(counts):
        if normal <= remaining[0] and positive <= remaining[1]:
            chosen.add(i)
            remaining[0] -= normal
            remaining[1] -= positive
    if remaining != [0, 0]:
        singletons = [[i for i, count in enumerate(counts) if count == target] for target in ((1, 0), (0, 1))]
        shape = (quota[0] + 1, quota[1] + 1)
        reachable = np.zeros(shape, dtype=bool)
        predecessor_group = np.full(shape, -1, dtype=np.int32)
        reachable[0, 0] = True
        for i, (normal, positive) in enumerate(counts):
            if normal + positive == 1 or normal > quota[0] or positive > quota[1]:
                continue
            target = reachable[normal:, positive:]
            new = reachable[:shape[0] - normal, :shape[1] - positive] & ~target
            predecessor_group[normal:, positive:][new] = i
            target |= new
        minimum = tuple(max(0, quota[k] - len(singletons[k])) for k in (0, 1))
        valid = reachable[minimum[0]:, minimum[1]:]
        feasible = np.flatnonzero(valid)
        if not len(feasible):
            raise ValueError(f"Exact class quotas {quota} are infeasible for the indivisible groups.")
        offset = np.unravel_index(feasible[int(rng.integers(len(feasible)))], valid.shape)
        position = [minimum[k] + int(offset[k]) for k in (0, 1)]
        chosen = set(singletons[0][:quota[0] - position[0]]) | set(singletons[1][:quota[1] - position[1]])
        while position != [0, 0]:
            i = int(predecessor_group[tuple(position)])
            chosen.add(i)
            position[0] -= counts[i][0]
            position[1] -= counts[i][1]
    return [group for i, group in enumerate(ordered) if i in chosen], [group for i, group in enumerate(ordered) if i not in chosen]


def _flatten(groups):
    return sorted(unit_id for group in groups for unit_id in group)


def _membership_summary(ids, labels):
    counts = _class_counts(ids, labels)
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()
    return {"unit_ids": ids, "class_counts": {"0": counts[0], "1": counts[1]}, "membership_sha256": digest}


def build_partition(splits, *, mode, selection_counts=None, seed=SEED):
    """Build and validate the prospective group-aware partition in memory."""
    if set(splits) != {"train", "val"}:
        raise ValueError("Only the official non-test partitions may be supplied.")
    if mode not in ("official", "prospective"):
        raise ValueError("Unknown partition mode.")
    if mode == "official" and selection_counts is not None:
        raise ValueError("Selection quotas apply only to prospective repartitioning.")
    if mode == "prospective" and (
        selection_counts is None or len(selection_counts) != 2 or
        any(type(value) is not int or value <= 0 for value in selection_counts)
    ):
        raise ValueError("Prospective mode requires positive integer class quotas.")
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a nonnegative integer.")

    units, labels, exact_exclusions = _deduplicate(splits)
    near_groups, edge_count = _connected_groups(splits, units)
    mandatory = [group for group in near_groups if any(unit_id.startswith("val:") for unit_id in group)]
    remaining = [group for group in near_groups if not any(unit_id.startswith("val:") for unit_id in group)]
    linked_exclusions = []
    selection_rng, monitor_rng, threshold_rng = (np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(3))
    if mode == "prospective":
        mandatory_counts = _class_counts(_flatten(mandatory), labels)
        quota = tuple(target - have for target, have in zip(selection_counts, mandatory_counts))
        additional, remaining = _take_exact(remaining, labels, quota, selection_rng)
        selection = _flatten(mandatory + additional)
    else:
        selection = sorted(unit_id for unit_id in _flatten(mandatory) if unit_id.startswith("val:"))
        linked_exclusions = [
            {"unit_id": unit_id, "reason": "potential_near_duplicate_link_to_official_validation", "group_unit_ids": list(group)}
            for group in mandatory for unit_id in group if unit_id.startswith("train:")
        ]

    development_counts = _class_counts(_flatten(remaining), labels)
    internal_quota = tuple(count // 10 for count in development_counts)
    if min(internal_quota) == 0:
        raise ValueError("Development class sizes are insufficient for both internal holdouts.")
    monitor, remaining = _take_exact(remaining, labels, internal_quota, monitor_rng)
    threshold, fit = _take_exact(remaining, labels, internal_quota, threshold_rng)
    memberships = {"fit": _flatten(fit), "monitor": _flatten(monitor), "threshold": _flatten(threshold), "selection": selection}
    subsets = {name: _membership_summary(ids, labels) for name, ids in memberships.items()}
    if any(min(subset["class_counts"].values()) == 0 for subset in subsets.values()):
        raise ValueError("Every used subset must contain both diagnostic classes.")
    if mode == "prospective" and tuple(subsets["selection"]["class_counts"].values()) != tuple(selection_counts):
        raise RuntimeError("Unexpected selection quota mismatch.")
    used = {unit_id: subset for subset, ids in memberships.items() for unit_id in ids}
    excluded_linked_ids = {entry["unit_id"] for entry in linked_exclusions}
    if len(used) != sum(map(len, memberships.values())) or set(used) | excluded_linked_ids != set(units) or set(used) & excluded_linked_ids:
        raise RuntimeError("Incomplete or overlapping partition membership.")
    if any(len({used[unit_id] for unit_id in group if unit_id in used}) > 1 for group in near_groups):
        raise RuntimeError("A potential duplicate group crosses used subsets.")

    return {
        "partition_mode": mode,
        "seed": seed,
        "selection_target_class_counts": {"0": selection_counts[0], "1": selection_counts[1]} if selection_counts is not None else None,
        "internal_holdout_rule": "10% per class, rounded down, of the development pool before internal allocation, separately for monitor and threshold",
        "internal_holdout_target_class_counts": {"0": internal_quota[0], "1": internal_quota[1]},
        "subsets": subsets,
        "exact_duplicate_exclusions": exact_exclusions,
        "official_linked_train_exclusions": linked_exclusions,
        "potential_duplicate_grouping": {
            "hamming_distance_maximum": NEAR_DUPLICATE_DISTANCE,
            "edge_count_after_exact_deduplication": edge_count,
            "groups_with_multiple_units": [list(group) for group in near_groups if len(group) > 1],
            "cross_used_subset_group_count": 0,
            "interpretation": "Potential perceptual similarity flags, including transitive links, are grouped. These are not verified patient identities.",
        },
    }


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_development(dataset_path, audit_path, output_dir, *, mode, selection_counts=None, choice_date, seed=SEED):
    """Write the locked partition manifest and development-only NumPy package."""
    date.fromisoformat(choice_date)
    audit_path = Path(audit_path)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Partition output directory already exists: {output_dir}")
    hashes = _file_hashes(Path(dataset_path))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit["methodology_version"] != "2.1" or audit["archive_checksums"] != hashes or audit["locked_test"]["arrays_decoded"]:
        raise ValueError("Audit provenance or locked-test status is inconsistent.")
    splits = load_official_non_test(dataset_path)
    if any(_split_summary(*data) != audit["non_test_split_integrity"][split] for split, data in splits.items()):
        raise ValueError("Loaded non-test splits do not match the data audit.")
    manifest = build_partition(splits, mode=mode, selection_counts=selection_counts, seed=seed)

    development_arrays = {}
    for subset in ("fit", "monitor", "threshold"):
        records = [unit_id.split(":") for unit_id in manifest["subsets"][subset]["unit_ids"]]
        development_arrays[f"{subset}_images"] = np.stack([splits[split][0][int(index)] for split, index in records])
        development_arrays[f"{subset}_labels"] = np.asarray([splits[split][1][int(index)] for split, index in records], dtype=np.int8)

    output_dir.mkdir(parents=True, exist_ok=False)
    package_path = output_dir / "development_only.npz"
    np.savez_compressed(package_path, **development_arrays)
    manifest.update({
        "protocol_version": "2.1",
        "investigator_choice_date": choice_date,
        "dataset_archive_checksums": hashes,
        "audit_report_sha256": _sha256_file(audit_path),
        "development_package_filename": package_path.name,
        "development_package_sha256": _sha256_file(package_path),
        "analysis_designation": "image-level exploratory demonstration under working independence",
        "patient_independence_verified": False,
        "locked_test": {
            "official_sample_count": SPLIT_SIZES["test"],
            "arrays_decoded": False,
            "duplicate_screening_pending": True,
        },
    })
    manifest_path = output_dir / "partition_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    return manifest
