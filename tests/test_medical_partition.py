import hashlib
import json

import numpy as np
import pytest

from medpareto import medical_data, medical_partition


def synthetic_splits(monkeypatch):
    """Use isolated hash groups except for two explicit, transitive near links."""
    rng = np.random.default_rng(42)
    train_images = rng.integers(30, 200, (60, 128, 128), dtype=np.uint8)
    val_images = rng.integers(30, 200, (10, 128, 128), dtype=np.uint8)
    train_labels = np.repeat([0, 1], 30).astype(np.int8)
    val_labels = np.repeat([0, 1], 5).astype(np.int8)
    # Exact duplicate retained in validation. A multi-hop component links
    # val:0001 to train:0002 and train:0032 (different classes).
    train_images[0] = val_images[0]
    train_hashes = rng.integers(0, 2**63, 60, dtype=np.uint64)
    val_hashes = rng.integers(0, 2**63, 10, dtype=np.uint64)
    val_hashes[1] = 0
    train_hashes[2] = 15
    train_hashes[32] = 255
    train_hashes[0] = val_hashes[0]
    monkeypatch.setattr(medical_partition, "_perceptual_hashes", lambda images: train_hashes if len(images) == 60 else val_hashes)
    return {"train": (train_images, train_labels), "val": (val_images, val_labels)}


def test_prospective_repartition_preserves_components_and_exact_quotas(monkeypatch):
    splits = synthetic_splits(monkeypatch)
    result = medical_partition.build_partition(splits, mode="prospective", selection_counts=(15, 15))
    repeat = medical_partition.build_partition(splits, mode="prospective", selection_counts=(15, 15))
    assert result == repeat
    subsets = result["subsets"]
    selection = subsets["selection"]
    assert selection["class_counts"] == {"0": 15, "1": 15}
    assert {"val:0001", "train:0002", "train:0032"} <= set(selection["unit_ids"])
    assert {f"val:{i:04d}" for i in range(10)} <= set(selection["unit_ids"])
    assert result["exact_duplicate_exclusions"] == [{"unit_id": "train:0000", "retained_unit_id": "val:0000", "reason": "exact_pixel_duplicate"}]
    assert subsets["monitor"]["class_counts"] == subsets["threshold"]["class_counts"] == {"0": 1, "1": 2}
    assert result["potential_duplicate_grouping"]["cross_used_subset_group_count"] == 0
    assert sum(len(s["unit_ids"]) for s in subsets.values()) == 69


def test_official_mode_excludes_train_links_but_keeps_validation(monkeypatch):
    result = medical_partition.build_partition(synthetic_splits(monkeypatch), mode="official")
    selection = result["subsets"]["selection"]
    assert selection["unit_ids"] == [f"val:{i:04d}" for i in range(10)]
    assert {entry["unit_id"] for entry in result["official_linked_train_exclusions"]} == {"train:0002", "train:0032"}
    assert sum(len(subset["unit_ids"]) for subset in result["subsets"].values()) == 67


def test_conflicting_exact_labels_and_impossible_quota_fail_closed(monkeypatch):
    splits = synthetic_splits(monkeypatch)
    with pytest.raises(ValueError, match="Mandatory groups"):
        medical_partition.build_partition(splits, mode="prospective", selection_counts=(1, 1))
    with pytest.raises(ValueError, match="infeasible"):
        medical_partition.build_partition(splits, mode="prospective", selection_counts=(100, 100))
    splits["train"][1][0] = 1
    with pytest.raises(ValueError, match="Conflicting labels"):
        medical_partition.build_partition(splits, mode="official")


def test_exact_quota_search_fallback(monkeypatch):
    # Greedy consumes a singleton first, making an exact two-item group
    # impossible to add. The exact fallback must find the feasible group.
    class OrderedRng:
        def permutation(self, n):
            return np.arange(n)

        def integers(self, n):
            return 0

    groups = [("a",), ("b", "c")]
    labels = {unit_id: 0 for group in groups for unit_id in group}
    chosen, remaining = medical_partition._take_exact(groups, labels, (2, 0), OrderedRng())
    assert chosen == [("b", "c")]
    assert remaining == [("a",)]


def test_prepare_exports_development_only_and_hashes_match(tmp_path, monkeypatch):
    splits = synthetic_splits(monkeypatch)
    path = tmp_path / "fixture.npz"
    np.savez(path, train_images=splits["train"][0], train_labels=splits["train"][1], val_images=splits["val"][0], val_labels=splits["val"][1], test_images=np.array([None], dtype=object), test_labels=np.array([None], dtype=object))
    monkeypatch.setattr(medical_data, "DATASET_MD5", hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest())
    monkeypatch.setattr(medical_data, "SPLIT_SIZES", {"train": 60, "val": 10, "test": 1})
    monkeypatch.setattr(medical_partition, "SPLIT_SIZES", {"train": 60, "val": 10, "test": 1})
    audit = {"methodology_version": "2.1", "archive_checksums": medical_data._file_hashes(path), "locked_test": {"arrays_decoded": False}, "non_test_split_integrity": {split: medical_data._split_summary(images, labels) for split, (images, labels) in splits.items()}}
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    output = tmp_path / "first"
    manifest = medical_partition.prepare_development(path, audit_path, output, mode="prospective", selection_counts=(15, 15), choice_date="2026-12-20")
    replay = medical_partition.prepare_development(path, audit_path, tmp_path / "repeat", mode="prospective", selection_counts=(15, 15), choice_date="2026-12-20")
    assert manifest == replay
    assert manifest["protocol_version"] == "2.1"
    assert manifest["locked_test"]["arrays_decoded"] is False
    package = output / "development_only.npz"
    assert manifest["development_package_sha256"] == hashlib.sha256(package.read_bytes()).hexdigest()
    with np.load(package, allow_pickle=False) as arrays:
        assert set(arrays.files) == {f"{subset}_{kind}" for subset in ("fit", "monitor", "threshold") for kind in ("images", "labels")}
        for subset in ("fit", "monitor", "threshold"):
            records = [unit_id.split(":") for unit_id in manifest["subsets"][subset]["unit_ids"]]
            for position, (split, index) in enumerate(records):
                np.testing.assert_array_equal(arrays[f"{subset}_images"][position], splits[split][0][int(index)])
                assert arrays[f"{subset}_labels"][position] == splits[split][1][int(index)]
    with pytest.raises(FileExistsError):
        medical_partition.prepare_development(path, audit_path, output, mode="official", choice_date="2026-12-20")
