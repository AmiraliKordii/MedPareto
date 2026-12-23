import hashlib

import numpy as np
import pytest

from medpareto import medical_data


def fixture_archive(tmp_path, monkeypatch, *, invalid_val=False):
    rng = np.random.default_rng(42)
    first = rng.integers(30, 200, (128, 128), dtype=np.uint8)
    variant = first.copy()
    variant[0, 0] += 1
    distinct = rng.integers(0, 256, (128, 128), dtype=np.uint8)
    train_images = np.stack((first, first, distinct))
    train_labels = np.array([[0], [1], [1]], dtype=np.uint8)
    val_images = np.stack((first, variant))
    val_labels = np.array([0, 1], dtype=np.uint8)
    if invalid_val:
        val_images = val_images.astype(np.float32)
    path = tmp_path / "fixture.npz"
    # Object arrays raise with allow_pickle=False if accessed. Their presence
    # checks that test members stay locked even during validation and auditing.
    np.savez(
        path, train_images=train_images, train_labels=train_labels,
        val_images=val_images, val_labels=val_labels,
        test_images=np.array([None], dtype=object), test_labels=np.array([None], dtype=object),
    )
    monkeypatch.setattr(medical_data, "DATASET_MD5", hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest())
    monkeypatch.setattr(medical_data, "SPLIT_SIZES", {"train": 3, "val": 2, "test": 1})
    return path, train_images, train_labels


def test_official_train_loader_does_not_decode_validation_or_test(tmp_path, monkeypatch):
    path, images, labels = fixture_archive(tmp_path, monkeypatch, invalid_val=True)
    loaded_images, loaded_labels = medical_data.load_official_train(path)
    np.testing.assert_array_equal(loaded_images, images)
    np.testing.assert_array_equal(loaded_labels, labels[:, 0])
    assert loaded_labels.dtype == np.int8
    with pytest.raises(ValueError, match="val image shape or dtype"):
        medical_data.load_official_non_test(path)


def test_non_test_audit_exact_near_and_locked_test(tmp_path, monkeypatch):
    path, _, _ = fixture_archive(tmp_path, monkeypatch)
    report = medical_data.audit_pneumoniamnist(path)
    assert report == medical_data.audit_pneumoniamnist(path)
    assert report["published_md5_verified"]
    assert report["patient_independence_verified"] is False
    assert report["non_test_split_integrity"]["train"]["class_counts"] == {"0": 1, "1": 2}
    assert report["non_test_split_integrity"]["val"]["class_counts"] == {"0": 1, "1": 1}
    assert report["locked_test"]["arrays_decoded"] is False
    assert report["locked_test"]["class_counts_verified"] is False
    assert set(report["locked_test"]["archive_directory_metadata"]) == {"test_images.npy", "test_labels.npy"}
    exact = report["duplicate_screening"]["exact_pixel_pairs"]
    near = report["duplicate_screening"]["near_duplicate_pairs_excluding_exact_matches"]
    assert exact["train/train"]["pair_count"] == 1
    assert exact["train/train"]["label_conflict_pair_count"] == 1
    assert exact["train/val"]["pair_count"] == 2
    assert exact["train/val"]["label_conflict_pair_count"] == 1
    assert near["train/val"]["pair_count"] == 2
    assert near["val/val"]["pair_count"] == 1
    assert near["train/train"]["pair_count"] == 0
    assert report["duplicate_screening"]["automatic_removal_performed"] is False


def test_archive_md5_mismatch_fails_before_load(tmp_path, monkeypatch):
    path, _, _ = fixture_archive(tmp_path, monkeypatch)
    monkeypatch.setattr(medical_data, "DATASET_MD5", "0" * 32)
    with pytest.raises(ValueError, match="published MD5"):
        medical_data.audit_pneumoniamnist(path)


def test_test_split_load_is_rejected():
    with pytest.raises(ValueError, match="non-test partitions"):
        medical_data._load_split(None, "test")
