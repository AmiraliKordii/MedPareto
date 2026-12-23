import json

import numpy as np
import pytest

from medpareto.medical_reference import (
    binary_auc, choose_youden_threshold, fit_normalization,
    load_development_package, normalize_images, sha256_file,
)


def test_youden_tie_prefers_higher_sensitivity():
    result = choose_youden_threshold([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6])
    assert result["threshold"] == 0.7
    assert result["sensitivity"] == 1
    assert result["specificity"] == 0.5
    assert result["youden_j"] == 0.5


def test_youden_tie_prefers_lower_threshold_and_treats_equal_scores_together():
    result = choose_youden_threshold([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5])
    assert result["threshold"] == 0
    assert result["tp"] == result["fp"] == 2
    assert result["youden_j"] == 0


@pytest.mark.parametrize("labels,scores,expected", [
    ([0, 0, 1, 1], [.1, .2, .8, .9], 1),
    ([0, 1], [.5, .5], .5),
    ([1, 0, 1, 0], [.9, .8, .7, .6], .75),
    ([0, 1], [.9, .1], 0),
])
def test_empirical_auc(labels, scores, expected):
    assert binary_auc(labels, scores) == expected


@pytest.mark.parametrize("labels,scores", [([0, 0], [.1, .2]), ([0, 1], [.1, np.nan]), ([0, 1], [-.1, .2]), ([0, 1], [.1])])
def test_invalid_scores_fail_closed(labels, scores):
    with pytest.raises(ValueError):
        choose_youden_threshold(labels, scores)


def make_package(tmp_path, *, extra_selection_array=False, overlap=False):
    arrays = {}
    subsets = {}
    for i, name in enumerate(("fit", "monitor", "threshold")):
        arrays[f"{name}_images"] = np.stack((np.zeros((128, 128), dtype=np.uint8), np.full((128, 128), 255, dtype=np.uint8)))
        arrays[f"{name}_labels"] = np.array([0, 1], dtype=np.int8)
        subsets[name] = {"unit_ids": [f"train:{2*i}", f"train:{2*i+1}"], "class_counts": {"0": 1, "1": 1}}
    subsets["selection"] = {"unit_ids": ["train:0" if overlap else "val:0", "val:1"], "class_counts": {"0": 1, "1": 1}}
    if extra_selection_array:
        arrays["selection_images"] = arrays["fit_images"]
    package = tmp_path / "development.npz"
    np.savez(package, **arrays)
    manifest = tmp_path / "partition.json"
    manifest.write_text(json.dumps({
        "protocol_version": "2.1", "development_package_sha256": sha256_file(package),
        "partition_mode": "prospective", "investigator_choice_date": "2026-12-20",
        "locked_test": {"arrays_decoded": False}, "potential_duplicate_grouping": {"cross_used_subset_group_count": 0},
        "subsets": subsets,
    }), encoding="utf-8")
    return package, manifest


def test_development_only_package_and_fit_normalization(tmp_path):
    package, manifest = make_package(tmp_path)
    data, _ = load_development_package(package, manifest)
    assert set(data) == {"fit", "monitor", "threshold"}
    mean, std = fit_normalization(data["fit"][0])
    assert (mean, std) == (.5, .5)
    np.testing.assert_array_equal(normalize_images(data["fit"][0], mean, std)[:, 0, 0, 0], [-1, 1])


def test_no_selection_overlap(tmp_path):
    package, manifest = make_package(tmp_path, overlap=True)
    with pytest.raises(ValueError, match="disjoint"):
        load_development_package(package, manifest)


def test_training_rejects_archive_containing_selection_data(tmp_path):
    package, manifest = make_package(tmp_path, extra_selection_array=True)
    with pytest.raises(ValueError, match="only fit"):
        load_development_package(package, manifest)


def test_development_archive_hash_mismatch(tmp_path):
    package, manifest = make_package(tmp_path)
    with package.open("ab") as archive:
        archive.write(b"tampered")
    with pytest.raises(ValueError, match="does not match"):
        load_development_package(package, manifest)


def test_training_rejects_missing_partition_approval(tmp_path):
    package, manifest = make_package(tmp_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    del payload["investigator_choice_date"]
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="investigator"):
        load_development_package(package, manifest)
