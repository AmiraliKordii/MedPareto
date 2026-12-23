import numpy as np

from experiments.wp5_locked_test import descriptive_metrics, duplicate_audit


def test_locked_duplicate_policy_retains_first_and_excludes_cross_matches():
    rng = np.random.default_rng(42)
    source, a, b = rng.integers(0, 256, size=(3, 128, 128), dtype=np.uint8)
    non_test = {"train": (source[None], np.array([0])), "val": (b[None], np.array([1]))}
    test = np.stack([source, a, a, b])
    y = np.array([0, 1, 1, 0])
    audit = duplicate_audit(non_test, test, y)
    assert {x["test_index"] for x in audit["integrity_sensitivity_exclusions"]} == {0, 2, 3}
    assert len(audit["cross_exact_pairs"]) == 2
    assert audit["cross_exact_pairs"][1]["label_conflict"]


def test_locked_descriptive_metrics_and_bounds_policy():
    labels = np.array([0, 0, 1, 1]); scores = np.array([.1, .6, .9, .8])
    result = descriptive_metrics(labels, scores, .5)
    assert result["confusion"] == {"tp": 2, "fn": 0, "tn": 1, "fp": 1}
    assert result["sensitivity"] == 1 and result["specificity"] == .5 and result["accuracy"] == .75 and result["auroc"] == 1
    assert "sensitivity_one_sided_95_lower" in result
    assert "sensitivity_one_sided_95_lower" not in descriptive_metrics(labels, scores, .5, include_bounds=False)
