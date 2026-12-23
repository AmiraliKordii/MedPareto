import numpy as np

from experiments.wp5_joint_power import bound_pass, holm_signals, population_correctness
from medpareto.select import holm_correction
from medpareto.stats import PairedCounts, paired_difference_pvalue


def test_vector_holm_matches_existing_step_down():
    raw = np.array([[.001, .02, .04, .6], [.02, .02, .02, .02], [.001, .001, .02, .03], [.0125, .0125, .025, .05]])
    levels = .05 / np.arange(4, 0, -1)
    actual = holm_signals(raw[:, :, None] <= levels)
    expected = [[value.significant for value in holm_correction({str(i): p for i, p in enumerate(row)}).values()] for row in raw]
    np.testing.assert_array_equal(actual, expected)


def test_planning_bound_matches_primary_at_representative_counts():
    n = 750
    plus = np.array([0, 3, 10, 20, 40])
    minus = np.array([0, 6, 10, 10, 50])
    for boundary in (-.03, .03):
        for alpha in (.0125, .05):
            actual = bound_pass(plus, minus, n, alpha, boundary, 1e-12)
            expected = [paired_difference_pvalue(PairedCounts(n-int(p)-int(m), 0, int(p), int(m)), boundary) <= alpha for p, m in zip(plus, minus)]
            np.testing.assert_array_equal(actual, expected)


def test_hypothetical_joint_distribution_marginals():
    patterns, probs = population_correctness(.05, .85, 3)
    np.testing.assert_allclose(probs.sum(), 1)
    np.testing.assert_allclose(probs @ patterns, [.85] * 4)
    np.testing.assert_allclose(probs @ (patterns[:, 1:] != patterns[:, :1]), [.05] * 3)
