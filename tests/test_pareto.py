
import itertools

import pytest

from medpareto.pareto import (
    ModelCost,
    dominates,
    pareto_frontier,
)


def cost(model_id, size, latency):

    return ModelCost(
        model_id=model_id,
        size_bytes=size,
        p95_latency_ms=latency,
    )


def test_strict_dominance():

    a = cost("A", 10, 10)
    b = cost("B", 20, 20)

    assert dominates(a, b)
    assert not dominates(b, a)


def test_equal_size_dominance():

    assert dominates(
        cost("A", 10, 5),
        cost("B", 10, 10),
    )


def test_equal_latency_dominance():

    assert dominates(
        cost("A", 5, 10),
        cost("B", 10, 10),
    )


def test_equal_objectives_no_dominance():

    a = cost("A", 10, 10)
    b = cost("B", 10, 10)

    assert not dominates(a, b)
    assert not dominates(b, a)


def test_tradeoff_no_dominance():

    a = cost("A", 10, 20)
    b = cost("B", 20, 10)

    assert not dominates(a, b)
    assert not dominates(b, a)


def test_self_dominance_false():

    a = cost("A", 10, 10)

    assert not dominates(a, a)


def test_transitivity():

    a = cost("A", 10, 10)
    b = cost("B", 20, 20)
    c = cost("C", 30, 30)

    assert dominates(a, b)
    assert dominates(b, c)
    assert dominates(a, c)


def test_empty_frontier():

    assert pareto_frontier({}) == ()


def test_single_model_frontier():

    assert pareto_frontier({
        "A": cost("A", 10, 10),
    }) == ("A",)


def test_known_frontier():

    costs = {
        "A": cost("A", 12, 28),
        "B": cost("B", 19, 18),
        "C": cost("C", 27, 12),
        "D": cost("D", 24, 32),
    }

    assert pareto_frontier(costs) == (
        "A", "B", "C"
    )


def test_single_dominant_model():

    costs = {
        "A": cost("A", 10, 10),
        "B": cost("B", 20, 20),
        "C": cost("C", 30, 30),
    }

    assert pareto_frontier(costs) == ("A",)


def test_all_nondominated():

    costs = {
        "A": cost("A", 10, 30),
        "B": cost("B", 20, 20),
        "C": cost("C", 30, 10),
    }

    assert pareto_frontier(costs) == (
        "A", "B", "C"
    )


def test_equal_cost_models_preserved():

    costs = {
        "A": cost("A", 10, 10),
        "B": cost("B", 10, 10),
    }

    assert pareto_frontier(costs) == (
        "A", "B"
    )


def test_frontier_order_invariance():

    costs = {
        "A": cost("A", 12, 28),
        "B": cost("B", 19, 18),
        "C": cost("C", 27, 12),
        "D": cost("D", 24, 32),
    }

    expected = pareto_frontier(costs)

    for order in itertools.permutations(costs):

        reordered = {
            key: costs[key]
            for key in order
        }

        assert pareto_frontier(
            reordered
        ) == expected


@pytest.mark.parametrize(
    "size",
    [0, -1, 1.5, True, "100"],
)
def test_invalid_size(size):

    with pytest.raises(ValueError):

        cost("A", size, 10)


@pytest.mark.parametrize(
    "latency",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
        True,
        "10",
    ],
)
def test_invalid_latency(latency):

    with pytest.raises(ValueError):

        cost("A", 100, latency)


@pytest.mark.parametrize(
    "model_id",
    ["", " ", None, 123],
)
def test_invalid_model_id(model_id):

    with pytest.raises(ValueError):

        cost(model_id, 100, 10)


def test_cost_identifier_mismatch():

    with pytest.raises(ValueError):

        pareto_frontier({
            "A": cost("B", 100, 10),
        })


def test_invalid_cost_object():

    with pytest.raises(ValueError):

        pareto_frontier({
            "A": None,
        })


def test_exhaustive_frontier_verification():

    grid = list(itertools.product(
        [1, 2, 3],
        [1, 2, 3],
    ))

    for points in itertools.product(
        grid, repeat=3
    ):

        costs = {
            str(i): cost(str(i), size, latency)
            for i, (size, latency)
            in enumerate(points)
        }

        frontier = set(
            pareto_frontier(costs)
        )

        # Every frontier member must be nondominated.

        for model_id in frontier:

            assert not any(
                dominates(other, costs[model_id])
                for other_id, other in costs.items()
                if other_id != model_id
            )

        # Every excluded point must be dominated
        # by at least one frontier member.

        for model_id in set(costs) - frontier:

            assert any(
                dominates(
                    costs[front_id],
                    costs[model_id],
                )
                for front_id in frontier
            )
