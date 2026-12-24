"""Tests for the NumPy MLP: the gradients match finite differences and the network learns XOR."""

import numpy as np

from src.nn_from_scratch import forward, gradient_check, init_params, predict, train


def small_problem():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(20, 4))
    y = rng.integers(0, 3, size=20)
    return init_params(4, 6, 3, seed=2), x, y


def test_softmax_rows_sum_to_one():
    p, x, _ = small_problem()
    assert np.allclose(forward(p, x)[2].sum(axis=1), 1.0)


def test_gradient_check_is_below_1e_5_for_all_four_tensors():
    p, x, y = small_problem()
    errors = gradient_check(p, x, y)
    assert set(errors) == {"W1", "b1", "W2", "b2"}
    assert max(errors.values()) < 1e-5, errors
    assert max(errors.values()) < 1e-6  # the measured worst error is far below the limit, so a drift shows up here


def test_the_network_learns_xor():
    x = np.array([[0.0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 1, 1, 0])
    p = init_params(2, 8, 2, seed=0)
    losses = train(p, x, y, lr=0.05, epochs=500)
    assert losses[-1] < 0.01 < losses[0]
    assert (predict(p, x) == y).all()
