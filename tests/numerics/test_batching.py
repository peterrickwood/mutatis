"""Evaluating with less held at once: the same values and derivatives, less working memory."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mutatis.numerics.batching import hessian, in_batches, one_at_a_time
from mutatis.numerics.parallel import working_memory

A = np.random.default_rng(0).normal(size=(7, 7))


def _f(x):
    return jnp.sum(jnp.sin(x) * x**2) + (x @ A @ x) ** 2 / 10


def test_one_at_a_time_gives_the_same_values_and_derivatives_at_any_depth_of_batching():
    g = one_at_a_time(_f)
    xs = np.random.default_rng(1).normal(size=(5, 6, 7))
    np.testing.assert_allclose(jax.jit(jax.vmap(jax.vmap(g)))(xs), jax.vmap(jax.vmap(_f))(xs), rtol=1e-13)
    x = xs[0, 0]
    np.testing.assert_array_equal(jax.grad(g)(x), jax.grad(_f)(x))
    value, gradient = jax.jit(jax.value_and_grad(g))(x)
    np.testing.assert_allclose(value, _f(x), rtol=1e-14)
    np.testing.assert_allclose(gradient, jax.grad(_f)(x), rtol=1e-13)
    np.testing.assert_allclose(jax.vmap(jax.grad(g))(xs[0]), jax.vmap(jax.grad(_f))(xs[0]), rtol=1e-13)
    np.testing.assert_allclose(jax.hessian(g)(x), jax.hessian(_f)(x), rtol=1e-12)


def test_one_at_a_time_holds_one_evaluation_s_working_memory_however_many_points():
    def needy(x):
        return jnp.sum(jnp.cumsum(jnp.outer(x, x), axis=0)[-1])   # a 200 x 200 matrix held while evaluating: 320 kB

    points = np.ones((1000, 200))
    together = working_memory(jax.jit(jax.vmap(needy)).lower(points).compile())
    looped = working_memory(jax.jit(jax.vmap(one_at_a_time(needy))).lower(points).compile())
    print(f"\n   1,000 points: {together / 2**20:.1f} MB together, {looped / 2**20:.2f} MB one at a time")
    assert together >= 1000 * 200 * 200 * 8 and looped < together / 100


@pytest.mark.parametrize("batch", [1, 3, 7, 8])
def test_the_hessian_in_batches_of_directions_equals_jax_s(batch):
    x = np.random.default_rng(2).normal(size=7)
    np.testing.assert_allclose(jax.jit(hessian(_f, batch))(x), jax.hessian(_f)(x), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n", [0, 1, 7, 8, 19])
def test_in_batches_gives_each_point_s_value_with_one_compiled_program(n):
    compiled = []

    def f(x):
        compiled.append(1)          # runs when the function is traced, so once for each program compiled
        return jnp.sum(x**2) > 1.0

    points = np.random.default_rng(n).normal(size=(n, 3))
    g = in_batches(f, 8)
    np.testing.assert_array_equal(g(points), np.sum(points**2, axis=1) > 1.0)
    np.testing.assert_array_equal(g(points[: n // 2]), np.sum(points[: n // 2] ** 2, axis=1) > 1.0)
    assert len(compiled) == 1
