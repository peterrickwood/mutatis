"""How much is evaluated at once: the same results, computed with less memory held at one time.

Evaluating a function at a batch of points with `jax.vmap` runs all of them together, so the working memory of every
evaluation is held at once. For a Kalman-filter log density that is several MB per point, and libraries batch freely:
blackjax's Pathfinder scores each of its 31 path points with 200 draws, 6,200 evaluations at once, which for the housing model
of stage 4 is 22.2 GB of working memory in one program (XLA's figure, 2026-11-29). `one_at_a_time` makes a function whose
batched evaluation is a loop over the points instead, however deeply it is batched, with the same values and derivatives.

`hessian` is the matrix of second derivatives, computed `batch` directions at a time rather than all at once as
`jax.hessian` does. For the housing model (58 unknowns, one CPU), measured 2026-11-29: all 58 at once, 910 MB of working
memory and 37.6 s; 8 at a time, 183 MB and 32.3 s; 1 at a time, 32 MB and 56.2 s; every result equal to `jax.hessian`'s to
within 4e-12 relative to its largest entry (rounding). The directions are padded to a multiple of `batch`, because an
uneven last batch would be compiled as a second copy of the code.

`in_batches` is for a function called again and again on a growing number of points (the sampler asks, after every block of
draws, which of them count): each new number of points would be a new program to compile, so the points go through one
compiled program of `batch` points, the last batch padded.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_batching import custom_vmap


def one_at_a_time(f):
    """`f` (of one array), but evaluated one point at a time when it is batched by `jax.vmap`, at any depth of batching.
    Values, gradients and Hessians are those of `f`: derivatives are taken of `f` itself, so a batched derivative is
    computed all at once, as usual."""

    @custom_vmap
    def looped(x):
        return f(x)

    @looped.def_vmap
    def rule(axis_size, in_batched, x):
        return jax.lax.map(looped, x), True     # a loop with no batch size: one point at a time, never batched again

    @jax.custom_jvp
    def g(x):
        return looped(x)

    @g.defjvp
    def g_jvp(primals, tangents):
        return jax.jvp(f, primals, tangents)

    return g


def hessian(f, batch: int):
    """The Hessian of `f` (a scalar function of one vector), `batch` directions at a time. Equal to `jax.hessian(f)` up to
    rounding."""
    gradient = jax.grad(f)

    def h(x):
        d = x.shape[0]
        directions = jnp.eye(-(-d // batch) * batch, d, dtype=x.dtype)        # padded with zero directions, dropped below
        columns = jax.lax.map(lambda v: jax.jvp(gradient, (x,), (v,))[1], directions, batch_size=batch)
        return columns[:d].T            # jax.hessian puts the direction of differentiation last

    return h


def in_batches(f, batch: int):
    """`f` (of one point), as a function of many points (the rows of an array), evaluated `batch` rows at a time by one
    compiled program whatever the number of rows. The last batch is padded with copies of the last row, which are dropped.
    Returns a NumPy array with one entry (or row) per point."""
    one_batch = jax.jit(jax.vmap(f))

    def g(points) -> np.ndarray:
        points = np.asarray(points)
        n = points.shape[0]
        if n == 0:
            return np.asarray(one_batch(jnp.zeros((batch,) + points.shape[1:], points.dtype)))[:0]
        padded = np.concatenate([points, np.broadcast_to(points[-1], ((-n) % batch,) + points.shape[1:])])
        return np.concatenate([np.asarray(one_batch(jnp.asarray(padded[i:i + batch]))) for i in range(0, len(padded), batch)])[:n]

    return g
