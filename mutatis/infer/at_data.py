"""The likelihood computed block by block, with every value read from the data (decision 87).

Each block's part is the density of the block's own outputs given everything else its equations use, all of it read from the
data as given. The block's shocks follow from its equations at the data, as in `mutatis.infer.regression` (decision 44); the
density of its outputs is then the shocks' density times the change of variables from shocks to outputs, within the block
alone. The likelihood is the product of the blocks' parts. This is how models built equation by equation are estimated.

It equals the joint likelihood of the whole model when no blocks depend on each other's current values in a circle. When
some do, the joint likelihood has a term for how they determine each other within the period, and this one does not: it is
then a different (limited-information) likelihood, the one equation-by-equation estimation uses.

Conditions, checked on the model: no expectation terms and no long-run blocks; every variable can be read from the data
(observed exactly, or a lag of something observed or fed); each block has as many shocks as equations, or none; the shocks
enter the equations as a straight line; each shock belongs to one block.

A block uses the periods in which every value its equations need is present and which lie inside its own sample, if the
specification gives it one (one span of quarters, or several for a sample with gaps). A block without shocks (an identity) adds nothing to the likelihood; how far its equations are
from holding at the data is reported by `identity_gaps`.
"""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from mutatis import _jax_config  # noqa: F401
from mutatis.compile.system import System, linear_in_shocks
from mutatis.measure.data import Arranged, data_states


class NotReadable(ValueError):
    pass


@dataclass(frozen=True)
class BlockAtData:
    block: str
    outputs: np.ndarray           # positions of its outputs among the variables
    shock_keys: tuple[str, ...]
    shock_positions: np.ndarray   # positions of its shocks in the flat shock vector, in the order of `shock_keys`
    parameters: tuple[str, ...]   # the parameters its equations and its shocks' distributions refer to
    periods: np.ndarray           # the periods it uses, counted from the first period the model explains
    residual: Callable            # (now, lag, shocks, outside, params) -> its equations' rows


@dataclass(frozen=True)
class AtData:
    dates: tuple[str, ...]        # the periods the model explains
    now: np.ndarray               # (periods, variables): the state read from the data, missing values as zero
    previous: np.ndarray
    outside: np.ndarray
    blocks: tuple[BlockAtData, ...]   # every block except the copies of lags, in the specification's order

    @property
    def stochastic(self) -> tuple[BlockAtData, ...]:
        return tuple(b for b in self.blocks if len(b.shock_positions))


def read_at_data(system: System, data: Arranged) -> AtData:
    if system.has_expectations:
        raise NotReadable("a model with expectations of future values cannot be read block by block at the data")
    if system.long_run is not None:
        raise NotReadable("long-run blocks are not supported when the likelihood is computed block by block, for now")
    states = data_states(system, data.observed, data.outside)
    if states is None:
        raise NotReadable("every variable must be read from the data: observed exactly, or a lag of something observed or fed")
    now, previous = states
    first = system.presample
    outside, dates = data.outside[first:], data.dates[first:]
    order = {date: i for i, date in enumerate(dates)}
    owners: dict[str, str] = {}
    blocks = []
    for label in dict.fromkeys(e.block for e in system.equations):
        if label == "auxiliary":
            continue
        uses = system.block_uses(label)
        outputs = np.array([system.variable_labels.index(v) for v in system.outputs_by_block[label]], dtype=int)
        positions = np.concatenate([system.layout.shocks[key].positions.reshape(-1) for key in uses.shocks]).astype(int) if uses.shocks else np.zeros(0, dtype=int)
        if len(positions) not in (0, len(outputs)):
            raise NotReadable(f"block {label} has {len(positions)} shocks for {len(outputs)} equations: it needs as many, or none")
        for key in uses.shocks:
            if owners.setdefault(key, label) != label:
                raise NotReadable(f"the shock {key} is used by blocks {owners[key]} and {label}: each shock must belong to one block")
        if not all(linear_in_shocks(e.expr) for e in system.equations if e.block == label):
            raise NotReadable(f"block {label}'s shocks do not enter its equations as a straight line")
        usable = ~np.isnan(now[:, uses.now]).any(axis=1) & ~np.isnan(previous[:, uses.lag]).any(axis=1) & ~np.isnan(outside[:, uses.outside]).any(axis=1)
        if label in system.block_samples:
            inside = np.zeros(len(dates), dtype=bool)
            for span_first, span_last in system.block_samples[label]:
                for bound in (span_first, span_last):
                    if bound is not None and bound not in order:
                        raise NotReadable(f"block {label}'s sample: the quarter {bound} is not among the periods the model explains ({dates[0]} to {dates[-1]})")
                inside[(0 if span_first is None else order[span_first]):(len(dates) if span_last is None else order[span_last] + 1)] = True
            usable &= inside
        if len(positions) and not usable.any():
            raise NotReadable(f"block {label} has no period in which every value its equations need is present")
        blocks.append(BlockAtData(label, outputs, uses.shocks, positions, uses.parameters, np.flatnonzero(usable), system.block_residual(label)))
    return AtData(tuple(dates), np.nan_to_num(now), np.nan_to_num(previous), np.nan_to_num(outside), tuple(blocks))


def block_shocks(system: System, at: AtData, block: BlockAtData, params: dict):
    """One block's shocks in each of its periods, read from its equations at the data, and the log of the change of variables
    from those shocks to the block's outputs: (shocks (periods, k), log Jacobian (periods,))."""
    n_shocks, outputs, positions = len(system.shock_labels), block.outputs, block.shock_positions

    def period(now, lag, outside):
        def rows(own, shocks):
            return block.residual(now.at[outputs].set(own), lag, jnp.zeros(n_shocks).at[positions].set(shocks), outside, params)

        at_zero = rows(now[outputs], jnp.zeros(len(positions)))
        by_outputs, by_shocks = jax.jacfwd(rows, argnums=(0, 1))(now[outputs], jnp.zeros(len(positions)))
        return -jnp.linalg.solve(by_shocks, at_zero), jnp.linalg.slogdet(by_outputs)[1] - jnp.linalg.slogdet(by_shocks)[1]

    t = block.periods
    return jax.vmap(period)(jnp.asarray(at.now[t]), jnp.asarray(at.previous[t]), jnp.asarray(at.outside[t]))


def _shock_log_prob(system: System, block: BlockAtData, params: dict, shocks):
    """Log density of one block's shocks over its periods: (periods,)."""
    full = jnp.zeros((shocks.shape[0], len(system.shock_labels))).at[:, block.shock_positions].set(shocks)
    total = jnp.zeros(shocks.shape[0])
    for key in block.shock_keys:
        info = system.shocks[key]
        values = full[:, system.layout.shocks[key].positions.reshape(-1)].reshape((shocks.shape[0], *info.shape))
        log_prob = info.distribution.build(params).log_prob(values)
        total = total + log_prob.reshape(shocks.shape[0], -1).sum(axis=1)
    return total


def log_likelihood_by_block(system: System, at: AtData, params: dict) -> dict:
    """Each block's part of the log likelihood (blocks with shocks only); minus infinity where it is not finite."""
    parts = {}
    for block in at.stochastic:
        shocks, log_jacobian = block_shocks(system, at, block, params)
        value = jnp.sum(_shock_log_prob(system, block, params, shocks) + log_jacobian)
        parts[block.block] = jnp.where(jnp.isfinite(value), value, -jnp.inf)
    return parts


def log_likelihood(system: System, at: AtData, params: dict):
    return sum(log_likelihood_by_block(system, at, params).values(), jnp.zeros(()))


def identity_gaps(system: System, at: AtData, params: dict) -> dict[str, float]:
    """For each block without shocks: the largest amount by which one of its equations fails to hold at the data, over the
    periods in which every value it needs is present (NaN if there is none)."""
    zero = jnp.zeros(len(system.shock_labels))
    gaps = {}
    for block in at.blocks:
        if len(block.shock_positions):
            continue
        t = block.periods
        rows = jax.vmap(lambda now, lag, outside: block.residual(now, lag, zero, outside, params))(jnp.asarray(at.now[t]), jnp.asarray(at.previous[t]), jnp.asarray(at.outside[t]))
        gaps[block.block] = float(jnp.max(jnp.abs(rows))) if len(t) else float("nan")
    return gaps
