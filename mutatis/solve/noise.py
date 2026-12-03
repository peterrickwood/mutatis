"""The noise of a solved model: its shocks' and measurement errors' distributions, and everything contract 1 asks about
them. Shared by every kind of solved model, since none of it depends on how the model was solved."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mutatis import _jax_config  # noqa: F401
from mutatis.compile.system import System
from mutatis.dist import MultivariateNormal
from mutatis.solve.contract import GaussianNoise, SolvedModel


class Noisy(SolvedModel):
    """The part of contract 1 about shocks and measurement errors, from their distributions."""

    shock_dists: tuple
    shock_positions: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    shock_shapes: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    error_dists: tuple
    all_gaussian: bool = eqx.field(static=True)

    def shock_log_prob(self, shocks):
        total = jnp.zeros(())
        for dist, positions, shape in zip(self.shock_dists, self.shock_positions, self.shock_shapes):
            values = shocks[np.array(positions, dtype=int)].reshape(shape)
            total = total + jnp.sum(dist.log_prob(values))
        return total

    def sample_shocks(self, key, n_periods):
        k = sum(len(p) for p in self.shock_positions)
        out = jnp.zeros((n_periods, k))
        for dist, positions, shape, subkey in zip(self.shock_dists, self.shock_positions, self.shock_shapes, jax.random.split(key, len(self.shock_dists))):
            draws = dist.sample(subkey, (n_periods,)) if dist.event_shape else dist.sample(subkey, (n_periods, *shape))
            out = out.at[:, np.array(positions, dtype=int)].set(draws.reshape(n_periods, -1))
        return out

    def _slots(self):
        return zip(self.shock_dists, (np.array(p, dtype=int) for p in self.shock_positions), self.shock_shapes)

    def shocks_from_standard(self, standard):
        shocks = jnp.zeros_like(standard)
        for dist, index, shape in self._slots():
            shocks = shocks.at[index].set(jnp.reshape(dist.from_standard(standard[index].reshape(shape)), -1))
        return shocks

    def standard_log_prob(self, standard):
        return sum(jnp.sum(dist.standard().log_prob(standard[index].reshape(shape))) for dist, index, shape in self._slots())

    def sample_standard(self, key, n_periods):
        k = sum(len(p) for p in self.shock_positions)
        out = jnp.zeros((n_periods, k))
        for (dist, index, shape), subkey in zip(self._slots(), jax.random.split(key, len(self.shock_dists))):
            standard = dist.standard()
            draws = standard.sample(subkey, (n_periods,)) if standard.event_shape else standard.sample(subkey, (n_periods, *shape))
            out = out.at[:, index].set(draws.reshape(n_periods, -1))
        return out

    def error_log_prob(self, observed, predicted):
        total = jnp.zeros(())
        for i, dist in enumerate(self.error_dists):
            if dist is None:
                continue
            seen = ~jnp.isnan(observed[i])
            total = total + jnp.where(seen, dist.log_prob(jnp.where(seen, observed[i] - predicted[i], 0.0)), 0.0)
        return total

    def sample_errors(self, key, n_periods):
        columns = [jnp.zeros(n_periods) if dist is None else dist.sample(jax.random.fold_in(key, i), (n_periods,)) for i, dist in enumerate(self.error_dists)]
        return jnp.stack(columns, axis=1) if columns else jnp.zeros((n_periods, 0))

    def gaussian_noise(self):
        if not self.all_gaussian:
            return None
        cov = shock_covariance(self.shock_dists, self.shock_positions, self.shock_shapes)
        error_variance = jnp.array([0.0 if dist is None else dist.scale ** 2 for dist in self.error_dists]) if self.error_dists else jnp.zeros(0)
        return GaussianNoise(cov, error_variance)


def shock_covariance(shock_dists, positions, shapes):
    """The covariance of one period's shocks, all normal with mean zero, over the flat shock vector."""
    k = sum(len(p) for p in positions)
    cov = jnp.zeros((k, k))
    for dist, where, shape in zip(shock_dists, positions, shapes):
        index = np.array(where, dtype=int)
        block = dist.cov if isinstance(dist, MultivariateNormal) else jnp.diag(jnp.broadcast_to(jnp.asarray(dist.scale) ** 2, shape).reshape(-1))
        cov = cov.at[np.ix_(index, index)].set(block)
    return cov


def noise_of(system: System, params: dict) -> dict:
    """The fields of `Noisy` for a compiled system at given parameter values."""
    shock_dists, positions, shapes = [], [], []
    for info in system.shocks.values():
        shock_dists.append(info.distribution.build(params))
        positions.append(tuple(int(i) for i in system.layout.shocks[info.key].positions.reshape(-1)))
        shapes.append(info.shape)
    error_dists = tuple(None if o.error is None else o.error.build(params) for o in system.observations)
    all_gaussian = all(s.distribution.gaussian for s in system.shocks.values()) and all(o.error is None or o.error.gaussian for o in system.observations)
    return {"shock_dists": tuple(shock_dists), "shock_positions": tuple(positions), "shock_shapes": tuple(shapes), "error_dists": error_dists,
            "all_gaussian": all_gaussian}
