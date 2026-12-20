"""Held-out targets from Google's Inference Gym (Apache-2.0; github.com/tensorflow/probability, spinoffs/inference_gym).

They are in the long suite only, and the sampler's rules are never tuned on them: they check that what works on our own
targets also works on problems we did not choose. Each one is wrapped as contract 2, like the other targets:

- A Bayesian model (prior and likelihood given separately) keeps them separate, so that the ladder can temper the likelihood.
  The unknowns are the Inference Gym's own unconstrained ones: its bijector maps them to the model's values, and the prior
  includes the bijector's log Jacobian.
- A plain density (Banana, IllConditionedGaussian, NealsFunnel) is treated as our density targets are: a normal prior
  covering it, and the likelihood density / prior, so that the posterior is the density. These densities are normalised, so
  the true log evidence is 0; for the Bayesian models it is not known.

The reference is the Inference Gym's ground truth for its "identity" transformation: the mean and standard deviation of each
model value, from exact formulas or long runs (with their own standard errors, checked to be small in tests/benchmarks). One
target's reference is computed here instead (`EXACT`): for Brownian motion with unknown scales the Gym's values, from its long
runs, are wrong (27 of its 32 means are more than 3 of its own standard errors from the exact ones, up to 18; decision 135). The
quantities compared with it are that same transformation of each draw, because its order is not always the unknowns' order:
for a model with named parts it lists the parts by name, alphabetically (Brownian motion with unknown scales: innovation
scale, locations, observation scale; the unknowns: innovation scale, observation scale, locations).

Inference Gym models are written in 32-bit floats (except the log-Gaussian Cox process); the wrapper evaluates them at
32-bit precision and returns 64-bit values. This needs the `benchmarks` extra: `pip install -e ".[benchmarks]"` (TensorFlow
Probability's nightly build, because its last release does not work with JAX 0.12).
"""

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.samplers.targets import GYM, DensityTarget, Reference, Target

GROUP = "Inference Gym (held out)"


def _gym():
    try:
        from inference_gym import using_jax as gym
    except ImportError as error:
        raise ImportError("the Inference Gym targets need the benchmarks extra: pip install -e \".[benchmarks]\"") from error
    return gym


def _raw_key(key):
    """TensorFlow Probability's sampling wants a raw key (two 32-bit words), not a typed JAX key."""
    return jax.random.key_data(key) if jnp.issubdtype(key.dtype, jax.dtypes.prng_key) else key


class _Wrapped:
    """The parts shared by both kinds: the flat model, its bijector, its precision and its ground truth."""

    def _wrap(self, name: str):
        gym = _gym()
        class_name, self.description = GYM[name]
        self.name, self.group = name, GROUP
        self.model = getattr(gym.targets, class_name)()
        self.flat = gym.targets.VectorModel(self.model, flatten_sample_transformations=True)
        self.bijector = self.flat.default_event_space_bijector
        self.dtype = self.flat.dtype
        self.size = int(np.prod(self.flat.event_shape))
        truth = self.identity = self.flat.sample_transformations["identity"]
        self.truth_mean = np.asarray(truth.ground_truth_mean, dtype=float)
        self.truth_sd = np.asarray(truth.ground_truth_standard_deviation, dtype=float)
        se = getattr(truth, "ground_truth_mean_standard_error", None)
        self.truth_mean_se = None if se is None else np.asarray(se, dtype=float)

    def _x(self, z):
        """Model values from the unconstrained unknowns, at the model's precision; and the log Jacobian of that map."""
        z = jnp.asarray(z).astype(self.dtype)
        return self.bijector(z), self.bijector.forward_log_det_jacobian(z)

    def quantities(self, z: np.ndarray) -> np.ndarray:
        """The model values the ground truth describes, in its order (see the module's description)."""
        return np.asarray(jax.vmap(lambda u: self.identity(self._x(u)[0]))(jnp.asarray(z)), dtype=float)

    def _reference(self, log_evidence: float, source: str) -> Reference:
        names = tuple(f"x[{i}]" for i in range(self.size))
        return Reference(names, self.truth_mean, self.truth_sd, (None,) * self.size, log_evidence, source)


def brownian_motion_given_scales(observed: np.ndarray):
    """Brownian motion with unknown scales, its locations integrated out by formula. Given the two scales the locations are
    normal (locs[0] ~ N(0, innovation), each step adds N(0, innovation), each observed one is seen with N(0, observation)
    noise), so the observations are normal with covariance innovation^2 C + observation^2 I, where C[s, t] = min(s, t) + 1
    counts the steps two locations share. Returns `log_posterior(z)`, the log posterior density of z = the logarithms of
    the innovation and observation scales (each lognormal(0, 2) a priori, so normal(0, 2) in z), and `locations(z)`, the
    means and variances of the locations given the scales and the observations."""
    from jax.scipy.stats import multivariate_normal, norm

    seen = np.isfinite(observed)
    steps = np.arange(1.0, len(observed) + 1.0)
    shared = jnp.asarray(np.minimum.outer(steps, steps))
    shared_seen, shared_with_seen, y = shared[seen][:, seen], shared[:, seen], jnp.asarray(observed[seen])

    def covariance(z):
        return jnp.exp(2.0 * z[0]) * shared_seen + jnp.exp(2.0 * z[1]) * jnp.eye(len(y))

    def log_posterior(z):
        return norm.logpdf(z[0], 0.0, 2.0) + norm.logpdf(z[1], 0.0, 2.0) + multivariate_normal.logpdf(y, jnp.zeros(len(y)), covariance(z))

    def locations(z):
        innovation2 = jnp.exp(2.0 * z[0])
        gain = innovation2 * jnp.linalg.solve(covariance(z), shared_with_seen.T).T          # (locations, observations)
        return gain @ y, innovation2 * (jnp.diag(shared) - jnp.sum(gain * shared_with_seen, axis=1))

    return log_posterior, locations


def brownian_motion_observations(target) -> np.ndarray:
    """The Gym's own data for the target (NaN where a location is not observed), from the model's module in JAX form: the
    model object does not expose them."""
    import sys
    data = sys.modules[type(target.model).__module__].data
    return np.asarray(data.brownian_motion_missing_middle_observations()["observed_locs"], dtype=float)


def _brownian_motion_exact(target, n_points: int = 401) -> Reference:
    """The exact answer, with no sampler: the locations by formula, the two scales on a grid. In the Gym's order: innovation
    scale, locations, observation scale."""
    from benchmarks.samplers.quadrature import grid_posterior

    observed = brownian_motion_observations(target)
    log_posterior, locations = brownian_motion_given_scales(observed)
    g = grid_posterior(log_posterior, lambda k, values: np.exp(values), np.array([[-2.0, -2.0], [0.0, 0.0]]), n_points, given=locations)
    cdfs = (lambda x: g.cdf(0, x),) + (None,) * len(observed) + (lambda x: g.cdf(1, x),)
    return Reference(tuple(f"x[{i}]" for i in range(target.size)), np.concatenate([g.mean[:1], g.other_mean, g.mean[1:]]),
                     np.concatenate([g.sd[:1], g.other_sd, g.sd[1:]]), cdfs, float("nan"),
                     f"exact: the locations integrated out by formula, the two scales on a grid ({n_points} points per axis, reaching ±{g.width:.0f} sds); "
                     "the Inference Gym's own ground truth is wrong for this target (evidence not reported)")


EXACT = {"gym_brownian_motion_unknown_scales": _brownian_motion_exact}   # targets whose reference is computed here, not taken from the Gym


class GymBayesian(_Wrapped, Target):
    def __init__(self, name: str):
        self._wrap(name)
        if name in EXACT:
            self.reference, self.truth_mean_se = EXACT[name](self), None
        else:
            self.reference = self._reference(float("nan"), "Inference Gym ground truth (evidence unknown)")

    def log_prior(self, z):
        x, log_jacobian = self._x(z)
        prior = self.model.prior_distribution().log_prob(self.flat.vector_event_to_structured(x))
        return (prior + log_jacobian).astype(jnp.float64)

    def log_likelihood(self, z):
        x, _ = self._x(z)
        return jnp.asarray(self.model.log_likelihood(self.flat.vector_event_to_structured(x))).astype(jnp.float64)

    def draw_prior(self, key):
        x = self.flat.structured_event_to_vector(self.model.prior_distribution().sample(seed=_raw_key(key)))
        return jnp.asarray(self.bijector.inverse(x)).astype(jnp.float64)


class GymDensity(_Wrapped, DensityTarget):
    c = 0.0

    def __init__(self, name: str):
        self._wrap(name)
        self._set_prior(self.truth_mean, self.truth_sd)
        self.reference = self._reference(0.0, "Inference Gym ground truth; normalised density, so log evidence 0")

    def log_density(self, z):
        x, log_jacobian = self._x(z)
        return (self.flat.unnormalized_log_prob(x) + log_jacobian).astype(jnp.float64)


def build(name: str) -> Target:
    gym = _gym()
    model_class = getattr(gym.targets, GYM[name][0])
    return GymBayesian(name) if issubclass(model_class, gym.targets.BayesianModel) else GymDensity(name)
