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
model value, from exact formulas or long runs (with their own standard errors, checked to be small in tests/benchmarks). Two
targets' references are computed here instead, wholly or in part (`REPLACED`), because the Gym's values, from its long runs,
are wrong. Brownian motion with unknown scales: 27 of its 32 means are more than 3 of its own standard errors from the exact
ones, up to 18 (decision 135); the whole reference is the exact answer. The small stochastic volatility model: the Gym's spread
of the mean log volatility is 17% too small (decision 141); that one quantity's mean and spread are computed here, and the
other 102 are the Gym's. The quantities compared with a reference are that same transformation of each draw, because its order
is not always the unknowns' order:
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


def stochastic_volatility_given_log_volatilities(log_volatilities):
    """The stochastic volatility model's three hyperparameters given its hidden log volatilities h: the data do not enter
    (they bear on the hyperparameters only through h), so their distribution is the prior times the density of h as a
    first-order autoregression: h[0] ~ N(mu, sigma^2 / (1 - phi^2)), h[t] ~ N(mu + phi (h[t-1] - mu), sigma^2), with
    (phi + 1) / 2 ~ Beta(20, 1.5), mu ~ Cauchy(0, 5), sigma ~ half-Cauchy(0, 2). mu's Cauchy prior is written as a normal
    with variance 25 / s^2, s half-normal, so that mu, normal given the rest, is integrated out by formula.

    Returns `log_density(u)` and `mean_log_volatility(u)` for u = (log of (1 - phi) / (1 + phi), log sigma, log s); the
    first is in terms of 1 - phi because the density falls off slowly towards phi = 1, and 1 - phi keeps its digits there:
    `log_density` is the log of the joint density of u and h with mu integrated out (every constant kept: it is the model's
    prior density of phi, sigma and h, in u's coordinates, once log s is integrated out too); `mean_log_volatility` is the
    mean and variance of mu given u and h. They are what `grid_posterior` takes, as `log_posterior` and `given`."""
    from jax.scipy.special import betaln

    h = jnp.asarray(log_volatilities, dtype=float)
    n = h.shape[0]
    first, now, before = h[0], h[1:], h[:-1]

    def parts(u):
        gap = 2.0 * jax.nn.sigmoid(u[0])                                             # 1 - phi
        phi, sigma, s = 1.0 - gap, jnp.exp(u[1]), jnp.exp(u[2])
        stationary = gap * (2.0 - gap)                                               # 1 - phi^2
        steps = now - phi * before                                                   # each is N(gap mu, sigma^2)
        # as a function of mu, the density of h is exp(-(precision mu^2 - 2 linear mu + constant) / 2)
        precision = (stationary + (n - 1) * gap**2) / sigma**2
        linear = (stationary * first + gap * jnp.sum(steps)) / sigma**2
        constant = (stationary * first**2 + jnp.sum(steps**2)) / sigma**2
        return gap, sigma, s, stationary, precision + s**2 / 25.0, linear, constant

    def log_density(u):
        gap, sigma, s, stationary, total, linear, constant = parts(u)
        half = gap / 2.0                                                             # 1 - (phi + 1) / 2
        persistence = 19.0 * jnp.log1p(-half) + 0.5 * jnp.log(half) - betaln(20.0, 1.5) + jnp.log(half) + jnp.log1p(-half)   # Beta(20, 1.5) on (phi + 1) / 2, and |d((phi + 1) / 2) / du[0]|
        scale = jnp.log(2.0 / jnp.pi) - jnp.log(2.0) - jnp.log1p((sigma / 2.0) ** 2) + u[1]                                 # half-Cauchy(0, 2), and d sigma / du[1]
        mixing = 0.5 * jnp.log(2.0 / jnp.pi) - 0.5 * s**2 + u[2]                                                             # half-normal, and d s / du[2]
        series = -0.5 * n * jnp.log(2.0 * jnp.pi) - n * jnp.log(sigma) + 0.5 * jnp.log(stationary)
        integrated = 0.5 * jnp.log(s**2 / 25.0 / total) - 0.5 * (constant - linear**2 / total)                               # mu ~ N(0, 25 / s^2), integrated out
        return persistence + scale + mixing + series + integrated

    def mean_log_volatility(u):
        _, _, _, _, total, linear, _ = parts(u)
        return jnp.stack([linear / total]), jnp.stack([1.0 / total])

    return log_density, mean_log_volatility


def stochastic_volatility_given_one(log_volatilities: np.ndarray, n_points: int = 61) -> tuple[np.ndarray, np.ndarray]:
    """The means and the variances of the three hyperparameters (mean log volatility, persistence, shock scale, the Gym's
    order) given one draw of the hidden log volatilities, by grid integration."""
    from benchmarks.samplers.quadrature import grid_posterior

    constrain = lambda k, values: 2.0 / (1.0 + np.exp(-values)) if k == 0 else np.exp(values)      # axis 0: 1 - phi
    log_density, mean_log_volatility = stochastic_volatility_given_log_volatilities(log_volatilities)
    g = grid_posterior(log_density, constrain, np.array([[-2.5, -0.7, 0.0], [-1.5, 0.0, -1.0]]), n_points, given=mean_log_volatility)
    return np.array([g.other_mean[0], 1.0 - g.mean[0], g.mean[1]]), np.array([g.other_sd[0], g.sd[0], g.sd[1]]) ** 2


def stochastic_volatility_over_draws(means: np.ndarray, variances: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """From the hyperparameters' means and variances given each of several draws of the log volatilities (one a row): their
    means and spreads over all of them (the mean of the means; the mean of the variances plus the variance of the means),
    and the standard errors of those means and spreads, taking the rows as independent."""
    first = np.asarray(means, dtype=float)
    second = np.asarray(variances, dtype=float) + first**2
    mean, rows = first.mean(axis=0), len(first)
    sd = np.sqrt(second.mean(axis=0) - mean**2)
    variance_se = np.std(second - 2.0 * mean * first, axis=0, ddof=1) / np.sqrt(rows)      # the delta method for mean(second) - mean(first)^2
    return mean, sd, np.std(first, axis=0, ddof=1) / np.sqrt(rows), variance_se / (2.0 * sd)


def stochastic_volatility_hyperparameters(log_volatilities: np.ndarray, n_points: int = 61) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The posterior means and spreads of the stochastic volatility model's hyperparameters (mean log volatility,
    persistence, shock scale, the Gym's order), from draws of the hidden log volatilities alone (one a row): for each draw
    the hyperparameters' distribution given it, by grid integration, with no sampler; then over the draws. Also the
    standard errors of those means and spreads, taking the rows as independent (so give it rows well apart in their chain).

    So a sampler's own draws of the hyperparameters are not used. That matters where the persistence is near 1: the mean
    log volatility is then barely tied down and ranges as widely as its Cauchy prior lets it, a few draws in a thousand
    carry almost half of its variance, and a sampler that does not get there reports too small a spread (as mutatis's did
    on the model written the way the Gym's own long run had it, where trajectories break down there: decision 141)."""
    means, variances = zip(*(stochastic_volatility_given_one(h, n_points) for h in np.asarray(log_volatilities, dtype=float)))
    return stochastic_volatility_over_draws(np.array(means), np.array(variances))


# The small stochastic volatility model's hyperparameters, by `stochastic_volatility_hyperparameters` (decision 141), in its
# order: the hidden log volatilities are from mutatis's sampler on the target as the Gym writes it, on a seed no suite uses
# (precision 0.0125, the key jax.random.split(jax.random.key(1000))[0]: 4 chains of 38,893 draws), every 130th draw of
# each chain, 1,200 rows. Only the first, the mean log volatility, replaces the Gym's value. 96% of its variance is within
# a draw of the log volatilities, so little rests on the sampler; and the Gym's mean is 8 of these standard errors away,
# its spread 30. The other two are here as the check that the Gym's values for them stand (within 1.5 of these standard
# errors): 62% and 7% of their variance is within a draw, so these values are mostly the sampler's own, and less precise
# than the Gym's.
STOCHASTIC_VOLATILITY_SMALL = {"names": ("mean_log_volatility", "persistence_of_volatility", "white_noise_shock_scale"),
                               "mean": (7.85185, 0.926266, 0.497693), "sd": (1.26207, 0.0469876, 0.140941),
                               "mean_se": (0.00749849, 0.000834852, 0.00392467), "sd_se": (0.0070257, 0.000679296, 0.00278997)}


def _stochastic_volatility_small(target) -> tuple[Reference, np.ndarray]:
    """The Gym's ground truth, but for the mean log volatility, whose mean and spread are `STOCHASTIC_VOLATILITY_SMALL`'s;
    and the standard errors of the reference's means."""
    truth = target.model.sample_transformations["identity"].ground_truth_mean
    sizes = [int(np.size(np.asarray(truth[name]))) for name in sorted(truth)]     # the Gym lists the parts by name
    at = int(np.sum(sizes[:sorted(truth).index(STOCHASTIC_VOLATILITY_SMALL["names"][0])]))
    mean, sd, se = target.truth_mean.copy(), target.truth_sd.copy(), target.truth_mean_se.copy()
    mean[at], sd[at], se[at] = (STOCHASTIC_VOLATILITY_SMALL[k][0] for k in ("mean", "sd", "mean_se"))
    return Reference(tuple(f"x[{i}]" for i in range(target.size)), mean, sd, (None,) * target.size, float("nan"),
                     "Inference Gym ground truth, but for the mean log volatility (the Gym's spread of it is 17% too small): its mean and spread are from "
                     "its exact distribution given the hidden log volatilities (a grid, no sampler), averaged over 1,200 draws of those (evidence unknown)"), se


# Targets whose reference is computed here, wholly or in part, and not taken from the Gym: each gives the reference and the
# standard errors of its means (None where it is exact).
REPLACED = {"gym_brownian_motion_unknown_scales": lambda target: (_brownian_motion_exact(target), None),
            "gym_stochastic_volatility_small": _stochastic_volatility_small}


class GymBayesian(_Wrapped, Target):
    def __init__(self, name: str):
        self._wrap(name)
        if name in REPLACED:
            self.reference, self.truth_mean_se = REPLACED[name](self)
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
