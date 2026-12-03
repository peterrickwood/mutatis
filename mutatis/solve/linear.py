"""Solving a linear equation system: the matrices, then the rule for stepping forward.

The system's residual is linear, so its derivatives at zero give it exactly:

    A E[x(t+1)] + B x(t) + C x(t-1) + D e(t) + G z(t) + f = 0

(x variables, e shocks, z outside variables). With expectation terms the forward-looking solve applies; without, the backward
one. The constant f moves the resting point: kappa solves (A P + B + A) kappa = -f, because E[x(t+1)] = kappa + P x(t).

A nonlinear system is solved to first order around its steady state: the point where every period's values are equal and the
shocks are zero, found by Newton's method (`mutatis.numerics.rootfind`) from the `steady_state` values in the specification.
The same formulas then apply to the derivatives taken there, with the constant f - (A + B + C) x_ss, so the solution in levels
rests at the steady state. If the steady state is not found, the status says so. Derivatives with respect to the parameters
pass through the steady state by the implicit function theorem.

One limit for now: a model with expectation terms, or a nonlinear one, may not have outside variables, because the solution
would then depend on what people expect them to do (and on where they rest).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mutatis import _jax_config  # noqa: F401
from mutatis.compile.system import System
from mutatis.dist import MultivariateNormal
from mutatis.numerics.factor import cholesky_with_jitter
from mutatis.numerics.kalman import stationary_covariance
from mutatis.numerics.linear_re import solve_backward, solve_forward_looking
from mutatis.numerics.rootfind import find_root
from mutatis.numerics.status import Status
from mutatis.solve.long_run import complete_parameters
from mutatis.solve.contract import LinearForm
from mutatis.solve.noise import Noisy, noise_of, shock_covariance


class SolveError(ValueError):
    pass


class LinearSolved(Noisy):
    status: jax.Array
    exact: tuple[bool, ...] = eqx.field(static=True)
    kappa: jax.Array
    P: jax.Array
    Q: jax.Array
    R: jax.Array
    d: jax.Array
    Z: jax.Array
    initial_mean: jax.Array | None
    initial_cov: jax.Array | None

    def step(self, state, shocks, outside):
        return self.kappa + self.P @ state + self.Q @ shocks + self.R @ outside

    def observe(self, state):
        return self.d + self.Z @ state

    def initial_gaussian(self):
        return None if self.initial_mean is None else (self.initial_mean, self.initial_cov)

    def initial_log_prob(self, state):
        if self.initial_mean is None:
            raise SolveError("this model has no starting distribution: give `initial` values, or start from the data")
        return MultivariateNormal(self.initial_mean, self.initial_cov).log_prob(state)

    def sample_initial(self, key):
        if self.initial_mean is None:
            raise SolveError("this model has no starting distribution: give `initial` values, or start from the data")
        return self.initial_mean + cholesky_with_jitter(self.initial_cov) @ jax.random.normal(key, self.initial_mean.shape)

    def linear_form(self):
        return LinearForm(self.kappa, self.P, self.Q, self.R, self.d, self.Z)

def steady_state(system: System, params: dict) -> tuple[jax.Array, jax.Array]:
    """The steady state of a system (values equal in every period, shocks zero), from the specification's `steady_state` values,
    and the status of the search."""
    n, k, m = system.n_variables, len(system.shock_labels), len(system.outside_labels)
    if m:
        raise SolveError("a nonlinear model cannot have outside variables yet: where they rest would set its steady state")
    return find_root(lambda x, p: system.residual(x, x, x, jnp.zeros(k), jnp.zeros(m), p), system.steady_guess(params), params)


def solve_linear(system: System, params: dict) -> LinearSolved:
    """The solution of a linear system, or the first-order solution of a nonlinear one around its steady state. Parameters that
    long-run blocks compute are worked out first; if that fails, the status says so."""
    n, k, m = system.n_variables, len(system.shock_labels), len(system.outside_labels)
    params, completed = complete_parameters(system, params)
    if system.linear:
        point, found = jnp.zeros(n), Status.OK
    else:
        if not system.steady_state:
            raise SolveError("this system is not linear: give the `steady_state` values of its blocks' outputs, where finding the steady state starts")
        point, found = steady_state(system, params)
    expansion = (point, point, point, jnp.zeros(k), jnp.zeros(m))
    A, B, C, D, G = jax.jacfwd(system.residual, argnums=(0, 1, 2, 3, 4))(*expansion, params)
    f = system.residual(*expansion, params) - (A + B + C) @ point
    if system.has_expectations:
        if m:
            raise SolveError("a model with expectation terms cannot have outside variables yet: give each one a block of its own")
        P, Q, status = solve_forward_looking(A, B, C, D)
        ok = status == Status.OK
        kappa = -jnp.linalg.solve(jnp.where(ok, A @ P + B + A, jnp.eye(n)), f)
        R = jnp.zeros((n, m))
    else:
        P, Q, status = solve_backward(B, C, jnp.concatenate([D, G, f[:, None]], axis=1))
        Q, R, kappa = Q[:, :k], Q[:, k:k + m], Q[:, -1]
    Z = jax.jacfwd(system.observe)(point, params) if system.observations else jnp.zeros((0, n))
    d = system.observe(point, params) - Z @ point
    status = jnp.where(found == Status.OK, status, found)
    status = jnp.where(completed == Status.OK, status, completed)

    noise = noise_of(system, params)
    initial_mean, initial_cov = _initial(system, params, P, Q, kappa, m, noise["all_gaussian"], noise["shock_dists"], noise["shock_positions"], noise["shock_shapes"])
    return LinearSolved(status=status, exact=tuple(o.error is None for o in system.observations), kappa=kappa, P=P, Q=Q, R=R, d=d, Z=Z,
                        initial_mean=initial_mean, initial_cov=initial_cov, **noise)


def _initial(system: System, params, P, Q, kappa, m, all_gaussian, shock_dists, positions, shapes):
    """The starting distribution: the `initial` priors if every variable has one, otherwise the long-run distribution if it exists."""
    n = system.n_variables
    if system.initial and set(system.initial) == set(system.model_variables) and not system.auxiliary:
        means, variances = jnp.zeros(n), jnp.zeros(n)
        for variable, spec in system.initial.items():
            if spec.family != "normal":
                raise SolveError(f"the starting value of {variable!r} must have a normal distribution for now")
            dist = spec.build(params)
            index = system.layout.variables[variable].positions.reshape(-1)
            means = means.at[index].set(jnp.broadcast_to(dist.loc, index.shape))
            variances = variances.at[index].set(jnp.broadcast_to(jnp.asarray(dist.scale) ** 2, index.shape))
        return means, jnp.diag(variances)
    if system.initial:
        raise SolveError("give a starting value (`initial`) for every variable, or for none")
    if m or not all_gaussian:
        return None, None
    cov, status = stationary_covariance(P, Q @ shock_covariance(shock_dists, positions, shapes) @ Q.T)
    mean = jnp.linalg.solve(jnp.eye(n) - P, kappa)
    usable = status == Status.OK
    return jnp.where(usable, mean, jnp.nan), jnp.where(usable, cov, jnp.nan)
