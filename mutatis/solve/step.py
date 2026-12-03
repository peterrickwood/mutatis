"""A model stepped forward by solving its own equations in every period.

For a system without expectation terms, whose equations need not be straight lines in the variables:

    residual(x(t), x(t-1), shocks(t), outside(t)) = 0    solved for x(t)

by Newton's method with exact derivatives (`mutatis.numerics.rootfind`), all of the period's equations at once, starting from
last period's values. Each equation is divided by the size of its own terms at the start (one, plus the sum over variables
of the size of its derivative times the size of the variable), so that "solved" means the same for an identity among
levels in the hundreds of thousands as for an equation in growth rates: in levels, rounding alone leaves a remainder far
above any fixed tolerance. Nothing is solved in advance, and there is no steady state to find: a model whose variables trend is
stepped from wherever it is. Derivatives of a step with respect to the parameters, the shocks and the earlier state come from
the implicit function theorem. A period whose equations cannot be solved gives a state that is not a number, which everything
computed from it shows; nothing is raised.

Ordering the equations so that most are evaluated one after another, as packages for large models do, is a way of making this
faster. It is left until a model is large enough to need it.

Such a model has no starting distribution of its own: it starts from a state read from the data.
"""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp

from mutatis import _jax_config  # noqa: F401
from mutatis.compile.system import System
from mutatis.numerics.rootfind import find_root
from mutatis.numerics.status import Status
from mutatis.solve.linear import SolveError
from mutatis.solve.long_run import complete_parameters
from mutatis.solve.noise import Noisy, noise_of


class StepSolved(Noisy):
    status: jax.Array
    exact: tuple[bool, ...] = eqx.field(static=True)
    params: dict
    period: Callable = eqx.field(static=True)        # (x, (state, shocks, outside, params)) -> the equations' residuals
    scaled: Callable = eqx.field(static=True)        # the same with a fifth argument, each equation's size, which divides it
    observation: Callable = eqx.field(static=True)   # (state, params) -> what would be observed

    def step(self, state, shocks, outside):
        args = (state, shocks, outside, self.params)
        size = 1.0 + jnp.abs(jax.jacfwd(self.period)(state, args)) @ jnp.abs(state)
        size = jax.lax.stop_gradient(jnp.where(jnp.isfinite(size), size, 1.0))
        x, found = find_root(self.scaled, state, (*args, size))
        return jnp.where(found == Status.OK, x, jnp.nan)

    def observe(self, state):
        return self.observation(state, self.params)

    def initial_log_prob(self, state):
        raise SolveError("a model stepped by solving its equations has no starting distribution: start from the data")

    def sample_initial(self, key):
        raise SolveError("a model stepped by solving its equations has no starting distribution: start from the data")


def step_solver(system: System) -> Callable[[dict], StepSolved]:
    """The solver of a system without expectation terms: a function from parameter values to a `StepSolved`."""
    if system.has_expectations:
        raise SolveError("a model with expectations of future values cannot be stepped forward by solving one period at a time")

    def period(x, args):
        state, shocks, outside, params = args
        return system.residual(x, x, state, shocks, outside, params)

    def scaled(x, args):
        return period(x, args[:4]) / args[4]

    exact = tuple(o.error is None for o in system.observations)

    def solve(params: dict) -> StepSolved:
        params, completed = complete_parameters(system, params)
        return StepSolved(status=completed, exact=exact, params=params, period=period, scaled=scaled, observation=system.observe, **noise_of(system, params))

    return solve
