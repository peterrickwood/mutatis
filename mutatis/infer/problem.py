"""Contract 2: the posterior problem, which every sampler consumes.

A posterior problem is a vector of unconstrained numbers z, a log prior and a log likelihood as two separate functions of z
(bringing the data in gradually needs them apart), a way to draw z from the prior, and a layout that says which part of z is
which unknown. `build_problem` assembles one from a compiled system, a solver (a function from parameter values to a solved
model, so that this layer never depends on how models are solved), and arranged data.

The unknowns are the parameters that have a prior; with the `sample` route also every period's shocks, in standard form (the
shocks are shocks_from_standard(u), see contract 1), and, when the starting state is not read from the data, a standard normal
vector u that gives it as mean + L u (see `_initial_from_standard`). Standard forms keep the sampler's geometry from changing
with the parameters, which matters: with the shocks themselves as unknowns, SMC returned confidently wrong posteriors (risk
experiment 1, PLAN.md). Fixed parameters are constants. Parameters with no prior need the bounds route, which comes
with the first demonstration.

The specification's restrictions truncate the prior: the log prior is minus infinity wherever one fails, and `draw_prior` draws
until all hold. A sampler given the problem as it is therefore respects them, but chains that move by gradients do so badly
when a restriction cuts away most of the posterior, so `estimate()` gives them the problem without its restrictions and keeps
the draws where they hold (`meets_restrictions`; decision 105), as the exact regression formula does.
The truncated prior is not renormalised, so a marginal likelihood computed with restrictions leaves out log P(restrictions hold
under the prior).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from mutatis import _jax_config  # noqa: F401
from mutatis.compile.distributions import DistributionSpec
from mutatis.compile.symbols import PARAMETER
from mutatis.compile.system import System, references
from mutatis.dist.domains import Domain, Real
from mutatis.infer import at_data, routes
from mutatis.measure.data import Arranged
from mutatis.numerics.factor import cholesky_with_jitter
from mutatis.quantities.expressions import Context, evaluate_quantity
from mutatis.solve.contract import SolvedModel
from mutatis.spec.expr import parse_expression, parse_requirement

ROUTES = ("read_off", "kalman", "sample", "by_block")
_SIGN = {">=": 1.0, ">": 1.0, "<=": -1.0, "<": -1.0}
MAX_PRIOR_TRIES = 10_000   # prior draws tried, one at a time, for one that satisfies the restrictions


class ProblemError(ValueError):
    pass


@dataclass(frozen=True)
class Unknown:
    name: str
    shape: tuple[int, ...]
    domain: Domain
    prior: DistributionSpec | None   # None for shocks and the starting state, whose distributions come from the solved model
    offset: int
    size: int                        # length of its unconstrained part of z
    no_prior: bool = False           # restricted, with no prior behind it: results are reported as ranges


@dataclass(frozen=True)
class UnknownLayout:
    unknowns: tuple[Unknown, ...]
    fixed: dict

    @property
    def size(self) -> int:
        return sum(u.size for u in self.unknowns)

    def constrain(self, z) -> tuple[dict, jax.Array]:
        """Values of every unknown (and the fixed parameters) from z, and the log Jacobian of the map from z."""
        values, log_det = dict(self.fixed), jnp.zeros(())
        for u in self.unknowns:
            part = z[u.offset:u.offset + u.size]
            values[u.name] = u.domain.to_constrained(part, u.shape)
            log_det = log_det + u.domain.log_det_jacobian(part, u.shape)
        return values, log_det

    def unconstrain(self, values: dict) -> jax.Array:
        return jnp.concatenate([jnp.ravel(u.domain.to_unconstrained(values[u.name])) for u in self.unknowns]) if self.unknowns else jnp.zeros(0)


class PosteriorProblem:
    def __init__(self, system: System, solve: Callable[[dict], SolvedModel], data: Arranged, route: str, start: str, layout: UnknownLayout,
                 observed, outside, start_state, apply_restrictions: bool = True, at_data_blocks: tuple[str, ...] | None = None):
        self.system, self.solve, self.data, self.route, self.start, self.layout = system, solve, data, route, start, layout
        self.observed, self.outside, self.start_state = observed, outside, start_state
        self.apply_restrictions = apply_restrictions
        self.parameter_unknowns = tuple(u for u in layout.unknowns if u.prior is not None)
        self.no_prior_unknowns = tuple(u for u in layout.unknowns if u.no_prior)
        self.proper = all(u.prior.proper for u in self.parameter_unknowns) and not self.no_prior_unknowns
        self.restrictions = []
        for name, quantity, require in (system.restrictions if apply_restrictions else ()):
            op, bound = parse_requirement(require)
            if op not in _SIGN:
                raise ProblemError(f"restriction {name}: only inequalities are supported so far, not {op!r}")
            self.restrictions.append((parse_expression(quantity), _SIGN[op], bound))
        first = _first_period(system, data, route, start)
        self.at_data = at_data.read_at_data(system, data) if route == "by_block" else None
        self.at_data_blocks = at_data_blocks
        if at_data_blocks is not None:   # one part of a likelihood that is a product over blocks (`components`)
            self.at_data = replace(self.at_data, blocks=tuple(b for b in self.at_data.blocks if b.block in at_data_blocks))
        self.series = {o.series: jnp.asarray(data.observed[first:, i]) for i, o in enumerate(system.observations)}
        self.series.update({name: jnp.asarray(values[first:]) for name, values in data.auxiliary.items()})
        self.gradient_ready = all(u.domain.has_transform for u in layout.unknowns) and not self.no_prior_unknowns

    @property
    def size(self) -> int:
        return self.layout.size

    def with_fixed(self, values: dict, apply_restrictions: bool = True, at_data_blocks: tuple[str, ...] | None = None) -> "PosteriorProblem":
        """The same problem with some unknowns held at given values (and, optionally, its restrictions not applied)."""
        unknowns, offset = [], 0
        for u in self.layout.unknowns:
            if u.name not in values:
                unknowns.append(Unknown(u.name, u.shape, u.domain, u.prior, offset, u.size, u.no_prior))
                offset += u.size
        layout = UnknownLayout(tuple(unknowns), {**self.layout.fixed, **{k: jnp.asarray(v) for k, v in values.items()}})
        return PosteriorProblem(self.system, self.solve, self.data, self.route, self.start, layout, self.observed, self.outside, self.start_state,
                                apply_restrictions, self.at_data_blocks if at_data_blocks is None else at_data_blocks)

    def components(self) -> list["PosteriorProblem"]:
        """The parts this problem falls into, each a problem of its own that can be estimated alone: when the likelihood is
        computed block by block it is a product over blocks, and the prior a product over unknowns, so unknowns that no
        block's part of the likelihood, and no prior, ties together have independent posteriors. The other unknowns are
        held at placeholder values in each part, where nothing uses them. One part (this problem) on any other route, or
        when restrictions tie the unknowns together."""
        if self.route != "by_block" or self.restrictions or len(self.layout.unknowns) < 2:
            return [self]
        names = [u.name for u in self.layout.unknowns]
        group = {name: name for name in names}

        def find(name):
            while group[name] != name:
                name = group[name]
            return name

        def tie(members):
            members = [m for m in members if m in group]
            for other in members[1:]:
                group[find(other)] = find(members[0])

        blocks = self.at_data.stochastic
        for block in blocks:
            tie(list(block.parameters))
        for u in self.layout.unknowns:
            if u.prior is not None:
                tie([u.name] + [key for argument in u.prior.arguments.values() for kind, key, _ in references(argument) if kind == PARAMETER])
        roots = list(dict.fromkeys(find(name) for name in names))
        if len(roots) == 1:
            return [self]
        parts = []
        for root in roots:
            mine = {name for name in names if find(name) == root}
            others = {u.name: jnp.zeros(u.shape) for u in self.layout.unknowns if u.name not in mine}
            part = self.with_fixed(others, at_data_blocks=tuple(b.block for b in blocks if mine & set(b.parameters)))
            parts.append(part)
        return parts

    def parameters(self, z) -> dict:
        values, _ = self.layout.constrain(z)
        return {k: v for k, v in values.items() if k in self.system.parameters}

    def context(self, values: dict, solved: SolvedModel | None = None) -> Context:
        """What a quantity needs, for given values of the unknowns (the model is solved unless `solved` is given)."""
        if solved is None:
            solved = self.solve({k: v for k, v in values.items() if k in self.system.parameters})
        return Context(self.system, solved, self.observed, self.outside, self.start_state, self.series, self.data)

    def restriction_values(self, values: dict, solved: SolvedModel | None = None) -> jax.Array:
        """Every restriction of the specification as one flat vector, >= 0 where the restriction holds."""
        if not self.restrictions:
            return jnp.zeros(0)
        ctx = self.context(values, solved)
        return jnp.concatenate([sign * (jnp.ravel(evaluate_quantity(q, ctx)) - evaluate_quantity(b, ctx)) for q, sign, b in self.restrictions])

    def meets_restrictions(self, z) -> jax.Array:
        """Whether every restriction of the specification holds at z."""
        values, _ = self.layout.constrain(z)
        return jnp.all(self.restriction_values(values) >= 0)

    def log_densities(self, z) -> tuple[jax.Array, jax.Array]:
        """(log prior, log likelihood) at z, solving the model once."""
        values, log_det = self.layout.constrain(z)
        params = {k: v for k, v in values.items() if k in self.system.parameters}
        log_prior = log_det
        for u in self.parameter_unknowns:
            log_prior = log_prior + jnp.sum(u.prior.build(params).log_prob(values[u.name]))
        if self.route == "by_block":   # nothing is solved: each block's equations are read at the data
            if self.restrictions:
                log_prior = jnp.where(jnp.all(self.restriction_values(values) >= 0), log_prior, -jnp.inf)
            return jnp.where(jnp.isfinite(log_prior), log_prior, -jnp.inf), at_data.log_likelihood(self.system, self.at_data, params)
        solved = self.solve(params)
        if self.route == "sample":
            standard = values["shocks"]
            log_prior = log_prior + jnp.sum(jax.vmap(solved.standard_log_prob)(standard))
            shocks = jax.vmap(solved.shocks_from_standard)(standard)
            if self.start == "model":
                standard = values["initial"]
                start = _initial_from_standard(solved, standard)
                log_prior = log_prior - 0.5 * jnp.sum(standard**2) - 0.5 * standard.size * jnp.log(2 * jnp.pi)
            else:
                start = self.start_state
            log_likelihood = routes.sample(solved, self.observed, self.outside, shocks, start)
        elif self.route == "kalman":
            log_likelihood = routes.kalman(solved, self.observed, self.outside, None if self.start == "model" else self.start_state)
        else:
            log_likelihood = routes.read_off(solved, self.observed, self.outside, self.start_state)
        if self.restrictions:
            log_prior = jnp.where(jnp.all(self.restriction_values(values, solved) >= 0), log_prior, -jnp.inf)
        log_prior = jnp.where(jnp.isfinite(log_prior), log_prior, -jnp.inf)
        return log_prior, log_likelihood

    def log_prior(self, z):
        return self.log_densities(z)[0]

    def log_likelihood(self, z):
        return self.log_densities(z)[1]

    def log_posterior(self, z):
        log_prior, log_likelihood = self.log_densities(z)
        return log_prior + log_likelihood

    def draw_prior(self, key) -> jax.Array:
        """One draw of z from the prior, truncated by the restrictions: prior draws until one satisfies them all (at most
        MAX_PRIOR_TRIES; after that the last draw is returned, and its log prior is minus infinity). Every prior must be proper."""
        if not self.restrictions:
            return self._draw_prior(key)
        allowed = self.meets_restrictions

        def body(state):
            key, z, ok, tries = state
            key, sub = jax.random.split(key)
            candidate = self._draw_prior(sub)
            return key, jnp.where(ok, z, candidate), ok | allowed(candidate), tries + 1

        key, first = jax.random.split(key)
        z = self._draw_prior(first)
        _, z, _, _ = jax.lax.while_loop(lambda s: ~s[2] & (s[3] < MAX_PRIOR_TRIES), body, (key, z, allowed(z), 1))
        return z

    def _draw_prior(self, key) -> jax.Array:
        if not self.proper:
            raise ProblemError("cannot draw from an improper prior (flat or jeffreys) or from a parameter with no prior; use the exact formula instead")
        values = dict(self.layout.fixed)
        keys = jax.random.split(key, len(self.layout.unknowns) + 2)
        for u, subkey in zip(self.parameter_unknowns, keys):
            params = {k: v for k, v in values.items() if k in self.system.parameters}
            dist = u.prior.build(params)
            values[u.name] = dist.sample(subkey) if dist.event_shape else dist.sample(subkey, u.shape)
        if self.route == "sample":
            solved = self.solve({k: v for k, v in values.items() if k in self.system.parameters})
            values["shocks"] = solved.sample_standard(keys[-2], self.observed.shape[0])
            if self.start == "model":
                values["initial"] = jax.random.normal(keys[-1], (self.system.n_variables,))
        return self.layout.unconstrain(values)


def _initial_from_standard(solved: SolvedModel, standard):
    """The starting state as mean + L u, with u standard normal and L a Cholesky factor of the starting covariance.

    Sampling u rather than the state itself works even when the covariance is singular, which it is whenever some variables are
    exact functions of others (the price in the forward-looking toy is a fixed multiple of demand).
    """
    initial = solved.initial_gaussian()
    if initial is None:
        raise ProblemError("sampling the starting state needs a normal starting distribution: give `initial` values, or start from the data")
    mean, cov = initial
    return mean + cholesky_with_jitter(cov) @ standard


def choose_route(system: System, data: Arranged) -> str:
    """The cheapest method that applies to this model and data. The choice depends only on the specification and the data. The
    conditions on linearity are on the solution, not on the equations: a nonlinear system with a steady state is solved to
    first order around it. The likelihood computed block by block (`by_block`) is never chosen here: it is a different
    likelihood when blocks depend on each other within a period, so it is asked for by name."""
    exact = [o.error is None for o in system.observations]
    first = data.start.first if data.start else 0
    complete = not np.isnan(data.observed[first:]).any()
    gaussian = all(s.distribution.gaussian for s in system.shocks.values()) and all(o.error is None or o.error.gaussian for o in system.observations)
    if system.stepped_exactly:   # no linear form: only sampling the shocks applies, and it needs every series to have an error
        if not any(exact):
            return "sample"
        raise ProblemError("this model's equations are not straight lines and it is stepped by solving them in every period, so the "
                           "likelihood of the whole model at once is not available for series observed exactly. Ask for the route "
                           "by_block: every block's inputs read from the data, as models estimated equation by equation are")
    if all(exact) and len(exact) == len(system.shock_labels) and data.start is not None and complete:
        return "read_off"
    if gaussian:
        return "kalman"
    if not any(exact):
        return "sample"
    raise ProblemError("no method applies: series observed exactly need either normal noise and a linear model (kalman), or as many "
                       "shocks as series and a starting state readable from the data (read_off)")


def _first_period(system: System, data: Arranged, route: str, start: str) -> int:
    """The first period of the data that the model explains."""
    if route == "by_block":
        return system.presample
    return data.start.first if start == "data" else 0


def build_problem(system: System, solve: Callable[[dict], SolvedModel], data: Arranged, route: str = "auto", start: str = "auto") -> PosteriorProblem:
    route = choose_route(system, data) if route == "auto" else route
    if route not in ROUTES:
        raise ProblemError(f"unknown route {route!r}; known: {ROUTES}")
    if route == "by_block":   # every block reads its own periods from the data; series may begin at different dates
        if start not in ("auto", "data"):
            raise ProblemError("the likelihood computed block by block reads every value from the data: the start is the data")
        start = "data"
    elif any(sample is not None for sample in system.block_samples.values()):
        raise ProblemError(f"blocks {sorted(system.block_samples)} give a sample of their own, which applies only when the likelihood is "
                           "computed block by block (route by_block)")
    if start == "auto":
        start = "data" if data.start is not None else "model"
    if start == "data" and data.start is None and route != "by_block":
        raise ProblemError("the starting state cannot be read from the data: some part of it is not observed exactly")
    if route == "read_off" and start != "data":
        raise ProblemError("reading shocks off the data needs the starting state from the data")
    first = _first_period(system, data, route, start)
    observed, outside = jnp.asarray(data.observed[first:]), jnp.asarray(data.outside[first:])
    start_state = jnp.asarray(data.start.state) if start == "data" and data.start is not None else None

    fixed, unknowns, offset = {}, [], 0
    for key, info in system.parameters.items():
        if info.kind == "fixed":
            fixed[key] = info.fixed_value
            continue
        size = info.domain.unconstrained_size(info.shape)
        unknowns.append(Unknown(key, info.shape, info.domain, info.prior, offset, size, info.kind == "no_prior"))
        offset += size
    if route == "sample":
        shape = (observed.shape[0], len(system.shock_labels))
        unknowns.append(Unknown("shocks", shape, Real(), None, offset, math.prod(shape)))
        offset += math.prod(shape)
        if start == "model":
            unknowns.append(Unknown("initial", (system.n_variables,), Real(), None, offset, system.n_variables))
            offset += system.n_variables
    layout = UnknownLayout(tuple(unknowns), fixed)
    return PosteriorProblem(system, solve, data, route, start, layout, observed, outside, start_state)
