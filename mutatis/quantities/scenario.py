"""Scenarios: paths of a model with some variables held at given values, beside its baseline (decision 91).

A scenario says what is held at what values and which shocks adjust to make that so (`mutatis.spec.model.Scenario`). It is
computed by stepping a solved model forward (contract 1 only), so one definition serves every kind of model:

- the baseline: every shock zero, from the scenario's starting state;
- the scenario: in each period, the adjusting shocks take the values at which the model's step puts every held variable on
  its path (found by Newton's method on the step itself; exact in one iteration when the step is a straight line), and every
  other shock is zero. Each period is solved given the periods before it, so nothing in the model anticipates what is held
  later.

The starting state is read from the data, just before the scenario's first quarter, with the outside variables' values from
the data over the scenario; or, for a scenario with no start, it is zero with the outside variables at zero.
"""

import jax
import jax.numpy as jnp
import numpy as np

from mutatis import _jax_config  # noqa: F401
from mutatis.compile.system import System
from mutatis.measure.data import Arranged, data_states
from mutatis.numerics.rootfind import find_root
from mutatis.numerics.simulate import simulate
from mutatis.numerics.status import Status
from mutatis.solve.contract import SolvedModel
from mutatis.spec.model import Scenario


class ScenarioError(ValueError):
    pass


def shock_position(system: System, label: str) -> int:
    """A shock by its full label (`block.name`, with any element in brackets) or, if that is unique, without the block."""
    matches = [i for i, full in enumerate(system.shock_labels) if full == label or full.split(".", 1)[-1] == label]
    if len(matches) != 1:
        raise ScenarioError(f"{label} matches {len(matches)} shocks of the model; it must match exactly one")
    return matches[0]


def start_of(system: System, scenario: Scenario, data: Arranged | None):
    """The state just before the scenario and the outside variables over it: (state (n,), outside (periods, m))."""
    n, m = system.n_variables, len(system.outside_labels)
    if scenario.start is None:
        return jnp.zeros(n), jnp.zeros((scenario.periods, m))
    if data is None or scenario.start not in data.dates:
        raise ScenarioError(f"the scenario starts in {scenario.start}, which is not in the data")
    states = data_states(system, data.observed, data.outside)
    first = data.dates.index(scenario.start)
    if states is None or first < system.presample:
        raise ScenarioError(f"the state before {scenario.start} cannot be read from the data: every variable must be observed exactly there, "
                            f"or be a lag of something observed or fed, and {system.presample} earlier periods are needed")
    state, outside = states[1][first - system.presample], data.outside[first:first + scenario.periods]
    if np.isnan(state).any():
        raise ScenarioError(f"the state before {scenario.start} has no value for {[system.variable_labels[i] for i in np.flatnonzero(np.isnan(state))]}")
    if len(outside) < scenario.periods or np.isnan(outside).any():
        missing = [system.outside_labels[i] for i in np.flatnonzero(np.isnan(outside).any(axis=0))]
        raise ScenarioError(f"the data must give every outside variable for the {scenario.periods} periods from {scenario.start}"
                            + (f"; missing: {missing}" if missing else f"; it ends after {len(outside)}"))
    return jnp.asarray(state), jnp.asarray(outside)


def _miss(adjustment, args):
    """How far the held variables are from their targets after a step with the adjusting shocks at `adjustment`, each measured
    against the size of its target: a variable in the hundreds of thousands can be put on its path only to rounding error of
    that size, which a fixed number of decimals would never accept."""
    solved, state, outside, target, zero, shocks, variables = args
    return (solved.step(state, zero.at[shocks].set(adjustment), outside)[variables] - target) / (1.0 + jnp.abs(target))


def scenario_paths(system: System, solved: SolvedModel, scenario: Scenario, data: Arranged | None = None):
    """(baseline, scenario): the state in each of the scenario's periods, each (periods, variables). Not a number from the first
    period in which the model cannot be stepped, or no values of the adjusting shocks put the held variables on their paths."""
    from mutatis.quantities.expressions import variable_index  # imported here: that module evaluates scenarios

    from mutatis.spec.expr import parse_expression

    k = len(system.shock_labels)
    state, outside = start_of(system, scenario, data)
    step = lambda s, inputs: solved.step(s, inputs[0], inputs[1])
    baseline = simulate(step, state, (jnp.zeros((scenario.periods, k)), outside))
    holds = [(variable_index(system, parse_expression(h.variable)), shock_position(system, h.adjusting), h.add, h.scale, h.periods or scenario.periods)
             for h in scenario.hold]
    ends = sorted({length for *_, length in holds} | {scenario.periods})
    pieces, begin = [], 0
    for end in ends:   # between two of these, the same variables are held
        active = [h for h in holds if h[4] > begin]
        if not active:
            piece = simulate(step, state, (jnp.zeros((end - begin, k)), outside[begin:end]))
        else:
            variables, shocks = np.array([h[0] for h in active]), np.array([h[1] for h in active])
            targets = baseline[begin:end][:, variables] * jnp.array([h[3] for h in active]) + jnp.array([h[2] for h in active])

            def held(s, inputs, variables=variables, shocks=shocks):
                z, target = inputs
                adjustment, found = find_root(_miss, jnp.zeros(len(shocks)), (solved, s, z, target, jnp.zeros(k), shocks, variables))
                after = solved.step(s, jnp.zeros(k).at[shocks].set(adjustment), z)
                return jnp.where(found == Status.OK, after, jnp.nan)

            piece = simulate(held, state, (outside[begin:end], targets))
        pieces.append(piece)
        state, begin = piece[-1], end
    return baseline, jnp.concatenate(pieces)
