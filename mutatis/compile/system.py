"""Compiling a specification into an equation system.

The result, `System`, lists every scalar variable, shock and outside variable in a fixed order, describes every parameter,
and evaluates all the equations at once:

    residual(lead, now, lag, shocks, outside, params) = 0

where lead, now and lag are the variables one period ahead (inside expectations), now, and one period back. Data links
become observation expressions in terms of the current period: observe(now, params). Nothing here solves anything.
"""

import math
import re
from dataclasses import dataclass, field, fields

import jax
import jax.numpy as jnp
import numpy as np

from mutatis import _jax_config  # noqa: F401
from mutatis.compile.distributions import DistributionSpec, parse_distribution, value_domain
from mutatis.compile.evaluate import Layout, Slot, Values, evaluate
from mutatis.compile.expand import CompileError, Scope, expand_differences, inline_definitions, resolve, substitute, unroll, element_node
from mutatis.compile.expectations import apply_scheme, parse_scheme
from mutatis.compile.lags import Auxiliary, LagReducer
from mutatis.compile.symbols import OUTSIDE, PARAMETER, SHOCK, VARIABLE, Ref
from mutatis.dist.domains import Domain
from mutatis.spec.checks import check, instances
from mutatis.spec.expr import Binary, Call, Expr, Index, Num, Shift, Unary, parse_expression
from mutatis.spec.model import Block, Model, Parameter, port


@dataclass(frozen=True)
class ParameterInfo:
    key: str
    spec: Parameter
    axes: tuple[str, ...]
    shape: tuple[int, ...]
    prior: DistributionSpec | None      # None when fixed, or when it has no prior
    domain: Domain

    @property
    def kind(self) -> str:
        return self.spec.kind

    @property
    def fixed_value(self):
        return None if self.spec.fixed is None else jnp.broadcast_to(jnp.asarray(self.spec.fixed, dtype=float), self.shape)


@dataclass(frozen=True)
class ShockInfo:
    key: str
    axes: tuple[str, ...]
    shape: tuple[int, ...]
    distribution: DistributionSpec


@dataclass(frozen=True)
class OutsideInfo:
    key: str
    axes: tuple[str, ...]
    shape: tuple[int, ...]
    series: dict[str, str]          # flat label -> data series that feeds it
    calendar: str | None = None     # or the calendar expression that defines it


@dataclass(frozen=True)
class ObservationInfo:
    series: str
    expr: Expr                       # in terms of the current period only
    error: DistributionSpec | None   # None: observed exactly


@dataclass(frozen=True)
class EquationInfo:
    block: str
    expr: Expr                       # the residual: zero when the equation holds
    text: str


@dataclass(frozen=True)
class System:
    name: str
    sets: dict
    layout: Layout
    variable_labels: tuple[str, ...]
    shock_labels: tuple[str, ...]
    outside_labels: tuple[str, ...]
    parameters: dict[str, ParameterInfo]
    shocks: dict[str, ShockInfo]
    outside: dict[str, OutsideInfo]
    equations: tuple[EquationInfo, ...]
    outputs_by_block: dict[str, tuple[str, ...]]
    observations: tuple[ObservationInfo, ...]
    auxiliary_series: tuple[str, ...]
    initial: dict[str, DistributionSpec]
    auxiliary: dict[str, Auxiliary]
    has_expectations: bool
    linear: bool
    presample: int                   # periods of data before the first one explained, when starting from the data itself
    model_variables: tuple[str, ...] = field(default=())
    restrictions: tuple[tuple[str, str, str], ...] = field(default=())   # (name, quantity, requirement), as in the specification
    steady_state: tuple[tuple[str, Expr], ...] = field(default=())         # (variable, its resting value), in the order given
    long_run: "LongRun | None" = None                                       # the long-run blocks, if any (decisions 65, 69)
    block_samples: dict = field(default_factory=dict)                        # block label -> its sample's spans, each (first, last), where it gives its own
    scenarios: dict = field(default_factory=dict)                            # name -> the specification's Scenario
    concepts: dict = field(default_factory=dict)                             # shared name -> its expression in the current state (decision 96)
    shock_concepts: dict = field(default_factory=dict)                       # shared name -> the label of the shock it names

    def parameter_shapes(self) -> dict:
        """Every parameter's shape, including those long-run blocks compute, as JAX shape structures."""
        shapes = {key: jax.ShapeDtypeStruct(info.shape, jnp.float64) for key, info in self.parameters.items()}
        if self.long_run is not None:
            shapes.update({key: jax.ShapeDtypeStruct(slot.positions.shape, jnp.float64) for key, slot in self.long_run.slots.items()})
        return shapes

    def with_long_run(self, params: dict, x) -> dict:
        """The parameter values plus those the long-run blocks compute, read from the flat vector x."""
        return {**params, **{key: x[slot.positions] for key, slot in self.long_run.slots.items()}}

    def long_run_residual(self, x, params):
        """The long-run blocks' equations, all zero when x holds the computed parameters."""
        values = Values(None, None, None, None, None, self.with_long_run(params, x))
        return jnp.concatenate([jnp.ravel(evaluate(e.expr, self.layout, values)) for e in self.long_run.equations])

    def long_run_guess(self, params) -> jnp.ndarray:
        """Where solving the long-run blocks starts: their `steady_state` values (one where none is given)."""
        x = jnp.ones(self.long_run.size)
        for positions, expr in self.long_run.start:
            value = evaluate(expr, self.layout, Values(None, None, None, None, None, params))
            x = x.at[positions.reshape(-1)].set(jnp.broadcast_to(value, positions.shape).reshape(-1))
        return x

    def steady_guess(self, params) -> jnp.ndarray:
        """Where finding the steady state starts: each `steady_state` entry evaluated in the order given (an entry may use the
        values of the entries before it); every other variable, zero; lag copies, the value of what they copy."""
        x = jnp.zeros(self.n_variables)
        for key, expr in self.steady_state:
            positions = self.layout.variables[key].positions
            value = evaluate(expr, self.layout, Values(None, x, None, None, None, params))
            x = x.at[positions.reshape(-1)].set(jnp.broadcast_to(value, positions.shape).reshape(-1))
        for key, aux in self.auxiliary.items():
            if aux.base in self.layout.variables:
                x = x.at[self.layout.variables[key].positions.reshape(-1)].set(x[self.layout.variables[aux.base].positions.reshape(-1)])
        return x

    def residual(self, lead, now, lag, shocks, outside, params):
        values = Values(lead, now, lag, shocks, outside, params)
        return jnp.concatenate([jnp.ravel(evaluate(e.expr, self.layout, values)) for e in self.equations])

    def concept_value(self, name: str, state):
        """A shared name's value in one period, from that period's state."""
        return jnp.reshape(evaluate(self.concepts[name], self.layout, Values(None, state, None, None, None, {})), ())

    def observe(self, now, params):
        values = Values(None, now, None, None, None, params)
        return jnp.stack([jnp.reshape(evaluate(o.expr, self.layout, values), ()) for o in self.observations]) if self.observations else jnp.zeros(0)

    def fixed_parameters(self) -> dict:
        return {k: p.fixed_value for k, p in self.parameters.items() if p.spec.fixed is not None}

    def equation_rows(self) -> dict[str, np.ndarray]:
        """The rows of `residual` that belong to each block (lag copies are the block "auxiliary"), from the equations' shapes."""
        n, k, m = self.n_variables, len(self.shock_labels), len(self.outside_labels)
        params = self.parameter_shapes()
        sizes = [math.prod(jax.eval_shape(lambda p, e=e: evaluate(e.expr, self.layout, Values(jnp.zeros(n), jnp.zeros(n), jnp.zeros(n), jnp.zeros(k), jnp.zeros(m), p)), params).shape)
                 for e in self.equations]
        rows, start = {}, 0
        for equation, size in zip(self.equations, sizes):
            rows.setdefault(equation.block, []).extend(range(start, start + size))
            start += size
        return {block: np.asarray(r, dtype=int) for block, r in rows.items()}

    def block_residual(self, block: str):
        """One block's equations alone: a function (now, lag, shocks, outside, params) giving the rows of `residual` that belong
        to it. For a system without expectation terms."""
        equations = [e for e in self.equations if e.block == block]

        def residual(now, lag, shocks, outside, params):
            values = Values(None, now, lag, shocks, outside, params)
            return jnp.concatenate([jnp.ravel(evaluate(e.expr, self.layout, values)) for e in equations])

        return residual

    def block_uses(self, block: str) -> "BlockUses":
        """What one block's equations refer to, read from the equations themselves (and, for parameters, from its shocks'
        distributions too). A reference to one element of a vector counts as a reference to the whole vector."""
        now, lag, shocks, outside, parameters = set(), set(), [], set(), []
        for equation in self.equations:
            if equation.block == block:
                for kind, key, lagged in references(equation.expr):
                    if kind == VARIABLE:
                        (lag if lagged else now).update(int(i) for i in self.layout.variables[key].positions.reshape(-1))
                    elif kind == OUTSIDE:
                        outside.update(int(i) for i in self.layout.outside[key].positions.reshape(-1))
                    elif kind == SHOCK and key not in shocks:
                        shocks.append(key)
                    elif kind == PARAMETER and key not in parameters:
                        parameters.append(key)
        for key in shocks:
            for argument in self.shocks[key].distribution.arguments.values():
                parameters += [k for kind, k, _ in references(argument) if kind == PARAMETER and k not in parameters]
        return BlockUses(np.array(sorted(now), dtype=int), np.array(sorted(lag), dtype=int), tuple(shocks), np.array(sorted(outside), dtype=int), tuple(parameters))

    @property
    def n_variables(self) -> int:
        return len(self.variable_labels)

    @property
    def stepped_exactly(self) -> bool:
        """True if the model is stepped forward by solving its own equations in every period: they are not all straight lines,
        there are no expectation terms, and the specification gives no steady state to solve around to first order."""
        return not (self.linear or self.has_expectations or bool(self.steady_state))


@dataclass(frozen=True)
class BlockUses:
    """Positions of the current and the previous period's variables, the shocks (by key) and the outside variables that a
    block's equations refer to."""

    now: np.ndarray
    lag: np.ndarray
    shocks: tuple[str, ...]
    outside: np.ndarray
    parameters: tuple[str, ...] = ()


def references(expr: Expr, lagged: bool = False):
    """Every resolved name in an expression: (kind, key, whether it is inside a lag)."""
    if isinstance(expr, Shift):
        yield from references(expr.base, int(expr.lag.value) < 0)
    elif isinstance(expr, Ref):
        yield expr.kind, expr.key, lagged
    else:
        for f in fields(expr):
            value = getattr(expr, f.name)
            for child in (value if isinstance(value, tuple) else (value,)):
                if isinstance(child, Expr):
                    yield from references(child, lagged)
                elif isinstance(child, tuple):
                    for item in child:
                        if isinstance(item, Expr):
                            yield from references(item, lagged)


@dataclass(frozen=True)
class LongRun:
    """The long-run blocks, compiled: the parameters they compute sit in one flat vector x, found by solving their equations."""

    slots: dict[str, Slot]                       # each computed parameter's positions in x, and the sets it runs over
    labels: tuple[str, ...]                      # one per entry of x
    equations: tuple[EquationInfo, ...]
    start: tuple[tuple[np.ndarray, Expr], ...]   # (positions in x, starting value), from the blocks' `steady_state` entries
    outputs_by_block: dict[str, tuple[str, ...]]

    @property
    def size(self) -> int:
        return len(self.labels)


def _scheme(model: Model, block: Block, instance: Block) -> tuple[str, str | None]:
    """How the expected future values in an instance's equations are computed: by its own setting, else its template's, else
    the model's (decision 101). A discounting factor is a model-level parameter."""
    own = instance.expectations if instance.expectations is not None else block.expectations
    scheme, factor = parse_scheme(model.expectations if own is None else own)
    if factor is not None and factor not in model.parameters:
        raise CompileError(f"the discounting factor {factor!r} must be a model-level parameter")
    return scheme, factor


def compile_model(model: Model) -> System:
    findings = check(model)
    if findings:
        raise CompileError("the specification has problems:\n  " + "\n  ".join(map(str, findings)))
    sets = model.sets
    variable_axes, outside_axes, block_outputs = _variables(model)
    derived_axes, derived_outputs = _variables(model, long_run=True)[::2]
    parameters = _parameters(model)
    model_keys = {**{p: p for p in model.parameters}, **{d: d for d in derived_axes}}   # computed parameters are model-level

    reducer = LagReducer()
    equations, shocks, initial, steady, block_samples = [], {}, {}, [], {}
    long_run_equations, long_run_start = [], []
    derived_slots, derived_labels = _slots(derived_axes, sets)
    for name, block in model.blocks.items():
        for label, instance, binding in instances(name, block, model):
            element = binding.get(block.over[0]) if block.over else None
            parameter_keys = {**model_keys, **{p: _block_parameter_key(name, p, block.parameters[p], element) for p in block.parameters}}
            if block.over and instance is not block:  # a replaced instance: its own parameters
                parameter_keys.update({p: f"{label}.{p}" for p in instance.parameters})
            shock_keys = {s: (f"{label}.{s}" if instance is not block else f"{name}.{s}") for s in instance.shocks}
            if block.long_run:   # holds in the long run, among parameters only
                scope = Scope(parameter_keys, {}, set(), set(), sets)
            else:
                scope = Scope(parameter_keys, shock_keys, set(variable_axes), set(outside_axes), sets)
            bindings = {k: element_node(_element_value(sets, block.over[1], v)) for k, v in binding.items()} if block.over else {}
            definitions = {k: substitute(parse_expression(v), bindings) for k, v in instance.definitions.items()}
            scheme, factor = _scheme(model, block, instance)
            for text in instance.equations:
                parsed = parse_expression(text)
                residual = Binary("-", parsed.left, parsed.right)
                residual = resolve(unroll(inline_definitions(substitute(residual, bindings), definitions), sets), scope)
                if block.long_run:
                    long_run_equations.append(EquationInfo(label, residual, text))
                else:
                    residual = apply_scheme(expand_differences(residual), scheme, factor)
                    equations.append(EquationInfo(label, reducer.equation(residual), text))
            if instance.sample is not None or block.sample is not None:
                block_samples[label] = instance.sample if instance.sample is not None else block.sample
            if block.long_run:
                for variable, text in instance.steady_state.items():
                    start = resolve(unroll(substitute(parse_expression(text), bindings), sets), scope)
                    long_run_start.append((_covered(derived_slots[variable], instance, variable, binding, sets), start))
                continue
            for s, info in instance.shocks.items():
                key = shock_keys[s]
                if key in shocks:
                    continue
                shape = tuple(len(sets[a]) for a in info.shape)
                shocks[key] = ShockInfo(key, info.shape, shape, parse_distribution(info.distribution, parameter_keys, shape))
            for variable, text in instance.initial.items():
                shape = tuple(len(sets[a]) for a in variable_axes[variable])
                initial[variable] = parse_distribution(text, parameter_keys, shape)
            for variable, text in instance.steady_state.items():
                steady.append((variable, resolve(unroll(substitute(parse_expression(text), bindings), sets), scope)))

    observations, auxiliary_series = [], []
    for series, link in model.data.items():
        if link.observes is None:
            if link.feeds is None:
                auxiliary_series.append(series)
            continue
        keys = {**model_keys, **{p: f"{series}.{p}" for p in link.parameters}}
        scope = Scope(keys, {}, set(variable_axes), set(outside_axes), sets)
        expr = reducer.observation(expand_differences(resolve(unroll(parse_expression(link.observes), sets), scope)))
        error = None if link.error is None else parse_distribution(link.error, keys, ())
        observations.append(ObservationInfo(series, expr, error))

    concepts, shock_names = {}, {}
    carried = set(reducer.auxiliary)
    for name, text in model.concepts.items():
        if name in variable_axes or name in outside_axes or any(name == key.split(".", 1)[-1] for key in shocks):   # a shared name is read only
            # where a variable or a shock goes, so those are the names it must not take (a parameter of the same name is no clash)
            raise CompileError(f"concepts.{name}: the model already uses this name for a variable or a shock of its own")
        if re.fullmatch(r"\w+\.\w+(\[[^\]]*\])?", text.strip()) or (re.fullmatch(r"\w+(\[[^\]]*\])?", text.strip()) and text.split("[")[0].strip() not in variable_axes):
            shock_names[name] = re.sub(r"\s+", "", text).replace(",", ", ")   # a shock; which one is settled once the shocks are laid out
            continue
        scope = Scope({}, {}, set(variable_axes), set(), sets)
        try:
            concepts[name] = reducer.observation(expand_differences(resolve(unroll(parse_expression(text), sets), scope)))
        except CompileError as error:
            raise CompileError(f"concepts.{name}: {error} (a shared name is an expression in the model's variables and numbers, or one of its shocks)") from None
        added = sorted(set(reducer.auxiliary) - carried)
        if added:
            raise CompileError(f"concepts.{name}: uses a lag the model's own equations do not carry ({', '.join(a.replace('@lag', ' lagged ') for a in added)} more than "
                               "they do); a shared name never changes the model, so it can reach back only as far as the equations already do")

    for aux in reducer.auxiliary.values():
        if aux.base in variable_axes:
            variable_axes[aux.key] = variable_axes[aux.base]
        elif aux.base in outside_axes:
            variable_axes[aux.key] = outside_axes[aux.base]
        else:
            variable_axes[aux.key] = shocks[aux.base].axes
        equations.append(EquationInfo("auxiliary", aux.equation, f"{aux.key} copies {aux.base}"))

    variable_slots, variable_labels = _slots(variable_axes, sets)
    outside_info = _outside(model, outside_axes, sets)
    outside_slots, outside_labels = _slots(outside_axes, sets)
    shock_slots, shock_labels = _slots({k: s.axes for k, s in shocks.items()}, sets)
    layout = Layout(variable_slots, shock_slots, outside_slots, {**{k: p.axes for k, p in parameters.items()}, **derived_axes}, sets)
    model_variables = tuple(v for v in variable_axes if v not in reducer.auxiliary)
    long_run = None
    if derived_axes:
        long_run = LongRun(derived_slots, derived_labels, tuple(long_run_equations), tuple(long_run_start),
                                  {label: tuple(_labels(outputs, sets)) for label, outputs in derived_outputs.items()})
    shock_concepts = {}
    for name, label in shock_names.items():
        matches = [full for full in shock_labels if full == label or full.split(".", 1)[-1] == label]
        if len(matches) != 1:
            raise CompileError(f"concepts.{name}: {label} matches {len(matches)} shocks of the model; it must match exactly one (give the block too, as in block.shock)")
        shock_concepts[name] = matches[0]
    system = System(model.name, sets, layout, variable_labels, shock_labels, outside_labels, parameters, shocks, outside_info, tuple(equations),
                    {label: tuple(_labels(outputs, sets)) for label, outputs in block_outputs.items()}, tuple(observations), tuple(auxiliary_series),
                    initial, dict(reducer.auxiliary), any(_has_expectation(e.expr) for e in equations),
                    all(_degree(e.expr) <= 1 for e in equations) and all(_degree(o.expr) <= 1 for o in observations),
                    _presample(reducer.auxiliary), model_variables,
                    tuple((name, r.quantity, r.require) for name, r in model.restrictions.items()), tuple(steady), long_run, block_samples, dict(model.scenarios), concepts, shock_concepts)
    _count(system)
    return system


# Variables, parameters, outside variables -------------------------------------------------------------------------------------

def _element_value(sets, set_name, text):
    for e in sets[set_name]:
        if str(e) == str(text):
            return e
    return text


def _set_of_element(sets, element) -> str:
    owners = [name for name, values in sets.items() if any(str(e) == str(element) for e in values)]
    if len(owners) != 1:
        raise CompileError(f"element {element!r} belongs to {len(owners)} sets; it must belong to exactly one")
    return owners[0]


def _port_axes(reference, sets, binding, template_set) -> tuple[str, tuple]:
    """A port's variable and the set each of its axes runs over. Inside a template instance, the instance's own element (as a
    replaced instance writes it, `inve[h]` for the instance h) runs over the template's set, even when that element also belongs
    to other sets."""
    name, items = port(reference)
    axes = []
    for item in items:
        if item in binding or (template_set is not None and item in {str(v) for v in binding.values()}):
            axes.append(template_set)
        elif item in sets:
            axes.append(item)
        else:
            axes.append(_set_of_element(sets, item))
    return name, tuple(axes)


def _variables(model: Model, long_run: bool = False):
    """The axes of every variable, the outside variables, and each block instance's outputs. With `long_run`, the same for
    the parameters long-run blocks compute (the outside variables are then irrelevant)."""
    variable_axes: dict[str, tuple] = {}
    block_outputs: dict[str, list[str]] = {}
    for name, block in model.blocks.items():
        if block.long_run != long_run:
            continue
        for label, instance, binding in instances(name, block, model):
            outputs = []
            for reference in instance.outputs:
                variable, axes = _port_axes(reference, model.sets, binding, block.over[1] if block.over else None)
                if variable_axes.setdefault(variable, axes) != axes:
                    raise CompileError(f"{variable!r} runs over {variable_axes[variable]} in one place and {axes} in another")
                bound = port(reference)[1]
                outputs.append((variable, tuple(binding.get(i, i) for i in bound)))
            block_outputs[label] = outputs
    outside_axes: dict[str, tuple] = {}
    for series, link in model.data.items():
        if link.feeds is not None:
            variable, axes = _port_axes(link.feeds, model.sets, {}, None)
            outside_axes.setdefault(variable, axes)
    for name, block in model.blocks.items():
        if block.long_run:
            continue
        for _, instance, binding in instances(name, block, model):
            for reference in instance.inputs:
                variable, axes = _port_axes(reference, model.sets, binding, block.over[1] if block.over else None)
                if variable not in variable_axes:
                    outside_axes[variable] = axes if variable not in outside_axes or len(axes) >= len(outside_axes[variable]) else outside_axes[variable]
    for name in model.calendar:
        outside_axes[name] = ()
    return variable_axes, outside_axes, block_outputs


def _covered(slot: Slot, instance, variable: str, binding: dict, sets) -> np.ndarray:
    """The positions of `variable` that this instance's outputs cover (all of them, for an output over whole sets)."""
    for reference in instance.outputs:
        name, items = port(reference)
        if name != variable:
            continue
        index = []
        for item, axis in zip(items, slot.axes):
            item = binding.get(item, item)
            index.append(slice(None) if item in sets else next(i for i, e in enumerate(sets[axis]) if str(e) == str(item)))
        return np.asarray(slot.positions[tuple(index)])
    raise CompileError(f"steady_state gives a starting value for {variable!r}, which is not an output of this block")


def _labels(outputs, sets) -> list[str]:
    labels = []
    for variable, items in outputs:
        combos = [()]
        for item in items:
            options = [str(e) for e in sets[item]] if item in sets else [str(item)]
            combos = [c + (o,) for c in combos for o in options]
        labels += [f"{variable}[{', '.join(c)}]" if c else variable for c in combos]
    return labels


def _slots(axes_by_key: dict[str, tuple], sets) -> tuple[dict[str, Slot], tuple[str, ...]]:
    slots, labels, position = {}, [], 0
    for key, axes in axes_by_key.items():
        shape = tuple(len(sets[a]) for a in axes)
        size = math.prod(shape)
        slots[key] = Slot(np.arange(position, position + size).reshape(shape), axes)
        combos = [()]
        for axis in axes:
            combos = [c + (str(e),) for c in combos for e in sets[axis]]
        labels += [f"{key}[{', '.join(c)}]" if c else key for c in combos]
        position += size
    return slots, tuple(labels)


def _block_parameter_key(block: str, name: str, parameter: Parameter, element) -> str:
    if element is not None and element in parameter.separate:
        return f"{block}.{name}[{element}]"
    return f"{block}.{name}"


def _parameter_info(key: str, spec: Parameter, sets, keys) -> ParameterInfo:
    shape = tuple(len(sets[a]) for a in spec.shape)
    prior = None
    if spec.prior is not None:
        prior = parse_distribution(spec.prior, keys, shape)
    return ParameterInfo(key, spec, tuple(spec.shape), shape, prior, value_domain(spec.domain, prior))


def _parameters(model: Model) -> dict[str, ParameterInfo]:
    model_keys = {p: p for p in model.parameters}
    out = {k: _parameter_info(k, p, model.sets, model_keys) for k, p in model.parameters.items()}
    for name, block in model.blocks.items():
        keys = {**model_keys, **{p: f"{name}.{p}" for p in block.parameters}}
        for p, spec in block.parameters.items():
            out[f"{name}.{p}"] = _parameter_info(f"{name}.{p}", spec, model.sets, keys)
            for element, own in spec.separate.items():
                out[f"{name}.{p}[{element}]"] = _parameter_info(f"{name}.{p}[{element}]", own, model.sets, keys)
        for element, override in block.overrides.items():
            for p, spec in override.parameters.items():
                key = f"{name}[{element}].{p}"
                out[key] = _parameter_info(key, spec, model.sets, {**model_keys, **{q: f"{name}[{element}].{q}" for q in override.parameters}})
    for series, link in model.data.items():
        keys = {**model_keys, **{p: f"{series}.{p}" for p in link.parameters}}
        for p, spec in link.parameters.items():
            out[f"{series}.{p}"] = _parameter_info(f"{series}.{p}", spec, model.sets, keys)
    return out


def _outside(model: Model, outside_axes, sets) -> dict[str, OutsideInfo]:
    out = {}
    for key, axes in outside_axes.items():
        shape = tuple(len(sets[a]) for a in axes)
        if key in model.calendar:
            out[key] = OutsideInfo(key, axes, shape, {}, model.calendar[key])
            continue
        series = {}
        for name, link in model.data.items():
            if link.feeds is not None and port(link.feeds)[0] == key:
                for label in _labels([(key, port(link.feeds)[1])], sets):
                    series[label] = name
        out[key] = OutsideInfo(key, axes, shape, series)
    return out


def _presample(auxiliary: dict[str, Auxiliary]) -> int:
    deepest = 0
    for key in auxiliary:
        if "@lag" in key:
            deepest = max(deepest, int(key.rsplit("@lag", 1)[1]))
    return deepest + 1


# Properties of the equations --------------------------------------------------------------------------------------------------

def _has_expectation(expr: Expr) -> bool:
    if isinstance(expr, Call) and expr.func == "E":
        return True
    return any(_has_expectation(getattr(expr, f)) for f in ("left", "right", "operand", "base") if isinstance(getattr(expr, f, None), Expr)) or \
        any(_has_expectation(a) for a in getattr(expr, "args", ()))


_INFINITE = 10**6


def _degree(expr: Expr, constant: tuple[str, ...] = (PARAMETER,)) -> int:
    """The polynomial degree of an expression in the variables, shocks and outside variables; _INFINITE if not a polynomial.
    `constant`: the kinds of name that count as constants (by default only parameters)."""
    match expr:
        case Num():
            return 0
        case Ref(kind=kind):
            return 0 if kind in constant else 1
        case Shift(base=base) | Index(base=base):
            return _degree(base, constant)
        case Unary(operand=operand):
            return _degree(operand, constant)
        case Binary(op=op, left=left, right=right):
            a, b = _degree(left, constant), _degree(right, constant)
            if op in "+-":
                return max(a, b)
            if op in ("*", "@"):
                return a + b
            if op == "/":
                return a if b == 0 else _INFINITE
            if op == "^":
                return 0 if a == 0 and b == 0 else _INFINITE
        case Call(func="E", args=(inner,)):
            return _degree(inner, constant)
        case Call(args=args):
            return 0 if all(_degree(a, constant) == 0 for a in args) else _INFINITE
    return _INFINITE


def linear_in_shocks(expr: Expr) -> bool:
    """True if the expression is a straight line in the shocks, everything else held fixed."""
    return _degree(expr, (PARAMETER, VARIABLE, OUTSIDE)) <= 1


def _count(system: System) -> None:
    """Each block must have exactly as many equation rows as scalar outputs."""
    params = system.parameter_shapes()
    n, k, m = len(system.variable_labels), len(system.shock_labels), len(system.outside_labels)
    rows_by_block: dict[str, int] = {}
    if system.long_run is not None:
        _count_long_run(system, params)
    for equation in system.equations:
        def one(lead, now, lag, shocks, outside, params, expr=equation.expr):
            return jnp.ravel(evaluate(expr, system.layout, Values(lead, now, lag, shocks, outside, params)))
        shape = jax.eval_shape(one, *(jax.ShapeDtypeStruct((size,), jnp.float64) for size in (n, n, n, k, m)), params)
        rows_by_block[equation.block] = rows_by_block.get(equation.block, 0) + shape.shape[0]
    problems = []
    for label, outputs in system.outputs_by_block.items():
        rows = rows_by_block.get(label, 0)
        if rows != len(outputs):
            problems.append(f"{label}: {rows} equation rows for {len(outputs)} outputs ({', '.join(outputs)})")
    total = sum(rows_by_block.values())
    if not problems and total != n:
        problems.append(f"{total} equation rows for {n} variables")
    if problems:
        raise CompileError("each block needs one equation per output:\n  " + "\n  ".join(problems))


def _count_long_run(system: System, params) -> None:
    long_run = system.long_run
    rows: dict[str, int] = {}
    for equation in long_run.equations:
        shape = jax.eval_shape(lambda p, e=equation.expr: jnp.ravel(evaluate(e, system.layout, Values(None, None, None, None, None, p))), params)
        rows[equation.block] = rows.get(equation.block, 0) + shape.shape[0]
    problems = [f"{label}: {rows.get(label, 0)} equation rows for {len(outputs)} outputs ({', '.join(outputs)})"
                for label, outputs in long_run.outputs_by_block.items() if rows.get(label, 0) != len(outputs)]
    if problems:
        raise CompileError("each long-run block needs one equation per output:\n  " + "\n  ".join(problems))
