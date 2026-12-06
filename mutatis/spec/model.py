"""The specification: a model as pure data.

A model is a set of blocks joined by shared variables, plus data links, restrictions, sets of names that variables can run
over, and the expectations setting. Everything here is plain, immutable data: no numbers are computed in this layer. Equations,
distributions and restrictions are kept as the text the person wrote; `mutatis.spec.expr` parses them when needed.

Names. Inside a block, an equation refers to the block's own parameters, shocks and definitions, and to model-level parameters,
by their bare names. From outside, a parameter is named by a target: `household.beta` (a block's), `y.sigma_eps` (a data
link's) or `beta` (the model's).
"""

import re
from dataclasses import dataclass, field, replace
from typing import Any

from mutatis.spec.expr import Index, Name, parse_expression

NO_PRIOR = "none"  # a parameter restricted with no prior behind it: results are reported as ranges


def freeze(value: Any) -> Any:
    """Lists to tuples, recursively, so fixed matrix values compare and hash like numbers."""
    return tuple(freeze(v) for v in value) if isinstance(value, (list, tuple)) else value


@dataclass(frozen=True)
class Parameter:
    """Exactly one of `fixed` or `prior` is set. `prior` is distribution text, or "none" (no prior: report ranges), or "flat"."""

    fixed: Any = None
    prior: str | None = None
    shape: tuple[str, ...] = ()            # names of the sets it runs over; empty for a single number
    domain: str | None = None              # positive, unit_interval, positive_definite, orthogonal; None means any real number
    separate: dict[str, "Parameter"] = field(default_factory=dict)  # template instances with a parameter of their own

    def __post_init__(self):
        if (self.fixed is None) == (self.prior is None):
            raise ValueError("a parameter needs exactly one of 'fixed' or 'prior'")
        object.__setattr__(self, "fixed", freeze(self.fixed))
        object.__setattr__(self, "shape", tuple(self.shape))

    @property
    def kind(self) -> str:
        return "fixed" if self.fixed is not None else "no_prior" if self.prior == NO_PRIOR else "prior"


@dataclass(frozen=True)
class Shock:
    distribution: str
    shape: tuple[str, ...] = ()


@dataclass(frozen=True)
class Block:
    """A part of the model with its own inputs, outputs, parameters, shocks and equations.

    A long-run block (`long_run=True`, decisions 65 and 69) holds in the long run only: its equations have no time shifts or
    expectations, its outputs are parameters rather than variables, and its inputs are outputs of other long-run blocks.
    All long-run blocks are solved together, for every set of parameter values, before the model itself; their `steady_state`
    values are where that search starts. Any block may then use their outputs by name, like model-level parameters. Typically
    such a block sets parameters so that the model's resting point meets targets (investment is 22% of output), the targets
    being ordinary parameters, fixed or with a prior.

    A block may have its own expectations setting (`expectations`, decision 101): how the expected future values in its own
    equations are computed, whatever they are expectations of. Without one it follows the model's setting; a replaced
    instance of a template follows its own, then the template's, then the model's."""

    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    parameters: dict[str, Parameter] = field(default_factory=dict)
    definitions: dict[str, str] = field(default_factory=dict)
    shocks: dict[str, Shock] = field(default_factory=dict)
    initial: dict[str, str] = field(default_factory=dict)
    steady_state: dict[str, str] = field(default_factory=dict)   # resting values of outputs: where finding the steady state starts
    equations: tuple[str, ...] = ()
    code: str | None = None
    over: tuple[str, str] | None = None    # a template: (index name, set name), one instance per element of the set
    overrides: dict[str, "Block"] = field(default_factory=dict)  # template instances replaced by a block of their own
    long_run: bool = False                 # a long-run block: holds in the long run; its outputs are parameters (see above)
    sample: tuple[tuple[str | None, str | None], ...] | None = None   # the block's own estimation sample: one or more spans, each a
    #                           (first, last) quarter. Used only when the likelihood is computed block by block (decisions 89, 95)
    expectations: str | None = None        # the block's own expectations setting; None: the model's (decision 101)

    def __post_init__(self):
        for name in ("inputs", "outputs", "equations"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.over is not None:
            object.__setattr__(self, "over", tuple(self.over))
        if self.code is not None and self.equations:
            raise ValueError("a block has either equations or code, not both")
        if self.long_run and (self.shocks or self.initial or self.code is not None or self.sample is not None or self.expectations is not None):
            raise ValueError("a long-run block has no shocks, initial values, code, sample or expectations setting")
        if self.sample is not None:
            object.__setattr__(self, "sample", _checked_sample(self.sample))


def _checked_sample(sample) -> tuple[tuple[str | None, str | None], ...]:
    """A block's sample as a tuple of (first, last) spans, or a ValueError saying what is wrong with it. One span may leave out
    either end. Several spans are in order of time and do not overlap; only the first may leave out its first quarter and only
    the last its last. Quarters compare correctly as text (1993Q1 < 1993Q2 < 1994Q1)."""
    form = "a block's sample is one or more spans, each a first and a last quarter such as 1993Q1"
    try:
        spans = tuple(tuple(span) for span in sample)
    except TypeError:
        raise ValueError(f"{form}, not {sample!r}") from None
    if not spans or any(len(span) != 2 or any(q is not None and not re.fullmatch(r"\d{4}Q[1-4]", str(q)) for q in span) for span in spans):
        raise ValueError(f"{form}, not {sample!r}")
    for i, (first, last) in enumerate(spans):
        if (first is None and i > 0) or (last is None and i < len(spans) - 1) or (first is None and last is None):
            raise ValueError(f"{form}; only the first span may leave out its first quarter and only the last its last, and a span gives at least one: {sample!r}")
        if first is not None and last is not None and first > last:
            raise ValueError(f"a span of a block's sample ends before it starts: {first} to {last}")
        if i > 0 and first <= spans[i - 1][1]:
            raise ValueError(f"the spans of a block's sample are in order of time and do not overlap: {spans[i - 1][1]} is followed by {first}")
    return spans


@dataclass(frozen=True)
class DataLink:
    """One data series. `observes`: the model must explain it. `feeds`: it supplies an outside variable. Neither: it is used only
    by restrictions. `error` is distribution text, or None when the series is observed exactly."""

    observes: str | None = None
    feeds: str | None = None
    error: str | None = None
    parameters: dict[str, Parameter] = field(default_factory=dict)
    transform: str | None = None

    def __post_init__(self):
        if self.observes is not None and self.feeds is not None:
            raise ValueError("a data series either is observed or feeds an outside variable, not both")
        if self.feeds is not None and self.error is not None:
            raise ValueError("a series that feeds an outside variable is taken as given, so it has no measurement error")

    @property
    def role(self) -> str:
        return "observes" if self.observes is not None else "feeds" if self.feeds is not None else "auxiliary"


@dataclass(frozen=True)
class Restriction:
    quantity: str
    require: str


@dataclass(frozen=True)
class Hold:
    """One variable held on a path in a scenario, and the shock that adjusts to keep it there. The path is the variable's
    baseline value times `scale` plus `add` (so the defaults hold it at baseline), for the scenario's first `periods` periods
    (all of them if None). `add` is one number, or one number for each period held, for a path that changes over time
    (1, 1, 1, 1, 0, 0, ...: one above baseline for four periods, then at baseline); `periods` is then their count. Or, with
    `as_in` naming another scenario of the specification, the path is the one the variable takes in that scenario (decision
    98): the same path for one variable while something else is held differently."""

    variable: str
    adjusting: str
    add: float | tuple[float, ...] = 0.0
    scale: float = 1.0
    periods: int | None = None
    as_in: str | None = None

    def __post_init__(self):
        if isinstance(self.add, (list, tuple)):
            object.__setattr__(self, "add", tuple(float(a) for a in self.add))
            if not self.add:
                raise ValueError(f"{self.variable}: a path of additions has at least one value")
            if self.periods is None:
                object.__setattr__(self, "periods", len(self.add))
            elif self.periods != len(self.add):
                raise ValueError(f"{self.variable} is held for {self.periods} periods but its path of additions has {len(self.add)} values")
        if self.as_in is not None and (self.add != 0.0 or self.scale != 1.0):
            raise ValueError(f"{self.variable} follows its path in scenario {self.as_in!r}, so it takes no `add` or `scale`")


@dataclass(frozen=True)
class Scenario:
    """What is held at what values, and which shocks adjust to make that so (decision 91). The baseline is the model stepped
    forward for `periods` periods with every shock at zero: from the state the data give just before `start` (a quarter), with
    the outside variables' values from the data; or, with no `start`, from a state of zeros with outside variables at zero,
    which serves a model whose steps are straight lines. The scenario is the same path with each held variable on its path,
    one period at a time: nothing in the model anticipates what is held later."""

    periods: int
    start: str | None = None
    hold: tuple[Hold, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "hold", tuple(self.hold))
        if not isinstance(self.periods, int) or self.periods < 1:
            raise ValueError("a scenario's periods is a whole number of at least 1")
        if self.start is not None and not re.fullmatch(r"\d{4}Q[1-4]", str(self.start)):
            raise ValueError(f"a scenario's start is a quarter such as 2019Q1, not {self.start!r}")
        for h in self.hold:
            if h.periods is not None and not (isinstance(h.periods, int) and 1 <= h.periods <= self.periods):
                raise ValueError(f"{h.variable} is held for {h.periods!r} periods: a whole number from 1 to the scenario's {self.periods}")
        if len({h.variable for h in self.hold}) != len(self.hold) or len({h.adjusting for h in self.hold}) != len(self.hold):
            raise ValueError("each held variable, and each adjusting shock, may appear once in a scenario")


@dataclass(frozen=True)
class Model:
    name: str
    time: str = "quarterly"
    sets: dict[str, tuple] = field(default_factory=dict)
    calendar: dict[str, str] = field(default_factory=dict)
    expectations: str = "rational"
    parameters: dict[str, Parameter] = field(default_factory=dict)   # model-level, shared by every block
    blocks: dict[str, Block] = field(default_factory=dict)
    data: dict[str, DataLink] = field(default_factory=dict)
    restrictions: dict[str, Restriction] = field(default_factory=dict)
    scenarios: dict[str, Scenario] = field(default_factory=dict)
    concepts: dict[str, str] = field(default_factory=dict)   # shared names (decision 96): a name that means the same thing in every
    #   model, given here as an expression in this model's variables (cash_rate: "400 * r") or as one of its shocks
    #   (policy_shock: "monetary_policy.eps_r"). Scenarios and quantities may use the name wherever a variable or shock goes.

    def __post_init__(self):
        object.__setattr__(self, "sets", {name: tuple(elements) for name, elements in self.sets.items()})
        for name in self.concepts:
            if not re.fullmatch(r"[A-Za-z_]\w*", str(name)):
                raise ValueError(f"a shared name is a plain name such as cash_rate, not {name!r}")

    # Looking things up by target -------------------------------------------------------------------------------------------

    def parameter(self, target: str) -> Parameter:
        owner, name = split_target(target)
        try:
            return self._parameters_of(owner)[name]
        except KeyError:
            raise KeyError(f"no parameter {target!r}") from None

    def _parameters_of(self, owner: str | None) -> dict[str, Parameter]:
        if owner is None:
            return self.parameters
        if owner in self.blocks:
            return self.blocks[owner].parameters
        if owner in self.data:
            return self.data[owner].parameters
        raise KeyError(f"no block or data series named {owner!r}")

    def with_parameter(self, target: str, parameter: Parameter | None) -> "Model":
        """A copy with one parameter set, added, or (with None) removed."""
        owner, name = split_target(target)
        parameters = dict(self._parameters_of(owner))
        if parameter is None:
            del parameters[name]
        else:
            parameters[name] = parameter
        if owner is None:
            return replace(self, parameters=parameters)
        if owner in self.blocks:
            return replace(self, blocks={**self.blocks, owner: replace(self.blocks[owner], parameters=parameters)})
        return replace(self, data={**self.data, owner: replace(self.data[owner], parameters=parameters)})


_TEMPLATE_KEY = re.compile(r"^\s*([A-Za-z_]\w*)\s*\[\s*([A-Za-z_]\w*)\s+in\s+([A-Za-z_]\w*)\s*\]\s*$")


def parse_block_key(key: str) -> tuple[str, tuple[str, str] | None]:
    """A block's name as written in a file or an edit: 'name', or 'name[j in set]' for a template block, as (name, over)."""
    template = _TEMPLATE_KEY.match(str(key))
    return (template.group(1), (template.group(2), template.group(3))) if template else (str(key), None)


def block_key(name: str, block: "Block") -> str:
    """The way back: how a block's name is written, 'name[j in set]' for a template block."""
    return f"{name}[{block.over[0]} in {block.over[1]}]" if block.over else name


def split_target(target: str) -> tuple[str | None, str]:
    owner, _, name = target.rpartition(".")
    return (owner or None), name


def port(reference: str) -> tuple[str, tuple[str, ...]]:
    """A port such as 'y[series]', 'x' or 'lambda_k[j]', as (variable name, the names in brackets)."""
    expr = parse_expression(reference)
    if isinstance(expr, Name):
        return expr.id, ()
    if isinstance(expr, Index) and isinstance(expr.base, Name) and all(isinstance(item, Name) for item in expr.items):
        return expr.base.id, tuple(item.id for item in expr.items)
    raise ValueError(f"a port is a variable name, optionally followed by set or element names in brackets: {reference!r}")
