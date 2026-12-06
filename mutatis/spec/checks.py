"""Checks on a specification that need no numbers: does everything parse, does every name refer to something, does each
variable come from exactly one place. Counting equations against variables needs the shapes of vector variables, so it is
done when the model is compiled.

Each check returns findings rather than raising, so that a tool can show every problem at once.
"""

import re
from dataclasses import dataclass

from mutatis.spec.expr import Call, Compare, Expr, Index, Name, Over, ParseError, Range, Shift, parse_expression
from mutatis.spec.model import Block, Model, port
from mutatis.spec.vocabulary import DISTRIBUTIONS, DOMAINS, EXPECTATION_SCHEMES, NO_PRIOR


@dataclass(frozen=True)
class Finding:
    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.where}: {self.message}"


def check(model: Model) -> list[Finding]:
    findings: list[Finding] = []
    elements = {str(x) for values in model.sets.values() for x in values}
    clash = elements & set(model.sets)
    if clash:
        findings.append(Finding("sets", f"names used both as a set and as an element: {sorted(clash)}"))
    findings += _expectations("expectations", model.expectations)
    for name, block in model.blocks.items():
        for where, own in ((name, block), *((f"{name}.overrides.{element}", instance) for element, instance in block.overrides.items())):
            if own.expectations is not None:
                findings += _expectations(f"{where}.expectations", own.expectations)
    for name, text in model.calendar.items():
        findings += _parses(f"calendar.{name}", text)
    findings += _parameters("parameters", model.parameters, model)
    produced, findings_produced = _produced(model, long_run=False)
    derived, findings_derived = _produced(model, long_run=True)
    findings += findings_produced + findings_derived + _derived_names(model, produced, derived)
    fed = {variable for series, link in model.data.items() if link.feeds for variable in _expand(link.feeds, model, {})}
    for name, block in model.blocks.items():
        findings += _block(name, block, model, derived if block.long_run else produced, set() if block.long_run else fed, derived)
    findings += _data(model, produced, fed, derived)
    for name, restriction in model.restrictions.items():
        findings += _parses(f"restrictions.{name}.quantity", restriction.quantity)
        findings += _parses(f"restrictions.{name}.require", "_ " + restriction.require)
    for name, text in model.concepts.items():
        if not re.fullmatch(r"\w+\.\w+(\[[^\]]*\])?", text.strip()):   # a shock by its block and name, such as policy.e, is not an expression
            findings += _parses(f"concepts.{name}", text)
    return findings


def _parses(where: str, text: str, shifts: bool = True) -> list[Finding]:
    try:
        parse_expression(text, shifts=shifts)
    except ParseError as error:
        return [Finding(where, str(error))]
    return []


def _expectations(where: str, setting: str) -> list[Finding]:
    try:
        expr = parse_expression(setting, shifts=False)
    except ParseError as error:
        return [Finding(where, str(error))]
    name = expr.id if isinstance(expr, Name) else expr.func if isinstance(expr, Call) else None
    if name not in EXPECTATION_SCHEMES:
        return [Finding(where, f"unknown scheme {setting!r}; known: {sorted(EXPECTATION_SCHEMES)}")]
    return []


def _distribution(where: str, text: str) -> list[Finding]:
    try:
        expr = parse_expression(text, shifts=False)
    except ParseError as error:
        return [Finding(where, str(error))]
    name = expr.id if isinstance(expr, Name) else expr.func if isinstance(expr, Call) else None
    if name not in DISTRIBUTIONS and name != NO_PRIOR:
        return [Finding(where, f"unknown distribution {text!r}; known: {sorted(DISTRIBUTIONS)}")]
    return []


def _parameters(where: str, parameters: dict, model: Model) -> list[Finding]:
    findings = []
    for name, parameter in parameters.items():
        if parameter.prior is not None:
            findings += _distribution(f"{where}.{name}.prior", parameter.prior)
        if parameter.domain is not None and parameter.domain not in DOMAINS:
            findings.append(Finding(f"{where}.{name}", f"unknown domain {parameter.domain!r}; known: {sorted(DOMAINS)}"))
        for set_name in parameter.shape:
            if set_name not in model.sets:
                findings.append(Finding(f"{where}.{name}", f"shape refers to unknown set {set_name!r}"))
    return findings


def _expand(reference: str, model: Model, substitute: dict[str, str]) -> set[tuple[str, tuple[str, ...]]]:
    """A port as the set of (variable, element names) it covers: 'y[series]' covers every element of series."""
    name, items = port(reference)
    combinations: list[tuple[str, ...]] = [()]
    for item in items:
        item = substitute.get(item, item)
        options = [str(x) for x in model.sets[item]] if item in model.sets else [item]
        combinations = [c + (o,) for c in combinations for o in options]
    return {(name, c) for c in combinations}


def instances(name: str, block: Block, model: Model):
    """The block's instances as (label, block, substitution). A plain block has one; a template has one per element of its set."""
    if block.over is None:
        yield name, block, {}
        return
    index, set_name = block.over
    for element in model.sets.get(set_name, ()):
        element = str(element)
        yield f"{name}[{element}]", block.overrides.get(element, block), {index: element}


def derived_names(model: Model) -> set[str]:
    """The names of the parameters that long-run blocks compute."""
    return {port(o)[0] for name, block in model.blocks.items() if block.long_run
            for _, instance, _ in instances(name, block, model) for o in instance.outputs}


def _produced(model: Model, long_run: bool):
    """What the blocks of one kind produce: variables (ordinary blocks) or computed parameters (long-run blocks)."""
    produced: dict[tuple[str, tuple[str, ...]], str] = {}
    findings = []
    for name, block in model.blocks.items():
        if block.long_run != long_run:
            continue
        if block.over is not None and block.over[1] not in model.sets:
            findings.append(Finding(f"blocks.{name}", f"template over unknown set {block.over[1]!r}"))
            continue
        for label, instance, substitute in instances(name, block, model):
            for output in instance.outputs:
                try:
                    covered = _expand(output, model, substitute)
                except ValueError as error:
                    findings.append(Finding(f"blocks.{label}.outputs", str(error)))
                    continue
                for variable in covered:
                    if variable in produced:
                        findings.append(Finding(f"blocks.{label}", f"{_show(variable)} is already an output of {produced[variable]}"))
                    produced[variable] = label
    return produced, findings


def _derived_names(model: Model, produced, derived) -> list[Finding]:
    findings = []
    variables = {name for name, _ in produced}
    for name in sorted({name for name, _ in derived}):
        where = f"blocks.{derived[next(v for v in derived if v[0] == name)]}.outputs"
        if name in model.parameters:
            findings.append(Finding(where, f"{name!r} is computed by a long-run block and also a model-level parameter"))
        if name in variables:
            findings.append(Finding(where, f"{name!r} is computed by a long-run block and also a variable"))
    return findings


def _show(variable) -> str:
    name, items = variable
    return f"{name}[{', '.join(items)}]" if items else name


def _block(name: str, block: Block, model: Model, produced, fed, derived) -> list[Finding]:
    """`produced`: what this block's inputs may come from (variables for an ordinary block, computed parameters for a
    long-run block); `derived`: every computed parameter, which any block may use by name."""
    where = f"blocks.{name}"
    findings = _parameters(f"{where}.parameters", block.parameters, model)
    for element, override in block.overrides.items():
        if override.long_run != block.long_run:
            findings.append(Finding(f"{where}.overrides.{element}", "an instance must be a long-run block exactly when its template is"))
    for shock_name, shock in block.shocks.items():
        findings += _distribution(f"{where}.shocks.{shock_name}", shock.distribution)
    for variable, text in block.initial.items():
        findings += _distribution(f"{where}.initial.{variable}", text)
    outputs = {port(o)[0] for o in block.outputs}
    for variable, text in block.steady_state.items():
        if variable not in outputs:
            findings.append(Finding(f"{where}.steady_state.{variable}", f"{variable!r} is not an output of this block"))
        try:
            parse_expression(text)
        except ParseError as error:
            findings.append(Finding(f"{where}.steady_state.{variable}", str(error)))
    if block.over is not None:
        set_elements = {str(x) for x in model.sets.get(block.over[1], ())}
        for element in block.overrides:
            if element not in set_elements:
                findings.append(Finding(f"{where}.overrides", f"{element!r} is not an element of {block.over[1]!r}"))
        for parameter_name, parameter in block.parameters.items():
            for element in parameter.separate:
                if element not in set_elements:
                    findings.append(Finding(f"{where}.parameters.{parameter_name}.separate", f"{element!r} is not an element of {block.over[1]!r}"))
    for instance_name, instance, substitute in instances(name, block, model):
        label = f"blocks.{instance_name}"
        for reference in instance.inputs:
            try:
                needed = _expand(reference, model, substitute)
            except ValueError as error:
                findings.append(Finding(f"{label}.inputs", str(error)))
                continue
            for variable in needed:
                if block.long_run:
                    if variable not in produced:
                        findings.append(Finding(f"{label}.inputs", f"{_show(variable)} is not an output of any long-run block"))
                elif variable not in produced and variable not in fed and variable[0] not in model.calendar:
                    findings.append(Finding(f"{label}.inputs", f"{_show(variable)} is not an output of any block, fed by any data series, or a calendar variable"))
        findings += _names(label, instance, block, model, {name for name, _ in derived})
        if block.long_run:
            findings += _long_run(label, instance)
    return findings


def _long_run(where: str, instance: Block) -> list[Finding]:
    """A long-run block's equations and definitions hold in the long run: no time shifts, differences or expectations."""
    findings = []
    texts = [(f"{where}.equations[{i}]", text) for i, text in enumerate(instance.equations)]
    texts += [(f"{where}.definitions.{name}", text) for name, text in instance.definitions.items()]
    for place, text in texts:
        try:
            expr = parse_expression(text)
        except ParseError:
            continue  # reported by _names
        if _dynamic(expr):
            findings.append(Finding(place, "a long-run block has no time shifts, differences (d) or expectations (E)"))
    return findings


def _dynamic(expr: Expr) -> bool:
    if isinstance(expr, Shift) or (isinstance(expr, Call) and expr.func in ("E", "d")):
        return True
    children = [getattr(expr, f) for f in ("operand", "left", "right", "base", "body") if isinstance(getattr(expr, f, None), Expr)]
    children += [*getattr(expr, "args", ()), *(v for _, v in getattr(expr, "kwargs", ())), *getattr(expr, "items", ())]
    return any(_dynamic(c) for c in children if isinstance(c, Expr))


def _names(where: str, instance: Block, template: Block, model: Model, derived: set[str]) -> list[Finding]:
    """Every name in the equations and definitions refers to a port, parameter (including one a long-run block computes),
    shock, definition, set, element or calendar variable."""
    allowed = {port(r)[0] for r in (*instance.inputs, *instance.outputs)}
    allowed |= set(instance.parameters) | set(template.parameters) | set(instance.shocks) | set(instance.definitions) | set(model.parameters) | derived
    allowed |= set(model.sets) | {str(x) for values in model.sets.values() for x in values} | set(model.calendar)
    if template.over is not None:
        allowed.add(template.over[0])
    findings = []
    texts = [(f"{where}.equations[{i}]", text, True) for i, text in enumerate(instance.equations)]
    texts += [(f"{where}.definitions.{name}", text, False) for name, text in instance.definitions.items()]
    for place, text, is_equation in texts:
        try:
            expr = parse_expression(text)
        except ParseError as error:
            findings.append(Finding(place, str(error)))
            continue
        if is_equation and not (isinstance(expr, Compare) and expr.op == "="):
            findings.append(Finding(place, "an equation needs exactly one '=' between its two sides"))
        for name in sorted(_free_names(expr) - allowed):
            findings.append(Finding(place, f"{name!r} is not an input, output, parameter, shock or definition of this block, nor a set, element or calendar variable"))
    return findings


def _free_names(expr: Expr, bound: frozenset = frozenset()) -> set[str]:
    match expr:
        case Name(id=name):
            return set() if name in bound else {name}
        case Over(index=index, body=body):
            return _free_names(body, bound | {index})
        case Range():
            return set()
        case Shift(base=base, lag=lag):
            return _free_names(base, bound) | _free_names(lag, bound)
        case Index(base=base, items=items):
            return _free_names(base, bound).union(*(_free_names(i, bound) for i in items))
        case Call(args=args, kwargs=kwargs):
            return set().union(*(_free_names(a, bound) for a in args), *(_free_names(v, bound) for _, v in kwargs))
    children = [getattr(expr, f) for f in ("operand", "left", "right") if hasattr(expr, f)]
    return set().union(*(_free_names(c, bound) for c in children))


def _data(model: Model, produced, fed, derived) -> list[Finding]:
    findings = []
    variables = {name for name, _ in produced} | {name for name, _ in fed}
    for series, link in model.data.items():
        where = f"data.{series}"
        findings += _parameters(f"{where}.parameters", link.parameters, model)
        if link.error is not None:
            findings += _distribution(f"{where}.error", link.error)
        if link.feeds is not None:
            for variable in _expand(link.feeds, model, {}):
                if variable in produced:
                    findings.append(Finding(where, f"feeds {_show(variable)}, which is already an output of {produced[variable]}"))
        if link.observes is not None:
            try:
                expr = parse_expression(link.observes)
            except ParseError as error:
                findings.append(Finding(f"{where}.observes", str(error)))
                continue
            allowed = variables | set(link.parameters) | set(model.parameters) | {name for name, _ in derived} | set(model.sets) | {str(x) for v in model.sets.values() for x in v}
            for name in sorted(_free_names(expr) - allowed):
                findings.append(Finding(f"{where}.observes", f"{name!r} is not a model variable"))
            if not _free_names(expr) & (variables | set(model.calendar)) and link.error is None:
                findings.append(Finding(where, "observes no variable, so it is a long-run observation (one number, decision 72): it needs "
                                               "an error distribution; to hold a long-run value exactly, use a long-run block"))
    return findings
