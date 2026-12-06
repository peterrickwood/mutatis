"""Reading and writing specifications as YAML (or any equivalent nested dictionaries, such as JSON).

Unknown keys are errors, not ignored: a typo, or a comma inside an unquoted value in YAML's inline `{...}` form (which YAML
reads as a second key), must not silently change the model.
"""

import re
from dataclasses import fields
from typing import Any

import yaml

from mutatis.spec.model import Block, DataLink, Hold, Model, Parameter, Restriction, Scenario, Shock, block_key, parse_block_key

_SHOCK_KEY = re.compile(r"^\s*([A-Za-z_]\w*)\s*(?:\[\s*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*\])?\s*$")
_RANGE = re.compile(r"^\s*(-?\d+)\s*\.\.\s*(-?\d+)\s*$")


class SpecError(ValueError):
    pass


def _check_keys(where: str, given: dict, allowed: set[str]):
    if not isinstance(given, dict):
        raise SpecError(f"{where}: expected a mapping, got {type(given).__name__}")
    unknown = set(given) - allowed
    if unknown:
        hint = " (a comma inside an unquoted value in {...} splits it into two keys: quote the value)" if any(")" in str(k) for k in unknown) else ""
        raise SpecError(f"{where}: unknown key(s) {sorted(map(str, unknown))}; allowed: {sorted(allowed)}{hint}")


def _set_elements(where: str, value) -> tuple:
    if isinstance(value, str):
        match = _RANGE.match(value)
        if not match:
            raise SpecError(f"{where}: a set is a list of names or a range such as 1..4, got {value!r}")
        start, stop = int(match.group(1)), int(match.group(2))
        return tuple(range(start, stop + 1))
    if not isinstance(value, list):
        raise SpecError(f"{where}: a set is a list of names or a range such as 1..4")
    return tuple(value)


def parameter_from_dict(where: str, value: dict) -> Parameter:
    _check_keys(where, value, {"fixed", "prior", "shape", "domain", "separate"})
    separate = {str(element): parameter_from_dict(f"{where}.separate.{element}", v) for element, v in value.get("separate", {}).items()}
    try:
        return Parameter(fixed=value.get("fixed"), prior=_text(value.get("prior")), shape=tuple(value.get("shape", ())),
                         domain=value.get("domain"), separate=separate)
    except ValueError as error:
        raise SpecError(f"{where}: {error}") from None


def _text(value):
    return None if value is None else str(value)


def block_from_dict(where: str, value: dict) -> Block:
    _check_keys(where, value, {"inputs", "outputs", "parameters", "definitions", "shocks", "initial", "steady_state", "equations", "code", "overrides",
                               "long_run", "sample", "expectations"})
    if not isinstance(value.get("long_run", False), bool):
        raise SpecError(f"{where}.long_run: true or false, got {value['long_run']!r}")
    shocks = {}
    for key, distribution in (value.get("shocks") or {}).items():
        match = _SHOCK_KEY.match(str(key))
        if not match:
            raise SpecError(f"{where}.shocks: a shock is a name, optionally followed by set names in brackets: {key!r}")
        shape = tuple(s.strip() for s in match.group(2).split(",")) if match.group(2) else ()
        shocks[match.group(1)] = Shock(str(distribution), shape)
    overrides = {str(element): block_from_dict(f"{where}.overrides.{element}", v) for element, v in (value.get("overrides") or {}).items()}
    sample = value.get("sample")
    if sample is not None:
        spans = [sample] if isinstance(sample, dict) else sample
        if not isinstance(spans, list) or not spans or any(not isinstance(span, dict) or not span or set(span) - {"first", "last"} for span in spans):
            raise SpecError(f"{where}.sample: give first and/or last, each a quarter such as 1993Q1, or a list of such spans for a sample with gaps")
        sample = tuple((_text(span.get("first")), _text(span.get("last"))) for span in spans)
    try:
        return Block(inputs=tuple(value.get("inputs") or ()), outputs=tuple(value.get("outputs") or ()),
                     parameters={k: parameter_from_dict(f"{where}.parameters.{k}", v) for k, v in (value.get("parameters") or {}).items()},
                     definitions={k: str(v) for k, v in (value.get("definitions") or {}).items()}, shocks=shocks,
                     initial={k: str(v) for k, v in (value.get("initial") or {}).items()},
                     steady_state={k: str(v) for k, v in (value.get("steady_state") or {}).items()},
                     equations=tuple(str(e) for e in (value.get("equations") or ())), code=value.get("code"), overrides=overrides,
                     long_run=value.get("long_run", False), sample=sample, expectations=_text(value.get("expectations")))
    except ValueError as error:
        raise SpecError(f"{where}: {error}") from None


def data_link_from_dict(where: str, value: dict) -> DataLink:
    _check_keys(where, value or {}, {"observes", "feeds", "error", "parameters", "transform"})
    value = value or {}
    error = value.get("error")
    try:
        return DataLink(observes=_text(value.get("observes")), feeds=_text(value.get("feeds")), error=None if error in (None, "none") else str(error),
                        parameters={k: parameter_from_dict(f"{where}.parameters.{k}", v) for k, v in (value.get("parameters") or {}).items()},
                        transform=value.get("transform"))
    except ValueError as error:
        raise SpecError(f"{where}: {error}") from None


def scenario_from_dict(where: str, value: dict) -> Scenario:
    _check_keys(where, value, {"periods", "start", "hold"})
    holds = []
    for i, hold in enumerate(value.get("hold") or ()):
        _check_keys(f"{where}.hold[{i}]", hold, {"variable", "adjusting", "add", "scale", "periods", "as_in"})
        if "variable" not in hold or "adjusting" not in hold:
            raise SpecError(f"{where}.hold[{i}]: give the variable held and the shock adjusting")
        add = hold.get("add", 0.0)
        try:
            holds.append(Hold(str(hold["variable"]), str(hold["adjusting"]), tuple(float(a) for a in add) if isinstance(add, list) else float(add),
                              float(hold.get("scale", 1.0)), hold.get("periods"), _text(hold.get("as_in"))))
        except (ValueError, TypeError) as error:
            raise SpecError(f"{where}.hold[{i}]: {error}") from None
    try:
        return Scenario(periods=value.get("periods"), start=_text(value.get("start")), hold=tuple(holds))
    except ValueError as error:
        raise SpecError(f"{where}: {error}") from None


def scenario_to_dict(scenario: Scenario) -> dict:
    out: dict[str, Any] = {"periods": scenario.periods}
    if scenario.start is not None:
        out["start"] = scenario.start
    if scenario.hold:
        out["hold"] = [{"variable": h.variable, "adjusting": h.adjusting, **({"add": list(h.add) if isinstance(h.add, tuple) else h.add} if h.add != 0.0 else {}),
                        **({"scale": h.scale} if h.scale != 1.0 else {}), **({"periods": h.periods} if h.periods is not None and not isinstance(h.add, tuple) else {}),
                        **({"as_in": h.as_in} if h.as_in is not None else {})} for h in scenario.hold]
    return out


def model_from_dict(value: dict) -> Model:
    _check_keys("model", value, {"model", "time", "sets", "calendar", "expectations", "parameters", "blocks", "data", "restrictions", "scenarios", "concepts"})
    blocks = {}
    for key, block in (value.get("blocks") or {}).items():
        name, over = parse_block_key(key)
        if name in blocks:
            raise SpecError(f"blocks: {name!r} appears twice")
        built = block_from_dict(f"blocks.{name}", block)
        blocks[name] = Block(**{f.name: getattr(built, f.name) for f in fields(Block) if f.name != "over"}, over=over)
    restrictions = {}
    for name, restriction in (value.get("restrictions") or {}).items():
        _check_keys(f"restrictions.{name}", restriction, {"quantity", "require"})
        restrictions[str(name)] = Restriction(str(restriction["quantity"]), str(restriction["require"]))
    try:
        return Model(name=str(value["model"]), time=value.get("time", "quarterly"),
                     sets={k: _set_elements(f"sets.{k}", v) for k, v in (value.get("sets") or {}).items()},
                     calendar={k: str(v) for k, v in (value.get("calendar") or {}).items()}, expectations=str(value.get("expectations", "rational")),
                     parameters={k: parameter_from_dict(f"parameters.{k}", v) for k, v in (value.get("parameters") or {}).items()},
                     blocks=blocks, data={str(k): data_link_from_dict(f"data.{k}", v) for k, v in (value.get("data") or {}).items()},
                     restrictions=restrictions,
                     scenarios={str(k): scenario_from_dict(f"scenarios.{k}", v) for k, v in (value.get("scenarios") or {}).items()},
                     concepts={str(k): str(v) for k, v in (value.get("concepts") or {}).items()})
    except ValueError as error:
        raise SpecError(f"model: {error}") from None


def load_model(text: str) -> Model:
    return model_from_dict(yaml.safe_load(text))


# Writing ----------------------------------------------------------------------------------------------------------------------

def _thaw(value):
    return [_thaw(v) for v in value] if isinstance(value, tuple) else value


def parameter_to_dict(parameter: Parameter) -> dict:
    out: dict[str, Any] = {"fixed": _thaw(parameter.fixed)} if parameter.fixed is not None else {"prior": parameter.prior}
    if parameter.shape:
        out["shape"] = list(parameter.shape)
    if parameter.domain:
        out["domain"] = parameter.domain
    if parameter.separate:
        out["separate"] = {k: parameter_to_dict(v) for k, v in parameter.separate.items()}
    return out


def block_to_dict(block: Block) -> dict:
    out: dict[str, Any] = {"long_run": True} if block.long_run else {}
    if block.expectations is not None:
        out["expectations"] = block.expectations
    if block.inputs:
        out["inputs"] = list(block.inputs)
    if block.outputs:
        out["outputs"] = list(block.outputs)
    if block.parameters:
        out["parameters"] = {k: parameter_to_dict(v) for k, v in block.parameters.items()}
    if block.definitions:
        out["definitions"] = dict(block.definitions)
    if block.shocks:
        out["shocks"] = {(f"{k}[{', '.join(s.shape)}]" if s.shape else k): s.distribution for k, s in block.shocks.items()}
    if block.initial:
        out["initial"] = dict(block.initial)
    if block.steady_state:
        out["steady_state"] = dict(block.steady_state)
    if block.equations:
        out["equations"] = list(block.equations)
    if block.code:
        out["code"] = block.code
    if block.overrides:
        out["overrides"] = {k: block_to_dict(v) for k, v in block.overrides.items()}
    if block.sample is not None:
        spans = [{k: v for k, v in zip(("first", "last"), span) if v is not None} for span in block.sample]
        out["sample"] = spans[0] if len(spans) == 1 else spans
    return out


def data_link_to_dict(link: DataLink) -> dict:
    out = {k: getattr(link, k) for k in ("observes", "feeds", "error", "transform") if getattr(link, k) is not None}
    if link.parameters:
        out["parameters"] = {k: parameter_to_dict(v) for k, v in link.parameters.items()}
    return out


def model_to_dict(model: Model) -> dict:
    out: dict[str, Any] = {"model": model.name, "time": model.time}
    if model.sets:
        out["sets"] = {k: list(v) for k, v in model.sets.items()}
    if model.calendar:
        out["calendar"] = dict(model.calendar)
    out["expectations"] = model.expectations
    if model.parameters:
        out["parameters"] = {k: parameter_to_dict(v) for k, v in model.parameters.items()}
    out["blocks"] = {block_key(k, b): block_to_dict(b) for k, b in model.blocks.items()}
    if model.data:
        out["data"] = {k: data_link_to_dict(v) for k, v in model.data.items()}
    if model.restrictions:
        out["restrictions"] = {k: {"quantity": r.quantity, "require": r.require} for k, r in model.restrictions.items()}
    if model.scenarios:
        out["scenarios"] = {k: scenario_to_dict(v) for k, v in model.scenarios.items()}
    if model.concepts:
        out["concepts"] = dict(model.concepts)
    return out


def dump_model(model: Model) -> str:
    return yaml.safe_dump(model_to_dict(model), sort_keys=False, width=200, allow_unicode=True)
