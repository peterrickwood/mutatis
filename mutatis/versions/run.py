"""Running a version of a model, storing the result, and comparing results.

A run is keyed by everything that says what is estimated and how: the specification (after edits), the data, the method
settings and the random seed. The time a run may take (`BUDGET`) is recorded with it and is not part of its key: a stored
run answers a request whatever the time allowed, unless it stopped short of its convergence tests and the request allows
more time than it had, in which case it is run again and replaced (decision 102). Nor is how the work is spread over the
machine (`SPREAD`): runs that differ only in that are different draws from the same posterior, and one answers for the
other (decision 109). Its folder holds:

    spec.yaml       the specification that was estimated
    run.json        the key, the edits applied, a fingerprint of the data, the settings, and the method used
    posterior.npz   the weighted draws of the unconstrained unknowns
    data.npz        the data it was estimated on, exactly (dates, series names, values)
    summary.json    per-parameter posterior summaries, and the log marginal likelihood when defined
    quantities.npz  the draws (or, for ranges, the bounds) of each reported quantity

A run by the general sampler is stored twice (decision 115): first when its first answer is in, marked `provisional` in its
summary, while the sampler goes on with what gives confidence in it; then, in the same place, when it ends. A provisional
run left behind by a run that was stopped answers no request: it is run again and replaced.
"""

import hashlib
import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from mutatis import _jax_config  # noqa: F401
from mutatis.infer.estimate import choose_method, estimate, takes
from mutatis.infer.estimate import settings as method_settings
from mutatis.infer.intervals import bootstrap_standard_errors, robust_credible_interval, shortest_centred_interval
from mutatis.infer.posterior import Posterior
from mutatis.measure.data import Dataset
from mutatis.numerics.parallel import make_room_for_programs
from mutatis.spec.diff import diff
from mutatis.spec.edits import Edit, apply_edits, edit_from_dict
from mutatis.spec.model import Model
from mutatis.spec.yaml_io import dump_model, load_model, model_to_dict
from mutatis.versions.pipeline import prepare

SUMMARY_DRAWS = 4000
DRAWS_AT_ONCE = 500         # quantities are computed for this many draws at a time, since the working memory of every draw in a batch is held at once
BUDGET = ("max_seconds",)   # settings that say how long a run may take, not what it estimates: recorded, and left out of the key
SPREAD = ("processes",)     # settings that say how the work is spread over the machine, not what is estimated: recorded, and left out of the key

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Result:
    folder: Path
    model: Model
    run: dict
    summary: dict


def data_fingerprint(dataset: Dataset) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(list(dataset.dates)).encode())
    for name in sorted(dataset.series):
        digest.update(name.encode())
        digest.update(np.ascontiguousarray(dataset.series[name], dtype=float).tobytes())
    return digest.hexdigest()


def run_key(model: Model, dataset: Dataset, settings: dict, seed: int) -> str:
    settings = {k: v for k, v in settings.items() if k not in BUDGET + SPREAD}
    payload = json.dumps({"model": model_to_dict(model), "data": data_fingerprint(dataset), "settings": settings, "seed": seed}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _answers(stored: "Result", settings: dict) -> bool:
    """Whether a stored run answers a request with these settings (the same in everything but the time allowed): it does
    unless it stopped short of its convergence tests and the request allows more time than it had."""
    had = stored.run["settings"]
    if stored.summary.get("provisional"):   # the first answer of a run that did not end
        return False
    return stored.summary.get("converged") is not False or all(settings[k] <= had.get(k, settings[k]) for k in BUDGET if k in settings)


def summarise(problem, posterior: Posterior, key, report=(), by_draw: dict | None = None) -> dict:
    """`by_draw`: the reported quantities' draws (`_reported_draws`), if the caller has them already."""
    summary = _summarise_parameters(problem, posterior, key)
    if posterior.diagnostics.get("peak") is not None:   # each parameter's value at the highest certified peak, beside its draws
        at_peak = problem.parameters(jnp.asarray(posterior.diagnostics["peak"]))
        for name, info in problem.system.parameters.items():
            if info.kind not in ("fixed", "no_prior"):
                for label, value in zip(_element_labels(name, info.axes, problem.system.sets), np.asarray(at_peak[name]).reshape(-1)):
                    summary["parameters"][label]["peak"] = float(value)
    summary["quantities"] = _summarise_quantities(problem, posterior, key, report, by_draw)
    for name in ("plausibility", "max_rhat", "min_ess", "divergences", "divergences_outside", "divergence_note", "trajectories_cut_off", "cut_off_note", "round_trips", "converged", "status", "findings",
                 "peak_search"):
        if name in posterior.diagnostics:
            summary[name] = posterior.diagnostics[name]
    return summary


def _summarise_quantities(problem, posterior, key, report, by_draw: dict | None = None) -> dict:
    """For each reported quantity, per element: the posterior mean, median, sd and 68% credible interval, over the draws in which
    it has a value (`draws`), with the number in which it has none (`draws_without_a_value`); or, when the rotation has no
    prior, the set of posterior means and the 68% robust credible interval, from the ranges computed with each draw. The
    quantities' draws are computed here unless they are given (`by_draw`)."""
    out = {}
    bounds = posterior.diagnostics.get("bounds", {})
    by_draw = _reported_draws(problem, posterior, key, report) if by_draw is None else by_draw
    for quantity in report:
        if quantity in bounds:
            lower, upper = (np.asarray(b) for b in bounds[quantity])
            robust = [robust_credible_interval(lower[:, i], upper[:, i]) for i in range(lower.shape[1])]
            out[quantity] = {"set_mean_lower": lower.mean(axis=0).tolist(), "set_mean_upper": upper.mean(axis=0).tolist(),
                             "robust68_lower": [r[0] for r in robust], "robust68_upper": [r[1] for r in robust],
                             "lower_sd": lower.std(axis=0).tolist(), "upper_sd": upper.std(axis=0).tolist(), "draws": int(len(lower))}
            continue
        values = by_draw[quantity]
        whole = np.isfinite(values).all(axis=1)   # a draw in which the quantity could not be computed (a scenario with no path, say) is
        if 0 < whole.sum() < len(values):          # counted and left out, not allowed to turn every statistic into "not a number"
            values = values[whole]
        intervals = [shortest_centred_interval(values[:, i]) for i in range(values.shape[1])]
        out[quantity] = {"mean": values.mean(axis=0).tolist(), "median": np.median(values, axis=0).tolist(), "sd": values.std(axis=0).tolist(), "ci68_lower": [c[0] for c in intervals],
                         "ci68_upper": [c[1] for c in intervals], "draws": int(len(values)), "draws_without_a_value": int((~whole).sum())}
    return out


def _equal_weight_draws(posterior, key):
    """The draws a summary is made from: the posterior's own, each once, when their weights are equal (every sampler's are);
    otherwise SUMMARY_DRAWS of them picked by weight."""
    if np.allclose(posterior.weights, posterior.weights[0]):
        return jnp.asarray(posterior.particles)
    return jnp.asarray(posterior.resample(key, SUMMARY_DRAWS))


def _reported_draws(problem, posterior, key, report) -> dict:
    """The draws of each reported quantity that has draws (one whose ranges came with the posterior has bounds for each draw
    instead)."""
    bounds = posterior.diagnostics.get("bounds", {})
    return _quantities_by_draw(problem, posterior, key, tuple(q for q in report if q not in bounds))


def _quantities_by_draw(problem, posterior, key, quantities: tuple[str, ...]) -> dict:
    """Each of the quantities at every (equal-weight) draw, as an array (draws, elements). Computed `DRAWS_AT_ONCE` draws at a
    time, so that the memory needed does not grow with the number of draws (a scenario of the housing model of stage 4 takes
    about 4.4 MB a draw: 39 GB for the 8,832 draws of one run, all at once). The draws are padded to whole batches, because an
    uneven last batch would be compiled as a second copy of the code."""
    if not quantities:
        return {}
    draws = _equal_weight_draws(posterior, key)
    n = draws.shape[0]
    batch = min(DRAWS_AT_ONCE, n)
    padded = jnp.concatenate([draws, jnp.broadcast_to(draws[-1], ((-n) % batch,) + draws.shape[1:])])
    values = jax.lax.map(lambda z: _quantities_at(problem, z, quantities), padded, batch_size=batch)
    return {quantity: np.asarray(v)[:n].reshape(n, -1) for quantity, v in zip(quantities, values)}


def _quantities_at(problem, z, quantities: tuple[str, ...]) -> tuple:
    """The quantities at one draw, from one solved model and one context: what several of them need (a scenario's paths, above
    all) is then computed once for the draw and not once for each quantity."""
    from mutatis.quantities.expressions import evaluate_quantity

    values, _ = problem.layout.constrain(z)
    context = problem.context(values)
    return tuple(evaluate_quantity(quantity, context) for quantity in quantities)


def compare_with_reference(result: "Result", path: str | Path, reference_draws: int = 1000, standard_errors: float = 5.0,
                           absolute_floor: float = 1e-6) -> list[dict]:
    """Each statistic in a reference file (quantity, element, statistic, value) against this result's.

    Both are Monte Carlo estimates. The standard error of each of this result's statistics is estimated by a bootstrap over its
    own stored draws; the reference's is the same scaled to its number of draws. The tolerance is `standard_errors` times the
    standard error of the difference, never below `absolute_floor` (a statistic pinned exactly by a restriction has no spread).
    """
    import csv

    report = result.run["settings"]["report"]
    stored = np.load(result.folder / "quantities.npz")
    errors_cache = {}

    def errors(quantity, statistic):
        key = (quantity, statistic)
        if key not in errors_cache:
            i = report.index(quantity)
            if f"q{i}" in stored:
                draws = stored[f"q{i}"]
                n = len(draws)
                fn = {"mean": lambda d: d.mean(axis=0),
                      "ci68_lower": lambda d: [shortest_centred_interval(d[:, j])[0] for j in range(d.shape[1])],
                      "ci68_upper": lambda d: [shortest_centred_interval(d[:, j])[1] for j in range(d.shape[1])]}[statistic]
                errors_cache[key] = (bootstrap_standard_errors(fn, [draws]), n)
            else:
                lower, upper = stored[f"q{i}_lower"], stored[f"q{i}_upper"]
                n = len(lower)
                fn = {"set_mean_lower": lambda lo, up: lo.mean(axis=0), "set_mean_upper": lambda lo, up: up.mean(axis=0),
                      "robust68_lower": lambda lo, up: [robust_credible_interval(lo[:, j], up[:, j])[0] for j in range(lo.shape[1])],
                      "robust68_upper": lambda lo, up: [robust_credible_interval(lo[:, j], up[:, j])[1] for j in range(lo.shape[1])]}[statistic]
                errors_cache[key] = (bootstrap_standard_errors(fn, [lower, upper], reps=50), n)
        return errors_cache[key]

    rows = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            quantity, element, statistic, theirs = row["quantity"], int(row["element"]), row["statistic"], float(row["value"])
            ours_all = result.summary["quantities"].get(quantity, {})
            if statistic not in ours_all:
                continue
            ours = ours_all[statistic][element]
            se, n = errors(quantity, statistic)
            difference_se = se[element] * np.sqrt(1.0 + n / reference_draws)   # ours, plus the reference's at its number of draws
            tolerance = max(standard_errors * difference_se, absolute_floor)
            rows.append({"quantity": quantity, "element": element, "statistic": statistic, "ours": ours, "theirs": theirs,
                         "tolerance": tolerance, "ok": bool(abs(ours - theirs) <= tolerance)})
    return rows


def _summarise_parameters(problem, posterior: Posterior, key) -> dict:
    draws = _equal_weight_draws(posterior, key)
    values = jax.vmap(problem.parameters)(draws)
    parameters = {}
    for name, info in problem.system.parameters.items():
        if info.kind == "fixed":
            parameters[name] = {"fixed": np.asarray(info.fixed_value).tolist()}
            continue
        if info.kind == "no_prior":
            parameters[name] = {"no_prior": True}  # its draws are placeholders; its effect is reported as ranges
            continue
        samples = np.asarray(values[name]).reshape(len(draws), -1)
        labels = _element_labels(name, info.axes, problem.system.sets)
        for i, label in enumerate(labels):
            column = samples[:, i]
            parameters[label] = {"mean": float(column.mean()), "sd": float(column.std()), "q05": float(np.quantile(column, 0.05)),
                                 "q50": float(np.quantile(column, 0.5)), "q95": float(np.quantile(column, 0.95)), "prior": info.spec.prior}
    return {"parameters": parameters, "log_marginal_likelihood": posterior.log_marginal_likelihood, "method": posterior.method,
            "route": problem.route, "start": problem.start, "draws": int(len(posterior.weights))}


def _element_labels(name, axes, sets):
    combos = [()]
    for axis in axes:
        combos = [c + (str(e),) for c in combos for e in sets[axis]]
    return [f"{name}[{', '.join(c)}]" if c else name for c in combos]


def _settings(problem, method: str, options: dict, report) -> dict:
    """Every setting of a run, which is what its key is made from: the method's settings at their defaults, with the options
    given over them. Anything added here changes the key of every run already stored."""
    return {"route": problem.route, "start": problem.start, "method": method, **method_settings(method), **options, "report": list(report)}


def run(model: Model, dataset: Dataset, store: str | Path = "results", edits: list[Edit] = (), seed: int = 0, route: str = "auto",
        method: str = "auto", report: tuple[str, ...] = (), **options) -> Result:
    edited = apply_edits(model, edits)
    problem = prepare(edited, dataset, route=route)
    method = choose_method(problem) if method == "auto" else method
    if "report" in takes(problem, method)[0]:
        options = {**options, "report": tuple(report)}  # ranges are computed draw by draw, so whatever computes them needs the report
    settings = _settings(problem, method, options, report)
    folder = Path(store) / run_key(edited, dataset, settings, seed)
    if (folder / "summary.json").exists():
        stored = load_result(folder)
        if _answers(stored, settings):
            log.info("run %s (%s): already in the store", folder.name, edited.name)
            return stored
        log.info("run %s (%s): %s", folder.name, edited.name, "the stored run is the first answer of a run that did not end" if stored.summary.get("provisional")
                 else "the stored run did not converge in the time it had, and more is allowed now")
    log.info("run %s (%s): estimating by %s", folder.name, edited.name, method)
    make_room_for_programs()   # a process that has estimated other models may be crowded with their compiled programs
    early = {}   # the first answer's draws and its reported quantities, which the final result uses again if its draws are the same

    def first_answer(posterior: Posterior):
        early["particles"], early["by_draw"] = posterior.particles, _reported_draws(problem, posterior, _summary_key(seed), report)
        first = save_result(folder, model, edits, dataset, problem, posterior, settings, seed, report, provisional=True, by_draw=early["by_draw"])
        log.info("run %s (%s): a first answer is stored, and the run goes on; %s\n%s", folder.name, edited.name, first.summary.get("status"), table(first))

    posterior = estimate(problem, jax.random.split(jax.random.key(seed))[0], method=method, first_answer=first_answer, **options)
    make_room_for_programs()   # the estimation's own programs are not needed again, and the reported quantities compile theirs
    same = "particles" in early and np.array_equal(early["particles"], posterior.particles)
    result = save_result(folder, model, edits, dataset, problem, posterior, settings, seed, report, by_draw=early["by_draw"] if same else None)
    log.info("run %s (%s): stored%s", folder.name, edited.name, f"; {result.summary['status']}" if "status" in result.summary else "")
    return result


def _summary_key(seed: int):
    return jax.random.split(jax.random.key(seed))[1]


def save_result(folder: str | Path, model: Model, edits: list[Edit] | tuple[Edit, ...], dataset: Dataset, problem, posterior: Posterior, settings: dict, seed: int,
                report: tuple[str, ...] = (), provisional: bool = False, by_draw: dict | None = None) -> Result:
    """Store a posterior for the problem built from `model` with `edits` applied, on `dataset`: the files listed at the top.
    `provisional`: it is the first answer of a run that goes on, and its summary says so. `by_draw`: the reported quantities'
    draws (`_reported_draws` with `_summary_key(seed)`), if the caller has them already."""
    folder = Path(folder)
    key_summary = _summary_key(seed)
    if by_draw is None:
        by_draw = _reported_draws(problem, posterior, key_summary, report)   # computed once, for the summary and for the file of draws
    summary = summarise(problem, posterior, key_summary, report, by_draw) | ({"provisional": True} if provisional else {})
    edited = apply_edits(model, edits)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "spec.yaml").write_text(dump_model(edited))
    record = {"key": folder.name, "model": edited.name, "base_model": model.name, "edits": [e.to_dict() for e in edits],
              "data": data_fingerprint(dataset), "data_dates": [dataset.dates[0], dataset.dates[-1]], "settings": settings, "seed": seed,
              "method": posterior.method, "route": problem.route}
    (folder / "run.json").write_text(json.dumps(record, indent=2, default=str))
    np.savez(folder / "posterior.npz", particles=posterior.particles, weights=posterior.weights)
    np.savez(folder / "data.npz", dates=np.array(dataset.dates), names=np.array(list(dataset.series)),
             values=np.stack([np.asarray(v, dtype=float) for v in dataset.series.values()], axis=1))
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez(folder / "quantities.npz", **_quantity_draws(posterior, report, by_draw))
    return Result(folder, edited, record, summary)


def _quantity_draws(posterior, report, by_draw: dict) -> dict:
    """Per reported quantity (by position in the report): its draws (from `by_draw`), or the lower and upper bounds of each draw."""
    out = {}
    bounds = posterior.diagnostics.get("bounds", {})
    for i, quantity in enumerate(report):
        if quantity in bounds:
            out[f"q{i}_lower"], out[f"q{i}_upper"] = (np.asarray(b) for b in bounds[quantity])
        else:
            out[f"q{i}"] = by_draw[quantity]
    return out


def load_result(folder: str | Path) -> Result:
    folder = Path(folder)
    return Result(folder, load_model((folder / "spec.yaml").read_text()), json.loads((folder / "run.json").read_text()),
                  json.loads((folder / "summary.json").read_text()))


def load_data(result: Result) -> Dataset | None:
    """The data a run was estimated on, checked against its fingerprint; None for a run stored before runs kept their data."""
    path = result.folder / "data.npz"
    if not path.exists():
        return None
    with np.load(path) as stored:
        dates, names, values = stored["dates"], stored["names"], stored["values"]
    dataset = Dataset(tuple(str(d) for d in dates), {str(n): values[:, i].copy() for i, n in enumerate(names)})
    if data_fingerprint(dataset) != result.run["data"]:
        raise ValueError(f"{path} does not hold the data this run was estimated on (its fingerprint differs)")
    return dataset


def load_posterior(result: Result) -> Posterior:
    """The stored draws, as the sampler returned them (no diagnostics)."""
    with np.load(result.folder / "posterior.npz") as stored:
        return Posterior(stored["particles"], stored["weights"], result.summary.get("log_marginal_likelihood"), result.run["method"])


def problem_of(result: Result, dataset: Dataset):
    """The posterior problem a run was estimated on: its specification, its data, and the route and start it used."""
    return prepare(result.model, dataset, route=result.run["route"], start=result.run["settings"].get("start", "auto"))


def report_on(result: Result, report: tuple[str, ...], edits: list[Edit] | tuple[Edit, ...] = (), model: Model | None = None, seed: int = 0) -> dict:
    """Quantities from a stored run's own draws, with scenarios and shared names added and nothing estimated again: each
    quantity's summary, as `summarise` gives it. `edits` are applied to the stored specification, or to `model` if given (the
    specification as it is now, with those of the run's own edits that change what is estimated applied first; the scenarios
    and shared names the run added are not carried over, so that it can be asked about other scenarios). Either way the
    result must be the stored specification apart from its scenarios and shared names, since those are the only parts that
    cannot change a posterior; anything else is refused, and needs a run."""
    neutral = ("add_scenario", "remove_scenario", "add_concept", "remove_concept")
    base = result.model if model is None else apply_edits(model, [edit_from_dict(d) for d in result.run["edits"] if next(iter(d)) not in neutral])
    return _report_as(result, apply_edits(base, edits), report, seed)


def _report_as(result: Result, edited: Model, report: tuple[str, ...], seed: int) -> dict:
    """The quantities of `edited`, which must be the stored specification apart from scenarios and shared names, at the stored draws."""
    stored = result.model
    if replace(edited, scenarios={}, concepts={}) != replace(stored, scenarios={}, concepts={}):
        changed = sorted({edit.op for edit in diff(replace(stored, scenarios={}, concepts={}), replace(edited, scenarios={}, concepts={}))})
        raise ValueError(f"the specification differs from the one this run estimated in more than scenarios and shared names ({', '.join(changed)}): "
                         "its draws are not this model's, so it has to be run")
    dataset = load_data(result)
    if dataset is None:
        raise ValueError(f"{result.folder} was stored before runs kept their data, so quantities cannot be computed from it")
    make_room_for_programs()   # a scenario is compiled each time it is computed
    problem = prepare(edited, dataset, route=result.run["route"], start=result.run["settings"].get("start", "auto"))
    return _summarise_quantities(problem, load_posterior(result), jax.random.split(jax.random.key(seed))[1], tuple(report))


def attribute(model: Model, dataset: Dataset, steps: list[tuple[str, list[Edit]]], report: tuple[str, ...], store: str | Path = "results",
              start: list[Edit] | tuple[Edit, ...] = (), seed: int = 0, route: str = "auto", method: str = "auto", **options) -> dict:
    """What each step along a path of edits does to reported quantities (decision 100).

    The versions are the model with `start` applied, then with each step's edits applied on top of the last, in order; a
    step is a name and a list of edits that are applied together. Every version is estimated on the same data with the same
    settings and its quantities summarised (as `summarise` does); a step's movement is the change in each quantity's median
    and mean from the version before it, so the movements add up to the change from the first version to the last. They
    depend on the order of the steps: a different order is a different question.

    Nothing is estimated that need not be. What is estimated is a version without its scenarios and shared names (they
    cannot change a posterior), through `run`, so a result already in the store is used; and a step that changes only
    scenarios and shared names keeps the posterior of the version before it, draw for draw.

    Returns {"versions": [{"name", "result" (the stored run's key), "estimated" (False if the posterior is the previous
    version's), "quantities"}], "steps": [{"name", "movement": {quantity: {"median": [...], "mean": [...]}}}]}."""
    versions = [("start", apply_edits(model, start))]
    for name, edits in steps:
        versions.append((name, apply_edits(versions[-1][1], edits)))
    plain = [replace(version, scenarios={}, concepts={}) for _, version in versions]
    out, result = {"versions": [], "steps": []}, None
    for i, (name, version) in enumerate(versions):
        estimated = i == 0 or plain[i] != plain[i - 1]
        if estimated:
            result = run(plain[i], dataset, store=store, seed=seed, route=route, method=method, **options)
        quantities = _report_as(result, version, tuple(report), seed)
        if i:
            before = out["versions"][-1]["quantities"]
            out["steps"].append({"name": name, "movement": {q: {statistic: (np.asarray(quantities[q][statistic]) - np.asarray(before[q][statistic])).tolist()
                                                                 for statistic in ("median", "mean")} for q in report}})
        out["versions"].append({"name": name, "result": result.folder.name, "estimated": estimated, "quantities": quantities})
    return out


def compare(a: Result, b: Result) -> str:
    """A plain-text comparison: the edits that turn a's specification into b's, then each parameter's posterior side by side."""
    lines = [f"Comparing {a.folder.name} ({a.run['method']}, {a.run['route']}) with {b.folder.name} ({b.run['method']}, {b.run['route']})", ""]
    try:
        edits = diff(a.model, b.model)
        lines.append("Edits from the first to the second:" if edits else "The specifications are the same.")
        lines += [f"  - {json.dumps(e.to_dict(), default=str)}" for e in edits]
    except ValueError as reason:
        lines.append(f"The specifications are not versions of one model: {reason}")
    lines.append("")
    if a.run["data"] != b.run["data"]:
        lines += ["Note: the two runs used different data.", ""]
    lines.append(f"{'parameter':<28} {'first: mean (sd)':>22} {'second: mean (sd)':>22} {'change':>10}")
    pa, pb = a.summary["parameters"], b.summary["parameters"]
    for name in list(pa) + [n for n in pb if n not in pa]:
        left, right = pa.get(name), pb.get(name)
        lines.append(f"{name:<28} {_cell(left):>22} {_cell(right):>22} {_change(left, right):>10}")
    la, lb = a.summary.get("log_marginal_likelihood"), b.summary.get("log_marginal_likelihood")
    lines.append("")
    if la is not None and lb is not None:
        lines.append(f"Log marginal likelihood: {la:.2f} versus {lb:.2f}. The data favour the {'second' if lb > la else 'first'} by {abs(lb - la):.2f} "
                     "(depends on how wide the priors are; see README, Open questions).")
    else:
        lines.append("Log marginal likelihood: not defined for at least one run (an improper prior).")
    return "\n".join(lines)


def table(result: Result) -> str:
    """A run's parameters as plain text, one a line: the posterior mean and standard deviation."""
    return "\n".join([f"{'parameter':<28} {'mean (sd)':>22}"] + [f"{name:<28} {_cell(entry):>22}" for name, entry in result.summary["parameters"].items()])


def _cell(entry) -> str:
    if entry is None:
        return "absent"
    if "no_prior" in entry:
        return "no prior: ranges"
    if "fixed" in entry:
        return f"fixed {entry['fixed']}"
    return f"{entry['mean']:.3f} ({entry['sd']:.3f})"


def _change(left, right) -> str:
    if left is None or right is None or "mean" not in left or "mean" not in right:
        return ""
    return f"{right['mean'] - left['mean']:+.3f}"
