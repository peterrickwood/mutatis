"""Choosing a sampler for a posterior problem.

- Improper priors (flat or Jeffreys), or parameters with no prior: the exact regression formula, if the model qualifies.
- A rotation that the likelihood ignores, with proper priors on everything else, in a model the formula does not cover: no
  sampler can move a rotation, so the chosen sampler draws the rest, and then for each draw the rotation is drawn from its
  prior where the restrictions hold, or, with no prior, given ranges (`mutatis.infer.restricted.rotation_apart`).
- Restrictions on what a sampler estimates: the sampler is given the problem without them, and the draws where they hold are
  kept (`_where_restrictions_hold`; decision 105). The exact formula does the same itself.
- Otherwise: `mcmc`, the general sampler (a peak search, chains started at the peaks, a tempering ladder when there are
  several, convergence tests; see `mutatis.infer.mcmc`). It is one sampler with settings, not several methods: for
  example `rungs=1, starts="prior"` is plain chains from prior draws (decision 106).

A method can also be forced: any name in `SAMPLERS`, including `peak`, the general sampler's peak search alone with the normal
approximation at the peaks it certifies (quick; the only method besides `mcmc` that takes flat priors where the exact formula
does not apply).
"""

import inspect
import numbers
import types
import typing

import jax
import numpy as np

from mutatis import _jax_config  # noqa: F401
from mutatis.infer.mcmc import mcmc, peak
from mutatis.infer.posterior import Posterior, SettingError
from mutatis.infer.regression import NotApplicable, regression_form, regression_posterior
from mutatis.dist.domains import Orthogonal
from mutatis.infer.restricted import rotation_apart
from mutatis.numerics.batching import in_batches

RESTRICTIONS_AT_ONCE = 100   # draws whose restrictions are evaluated in one compiled call
HOOKS = ("counted", "first_answer")   # arguments of a sampler that are functions, supplied by `estimate()` or passed through it: not settings a caller gives or a run records
SAMPLERS = {"mcmc": mcmc, "exact_regression": regression_posterior, "peak": peak}


def choose_method(problem) -> str:
    """The method used when none is named: the general sampler where every prior is proper, otherwise the exact regression
    formula; but the general sampler too for a model the formula does not cover whose only unknown without a prior is a
    rotation it can deal with apart (`rotation_apart`: ranges)."""
    if problem.proper:
        return "mcmc"
    if _rotation_is_apart(problem):
        try:
            regression_form(problem)
        except NotApplicable:
            return "mcmc"
    return "exact_regression"


def takes(problem, method: str) -> tuple[set, list]:
    """The settings `method` (a name in `SAMPLERS`) takes for `problem`, and the functions they go to: the method's own, and
    beside a sampler those of the step that deals with a rotation apart, where the problem has one."""
    taken, takers = set(settings(method)), [SAMPLERS[method]]
    if method != "exact_regression" and _rotation_is_apart(problem):
        taken |= set(inspect.signature(rotation_apart).parameters) - {"problem", "key", "sampler", "options"}
        takers.append(rotation_apart)
    return taken, takers


def _together(problem, parts, posteriors, key) -> Posterior:
    """One posterior for the whole problem from the posteriors of its independent parts: their draws side by side (any
    pairing of independent draws is a draw of the whole), as many as the part with the fewest."""
    n = min(len(p.weights) for p in posteriors)
    particles = np.zeros((n, problem.size))
    peak, has_peak = np.zeros(problem.size), all(p.diagnostics.get("peak") is not None for p in posteriors)
    where = {u.name: u for u in problem.layout.unknowns}
    reports = []
    for part, posterior, k in zip(parts, posteriors, jax.random.split(key, len(parts))):
        even = len(posterior.weights) == n and np.allclose(posterior.weights, 1.0 / n)
        draws = np.asarray(posterior.particles if even else posterior.resample(k, n))
        for u in part.layout.unknowns:
            whole = where[u.name]
            particles[:, whole.offset:whole.offset + whole.size] = draws[:, u.offset:u.offset + u.size]
            if has_peak:
                peak[whole.offset:whole.offset + whole.size] = np.asarray(posterior.diagnostics["peak"])[u.offset:u.offset + u.size]
        d = posterior.diagnostics
        reports.append({"unknowns": [u.name for u in part.layout.unknowns], **{name: d[name] for name in ("status", "converged", "peak_search", "max_rhat", "min_ess", "divergences", "divergences_outside", "peak_log_density", "seconds") if name in d}})
    diagnostics = {"parts": reports, "status": f"{len(parts)} parts estimated separately (no block of the likelihood and no prior ties their unknowns together): "
                                               + "; ".join(sorted({str(r.get("status")) for r in reports}))}
    if has_peak:
        diagnostics["peak"] = peak.tolist()
    if all("converged" in r for r in reports):
        diagnostics["converged"] = all(r["converged"] for r in reports)
    for name, worst in (("max_rhat", max), ("min_ess", min)):
        if all(name in r for r in reports):
            diagnostics[name] = worst(r[name] for r in reports)
    for name in ("divergences", "divergences_outside"):
        if all(name in r for r in reports):
            diagnostics[name] = sum(r[name] for r in reports)
    statements = sorted({str(r["peak_search"]) for r in reports if "peak_search" in r})
    if statements:
        diagnostics["peak_search"] = "in each part: " + " | ".join(statements)
    return Posterior(particles, np.full(n, 1.0 / n), None, posteriors[0].method, diagnostics)


def _where_restrictions_hold(problem, sampler, key, first_answer=None, **options) -> Posterior:
    """The posterior under the specification's restrictions: `sampler`'s draws from the problem without them, kept where
    they hold. Those are draws from the restricted posterior, because where the restrictions hold the two densities are the
    same function. A sampler that takes `counted` judges its convergence on the draws that will be kept. The share kept is
    reported as `plausibility`, as by the exact formula. The peak the sampler reports is that of the problem without
    restrictions: it is reported only if it meets them (then it is the restricted posterior's peak too). The sampler's
    chains and ladder are not passed on: they belong to the problem without restrictions, and the evidence step
    (`mutatis.infer.evidence`) would take them for this one's. A sampler's first answer (`first_answer`) is passed on the
    same way: its draws where the restrictions hold."""
    meets = in_batches(problem.meets_restrictions, RESTRICTIONS_AT_ONCE)

    def where_they_hold(sampled: Posterior) -> Posterior:
        kept = meets(sampled.particles)
        if not kept.any():
            raise ValueError(f"none of the {len(kept)} draws satisfies the restrictions")
        diagnostics = {k: v for k, v in sampled.diagnostics.items() if k not in ("chains", "ladder")}
        notes = [f"{int(kept.sum())} of {len(kept)} draws meet the restrictions and are kept"]
        if diagnostics.get("peak") is not None and not meets(np.asarray(diagnostics["peak"])[None])[0]:
            diagnostics = {k: v for k, v in diagnostics.items() if k not in ("peak", "peak_log_density")}
            notes.append("the peak found does not meet them, so no peak is reported")
        diagnostics |= {"plausibility": float(kept.mean()), "draws_sampled": len(kept), "status": "; ".join([str(diagnostics.get("status")), *notes])}
        particles = np.asarray(sampled.particles)[kept]
        return Posterior(particles, np.full(len(particles), 1.0 / len(particles)), None, sampled.method, diagnostics)

    takes = inspect.signature(sampler).parameters
    if "counted" in takes:
        options = {**options, "counted": meets}
    if first_answer is not None and "first_answer" in takes:
        options = {**options, "first_answer": lambda sampled: first_answer(where_they_hold(sampled))}
    return where_they_hold(sampler(problem.with_fixed({}, apply_restrictions=False), key, **options))


def _rotation_is_apart(problem) -> bool:
    """The problem has a rotation (with a prior or without), nothing else is without a prior, and every prior is proper: then a
    sampler draws the rest and the rotation is dealt with apart (`rotation_apart`, which checks that the likelihood ignores it)."""
    rotations = [u for u in problem.layout.unknowns if isinstance(u.domain, Orthogonal)]
    return (len(rotations) == 1 and all(u is rotations[0] for u in problem.no_prior_unknowns)
            and all(u.prior.proper for u in problem.parameter_unknowns))


KINDS = {int: "a whole number", float: "a number", str: "a word", bool: "true or false", type(None): "nothing"}   # the plain types a setting can state, in words


def _kinds(hint) -> tuple | None:
    """The plain types a setting's stated type allows (a type in `KINDS`, or a union of them); None for anything else, which
    is left to the method to check."""
    members = typing.get_args(hint) if typing.get_origin(hint) in (typing.Union, types.UnionType) else (hint,)
    return members if all(m in KINDS for m in members) else None


def _is_a(value, kind) -> bool:
    if kind is float:
        return isinstance(value, numbers.Real) and not isinstance(value, bool)
    if kind is int:
        return isinstance(value, numbers.Integral) and not isinstance(value, bool)
    return isinstance(value, kind)


def _check_types(chosen: str, takers, options: dict) -> None:
    """Each option's value is of the type its setting states (in the signatures of `takers`, the functions the options go
    to), or a `SettingError` says what the setting takes. Without this a word given for a number fails somewhere inside the
    method, with an error that does not name the setting."""
    hints = {name: hint for taker in takers for name, hint in typing.get_type_hints(taker).items()}
    for name, value in options.items():
        kinds = _kinds(hints[name]) if name in hints else None
        if kinds is not None and not any(_is_a(value, kind) for kind in kinds):
            raise SettingError(f"the setting {name} of the method {chosen} takes {' or '.join(KINDS[kind] for kind in kinds)}, not {value!r}")


def settings(method: str) -> dict:
    """The settings of a method (a name in `SAMPLERS`) and their defaults."""
    return {k: v.default for k, v in inspect.signature(SAMPLERS[method]).parameters.items() if v.default is not inspect.Parameter.empty and k not in HOOKS}


def estimate(problem, key, method: str = "auto", first_answer=None, **options) -> Posterior:
    """Draws from the posterior of `problem`, by `method` with `options` over its default settings. An option the method does
    not take, or a value of another type than the setting states, is a `SettingError`, as is a value the method itself refuses.

    `first_answer`: a function handed the general sampler's first answer while the run goes on (`mcmc`), as a posterior of
    `problem`. It is not called by a method that has no first answer, nor for a problem estimated in independent parts or
    with a rotation dealt with apart (each of those would need its own way of putting a whole answer together early)."""
    chosen = choose_method(problem) if method == "auto" else method
    if chosen not in SAMPLERS:
        raise ValueError(f"unknown method {chosen!r}: use auto or one of {', '.join(SAMPLERS)}")
    taken, takers = takes(problem, chosen)
    if set(options) - taken:
        raise SettingError(f"the method {chosen} has no setting {', '.join(sorted(set(options) - taken))}; its settings are {', '.join(sorted(taken))}")
    _check_types(chosen, takers, options)
    parts = problem.components() if chosen != "exact_regression" and hasattr(problem, "components") else [problem]
    if len(parts) > 1:   # independent parts, each estimated alone (the exact formula already works block by block)
        keys = jax.random.split(key, len(parts) + 1)
        return _together(problem, parts, [estimate(part, k, chosen, **options) for part, k in zip(parts, keys[1:])], keys[0])
    if chosen == "exact_regression":
        try:
            return regression_posterior(problem, key, **options)
        except NotApplicable as reason:
            if problem.proper:   # then the formula was asked for by name
                raise NotApplicable(f"the exact regression formula does not apply here: {reason}") from None
            raise NotApplicable(f"the exact regression formula, which is the automatic choice where a prior is improper, does not apply here: {reason}. "
                                "The methods peak and mcmc take improper priors; ask for one by name") from None
    if _rotation_is_apart(problem):
        return rotation_apart(problem, key, SAMPLERS[chosen], **options)
    if getattr(problem, "restrictions", None):
        return _where_restrictions_hold(problem, SAMPLERS[chosen], key, first_answer, **options)
    if first_answer is not None and "first_answer" in inspect.signature(SAMPLERS[chosen]).parameters:
        options = {**options, "first_answer": first_answer}
    return SAMPLERS[chosen](problem, key, **options)
