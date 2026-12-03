"""Choosing a sampler for a posterior problem.

- Improper priors (flat or Jeffreys), or parameters with no prior: the exact regression formula, if the model qualifies.
- A rotation with no prior that the likelihood ignores, with proper priors on everything else, in a model the formula does not
  cover: the default sampler for the rest, then ranges over the rotation for each draw (`mutatis.infer.restricted`).
- Shocks sampled as unknowns: NUTS chains. SMC is not reliable with that many unknowns (risk experiment 1, PLAN.md).
- Otherwise: sequential Monte Carlo, which copes with several peaks and gives the evidence.

A method can also be forced: any name in `SAMPLERS`, including `mcmc`, the general sampler (step rule, tempering ladder,
replicas, checks; see `mutatis.infer.mcmc`), and `peak`, that sampler's peak search alone with the normal approximation at the
peaks it certifies (quick; the only method besides `mcmc` that takes flat priors where the exact formula does not apply).
"""

import jax
import numpy as np

from mutatis import _jax_config  # noqa: F401
from mutatis.infer.mcmc import mcmc, nuts, peak
from mutatis.infer.posterior import Posterior
from mutatis.infer.regression import NotApplicable, regression_posterior
from mutatis.infer.restricted import ranges_posterior
from mutatis.infer.smc import smc

SAMPLERS = {"smc": smc, "nuts": nuts, "mcmc": mcmc, "exact_regression": regression_posterior, "peak": peak}


def choose_method(problem) -> str:
    return "exact_regression" if not problem.proper else "nuts" if problem.route == "sample" else "smc"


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
        reports.append({"unknowns": [u.name for u in part.layout.unknowns], **{name: d[name] for name in ("status", "converged", "peak_search", "max_rhat", "min_ess", "divergences", "peak_log_density", "seconds") if name in d}})
    diagnostics = {"parts": reports, "status": f"{len(parts)} parts estimated separately (no block of the likelihood and no prior ties their unknowns together): "
                                               + "; ".join(sorted({str(r.get("status")) for r in reports}))}
    if has_peak:
        diagnostics["peak"] = peak.tolist()
    if all("converged" in r for r in reports):
        diagnostics["converged"] = all(r["converged"] for r in reports)
    for name, worst in (("max_rhat", max), ("min_ess", min)):
        if all(name in r for r in reports):
            diagnostics[name] = worst(r[name] for r in reports)
    if all("divergences" in r for r in reports):
        diagnostics["divergences"] = sum(r["divergences"] for r in reports)
    statements = sorted({str(r["peak_search"]) for r in reports if "peak_search" in r})
    if statements:
        diagnostics["peak_search"] = "in each part: " + " | ".join(statements)
    return Posterior(particles, np.full(n, 1.0 / n), None, posteriors[0].method, diagnostics)


def _ranges_apply(problem) -> bool:
    return bool(problem.no_prior_unknowns) and all(u.prior.proper for u in problem.parameter_unknowns)


def estimate(problem, key, method: str = "auto", **options) -> Posterior:
    chosen = choose_method(problem) if method == "auto" else method
    if chosen not in SAMPLERS:
        raise ValueError(f"unknown method {chosen!r}: use auto or one of {', '.join(SAMPLERS)}")
    parts = problem.components() if chosen != "exact_regression" and hasattr(problem, "components") else [problem]
    if len(parts) > 1:   # independent parts, each estimated alone (the exact formula already works block by block)
        keys = jax.random.split(key, len(parts) + 1)
        return _together(problem, parts, [estimate(part, k, chosen, **options) for part, k in zip(parts, keys[1:])], keys[0])
    if chosen == "exact_regression":
        try:
            return regression_posterior(problem, key, **options)
        except NotApplicable as reason:
            if method == "auto" and _ranges_apply(problem):
                return ranges_posterior(problem, key, mcmc, **options)
            raise NotApplicable(f"with improper priors the method chosen automatically is the exact regression formula, which does not apply here: {reason}. "
                                "The methods peak and mcmc take improper priors; ask for one by name") from None
    if _ranges_apply(problem):
        return ranges_posterior(problem, key, SAMPLERS[chosen], **options)
    return SAMPLERS[chosen](problem, key, **options)
