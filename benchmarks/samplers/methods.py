"""The samplers compared, each a named setting of mutatis's own samplers, and how each one's evidence is computed.

- "default": `mutatis.infer.mcmc.mcmc` at its defaults, which choose from the data and the hardware (decisions 42, 80 and
  82): a peak search by optimisation, chains started at the peaks found, a tempering ladder from the prior only where
  separate peaks are found, a full mass matrix up to 200 unknowns, replicas from the CPUs available, and sampling until the
  convergence tests are met. Results stored before decision 82 under this name were run with always a ladder, which is now
  "search_then_ladder".
- "search_then_ladder": the default of decision 43: the peak search, then always a ladder from the prior.
- "ladder": always a tempering ladder from the prior, Pathfinder starts and no peak search (the default of decision 41), with
  the same convergence-based stopping.
- "adaptive" (a variant): the try-out of decision 42, a ladder only if the data call for one; the default again since
  decision 82.
- "nuts": one rung, 4 chains from prior draws, the same stopping.
- "smc": `mutatis.infer.smc.smc` at its defaults (a fixed amount of work; it has no convergence test of its own).

Every MCMC method stops on its convergence tests or at the suite's time limit, never after a fixed number of draws.
Evidence: stepping stones and bridge sampling for runs with a ladder, bridge sampling for one-rung runs, SMC's own estimate
for SMC.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Method:
    name: str
    label: str
    kind: str                     # "mcmc" or "smc"
    options: dict = field(default_factory=dict)


METHODS = {m.name: m for m in [
    Method("default", "Default: peak search, chains started at the peaks, a ladder only if needed, run to convergence", "mcmc"),
    Method("search_then_ladder", "Peak search, then always a ladder from the prior (decision 43's default), run to convergence", "mcmc",
           {"rungs": "auto"}),
    Method("ladder", "Ladder always, no peak search (decision 41's default): Pathfinder starts, run to convergence", "mcmc",
           {"rungs": "auto", "starts": "pathfinder"}),
    Method("nuts", "NUTS: one rung, 4 chains from prior draws, run to convergence", "mcmc", {"rungs": 1, "starts": "prior", "replicas": 4}),
    Method("smc", "SMC: tempered, 2,000 particles, 5 HMC moves of 5 steps", "smc"),
    Method("adaptive", "Adaptive (decision 42's try-out): peak search, a ladder only if needed, run to convergence", "mcmc", {"rungs": "decide"}),
    Method("adaptive_prior_starts", "Adaptive with prior-draw starts (no peak search; the ladder only by escalation)", "mcmc",
           {"rungs": "decide", "starts": "prior"}),
    Method("adaptive_hmc", "Adaptive with HMC steps (random length) instead of NUTS", "mcmc", {"rungs": "decide", "step": "hmc"}),
    Method("adaptive_random_walk", "Adaptive with random-walk steps instead of NUTS", "mcmc", {"rungs": "decide", "step": "random_walk"}),
    Method("ladder_fitted_reference", "Always a ladder, from a normal fitted at the peaks found instead of the prior", "mcmc",
           {"rungs": "auto", "reference": "fitted"}),
]}
MAIN = ("default", "ladder", "nuts", "smc")


PRECISION = 0.025   # the suites' own convergence standard (a bulk effective sample size of 1,600), kept when the sampler's default became 0.05


def run(method: Method, problem, key, max_seconds: float):
    """One run. MCMC methods stop at their convergence tests or after `max_seconds` (then flagged as not converged)."""
    if method.kind == "smc":
        from mutatis.infer.smc import smc
        return smc(problem, key, **method.options)
    from mutatis.infer.mcmc import mcmc
    return mcmc(problem, key, max_seconds=max_seconds, **{"precision": PRECISION, **method.options})


def evidence_estimates(method: Method, problem, posterior, key) -> dict:
    """Each applicable evidence estimate as {name: (log value, standard error, seconds)}, or {name: error message}."""
    import time

    if method.kind == "smc":
        return {"smc": (posterior.log_marginal_likelihood, None, 0.0)}
    from mutatis.infer.evidence import evidence
    names = ["stepping_stones", "bridge"] if (posterior.diagnostics.get("rungs") or 1) > 1 else ["bridge"]
    out = {}
    for name in names:
        start = time.perf_counter()
        try:
            result = evidence(problem, posterior, key, method=name)
            out[name] = (result.log_value, result.standard_error, time.perf_counter() - start)
        except Exception as error:  # an estimate that cannot be made is a result, recorded as such
            out[name] = f"{type(error).__name__}: {error}"
    return out
