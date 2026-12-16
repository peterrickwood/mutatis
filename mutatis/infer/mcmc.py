"""General MCMC, built from interchangeable parts: a step rule, a tempering ladder, independent replicas, starts, and a
stopping rule. By default each part is chosen from the problem itself and the hardware (decision 42): chains start at the
peaks a search finds, with the curvature there as their shape (decision 80), and there is a ladder only when the search or
warm-up finds separate peaks (decision 82).

- **Step rule**: how one chain moves. `nuts` (the No-U-Turn Sampler: gradient-based, chooses its own trajectory length),
  `hmc` (gradient-based, random trajectory length up to `hmc_max_steps`), or `random_walk` (no gradients; `random_walk_steps`
  Metropolis steps per scan). Each chain tunes its own step size at each rung (dual averaging, as in Stan). Each rung has a
  shape (the mass matrix), shared by the chains, which stretches the steps to the posterior's shape: a full matrix (scales
  and correlations) up to `dense_limit` unknowns, one scale per unknown above that. It is estimated again after each slow
  warm-up window from the draws of all the chains; a window too short to determine a full matrix adjusts the shape before
  it instead of replacing it (`_window_shape`, decision 79).
- **Starts**: `search` (the default) climbs from prior draws to the nearest peak: L-BFGS, then Newton steps until the end
  point is certified a peak (the density falls in every direction there: minus the Hessian is positive definite; and the
  predicted further rise, half the Newton decrement, is below 1e-8). End points that cannot be certified are not peaks and
  are left out. Certified peaks are told apart by the posterior density between them: two are separate when it dips by more
  than `valley` (2) log units on the straight line from one to the other. How long the search goes on is the caller's statement of
  what it may miss (decision 110): a peak reached from the share `smallest_peak` of starting draws is to have at most the
  chance `miss_probability` of being missed by every climb, which is N climbs with (1 - smallest_peak)^N <=
  miss_probability (299 at the defaults, 1 in 100 and 1 in 20). It stops sooner only when `max_seconds` runs out. Every
  result states the limit reached: with N starts, a peak reached from fewer than the share
  1 - miss_probability^(1/N) of starting draws could have been missed. The certificate needs the full Hessian, so there
  is no search above `search_limit` unknowns (200). Each peak's share of the probability is
  taken from the normal approximation there (its height times its volume). Chains start from draws of the normal
  approximations at the peaks with at least the share `minor_peak` (1 in 10,000) of the probability, in turn, and the starting shape is the
  covariance at the peak with the largest share: what the usual practice for these models hands its sampler (the mode and
  the curvature there). Where no climb ends at a certified peak, and with `pathfinder`, chains start from Pathfinder runs
  from prior draws (Zhang, Carpenter, Gelman and Vehtari, JMLR 2022), with one scale per unknown from their draws.
  `prior`: prior draws, unit scales.
- **The order of work** (decision 114): a first answer as soon as possible, then what gives confidence in it, in the time
  left. Before the chains only the first round of the search is made, one climb for each process, and the chains start at
  what it finds. Once they have converged the rest of the climbs asked for are made. If those find more peaks that matter
  than the chains were started at, the chains are run again with a ladder across all of them (the draws of the first
  chains are not used: chains in separate peaks cannot be pooled, as nothing says how much weight each peak has), and the
  search then goes on. If `max_seconds` runs out during the later climbs, the result is the converged draws and a peak
  statement for the climbs made, and `status` says the search stopped short. `first_answer` in the diagnostics says when
  the first answer came and whether it was superseded.
- **Ladder** (parallel tempering): chains at "inverse temperatures" beta from 0 to 1. The chain at beta targets
  reference^(1 - beta) x posterior^beta, so beta = 1 is the posterior and beta = 0 the reference: the prior, or a normal
  distribution fitted to the peaks' normal approximations or to Pathfinder's draws ("fitted", needed when the prior is
  improper). The beta = 0 rung draws exactly from the reference. After every scan, neighbouring rungs propose to exchange
  their states, alternating even and odd pairs (the non-reversible scheme of Syed, Bouchard-Cote, Deligiannidis and Doucet,
  JRSS B 2022). During warm-up the betas are respaced so that every exchange is rejected about equally often, and with
  automatic rungs their number is set from the estimated "communication barrier" (the sum of rejection rates along the
  ladder; about twice it is enough).
  `rungs="decide"` (the default): no ladder unless the data call for one: the search found two or more peaks that matter,
  or during warm-up the chains settle in separate peaks, or still disagree after `ladder_after` (1,000) scans of warm-up. Plain chains
  cannot weigh separate peaks, and on strongly curved peaks they have been confidently wrong (decision 43), which is why
  `rungs="auto"` (always a ladder, with an automatic number of rungs) was the default before; it costs every scan one
  trajectory per rung, too much where a gradient is expensive (decision 82). A whole number fixes the rungs; 1 is
  ordinary MCMC.
- **Replicas and processes**: independent copies of the whole ladder (or independent chains). `replicas="auto"` chooses from
  the hardware: on a CPU, one replica per usable CPU (at least 4, at most 64), each group of replicas run in its own process
  pinned to its own CPU (`mutatis.numerics.parallel`; in one process, chains do not spread over the cores). With one usable
  CPU, 4 replicas in this process. On a GPU or TPU, 64 replicas in this process (a rule of thumb, not measured). The search's
  climbs and the Pathfinder runs are spread over the same processes. Every program is compiled once, here, and sent to the
  processes compiled.
- **Stopping**: never a fixed number of draws. Warm-up runs in windows (Stan's: a first window, slow windows doubling in
  length, a last window) and ends after a slow window in which the chains agree (R-hat below `warmup_rhat`, 1.05) and the ladder's rung
  count has settled. Sampling then runs in blocks, each at least half as long as all before it, until every unknown has
  rank-normalised split R-hat below `rhat` (1.01), a bulk effective sample size of at least (1 / precision)^2 (so the Monte Carlo
  error of each posterior mean is at most `precision` posterior standard deviations; 400 at the default 0.05, decision 83),
  a tail effective sample size of at least `tail_ess` (400; together the minimum Vehtari and others, 2021, recommend), and, with a
  ladder, at least `round_trips` (2) round trips per replica from the reference end to the posterior end and back. If `max_seconds` runs out first, the draws so far are returned with `converged` False, a
  `status` saying what was not met, and a `NotConvergedWarning`. At most `max_kept` (50,000; or "all", for no limit) draws per chain are kept: past that the
  kept draws are thinned to every second one (and every second scan from then on), so a long run's memory stays bounded;
  the tests are then judged on the thinned draws, which only makes them stricter. Slow warm-up windows stop doubling at
  3,200 scans.

Decisions that change the sampler are all taken during warm-up; draws are kept only after the last change, since adapting
while keeping draws would break the guarantee that the draws come from the posterior.

NUTS as usually run (independent chains from prior draws, no peak search, no ladder) is the setting `rungs=1, starts="prior"`.

The ladder's record (each rung's log-likelihood ratios) is kept so the evidence can be computed afterwards by stepping stones
(`mutatis.infer.evidence`); computing it is a separate, optional step.
"""

import logging
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import blackjax
import blackjax.vi.pathfinder
import jax
import jax.numpy as jnp
import numpy as np
from blackjax.adaptation.step_size import dual_averaging_adaptation
from blackjax.optimizers.lbfgs import minimize_lbfgs

from mutatis import _jax_config  # noqa: F401
from mutatis.infer.convergence import bulk_ess, counted_diagnostics, split_rhat, tail_ess
from mutatis.infer.posterior import Posterior, SettingError
from mutatis.numerics.batching import hessian, one_at_a_time
from mutatis.numerics.parallel import Local, Workers, compile_program, usable_cpus

log = logging.getLogger(__name__)   # progress, for whoever listens (the command line shows it)

STEPS = ("nuts", "hmc", "random_walk")
STARTS = ("search", "pathfinder", "prior")
TARGET_ACCEPTANCE = {"nuts": 0.8, "hmc": 0.8, "random_walk": 0.234}
RHAT_LIMIT = 1.01             # the default of the setting `rhat`: every unknown, over the kept draws
WARMUP_RHAT_LIMIT = 1.05      # the default of the setting `warmup_rhat`. Over one warm-up window: the chains have found the same distribution
TAIL_ESS = 400                # the default of the setting `tail_ess` (Vehtari and others, 2021)
ROUND_TRIPS_PER_REPLICA = 2   # the default of the setting `round_trips`. With a ladder: states have travelled from the reference end to the posterior end and back
VALLEY = 2.0                  # the default of the setting `valley`: the log-density dip on the line between two points that puts them in different peaks
SEARCH_BATCH = 8              # the most climbs per compiled call; the time limit is checked between calls
MINOR_PEAK = 1e-4             # the default of the setting `minor_peak`: a peak with less than this share of the probability (normal approximation at each peak) gets no chains
HESSIAN_BATCH = 8             # directions of the Hessian computed at once (mutatis.numerics.batching: the fastest measured)
MISS_PROBABILITY = 0.05       # the defaults of the settings `miss_probability` and `smallest_peak`: the search makes the climbs that leave a peak
SMALLEST_PEAK = 0.01          # reached from 1 in 100 starting draws a 1 in 20 chance of being missed by all of them (299 climbs; `climbs_needed`)
LBFGS_ITERATIONS, LBFGS_LINE_SEARCH = 200, 50
NEWTON_STEPS = 20             # Newton steps after L-BFGS, to certify a peak
SADDLE_STEPS = 500            # the same, for a climb allowed to step through points that are not concave (the peak method)
PEAK_TOLERANCE = 1e-8         # certified when half the Newton decrement (the predicted further rise in log density) is below this
SAME_PEAK = 0.01              # certified points closer than this (squared distance in the peak's standard deviations) coincide
ESCALATE_AFTER = 1000         # the default of the setting `ladder_after`: warm-up scans in slow windows after which chains that still disagree get a ladder
DENSE_LIMIT = 200             # full mass matrix up to this many unknowns
SEARCH_LIMIT = 200            # the default of the setting `search_limit`: no peak search above this many unknowns (the certificate needs the full Hessian)
CHUNK = 25                    # the most scans per compiled call; the time limit is checked between calls
PROGRESS_SECONDS = 600.0      # within a warm-up window or a block of draws, progress is logged about this often
CALL_SECONDS = 10.0           # calls run as many scans as take about this long (from the last call's time per scan), at least one
FIRST_WINDOW, FIRST_SLOW_WINDOW, LAST_WINDOW = 75, 25, 50
FIRST_BLOCK, MIN_BLOCK = 100, 100
MAX_KEPT = 50_000             # the default of the setting `max_kept`: draws kept per chain; past this the kept draws are thinned (every second one), so memory is bounded
MAX_WINDOW = 3200             # longest slow warm-up window, in scans
SHAPE_DRAWS_PER_UNKNOWN = 5   # a slow window's draws (all chains) per unknown from which a full shape matrix is taken from the window alone
CPU_REPLICAS, ACCELERATOR_REPLICAS, MAX_PROCESSES = 4, 64, 64
PATHFINDER_RUNS = 4           # Pathfinder runs for the replicas' starts, where no peak was certified to start from
PATHFINDER_DRAWS = 200
NEVER, BOTTOM, TOP = -1, 0, 1
HELD, BROKE_INSIDE, BROKE_OUTSIDE = 0, 1, 2   # how a trajectory ended: it held together; or it broke down (a divergence) with the density finite
                                              # along it, or by reaching a point where the density is not finite (as where a model has no solution)


class MCMCError(RuntimeError):
    pass


class NotConvergedWarning(UserWarning):
    """The sampler stopped at its time limit before its convergence tests were met: its results are suspect."""


@dataclass(frozen=True)
class Reference:
    """The beta = 0 end of the ladder: a normalised density that can be drawn from exactly."""

    name: str
    log_density: Callable
    draw: Callable


@dataclass(frozen=True)
class Ladder:
    """What the evidence step needs: each rung's beta and, for every recorded scan, each rung's log ratio
    ell = log(prior x likelihood) - log(reference), with the reference normalised."""

    betas: np.ndarray   # (rungs,)
    ell: np.ndarray     # (replicas, draws, rungs)
    reference: str


def mcmc(problem, key, step: str = "nuts", rungs="decide", reference: str = "auto", replicas="auto", starts: str = "search",
         precision: float = 0.05, max_seconds: float = 3600.0, initial_rungs: int = 8, max_rungs: int = 64,
         hmc_max_steps: int = 10, random_walk_steps: int = 10, target_acceptance: float | None = None,
         dense_limit: int = DENSE_LIMIT, processes="auto", rhat: float = RHAT_LIMIT, tail_ess: int = TAIL_ESS,
         round_trips: int = ROUND_TRIPS_PER_REPLICA, miss_probability: float = MISS_PROBABILITY, smallest_peak: float = SMALLEST_PEAK,
         search_limit: int = SEARCH_LIMIT, valley: float = VALLEY, minor_peak: float = MINOR_PEAK,
         warmup_rhat: float = WARMUP_RHAT_LIMIT, ladder_after: int = ESCALATE_AFTER, max_kept: int | str = MAX_KEPT, counted=None,
         first_answer=None) -> Posterior:
    """Sample a posterior problem (contract 2: `log_prior`, `log_likelihood`, `draw_prior`, `size`, `proper`) until the
    convergence tests are met or `max_seconds` (the whole run) is used up.

    `counted`, if given, says which draws the caller will use: a function of an array of draws (one a row) that gives true or
    false for each. The convergence tests are then applied to the counted draws (`mutatis.infer.convergence`), so sampling
    goes on until there are enough of those. Every draw is still returned. `estimate()` uses it for the specification's
    restrictions (decision 105).

    `first_answer`, if given, is a function that is handed the first answer when it is in and more work follows (the rest of
    the peak search): a posterior like the one returned, whose status says it is a first answer. Its draws are the ones
    returned in the end unless later climbs find another peak that matters (decision 114). The caller can show or store it.

    How strict the convergence tests are: `rhat` (R-hat below it, for every unknown), `precision` and `tail_ess` (the bulk and
    tail effective sample sizes), and with a ladder `round_trips` (for each chain). How hard the peak search looks:
    it makes the climbs that leave a peak reached from the share `smallest_peak` of starting draws the chance
    `miss_probability` of being missed by all of them (`climbs_needed`), and is not made above `search_limit` unknowns
    (decision 110). Only one climb for each process is made before the chains; the rest follow the first converged answer,
    in the time left, and if they find more peaks that matter the chains are run again with a ladder (decision 114).

    What counts as separate peaks, and which of them get chains: two certified peaks are separate when the log density dips
    by more than `valley` on the straight line between them, and a peak with less than the share `minor_peak` of the
    probability (by the normal approximation at each peak) gets no chains and does not count towards a ladder. When a
    ladder is added to chains that started without one: warm-up ends once the chains agree to within `warmup_rhat` over a
    window, and chains that still disagree by more than that after `ladder_after` warm-up scans get a ladder. `max_kept`: the
    most draws kept for each chain; past it the kept draws are thinned to every second one, which bounds memory and the
    work done on the draws afterwards; "all" keeps every draw, however many (decision 111)."""
    clock = time.monotonic()
    if step not in STEPS:
        raise SettingError(f"unknown step rule {step!r}: use one of {', '.join(STEPS)}")
    if starts not in STARTS:
        raise SettingError(f"unknown starts {starts!r}: use one of {', '.join(STARTS)}")
    if not getattr(problem, "gradient_ready", True):
        raise MCMCError("this problem has unknowns that cannot be moved (a rotation, or no prior); use the exact formula")
    if rungs not in ("decide", "auto") and (not isinstance(rungs, int) or rungs < 1):
        raise SettingError("rungs is 'decide', 'auto' or a whole number of at least 1")
    if replicas != "auto" and (not isinstance(replicas, int) or replicas < 2):
        raise SettingError("replicas is 'auto' or a whole number of at least 2 (agreement between replicas is a convergence test)")
    if processes != "auto" and (not isinstance(processes, int) or processes < 1):
        raise SettingError("processes is 'auto' or a whole number of at least 1")
    if not precision > 0 or not max_seconds > 0:
        raise SettingError("precision and max_seconds must be positive")
    if min(initial_rungs, max_rungs, hmc_max_steps, random_walk_steps) < 1 or dense_limit < 0 or (target_acceptance is not None and not 0 < target_acceptance < 1):
        raise SettingError("initial_rungs, max_rungs, hmc_max_steps and random_walk_steps are at least 1, dense_limit is not negative, and target_acceptance is between 0 and 1")
    if not rhat > 1 or tail_ess < 0 or round_trips < 0:
        raise SettingError("rhat must be above 1, and tail_ess and round_trips not negative")
    if not 0 < miss_probability < 1 or not 0 < smallest_peak < 1 or search_limit < 0:
        raise SettingError("miss_probability and smallest_peak are between 0 and 1, and search_limit is not negative")
    if not valley > 0 or not 0 <= minor_peak < 1 or not warmup_rhat > 1 or ladder_after < 0:
        raise SettingError("valley is positive, minor_peak is at least 0 and below 1, warmup_rhat is above 1, and ladder_after is not negative")
    if max_kept != "all" and (not isinstance(max_kept, int) or max_kept < MIN_BLOCK):
        raise SettingError(f"max_kept is 'all' or a whole number of at least {MIN_BLOCK}")
    proper = getattr(problem, "proper", True)
    if starts == "prior" and not proper:
        raise SettingError("cannot start from prior draws: the prior is improper; use starts='search' or 'pathfinder'")
    reference = ("prior" if proper else "fitted") if reference == "auto" else reference
    if reference not in ("prior", "fitted"):
        raise SettingError(f"unknown reference {reference!r}: use auto, prior or fitted")
    if reference == "prior" and not proper and rungs != 1:
        raise SettingError("the ladder cannot end at an improper prior; use reference='fitted'")

    hw = hardware()
    R, n_processes = _plan(hw, replicas, processes)
    # Worker processes start while this one compiles. Each takes an equal share of the replicas, so if memory runs short the
    # pool shrinks to a number that divides them (mutatis.numerics.parallel).
    executor = Workers(usable_cpus()[:n_processes], counts=[k for k in range(1, n_processes + 1) if R % k == 0]) if n_processes > 1 else Local()
    try:
        return _mcmc(problem, key, step, rungs, reference, starts, precision, max_seconds, initial_rungs, max_rungs, hmc_max_steps,
                     random_walk_steps, target_acceptance, dense_limit, clock, hw, R, _Runner(executor), counted,
                     _Tests(rhat, tail_ess, round_trips, warmup_rhat), _SearchEffort(miss_probability, smallest_peak, search_limit, valley, minor_peak),
                     ladder_after, None if max_kept == "all" else max_kept, first_answer)
    finally:
        executor.close()


def _plan(hw: dict, replicas, processes) -> tuple[int, int]:
    """How many replicas, and over how many processes (each with an equal share)."""
    if hw["accelerator"]:
        return (ACCELERATOR_REPLICAS if replicas == "auto" else replicas), 1
    cpus = min(hw["usable_cpus"], MAX_PROCESSES) if processes == "auto" else processes
    R = max(CPU_REPLICAS, cpus) if replicas == "auto" else replicas
    return R, max(k for k in range(1, min(cpus, R) + 1) if R % k == 0)


def _mcmc(problem, key, step, rungs, reference, starts, precision, max_seconds, initial_rungs, max_rungs, hmc_max_steps,
          random_walk_steps, target_acceptance, dense_limit, clock, hw, R, runner, counted=None, tests: "_Tests | None" = None,
          effort: "_SearchEffort | None" = None, ladder_after: int = ESCALATE_AFTER, max_kept: int | None = MAX_KEPT, first_answer=None) -> Posterior:
    tests, effort = tests or _Tests(), effort or _SearchEffort()
    log_target = lambda z: problem.log_prior(z) + problem.log_likelihood(z)
    logp_batch = jax.jit(jax.vmap(log_target))
    rule = _UntilConverged(precision, max_seconds, clock, counted, tests)
    climber = _Climber(problem, log_target, logp_batch, runner, valley=effort.valley, minor_peak=effort.minor_peak)
    key_search, key_starts, key_run, key_escalated = jax.random.split(key, 4)

    searching, search, timings = None, None, {}
    start = shape = fit = initial = None   # fit: the mean and covariance a fitted reference is made from
    tic = time.monotonic()
    if starts == "search":
        # The first round only, for a peak to start the chains at; the other climbs follow the first answer (decision 114).
        searching = climber.begin(key_search, effort.climbs, effort.miss_probability, effort.limit)
        log.info("peak search begins: one climb for each of %d process%s now; the rest of the %d climbs asked for (a peak reached from 1 in %.0f starting draws is "
                 "then missed with probability %g) follow the first answer, in the time left", len(runner), "" if len(runner) == 1 else "es", effort.climbs,
                 1.0 / effort.smallest_peak, effort.miss_probability)
        search = searching.go_on(rule.wall_deadline(), stop=lambda so_far: True)
        runner.unload("climb")      # its memory is needed for what follows; reloaded when the search goes on
        if search.n_peaks:
            start, shape, fit = _starts_at_peaks(search, key_starts, R, logp_batch)
    timings["search"], tic = time.monotonic() - tic, time.monotonic()
    if start is None:               # no search, or no climb of the first round ended at a certified peak
        initial = _initial_points(problem, key_starts, log_target, R)
        start, shape = jnp.asarray(initial), np.ones(problem.size)
        if starts != "prior":
            start, pooled = _pathfinder(runner, key_starts, log_target, initial, min(R, PATHFINDER_RUNS), rule.wall_deadline())
            if pooled is not None:
                shape, fit = np.maximum(np.var(pooled, axis=0), 1e-12), (np.mean(pooled, axis=0), np.cov(pooled, rowvar=False))
    timings["starts"] = time.monotonic() - tic

    started_at = len(search.matter) if search is not None else 0   # the peaks that matter the chains were started at
    if rungs == "decide":
        use_ladder = started_at >= 2
        reason = f"the search found {started_at} separate peaks that matter" if use_ladder else None
    else:
        use_ladder, reason = rungs != 1, ("always (the rungs setting)" if rungs != 1 else None)

    def build(ladder: bool) -> _Sampler:
        nonlocal fit
        ref, ell_fn = None, None
        if ladder and reference == "prior":
            ref, ell_fn = Reference("prior", problem.log_prior, problem.draw_prior), problem.log_likelihood
        elif ladder:
            if fit is None:         # prior draws were the starts, so nothing has been fitted yet
                pooled = _pathfinder(runner, key_starts, log_target, initial, min(R, PATHFINDER_RUNS), rule.wall_deadline())[1]
                if pooled is None:
                    raise MCMCError("Pathfinder failed from every start, so no reference can be fitted")
                fit = (np.mean(pooled, axis=0), np.cov(pooled, rowvar=False))
            ref = _fitted_reference(*fit)
            ell_fn = lambda z: log_target(z) - ref.log_density(z)
        accept = TARGET_ACCEPTANCE[step] if target_acceptance is None else target_acceptance
        return _Sampler(problem.size, step, ref, ell_fn, log_target, accept, hmc_max_steps, random_walk_steps,
                        dense=problem.size <= dense_limit, names=_unknown_names(problem), logp_batch=logp_batch, runner=runner,
                        climber=climber, warmup_rhat=tests.warmup_rhat, ladder_after=ladder_after, max_kept=max_kept)

    automatic = rungs in ("decide", "auto")
    spent = {"seconds": 0.0, "gradients": 0, "densities": 0}   # by chains whose draws are not in the result
    sampler = build(use_ladder)
    result = sampler.run(key_run, start, shape, (initial_rungs if automatic else rungs) if use_ladder else 1, automatic, max_rungs, rule,
                         may_escalate=rungs == "decide" and not use_ladder)
    escalated = isinstance(result, _Escalation)
    if escalated:
        earlier, reason = result, result.reason
        scales = jnp.maximum(result.scales, 1e-12)
        sampler.unload()
        sampler = build(True)
        result = sampler.run(key_escalated, result.positions, scales, initial_rungs, True, max_rungs, rule)
        d = result.diagnostics
        d["warmup"] = tuple(earlier.history) + tuple(d["warmup"])
        d["timings"]["warm-up"] += earlier.cost["seconds"]
        d["gradient_evaluations"] += earlier.cost["gradients"]
        d["density_evaluations"] += earlier.cost["densities"]
    d = result.diagnostics

    def account() -> dict:
        """What the run adds to the chains' own diagnostics: the hardware, the search so far and what it can vouch for, and why a ladder."""
        found = search is not None and search.skipped is None
        return {"hardware": hw, "processes": len(runner), "process_notes": list(runner.executor.notes), "starts": starts,
                "starts_used": search.n_starts if search else (min(R, PATHFINDER_RUNS) if starts == "pathfinder" else 0),
                "peaks_found": search.n_peaks if found else None, "peaks_that_matter": len(search.matter) if found else None,
                "peak": search.points[0].tolist() if found and search.n_peaks else None,
                "search": search.summary() if search else None, "peak_search": _search_statement(search, starts, getattr(problem, "proper", True)),
                "ladder_used": d["rungs"] > 1, "ladder_reason": reason, "escalated": escalated, "first_answer": first,
                "seconds": time.monotonic() - clock, "timings": timings | d["timings"]}

    # The first answer is in. With the time left: the rest of the climbs asked for. Chains run without a ladder cannot weigh
    # separate peaks, and a fitted reference covers the peaks it was fitted to; so if the climbs find more peaks that
    # matter than the chains were started at, the chains are run again with a ladder across all of them, and the search
    # then goes on (decision 114).
    first, again, unweighed = None, 0, None
    more_peaks = lambda so_far: len(so_far.matter) > max(started_at, 1) and (d["rungs"] == 1 or reference == "fitted")
    while searching is not None and not searching.done and not rule.out_of_time():
        if first is None:
            first = {"status": d["status"], "converged": d["converged"], "seconds": time.monotonic() - clock, "draws_per_chain": d["draws_per_chain"],
                     "starts": search.n_starts, "superseded": False}
            log.info("first answer after %.0f s: %s. The peak search goes on in the time left (%d of the %d climbs asked for are made)",
                     first["seconds"], d["status"], search.n_starts, effort.climbs)
            if first_answer is not None:
                going_on = f"{d['status']}; a first answer: the peak search goes on ({search.n_starts:,} of the {effort.climbs:,} climbs asked for are made)"
                first_answer(Posterior(result.particles, result.weights, result.log_marginal_likelihood, result.method, d | account() | {"status": going_on}))
        sampler.unload()
        tic = time.monotonic()
        search = searching.go_on(rule.wall_deadline(), stop=more_peaks if rungs != 1 else None)
        runner.unload("climb")
        timings["later search"] = timings.get("later search", 0.0) + time.monotonic() - tic
        if not more_peaks(search):
            break                    # the search is done, or out of time
        unweighed = f"climbs made after the chains were run found {len(search.matter)} separate peaks that matter, where the chains were started at {started_at or 'none'}"
        if rungs == 1 or rule.out_of_time():
            break
        log.info("%s: the chains are run again with a ladder across them", unweighed)
        spent = {"seconds": spent["seconds"] + d["timings"]["warm-up"] + d["timings"]["sampling"],
                 "gradients": spent["gradients"] + d["gradient_evaluations"], "densities": spent["densities"] + d["density_evaluations"]}
        again, escalated, reason, unweighed, first["superseded"] = again + 1, False, unweighed, None, True
        start, shape, fit = _starts_at_peaks(search, jax.random.fold_in(key_starts, again), R, logp_batch)
        started_at = len(search.matter)
        sampler = build(True)
        result = sampler.run(jax.random.fold_in(key_escalated, again), start, shape, initial_rungs if automatic else rungs, automatic, max_rungs, rule)
        d = result.diagnostics
    if unweighed is not None:       # more peaks that matter than the chains were started at, and no ladder across them
        why = "chains without a ladder cannot weigh separate peaks (use rungs='decide' or 'auto')" if rungs == 1 else "no time was left to run the chains again with a ladder across them"
        finding = f"{unweighed}, and {why}"
        d |= {"converged": False, "findings": d["findings"] + [finding], "stopped_by": "separate peaks seen" if rungs == 1 else "time limit",
              "status": f"NOT CONVERGED: {finding} (before the climbs: {d['status']})"}
    if searching is not None and not searching.done:
        d["status"] += f"; the peak search stopped at the time limit with {search.n_starts:,} of the {effort.climbs:,} climbs asked for made"

    if again:
        timings["chains run before"] = spent["seconds"]
        d["gradient_evaluations"] += spent["gradients"]
        d["density_evaluations"] += spent["densities"]
    d |= account()
    if not d["converged"]:
        warnings.warn(f"NOT CONVERGED — RESULTS ARE SUSPECT: {d['status']}", NotConvergedWarning, stacklevel=3)
    return result


def peak(problem, key, n_draws: int = 2000, max_seconds: float = 600.0, processes: int = 1, miss_probability: float = MISS_PROBABILITY,
         smallest_peak: float = SMALLEST_PEAK, search_limit: int = SEARCH_LIMIT, valley: float = VALLEY, minor_peak: float = MINOR_PEAK) -> Posterior:
    """The peaks of the posterior density and the normal approximation at them (Laplace's). No chains are run.

    This is the general sampler's own peak search, alone: climbs from starting draws (prior draws; standard normal draws of the
    unconstrained unknowns when the prior is improper), each end point certified a peak or not (`_climb_one`), until the
    climbs that `miss_probability` and `smallest_peak` ask for have been made (`climbs_needed`), or `max_seconds`. Unlike the sampler's, its
    climbs step through points where the density does not fall in every direction (`through_saddles`). The draws returned come
    from the normal approximations at the peaks that matter, each in proportion to its share by that approximation, so their
    spread is right only as far as the posterior is normal around its peaks. It works with flat priors, where it gives the
    least-squares or maximum-likelihood estimate as the peak.

    Diagnostics: `peak`, the highest certified peak (the unconstrained unknowns; for an unknown with a restricted range that
    is the peak of its transformed value's density, not of its own), its log density, and the search's account of itself.
    Raises if no climb ends at a certified peak."""
    clock = time.monotonic()
    if not getattr(problem, "gradient_ready", True):
        raise MCMCError("this problem has unknowns that cannot be moved (a rotation, or no prior); use the exact formula")
    if not isinstance(processes, int) or processes < 1 or not max_seconds > 0 or n_draws < 1:
        raise SettingError("processes and n_draws are whole numbers of at least 1, and max_seconds is positive")
    if not 0 < miss_probability < 1 or not 0 < smallest_peak < 1 or search_limit < 0:
        raise SettingError("miss_probability and smallest_peak are between 0 and 1, and search_limit is not negative")
    if not valley > 0 or not 0 <= minor_peak < 1:
        raise SettingError("valley is positive, and minor_peak is at least 0 and below 1")
    log_target = lambda z: problem.log_prior(z) + problem.log_likelihood(z)
    logp_batch = jax.jit(jax.vmap(log_target))
    executor = Workers(usable_cpus()[:processes]) if processes > 1 else Local()
    key_search, key_peak, key_draws = jax.random.split(key, 3)
    try:
        search = _Climber(problem, log_target, logp_batch, _Runner(executor), through_saddles=True, valley=valley, minor_peak=minor_peak).search(
            key_search, time.time() + max_seconds, climbs_needed(miss_probability, smallest_peak), miss_probability, search_limit)
    finally:
        executor.close()
    statement = _search_statement(search, "search", getattr(problem, "proper", True))
    if not search.n_peaks:
        raise MCMCError(f"no peak found: {search.skipped or statement}")
    order, shares = search.matter, search.shares
    which = np.asarray(jax.random.choice(key_peak, len(order), (n_draws,), p=jnp.asarray(shares[order] / shares[order].sum())))
    noise = np.asarray(jax.random.normal(key_draws, (n_draws, problem.size)))
    particles = search.points[order][which] + np.einsum("nij,nj->ni", np.linalg.cholesky(search.covs[order])[which], noise)
    diagnostics = {"peak": search.points[0].tolist(), "peak_log_density": float(search.values[0]), "peaks_found": search.n_peaks,
                   "peaks_that_matter": len(order), "search": search.summary(), "peak_search": statement, "seconds": time.monotonic() - clock,
                   "status": f"{search.n_peaks} certified peak{'s' if search.n_peaks != 1 else ''}; the draws are from the normal approximation there, not from the posterior"}
    return Posterior(particles, np.full(n_draws, 1.0 / n_draws), None, "peak (normal approximation)", diagnostics)


def hardware() -> dict:
    """What the sampler runs on: the platform JAX uses, its device count, and the CPUs this process may use."""
    devices = jax.devices()
    platform = devices[0].platform
    return {"platform": platform, "devices": len(devices), "usable_cpus": len(usable_cpus()), "accelerator": platform != "cpu"}


def _unknown_names(problem) -> tuple[str, ...]:
    layout = getattr(problem, "layout", None)
    if layout is None or not hasattr(layout, "unknowns"):
        return tuple(f"z[{i}]" for i in range(problem.size))
    names = []
    for u in layout.unknowns:
        names += [u.name] if u.size == 1 else [f"{u.name}[{i}]" for i in range(u.size)]
    return tuple(names) if len(names) == problem.size else tuple(f"z[{i}]" for i in range(problem.size))


class _Runner:
    """Compiled programs run through an executor: worker processes, or this process (`mutatis.numerics.parallel`). Each
    program is compiled once, in this process."""

    def __init__(self, executor):
        self.executor = executor

    def __len__(self) -> int:
        return len(self.executor)

    def ensure(self, name, fn, *example_args):
        """Compile `fn` for arguments shaped like the examples and hand it to the executor, unless done already (then reload
        it if it was unloaded)."""
        if self.executor.loaded(name):
            self.executor.reload(name)
        else:
            self.executor.load(name, compile_program(fn, *example_args, use_cache=not self.executor.sends_programs))

    def unload(self, name):
        """Free the memory a program takes in the executor until `ensure` reloads it (no compiling again)."""
        self.executor.unload(name)

    def map(self, name, inputs: list, deadline: float) -> list:
        """One call of a program without state per input (a list of arrays), spread over the processes in turn. Returns
        each call's outputs, or None for calls not reached before `deadline` (wall-clock time)."""
        W = len(self.executor)
        groups = [list(range(k, len(inputs), W)) for k in range(W)]
        results = self.executor.iterate(name, [[] for _ in range(W)], [[inputs[i] for i in g] for g in groups], deadline)
        out = [None] * len(inputs)
        for g, (_, outputs) in zip(groups, results):
            for i, o in zip(g, outputs):
                out[i] = o
        return out


# ---------------------------------------------------------------------------------------------------------------- starts

def _initial_points(problem, key, log_target, n: int) -> np.ndarray:
    """n points to start from: prior draws with a finite posterior density, or standard normal draws if the prior is improper."""
    if getattr(problem, "proper", True):
        return np.asarray(_finite_prior_draws(problem, key, log_target, n))
    return np.asarray(jax.random.normal(key, (n, problem.size)))


def _finite_prior_draws(problem, key, log_target, n: int, tries: int = 50):
    """n prior draws at which the posterior density is finite (the model may have no solution at some prior draws)."""
    candidates = jax.vmap(problem.draw_prior)(jax.random.split(key, n * tries))
    finite = np.isfinite(np.asarray(jax.vmap(log_target)(candidates)))
    if finite.sum() < n:
        raise MCMCError(f"only {finite.sum()} of {n * tries} prior draws give a finite posterior density; need {n}")
    return candidates[np.flatnonzero(finite)[:n]]


def _pathfinder_one(log_target):
    """One Pathfinder run from x0 (a key given as its raw data): its normal approximation's draws and their log densities."""
    # Pathfinder scores every point of its path with PATHFINDER_DRAWS draws, all evaluated at once: for the housing model,
    # 22 GB of working memory. Evaluated one at a time instead, with the same values (decision 76).
    sequential = one_at_a_time(log_target)

    def one(raw_key, x0):
        k_fit, k_draw = jax.random.split(jax.random.wrap_key_data(raw_key))
        state, _ = blackjax.vi.pathfinder.approximate(k_fit, sequential, x0, num_samples=PATHFINDER_DRAWS)
        draws, _ = blackjax.vi.pathfinder.sample(k_draw, state, PATHFINDER_DRAWS)
        return draws, jax.vmap(sequential)(draws)
    return one


def _pathfinder(runner, key, log_target, initial, runs: int, deadline: float):
    """Pathfinder runs from the first `runs` initial points, spread over the processes. Replica r starts from a draw of run
    r mod runs (successive replicas on the same run take successive draws), or from its initial point if that run failed.
    Also returns all the runs' draws pooled, for initial scales and a fitted reference."""
    initial = np.asarray(initial)
    raw = np.asarray(jax.random.key_data(jax.random.split(key, runs)))
    runner.ensure("pathfinder", _pathfinder_one(log_target), raw[0], initial[0])
    found, pooled = [], []
    for out in runner.map("pathfinder", [[raw[i], initial[i]] for i in range(runs)], deadline):
        draws, values = out if out is not None else (np.zeros((0, initial.shape[1])), np.zeros(0))
        ok = np.all(np.isfinite(draws), axis=1) & np.isfinite(values)
        found.append(draws[ok])
        if ok.any():
            pooled.append(draws[ok])
    runner.unload("pathfinder")
    starts = []
    for r in range(len(initial)):
        draws = found[r % runs]
        starts.append(draws[(r // runs) % len(draws)] if len(draws) else initial[r])
    return jnp.asarray(np.stack(starts)), (np.concatenate(pooled) if pooled else None)


def _fitted_reference(mean, cov, variance_inflation: float = 4.0) -> Reference:
    """A normal distribution with the given mean and the given covariance inflated. Inflated because approximations made at
    a peak (the normal approximation there, Pathfinder's) tend to be too narrow, and a reference narrower than the posterior
    makes other peaks harder to reach."""
    mean = np.asarray(mean, dtype=float)
    d = len(mean)
    chol = jnp.asarray(np.linalg.cholesky(variance_inflation * (np.atleast_2d(cov) + 1e-9 * np.eye(d))))
    mean = jnp.asarray(mean)
    log_det = 2.0 * jnp.sum(jnp.log(jnp.diagonal(chol)))

    def log_density(z):
        u = jax.scipy.linalg.solve_triangular(chol, z - mean, lower=True)
        return -0.5 * jnp.sum(u**2) - 0.5 * log_det - 0.5 * d * jnp.log(2 * jnp.pi)

    return Reference("fitted", log_density, lambda k: mean + chol @ jax.random.normal(k, (d,)))


# ------------------------------------------------------------------------------------------------------------ peak search

def _climb_one(log_target, through_saddles: bool = False):
    """Climbs from x0 to the nearest peak: L-BFGS, then Newton steps (each the full step, halved until the density rises by at
    least a quarter of the rise the curvature predicts) until the end point is certified a peak or a step fails. Certified:
    minus the Hessian is positive definite (the density falls in every direction) and half the Newton decrement (the further
    rise predicted) is below `PEAK_TOLERANCE`. Returns the end point, its log density, whether it is certified, and the
    covariance of the normal approximation there (the inverse of minus the Hessian). From a start where the density is not
    finite (for instance where the model has no solution) nothing is tried: the start comes back, not certified, with a log
    density of minus infinity.

    The program takes a batch of starts and a count, and climbs from the first `count` of them (the rest come back as zeros),
    so that one compiled program serves calls of every size (as the sampler's scans, decision 78).

    Written to hold little memory (decision 76): the climbs of a batch run one after another, not together; the Hessian is
    computed `HESSIAN_BATCH` directions at a time; and the Newton step appears once in the program (XLA copies the code of
    every place a function is called).

    `through_saddles` (the peak method only, for now: parked item 10): where the density does not fall in every direction, a
    climb does not stop. It steps along the Newton direction with each curvature replaced by its size (so it moves uphill
    along the directions that curve upward too), for up to `SADDLE_STEPS` steps in all. What is certified does not change."""
    grad, hess = jax.grad(log_target), hessian(log_target, HESSIAN_BATCH)
    fractions = 0.5 ** jnp.arange(12)
    most_steps = SADDLE_STEPS if through_saddles else NEWTON_STEPS

    def newton(x):
        g, H = grad(x), hess(x)
        A = -0.5 * (H + H.T)
        L = jnp.linalg.cholesky(A)                          # not finite unless minus the Hessian is positive definite
        concave = jnp.all(jnp.isfinite(L))
        direction = jax.scipy.linalg.cho_solve((L, True), g)
        if through_saddles:
            sizes, vectors = jnp.linalg.eigh(jnp.where(jnp.isfinite(A), A, 0.0))
            sizes = jnp.maximum(jnp.abs(sizes), 1e-10 * jnp.max(jnp.abs(sizes)) + 1e-300)
            direction = jnp.where(concave, direction, vectors @ ((vectors.T @ g) / sizes))
        return direction, g @ direction, concave, L

    def climb(x0):
        x = minimize_lbfgs(lambda x: -log_target(x), x0, maxiter=LBFGS_ITERATIONS, maxls=LBFGS_LINE_SEARCH)[0].params

        def unfinished(s):
            return ~s[-1]

        def newton_then_step(s):
            # The Newton step at the current point; then, unless that ends the climb (certified, not concave, out of
            # steps, or the last step failed), a step along it. The same steps as evaluating the Newton step after each
            # step and once before the first.
            x, fx, _, _, _, _, k, stuck, _ = s
            direction, decrement, concave, L = newton(x)
            go_on = ((concave & (decrement / 2 >= PEAK_TOLERANCE)) | (through_saddles & ~concave & jnp.isfinite(decrement))) & (k < most_steps) & ~stuck

            def step(_):
                trial = x + fractions[:, None] * direction
                f_trial = jax.vmap(log_target)(trial)
                good = jnp.isfinite(f_trial) & (f_trial >= fx + 0.25 * fractions * decrement)
                i = jnp.argmax(good)
                return jnp.where(good[i], trial[i], x), jnp.where(good[i], f_trial[i], fx), ~good[i]

            x, fx, stuck = jax.lax.cond(go_on, step, lambda _: (x, fx, stuck), None)
            return x, fx, direction, decrement, concave, L, k + go_on, stuck, ~go_on

        d = x.shape[0]
        state = (x, log_target(x), jnp.zeros(d), jnp.zeros(()), False, jnp.zeros((d, d)), 0, False, False)
        x, fx, _, decrement, concave, L, _, _, _ = jax.lax.while_loop(unfinished, newton_then_step, state)
        certified = concave & (decrement / 2 < PEAK_TOLERANCE) & jnp.isfinite(fx)
        return x, fx, certified, jax.scipy.linalg.cho_solve((L, True), jnp.eye(d))

    def from_start(x0):
        d = x0.shape[0]
        nowhere = lambda x0: (x0, jnp.array(-jnp.inf, x0.dtype), jnp.array(False), jnp.zeros((d, d), x0.dtype))
        return jax.lax.cond(jnp.isfinite(log_target(x0)), climb, nowhere, x0)

    def some(x0s, count):
        d = x0s.shape[1]
        skip = lambda x0: (jnp.zeros(d, x0s.dtype), jnp.zeros((), x0s.dtype), jnp.array(False), jnp.zeros((d, d), x0s.dtype))
        return jax.lax.map(lambda a: jax.lax.cond(a[0] < count, from_start, skip, a[1]), (jnp.arange(x0s.shape[0]), x0s))

    return some


def _valley_between(a, b, value_a, value_b, logp_batch, valley: float = VALLEY, n_points: int = 20) -> bool:
    """True if the log density falls more than `valley` below the lower end somewhere on the straight line from a to b, or
    is not finite there (for instance where the model has no solution)."""
    t = np.linspace(0.0, 1.0, n_points + 2)[1:-1, None]
    values = np.asarray(logp_batch(jnp.asarray(a + t * (b - a))))
    return bool(np.any(~np.isfinite(values)) or np.min(values) < min(value_a, value_b) - valley)


class _Peaks:
    """Points grouped into peaks, each represented by its highest point. Points are taken highest first. A point joins the
    first peak (highest first) that it coincides with (only when covariances are given: within `SAME_PEAK` of the
    representative, in the representative's standard deviations) or that it reaches without a valley on the straight line;
    otherwise it starts a new peak."""

    def __init__(self, logp_batch, valley: float = VALLEY):
        self.logp_batch, self.valley = logp_batch, valley
        self.points, self.values, self.covs = [], [], []

    def add(self, points, values=None, covs=None) -> tuple[np.ndarray, int]:
        """Add points (with the covariance of the normal approximation at each, if they are certified peaks); returns the
        peak of each (-1 where the density is not finite) and how many new peaks they revealed."""
        points = np.asarray(points, dtype=float).reshape(-1, np.shape(points)[-1])
        values = np.asarray(self.logp_batch(jnp.asarray(points)) if values is None else values, dtype=float)
        labels, before = np.full(len(points), -1), len(self.points)
        finite = np.flatnonzero(np.isfinite(values))
        for i in finite[np.argsort(-values[finite])]:
            order = sorted(range(len(self.points)), key=lambda g: -self.values[g])
            near = [g for g in order if self.covs[g] is not None and np.sum((points[i] - self.points[g]) ** 2 / np.diag(self.covs[g])) < SAME_PEAK]
            g = near[0] if near else next((g for g in order if not _valley_between(self.points[g], points[i], self.values[g], values[i],
                                                                                    self.logp_batch, self.valley)), None)
            if g is None:
                g = len(self.points)
                self.points.append(points[i]), self.values.append(float(values[i])), self.covs.append(None if covs is None else covs[i])
            elif values[i] > self.values[g]:
                self.points[g], self.values[g], self.covs[g] = points[i], float(values[i]), (None if covs is None else covs[i])
            labels[i] = g
        return labels, len(self.points) - before


def _group_peaks(points: np.ndarray, logp_batch, valley: float = VALLEY) -> tuple[np.ndarray, int]:
    """Labels of the peaks the points lie in (-1 where the density is not finite), and the number of peaks, by the valley
    test alone."""
    peaks = _Peaks(logp_batch, valley)
    labels, n = peaks.add(points)
    return labels, n


@dataclass
class _Search:
    n_starts: int                 # climbs made
    n_finite: int                 # of them, from starts where the density is finite
    n_certified: int              # climbs that ended at a certified peak
    points: np.ndarray            # (peaks, unknowns): each peak's highest point
    values: np.ndarray            # (peaks,): the log density there
    covs: np.ndarray              # (peaks, unknowns, unknowns): the covariance of the normal approximation there
    seconds: float
    stopped: str                  # why the search stopped
    skipped: str | None = None    # why there was no search, if there was none
    miss_probability: float = MISS_PROBABILITY   # the chance of missing a peak that the detection limit is stated for
    minor_peak: float = MINOR_PEAK               # a peak with less than this share of the probability does not matter

    @property
    def n_peaks(self) -> int:
        return len(self.values)

    @property
    def shares(self) -> np.ndarray:
        """Each peak's share of the probability by the normal approximation at each peak (Laplace's): its height times the
        volume of its normal approximation, over the sum of these. Rough, where the peaks are far from normal."""
        if not self.n_peaks:
            return np.zeros(0)
        log_mass = self.values + 0.5 * np.linalg.slogdet(self.covs)[1]
        mass = np.exp(log_mass - log_mass.max())
        return mass / mass.sum()

    @property
    def matter(self) -> np.ndarray:
        """The peaks with at least the share `minor_peak` of the probability by `shares`, the largest share first."""
        shares = self.shares
        order = np.argsort(-shares, kind="stable")
        return order[shares[order] >= self.minor_peak]

    @property
    def detection_limit(self) -> float | None:
        """The share of starting draws from which a peak is reached that leaves it the chance `miss_probability` of being
        missed by every climb made: p with (1 - p)^climbs = miss_probability. A peak reached from a smaller share is missed
        more often than that."""
        return float(1.0 - self.miss_probability ** (1.0 / self.n_starts)) if self.n_starts else None

    def summary(self) -> dict:
        return {"starts": self.n_starts, "finite": self.n_finite, "certified": self.n_certified, "peaks": self.n_peaks,
                "peak_log_densities": self.values.tolist(), "peak_shares": self.shares.tolist(), "detection_limit": self.detection_limit,
                "seconds": self.seconds, "stopped": self.stopped, "skipped": self.skipped}


def _search_statement(search: "_Search | None", starts: str, proper: bool) -> str:
    """What the peak search can and cannot vouch for, in a sentence."""
    if search is None:
        return f"no peak search (starts='{starts}'): peaks the chains did not reach could have been missed"
    if search.skipped:
        return f"no peak search ({search.skipped}): peaks the chains did not reach could have been missed"
    draws = "prior draws" if proper else "standard normal draws"
    found = (f"{search.n_peaks} peak{'s' if search.n_peaks != 1 else ''} found" if search.n_certified
             else "no climb ended at a certified peak")
    minor = search.n_peaks - len(search.matter)
    if minor:
        found += f", {minor} of them with less than 1 in {1.0 / search.minor_peak:,.0f} of the probability by the normal approximation at each peak"
    return (f"searched {search.n_starts:,} starts ({found}): a peak reached from fewer than 1 in "
            f"{1.0 / search.detection_limit:,.0f} {draws} could have been missed (one reached from that share is missed with probability {search.miss_probability:g})")


def climbs_needed(miss_probability: float, smallest_peak: float) -> int:
    """The climbs, each from its own starting draw, after which a peak reached from the share `smallest_peak` of starting draws
    has been missed by all of them with probability at most `miss_probability`: the smallest N with
    (1 - smallest_peak)^N <= miss_probability. 299 for a 1 in 20 chance of missing a peak reached from 1 in 100 draws."""
    return int(np.ceil(np.log(miss_probability) / np.log1p(-smallest_peak)))


@dataclass(frozen=True)
class _Tests:
    """How strict the convergence tests are (the settings `rhat`, `tail_ess` and `round_trips` of `mcmc`), and how closely
    the chains must agree over a warm-up window for warm-up to end (`warmup_rhat`)."""
    rhat: float = RHAT_LIMIT
    tail_ess: int = TAIL_ESS
    round_trips: int = ROUND_TRIPS_PER_REPLICA
    warmup_rhat: float = WARMUP_RHAT_LIMIT


@dataclass(frozen=True)
class _SearchEffort:
    """How hard the peak search looks (the settings `miss_probability`, `smallest_peak` and `search_limit`),
    and what it takes for separate peaks and for peaks that matter (`valley`, `minor_peak`)."""
    miss_probability: float = MISS_PROBABILITY
    smallest_peak: float = SMALLEST_PEAK
    limit: int = SEARCH_LIMIT
    valley: float = VALLEY
    minor_peak: float = MINOR_PEAK

    @property
    def climbs(self) -> int:
        return climbs_needed(self.miss_probability, self.smallest_peak)


class _Climber:
    """Climbs to peaks (`_climb_one`) through the runner, and groups the certified ones."""

    def __init__(self, problem, log_target, logp_batch, runner, through_saddles: bool = False, valley: float = VALLEY, minor_peak: float = MINOR_PEAK):
        self.problem, self.log_target, self.logp_batch, self.runner, self.through_saddles = problem, log_target, logp_batch, runner, through_saddles
        self.valley, self.minor_peak = valley, minor_peak
        self.d, self.proper = problem.size, getattr(problem, "proper", True)
        self._draw = jax.jit(jax.vmap(problem.draw_prior)) if self.proper else None
        self._seconds = None   # the last calls' time per climb

    def _climb(self, points: np.ndarray, deadline: float):
        """Climbs from `points`, spread over the processes in turn, in compiled calls of as many climbs as take about
        CALL_SECONDS by the last calls' time per climb (one each while that is not known; at most SEARCH_BATCH), with
        `deadline` (wall-clock time) checked between calls. Returns how many of the points (the first ones) were reached
        before the deadline, and their climbs' end points, log densities, certificates and covariances."""
        points = np.asarray(points, dtype=float).reshape(-1, self.d)
        self.runner.ensure("climb", _climb_one(self.log_target, self.through_saddles), np.zeros((SEARCH_BATCH, self.d)), np.int64(1))
        size = _call_sizes(SEARCH_BATCH, self._seconds)[0]
        groups = [points[i:i + size] for i in range(0, len(points), size)]
        calls = [[np.concatenate([g, np.zeros((SEARCH_BATCH - len(g), self.d))]), np.int64(len(g))] for g in groups]
        tic = time.monotonic()
        outs = self.runner.map("climb", calls, deadline)
        made = [(len(g), o) for g, o in zip(groups, outs) if o is not None]
        n = sum(k for k, _ in made)
        if n:
            self._seconds = (time.monotonic() - tic) * min(len(self.runner), len(made)) / n
        cut = lambda j: (np.concatenate([np.asarray(o[j])[:k] for k, o in made]) if made
                         else np.zeros((0,) + ((self.d,), (), (), (self.d, self.d))[j], dtype=(float, float, bool, float)[j]))
        return n, cut(0), cut(1), cut(2), cut(3)

    def _starting_points(self, key, n: int) -> np.ndarray:
        keys = jax.random.split(key, -(-n // SEARCH_BATCH))
        if self.proper:
            return np.concatenate([np.asarray(self._draw(jax.random.split(k, SEARCH_BATCH))) for k in keys])[:n]
        return np.concatenate([np.asarray(jax.random.normal(k, (SEARCH_BATCH, self.d))) for k in keys])[:n]

    def begin(self, key, climbs: int, miss_probability: float = MISS_PROBABILITY, limit: int = SEARCH_LIMIT) -> "_Searching":
        """A search for peaks that can be made in parts (`_Searching.go_on`); nothing is climbed yet."""
        return _Searching(self, key, climbs, miss_probability, limit)

    def search(self, key, deadline: float, climbs: int, miss_probability: float = MISS_PROBABILITY, limit: int = SEARCH_LIMIT) -> _Search:
        """The whole search at once: `begin`, then rounds of climbs until it is done or `deadline` (wall-clock time)."""
        return self.begin(key, climbs, miss_probability, limit).go_on(deadline)

    def count_peaks(self, points: np.ndarray, deadline: float) -> int:
        """How many separate certified peaks the climbs from these points reach."""
        _, x, value, certified, cov = self._climb(points, deadline)
        self.runner.unload("climb")
        return _Peaks(self.logp_batch, self.valley).add(x[certified], value[certified], cov[certified])[1] if certified.any() else 0


class _Searching:
    """A search for peaks, made in parts: rounds of climbs from starting draws, spread over the processes. The first round
    makes one climb for each process, each later round twice the one before (the one that reaches `climbs` no larger than
    it needs to be). The search is done once `climbs` have been made and the last round found no new peak. How many climbs
    is the caller's statement of how small a peak may be missed, and how often (`climbs_needed`); the time a climb takes
    does not decide it (decision 110, which changes decision 81). No search above `limit` unknowns.

    The sampler makes the first round before its chains, to have a peak to start them at, and the rest after them, in the
    time left (decision 114); the peak method makes it all at once."""

    def __init__(self, climber: "_Climber", key, climbs: int, miss_probability: float, limit: int):
        self.climber, self.key, self.climbs, self.miss_probability = climber, key, climbs, miss_probability
        self.peaks, self.n_starts, self.n_finite, self.n_certified = _Peaks(climber.logp_batch, climber.valley), 0, 0, 0
        self.n, self.seconds = len(climber.runner), 0.0   # climbs in the next round
        self.skipped = (f"{climber.d} unknowns, more than {limit}; certifying a peak needs the full Hessian") if climber.d > limit else None
        self.done, self.stopped = self.skipped is not None, "skipped" if self.skipped else "not begun"

    def go_on(self, deadline: float, stop=None) -> _Search:
        """Rounds of climbs until the search is done, or `deadline` (wall-clock time) has passed, or `stop` (a function of
        the search so far, asked after each round) says to pause. Returns the search so far."""
        c, most = self.climber, 64 * SEARCH_BATCH * len(self.climber.runner)
        while not self.done:
            began = time.monotonic()
            self.key, k = jax.random.split(self.key)
            starts = c._starting_points(k, self.n if not self.n_starts or self.n_starts >= self.climbs else min(self.n, self.climbs - self.n_starts))
            made, x, value, certified, cov = c._climb(starts, deadline)
            self.n_starts, self.n_finite, self.n_certified = self.n_starts + made, self.n_finite + int(np.isfinite(value).sum()), self.n_certified + int(certified.sum())
            new = self.peaks.add(x[certified], value[certified], cov[certified])[1]
            self.seconds += time.monotonic() - began
            log.info("peak search: %d starts made (peaks found: %d), %.0f s", self.n_starts, len(self.peaks.values), self.seconds)
            self.n = min(2 * self.n, most)
            if self.n_starts >= self.climbs and new == 0:
                self.done = True
                self.stopped = f"{self.n_starts:,} starts made ({self.n_finite:,} where the density is finite; {self.climbs:,} asked for) and the last {made:,} found no new peak"
                break
            if time.time() > deadline:
                self.stopped = f"time limit reached after {self.n_starts:,} of the {self.climbs:,} starts asked for"
                break
            self.stopped = f"paused after {self.n_starts:,} of the {self.climbs:,} starts asked for"
            if stop is not None and stop(self.so_far()):
                break
        return self.so_far()

    def so_far(self) -> _Search:
        d = self.climber.d
        order = np.argsort(-np.asarray(self.peaks.values), kind="stable")
        return _Search(self.n_starts, self.n_finite, self.n_certified, np.asarray(self.peaks.points).reshape(-1, d)[order], np.asarray(self.peaks.values)[order],
                       np.asarray(self.peaks.covs).reshape(-1, d, d)[order], self.seconds, self.stopped, self.skipped, self.miss_probability, self.climber.minor_peak)


def _starts_at_peaks(search: _Search, key, n: int, logp_batch):
    """n starting points drawn from the normal approximations at the peaks that matter (round robin over them, the largest
    share of the probability first), each a draw at which the density is finite (the peak itself if 10 draws give none);
    the shape to start with, the covariance at the peak with the largest share; and the mean and covariance of those normal
    approximations taken together with equal weights, from which a fitted reference is made."""
    order = search.matter
    peak = order[np.arange(n) % len(order)]
    centres, factors = search.points[peak], np.linalg.cholesky(search.covs[peak])
    noise = np.asarray(jax.random.normal(key, (10, n, centres.shape[1])))
    starts, pending = centres.copy(), np.ones(n, bool)
    for attempt in noise:
        candidate = centres + np.einsum("nij,nj->ni", factors, attempt)
        take = pending & np.isfinite(np.asarray(logp_batch(jnp.asarray(candidate))))
        starts[take], pending = candidate[take], pending & ~take
        if not pending.any():
            break
    centre = search.points[order].mean(axis=0)
    apart = search.points[order] - centre
    together = np.mean(search.covs[order] + apart[:, :, None] * apart[:, None, :], axis=0)
    return jnp.asarray(starts), search.covs[order[0]], (centre, together)


# ---------------------------------------------------------------------------------------------------------------- warm-up

def _windows(n_chunks: int) -> list[tuple[int, str]]:
    """A fixed warm-up schedule in chunks (Stan's windows: a first window, slow windows doubling in length, a last window),
    used by the fixed-length rule that tests the machinery."""
    if n_chunks < 3:
        return [(n_chunks, "slow")]
    first, last = max(1, round(0.075 * n_chunks)), max(1, round(0.05 * n_chunks))
    slow, length, windows = n_chunks - first - last, 1, [(first, "first")]
    while slow > 0:
        this = slow if slow < 3 * length else length
        windows.append((this, "slow"))
        slow -= this
        length *= 2
    return windows + [(last, "last")]


def _respace(betas: np.ndarray, rejection: np.ndarray, n_new: int):
    """New betas spaced evenly in the cumulative rejection rate (the communication barrier), and the barrier itself."""
    barrier = np.concatenate([[0.0], np.cumsum(np.maximum(rejection, 1e-6))])
    targets = np.linspace(0.0, barrier[-1], n_new)
    new = np.interp(targets, barrier, betas)
    new[0], new[-1] = 0.0, 1.0
    return new, float(np.sum(rejection)), barrier


def _window_shape(count, total, second, old, dense: bool) -> np.ndarray:
    """Each rung's shape (the covariance its steps are stretched by) after a slow warm-up window, from the window's draws of
    every chain together. The draws come as sums centred at each chain's starting position: `count` draws a chain, and
    `total` and `second` of shape (chains, rungs, ...); `old` is the shape before the window, (rungs, ...).

    The (co)variance is taken around each chain's own mean and averaged over the chains, then regularised as Stan does
    (shrunk towards 1e-3 with the weight of 5 draws). With one scale per unknown, that is the shape. A full matrix takes its
    scales from it, and its correlations from a blend of the window's and the old shape's, with weight
    min(1, N / (SHAPE_DRAWS_PER_UNKNOWN d)) on the window's, N the draws of all the chains and d the unknowns: a window too
    short to determine d (d + 1) / 2 numbers adjusts the shape it was given, and a long one replaces it (decision 79)."""
    count, total, second, old = float(count), np.asarray(total, dtype=float), np.asarray(second, dtype=float), np.asarray(old, dtype=float)
    n, chains, d = max(count, 1.0), total.shape[0], total.shape[-1]
    mean = total / n
    centred = second / n - (mean[..., :, None] * mean[..., None, :] if dense else mean**2)
    within = np.mean(centred, axis=0) * n / max(n - 1.0, 1.0)                # (rungs, d, d) or (rungs, d)
    N = chains * n
    if not dense:
        return (N / (N + 5.0)) * np.maximum(within, 0.0) + 1e-3 * (5.0 / (N + 5.0))
    regularised = (N / (N + 5.0)) * within + 1e-3 * (5.0 / (N + 5.0)) * np.eye(d)
    correlations = lambda c: c / np.sqrt(np.diagonal(c, axis1=-2, axis2=-1)[..., :, None] * np.diagonal(c, axis1=-2, axis2=-1)[..., None, :])
    weight = min(1.0, N / (SHAPE_DRAWS_PER_UNKNOWN * d))
    sd = np.sqrt(np.diagonal(regularised, axis1=-2, axis2=-1))
    return (weight * correlations(regularised) + (1.0 - weight) * correlations(old)) * sd[..., :, None] * sd[..., None, :]


# ---------------------------------------------------------------------------------------------------------- stopping rules

def _convergence(draws: np.ndarray, trips: int, n_rungs: int, precision: float, names=None, counted: np.ndarray | None = None,
                 tests: "_Tests | None" = None) -> dict:
    """The convergence tests on the kept draws (chains, draws, unknowns): which are met, and the numbers behind them. With
    `counted` (chains, draws), the tests are on the counted draws alone, and the result says how many those are. `tests`:
    how strict they are (the defaults if not given)."""
    tests = tests or _Tests()
    R, n, d = draws.shape
    names = names or tuple(f"z[{i}]" for i in range(d))
    none = {"converged": False, "max_rhat": float("inf"), "min_ess": 0.0, "min_tail_ess": 0.0}
    if n < 4:
        return none | {"findings": [f"only {n} draws per chain"]} | ({} if counted is None else {"counted": int(np.sum(counted))})
    if counted is not None and np.sum(counted) < 4:
        return none | {"findings": [f"only {int(np.sum(counted))} of the {R * n} draws are counted"], "counted": int(np.sum(counted))}
    rhat, ess, tail = (split_rhat(draws), bulk_ess(draws), tail_ess(draws)) if counted is None else counted_diagnostics(draws, counted)
    rhat, ess, tail = np.where(np.isnan(rhat), np.inf, rhat), np.nan_to_num(ess, nan=0.0), np.nan_to_num(tail, nan=0.0)
    need = (1.0 / precision) ** 2
    unmet = []
    if np.max(rhat) >= tests.rhat:
        unmet.append(f"R-hat {np.max(rhat):.3f} for {names[int(np.argmax(rhat))]} (want below {tests.rhat:g}; "
                     f"{int(np.sum(rhat >= tests.rhat))} of {d} unknowns above)")
    if np.min(ess) < need:
        unmet.append(f"bulk effective sample size {np.min(ess):.0f} for {names[int(np.argmin(ess))]} (want at least {need:.0f})")
    if np.min(tail) < tests.tail_ess:
        unmet.append(f"tail effective sample size {np.min(tail):.0f} for {names[int(np.argmin(tail))]} (want at least {tests.tail_ess:g})")
    if n_rungs > 1 and trips < tests.round_trips * R:
        unmet.append(f"{trips} round trips between the reference and the posterior (want at least {tests.round_trips * R})")
    return {"converged": not unmet, "findings": unmet, "max_rhat": float(np.max(rhat)), "min_ess": float(np.min(ess)),
            "min_tail_ess": float(np.min(tail))} | ({} if counted is None else {"counted": int(np.sum(counted))})


def _divergence_note(broke: int, outside: int, trajectories: int) -> str | None:
    """What a run says of the trajectories on the posterior that broke down (divergences), of which `outside` reached a point
    where the density is not finite; None if none broke. It is a warning about the posterior's shape there, not a
    convergence test: runs with them have been right and runs without them wrong, and sampling longer does not lower their
    share (decision 113)."""
    if not broke:
        return None
    kinds = [f"{n:,} {where}" for n, where in ((broke - outside, "where the density is finite, so the chains may not have entered part of the posterior"),
                                               (outside, "by reaching a point where the density is not finite, as where the model has no solution, which costs "
                                                         "work and should not bias the draws")) if n]
    return f"{broke:,} of {trajectories:,} trajectories broke down ({broke / trajectories:.1%}): " + "; ".join(kinds)


class _Counted:
    """Which of the kept draws count, for a stopping rule that is asked after every block. The kept draws grow block by block,
    so only the new ones are put to `test` (a function of an array of draws, one a row); if the earlier ones are not as they
    were (kept draws are thinned past `max_kept`, and begin again when a ladder is added), every draw is."""

    def __init__(self, test):
        self.test, self.draws, self.counted = test, None, None

    def __call__(self, draws: np.ndarray) -> np.ndarray:
        R, n, d = draws.shape
        seen = 0
        if self.draws is not None and self.draws.shape[0] == R and self.draws.shape[1] <= n and np.array_equal(draws[:, :self.draws.shape[1]], self.draws):
            seen = self.draws.shape[1]
        new = np.asarray(self.test(draws[:, seen:].reshape(-1, d)), dtype=bool).reshape(R, n - seen)
        self.counted = new if seen == 0 else np.concatenate([self.counted, new], axis=1)
        self.draws = np.array(draws)
        return self.counted


class _UntilConverged:
    """The stopping rule of the public sampler: open-ended warm-up and sampling, judged by the convergence tests, with a
    deadline for the whole run."""

    def __init__(self, precision: float, max_seconds: float, clock: float, counted=None, tests: "_Tests | None" = None):
        self.precision, self.max_seconds, self.deadline, self.tests = precision, max_seconds, clock + max_seconds, tests or _Tests()
        self.counted = None if counted is None else _Counted(counted)

    def out_of_time(self) -> bool:
        return time.monotonic() > self.deadline

    def wall_deadline(self) -> float:
        return time.time() + (self.deadline - time.monotonic())

    def next_window(self, history: list[dict]):
        if not history:
            return FIRST_WINDOW, "first"
        last = history[-1]
        if last["window"] == "first":
            return FIRST_SLOW_WINDOW, "slow"
        if last["window"] == "last":
            return None
        slow = sum(h["window"] == "slow" for h in history)
        settled = slow >= 2 and last["rhat"] < self.tests.warmup_rhat and not last.get("rungs_changed", False)
        return (LAST_WINDOW, "last") if settled else (min(2 * last["planned"], MAX_WINDOW), "slow")

    def first_block(self) -> int:
        return FIRST_BLOCK

    def next_block(self, n_kept: int, verdict: dict) -> int:
        return max(MIN_BLOCK, n_kept // 2)

    def verdict(self, draws, trips, n_rungs, names) -> dict:
        return _convergence(draws, trips, n_rungs, self.precision, names, None if self.counted is None else self.counted(draws), self.tests)

    def status(self, verdict: dict, phase: str, n_kept: int) -> str:
        if verdict["converged"]:
            return f"converged after {n_kept} draws per chain" + (f" ({verdict['counted']} draws counted, which the tests are on)" if "counted" in verdict else "")
        cause = f"time limit of {self.max_seconds:g} s reached during {phase}" if self.out_of_time() else f"stopped during {phase}"
        return f"NOT CONVERGED: {cause} with {n_kept} draws per chain; " + "; ".join(verdict["findings"])


class _FixedLength:
    """A fixed warm-up and draw count. Used only by the unit tests of the ladder's machinery, which compare against formulas
    for fixed lengths; the public sampler never stops on a count."""

    def __init__(self, n_warmup: int, n_draws: int, precision: float = 0.025):
        self.windows = [(n * CHUNK, kind) for n, kind in _windows(max(1, -(-n_warmup // CHUNK)))]
        self.n_draws, self.precision = n_draws, precision

    def out_of_time(self) -> bool:
        return False

    def wall_deadline(self) -> float:
        return float("inf")

    def next_window(self, history):
        return self.windows[len(history)] if len(history) < len(self.windows) else None

    def first_block(self) -> int:
        return self.n_draws

    def next_block(self, n_kept, verdict):
        return None

    def verdict(self, draws, trips, n_rungs, names) -> dict:
        return _convergence(draws[:, :self.n_draws], trips, n_rungs, self.precision, names)

    def status(self, verdict, phase, n_kept) -> str:
        return f"fixed length ({self.n_draws} draws per chain; for testing)"


# ---------------------------------------------------------------------------------------------------------------- sampler

def _call_sizes(n_scans: int, seconds_per_scan: float | None) -> list[int]:
    """How many scans each compiled call of a chunk program runs, for `n_scans` scans: while a scan's time is not known, one
    call of one scan (to measure it); then as many as take about CALL_SECONDS, at least one and at most CHUNK."""
    if seconds_per_scan is None:
        return [1] if n_scans > 0 else []
    size = int(min(CHUNK, max(1, CALL_SECONDS // max(seconds_per_scan, 1e-9))))
    return [min(size, n_scans - i) for i in range(0, n_scans, size)]


def _take_replicas(carry, part: slice):
    """The carry of some of the replicas (the betas and the draw count are shared)."""
    z, step_size, inv_mass, da, betas, labels, last_end, trips, sums = carry
    sums = (sums[0], sums[1][part], sums[2][part], sums[3][part])
    return (z[part], step_size[part], inv_mass[part], jax.tree.map(lambda a: a[part], da), betas, labels[part], last_end[part],
            trips[part], sums)


def _join_replicas(parts):
    """The carries of groups of replicas joined back into one."""
    cat = lambda *xs: np.concatenate([np.asarray(x) for x in xs])
    column = lambda i: [p[i] for p in parts]
    first = parts[0]
    sums = (first[8][0],) + tuple(cat(*[p[8][i] for p in parts]) for i in (1, 2, 3))
    return (cat(*column(0)), cat(*column(1)), cat(*column(2)), jax.tree.map(cat, *column(3)), first[4], cat(*column(5)),
            cat(*column(6)), cat(*column(7)), sums)


class _Record:
    """What is kept from the scans: the posterior rung's draws and (with a ladder) every rung's log-likelihood ratio, thinned
    to at most `limit` per chain (the setting `max_kept`; None for no limit); and totals over every scan for the swap acceptance and the divergences."""

    def __init__(self, ladder: bool, divergences: bool, limit: int | None = MAX_KEPT):
        self.ladder, self.count_divergences, self.limit = ladder, divergences, limit
        self.top, self.ell, self.index = [], [], []
        self.stride, self.scans, self.accept_sum, self.divergences, self.outside = 1, 0, 0.0, 0, 0   # outside: the divergences that are BROKE_OUTSIDE

    def add(self, outs):
        for o in outs:
            top = np.asarray(o["top"])
            index = self.scans + np.arange(top.shape[0])
            keep = index % self.stride == 0
            self.top.append(top[keep])
            self.index.append(index[keep])
            if self.ladder:
                self.ell.append(np.asarray(o["ell"])[keep])
                self.accept_sum = self.accept_sum + np.asarray(o["accept_prob"]).sum(axis=0)    # (replicas, rungs - 1)
            if self.count_divergences:
                ended = np.asarray(o["divergent"])[:, :, -1].astype(int)
                self.divergences, self.outside = self.divergences + int(np.sum(ended != HELD)), self.outside + int(np.sum(ended == BROKE_OUTSIDE))
            self.scans += top.shape[0]
        while self.limit is not None and sum(len(i) for i in self.index) > self.limit:
            self.stride *= 2
            keep = [i % self.stride == 0 for i in self.index]
            self.top = [t[k] for t, k in zip(self.top, keep)]
            self.ell = [e[k] for e, k in zip(self.ell, keep)] if self.ladder else []
            self.index = [i[k] for i, k in zip(self.index, keep)]

    def draws(self) -> np.ndarray:
        return np.swapaxes(np.concatenate(self.top), 0, 1)                                    # (replicas, kept, d)

    def ratios(self) -> np.ndarray:
        return np.swapaxes(np.concatenate(self.ell), 0, 1)                                    # (replicas, kept, rungs)

    def swap_acceptance(self) -> np.ndarray:
        return np.mean(self.accept_sum, axis=0) / self.scans


@dataclass
class _Escalation:
    """Warm-up without a ladder found that one is needed: where the chains are, their scales, why, and what it cost."""
    positions: jnp.ndarray
    scales: jnp.ndarray
    reason: str
    history: list
    cost: dict = field(default_factory=dict)


class _Sampler:
    def __init__(self, size, step, reference, ell_fn, log_target, target_acceptance, hmc_max_steps, random_walk_steps,
                 dense: bool = False, names=None, logp_batch=None, runner: _Runner | None = None, climber: _Climber | None = None,
                 warmup_rhat: float = WARMUP_RHAT_LIMIT, ladder_after: int = ESCALATE_AFTER, max_kept: int | None = MAX_KEPT):
        self.size, self.step, self.reference, self.ell_fn, self.log_target = size, step, reference, ell_fn, log_target
        self.da_init, self.da_update, self.da_final = dual_averaging_adaptation(target_acceptance)
        self.hmc_max_steps, self.random_walk_steps, self.dense = hmc_max_steps, random_walk_steps, dense
        self.names = names or tuple(f"z[{i}]" for i in range(size))
        self.logp_batch = logp_batch if logp_batch is not None else jax.jit(jax.vmap(log_target))
        self._chunk_fns, self._out_keys, self._scan_seconds = {}, {}, {}   # _scan_seconds: program -> the last call's time per scan
        self._reported = time.monotonic()   # when progress within a window or block was last logged
        self.runner, self.climber = runner if runner is not None else _Runner(Local()), climber
        self.warmup_rhat, self.ladder_after, self.max_kept = warmup_rhat, ladder_after, max_kept

    # one chain, one scan ---------------------------------------------------------------------------------------------
    def _tempered(self, beta, single: bool):
        """The density at one rung: reference^(1 - beta) x (prior x likelihood)^beta, written so that beta = 0 never
        multiplies an infinite log density. A lone rung is the posterior itself."""
        if single:
            return self.log_target
        log_ref, log_target = self.reference.log_density, self.log_target
        return lambda z: (1.0 - beta) * log_ref(z) + jnp.where(beta > 0, beta * log_target(z), 0.0)

    def _move(self, key, z, beta, step_size, inv_mass, single: bool):
        """One scan of the step rule at one rung. Returns the new position, the acceptance rate, how the trajectory ended
        (`HELD`, `BROKE_INSIDE` or `BROKE_OUTSIDE`), and the number of gradient and density evaluations. `inv_mass` is a
        vector (one scale per unknown) or a full matrix."""
        log_density = self._tempered(beta, single)
        if self.step == "random_walk":
            factor = jnp.linalg.cholesky(inv_mass) if inv_mass.ndim == 2 else None

            def one(carry, k):
                z, lp = carry
                k_prop, k_accept = jax.random.split(k)
                noise = jax.random.normal(k_prop, z.shape)
                proposal = z + step_size * (factor @ noise if factor is not None else jnp.sqrt(inv_mass) * noise)
                lp_new = log_density(proposal)
                alpha = jnp.where(jnp.isnan(lp_new - lp), 0.0, jnp.minimum(1.0, jnp.exp(lp_new - lp)))
                accept = jax.random.uniform(k_accept) < alpha
                return (jnp.where(accept, proposal, z), jnp.where(accept, lp_new, lp)), alpha
            (z, _), alphas = jax.lax.scan(one, (z, log_density(z)), jax.random.split(key, self.random_walk_steps))
            return z, jnp.mean(alphas), jnp.array(HELD), jnp.array(0), jnp.array(self.random_walk_steps + 1)
        state = blackjax.nuts.init(z, log_density) if self.step == "nuts" else blackjax.hmc.init(z, log_density)
        if self.step == "nuts":
            state, info = blackjax.nuts.build_kernel()(key, state, log_density, step_size, inv_mass)
            ends = jnp.stack([info.trajectory_leftmost_state.logdensity, info.trajectory_rightmost_state.logdensity])   # a trajectory that breaks ends at the point where it broke
        else:
            k_length, key = jax.random.split(key)
            length = jax.random.randint(k_length, (), 1, self.hmc_max_steps + 1)
            state, info = blackjax.hmc.build_kernel()(key, state, log_density, step_size, inv_mass, length)
            ends = info.proposal.logdensity
        rate = jnp.where(jnp.isnan(info.acceptance_rate), 0.0, info.acceptance_rate)
        ended = jnp.where(info.is_divergent, jnp.where(jnp.all(jnp.isfinite(ends)), BROKE_INSIDE, BROKE_OUTSIDE), HELD)
        return state.position, rate, ended, info.num_integration_steps + 1, jnp.array(0)

    # one chunk of scans, all replicas and rungs ------------------------------------------------------------------------
    def _chunk_fn(self, n_rungs: int, length: int):
        """A compiled call running `length` scans. Its switches `adapt` (tune step sizes by dual averaging) and `accumulate`
        (sum the draws for new mass matrices) are run-time arguments, so one program serves warm-up and sampling; the work
        of a switch that is off is skipped, not done and discarded."""
        cache_key = (n_rungs, length)
        if cache_key in self._chunk_fns:
            return self._chunk_fns[cache_key]
        moved = slice(1, n_rungs) if n_rungs > 1 else slice(0, 1)  # rung 0 of a ladder draws exactly from the reference
        single = n_rungs == 1
        move = jax.vmap(jax.vmap(lambda k, z, b, e, m: self._move(k, z, b, e, m, single)))
        ell_all = None if single else jax.vmap(jax.vmap(self.ell_fn))
        draw_ref = None if single else jax.vmap(self.reference.draw)
        dense = self.dense

        def scan_one(carry, inputs, adapt, accumulate):
            key, parity = inputs
            z, step_size, inv_mass, da, betas, labels, last_end, trips, sums = carry
            R = z.shape[0]
            k_move, k_ref, k_swap = jax.random.split(key, 3)
            sub = z[:, moved]
            keys = jax.random.split(k_move, R * sub.shape[1]).reshape(R, sub.shape[1])
            new, rate, divergent, grads, densities = move(keys, sub, jnp.broadcast_to(betas[moved], sub.shape[:2]), step_size[:, moved], inv_mass[:, moved])
            z = z.at[:, moved].set(new)
            def tune(state):  # step-size adaptation at the rungs that moved
                da, _ = state
                da_new = jax.vmap(jax.vmap(self.da_update))(jax.tree.map(lambda a: a[:, moved], da), rate)
                da = jax.tree.map(lambda a, b: a.at[:, moved].set(b), da, da_new)
                return da, jnp.exp(da.log_step_size)
            da, step_size = jax.lax.cond(adapt, tune, lambda state: state, (da, step_size))
            out = {"rate": rate, "divergent": divergent, "grads": jnp.sum(grads), "densities": jnp.sum(densities)}
            if n_rungs > 1:
                z = z.at[:, 0].set(draw_ref(jax.random.split(k_ref, R)))
                ell = ell_all(z)                                                    # (R, N)
                dbeta = betas[1:] - betas[:-1]
                log_a = dbeta * (ell[:, :-1] - ell[:, 1:])
                accept_prob = jnp.where(jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))))
                pairs = jnp.arange(n_rungs - 1)
                attempt = (pairs % 2) == parity
                swap = attempt & (jax.random.uniform(k_swap, accept_prob.shape) < accept_prob)
                shift = jnp.pad(swap, ((0, 0), (0, 1))).astype(int) - jnp.pad(swap, ((0, 0), (1, 0))).astype(int)
                perm = jnp.arange(n_rungs)[None, :] + shift                          # non-overlapping pairs
                z = jnp.take_along_axis(z, perm[:, :, None], axis=1)
                ell = jnp.take_along_axis(ell, perm, axis=1)
                labels = jnp.take_along_axis(labels, perm, axis=1)
                bottom, top = labels[:, 0], labels[:, -1]
                rows = jnp.arange(R)
                came_back = last_end[rows, bottom] == TOP
                trips = trips + came_back.astype(int)
                last_end = last_end.at[rows, bottom].set(BOTTOM)
                last_end = last_end.at[rows, top].set(jnp.where(last_end[rows, top] == BOTTOM, TOP, last_end[rows, top]))
                out |= {"accept_prob": accept_prob, "ell": ell, "densities": out["densities"] + R * n_rungs}
            def add(sums):  # sums of each rung's draws, centred at the window's starting positions, for its mass matrix
                count, origin, total, second = sums
                x = z - origin
                return count + 1.0, origin, total + x, second + (x[..., :, None] * x[..., None, :] if dense else x**2)
            sums = jax.lax.cond(accumulate, add, lambda sums: sums, sums)
            out["top"] = z[:, -1]
            return (z, step_size, inv_mass, da, betas, labels, last_end, trips, sums), out

        @jax.jit
        def chunk(carry, key, start, count, adapt, accumulate):
            """Scans number `start` to `start + count - 1` (`count` at most `length`); the outputs of the remaining places
            are zeros. Scan s draws from fold_in(key, s), so how the scans are split into calls does not change the draws."""
            one = lambda c, s: scan_one(c, (jax.random.fold_in(key, s), s % 2), adapt, accumulate)
            shapes = jax.eval_shape(lambda c: one(c, start)[1], carry)
            skip = lambda c, s: (c, jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), shapes))
            return jax.lax.scan(lambda c, i: jax.lax.cond(i < count, one, skip, c, start + i), carry, jnp.arange(length))

        self._chunk_fns[cache_key] = chunk
        return chunk

    # the whole run -----------------------------------------------------------------------------------------------------
    def run(self, key, start, shape, n_rungs, auto_rungs, max_rungs, rule, may_escalate: bool = False):
        """Warm-up and sampling under a stopping rule, from the starting points `start` (chains, unknowns) and the starting
        `shape` of every rung: one variance per unknown, or a full covariance matrix (whichever is given, the sampler takes
        from it what its own kind of shape needs). Returns a Posterior, or an _Escalation when `may_escalate` and warm-up
        without a ladder finds that one is needed."""
        R, d = start.shape
        shape = jnp.asarray(shape, dtype=float)
        if self.dense:
            shape = jnp.diag(shape) if shape.ndim == 1 else shape
        else:
            shape = jnp.diagonal(shape) if shape.ndim == 2 else shape
        betas = np.array([1.0]) if n_rungs == 1 else (np.arange(n_rungs) / (n_rungs - 1)) ** 3
        initial_step = 2.38 / np.sqrt(d) if self.step == "random_walk" else 0.5
        z = jnp.broadcast_to(start[:, None, :], (R, n_rungs, d))
        step_size = jnp.full((R, n_rungs), initial_step)
        inv_mass = jnp.broadcast_to(shape, (R, n_rungs) + shape.shape)
        state = {"key": key, "scan": 0}
        cost = {"gradients": 0, "densities": 0}
        track = None  # (labels, last_end, trips): kept for as long as the ladder is not respaced

        def next_key():
            state["key"], k = jax.random.split(state["key"])
            return k

        def carry_for(z, step_size, inv_mass, betas, track):
            n = len(betas)
            da = jax.vmap(jax.vmap(self.da_init))(step_size)
            labels, last_end, trips = track if track is not None else (jnp.broadcast_to(jnp.arange(n), (R, n)), jnp.full((R, n), NEVER), jnp.zeros(R, int))
            mass_shape = (d, d) if self.dense else (d,)
            sums = (jnp.zeros(()), z, jnp.zeros((R, n, d)), jnp.zeros((R, n) + mass_shape))
            return (z, step_size, inv_mass, da, jnp.asarray(betas), labels, last_end, trips, sums)

        def run_scans(carry, n_scans, adapt, accumulate):
            """Chunks until n_scans are done or time runs out. Returns the carry, the chunks' outputs, and whether time ran out."""
            carry, outs, out_of_time = self._run_chunks(carry, next_key(), state["scan"], n_scans, adapt, accumulate, rule.wall_deadline())
            state["scan"] += sum(np.asarray(o["top"]).shape[0] for o in outs)
            cost["gradients"] += int(sum(np.sum(o["grads"]) for o in outs))
            cost["densities"] += int(sum(np.sum(o["densities"]) for o in outs))
            return carry, outs, out_of_time or rule.out_of_time()

        def top_draws(outs):
            return np.swapaxes(np.concatenate([np.asarray(o["top"]) for o in outs]), 0, 1)   # (R, draws, d)

        # warm-up: windows until the rule says the chains have settled
        history, began = [], time.monotonic()
        cost["seconds"] = 0.0
        while (window := rule.next_window(history)) is not None:
            n_scans, kind = window
            accumulate = kind == "slow"
            carry = carry_for(z, step_size, inv_mass, betas, track)
            before = cost["gradients"]
            carry, outs, out_of_time = run_scans(carry, n_scans, True, accumulate)
            z, step_size, _, da, _, labels, last_end, trips, sums = carry
            track = (labels, last_end, trips)
            if kind == "last":
                step_size = jnp.exp(da.log_step_size_avg)
            draws = top_draws(outs)
            entry = {"window": kind, "planned": n_scans, "scans": draws.shape[1], "rungs": len(betas), "gradients": cost["gradients"] - before}
            if out_of_time:
                history.append(entry)
                cost["seconds"] = time.monotonic() - began
                record = _Record(len(betas) > 1, self.step != "random_walk")
                record.add(outs)
                return self._result(record, betas, step_size, cost, history, track, rule, "warm-up", keep_ladder=False)
            if kind == "slow":
                count, _, total, second = sums
                inv_mass = jnp.broadcast_to(jnp.asarray(_window_shape(count, total, second, inv_mass[0], self.dense)), inv_mass.shape)
                entry["rhat"] = float(np.max(split_rhat(draws))) if draws.shape[1] >= 4 else float("inf")
                if n_rungs == 1:
                    entry["peaks"] = self._peaks_among_chains(draws, np.asarray(z[:, -1]), entry["rhat"], rule.wall_deadline())
                if may_escalate and n_rungs == 1:
                    reason = self._needs_ladder(history + [entry])
                    if reason:
                        cost["seconds"] = time.monotonic() - began
                        scales = jnp.diagonal(inv_mass[:, -1], axis1=-2, axis2=-1).mean(axis=0) if self.dense else inv_mass[:, -1].mean(axis=0)
                        return _Escalation(jnp.asarray(z[:, -1]), jnp.asarray(scales), reason, history + [entry], dict(cost))
            if len(betas) > 1 and kind in ("first", "slow"):
                rejection = 1.0 - np.mean(np.concatenate([np.asarray(o["accept_prob"]) for o in outs]), axis=(0, 1))
                n_new = len(betas)
                if auto_rungs:
                    n_new = int(np.clip(np.ceil(2.0 * np.sum(rejection)) + 2, 3, max_rungs))
                    if np.max(rejection) > 0.9:  # saturated: the barrier is underestimated, so grow quickly
                        n_new = int(min(max_rungs, max(n_new, 2 * len(betas))))
                new_betas, _, cumulative = _respace(betas, rejection, n_new)
                nearest = np.abs(np.interp(new_betas, betas, cumulative)[:, None] - cumulative[None, :]).argmin(axis=1)
                z, step_size, inv_mass = z[:, nearest], step_size[:, nearest], inv_mass[:, nearest]
                # the estimate behind the count is noisy, so a change of one rung (or 10%) is not counted as unsettled
                entry["rungs_changed"] = abs(n_new - len(betas)) > max(1, round(0.1 * len(betas)))
                betas, track = new_betas, None
            history.append(entry)
            log.info("warm-up: window %d (%s) done, %d scans%s, %.0f s of warm-up so far", len(history), kind, entry["scans"],
                     f", R-hat {entry['rhat']:.3f}" if "rhat" in entry else "", time.monotonic() - began)

        # sampling: blocks until the convergence tests are met or time runs out
        cost["seconds"], began = time.monotonic() - began, time.monotonic()
        carry = carry_for(z, step_size, inv_mass, betas, track)
        record = _Record(len(betas) > 1, self.step != "random_walk", None if isinstance(rule, _FixedLength) else self.max_kept)
        n_scans = rule.first_block()
        while True:
            carry, new, out_of_time = run_scans(carry, n_scans, False, False)
            record.add(new)
            track = carry[5:8]
            verdict = rule.verdict(record.draws(), int(np.sum(np.asarray(track[2]))), len(betas), self.names)
            log.info("sampling: %d draws per chain%s, largest R-hat %.3f, smallest effective sample size %.0f, %.0f s of sampling so far%s",
                     record.scans, f" ({verdict['counted']} draws counted, which the tests are on)" if "counted" in verdict else "",
                     verdict["max_rhat"], verdict["min_ess"], time.monotonic() - began, "; converged" if verdict["converged"] else "")
            seen = max((h.get("peaks") or 0 for h in history), default=0)
            if len(betas) == 1 and seen >= 2:
                # Chains without a ladder cannot weigh separate peaks, and chains that all ended in one peak would pass the
                # tests above; what warm-up saw decides.
                verdict |= {"converged": False, "findings": verdict["findings"] + [
                    f"the chains were seen in {seen} separate peaks during warm-up, and chains without a ladder cannot weigh "
                    "separate peaks (use rungs='decide' or 'auto')"]}
                break
            if verdict["converged"] or out_of_time:
                break
            n_scans = rule.next_block(record.scans, verdict)
            if n_scans is None:
                break
        cost["sampling_seconds"] = time.monotonic() - began
        return self._result(record, betas, step_size, cost, history, track, rule, "sampling", verdict=verdict)

    def _run_chunks(self, carry, key, first_scan, n_scans, adapt, accumulate, deadline):
        """`n_scans` scans from scan number `first_scan`, in compiled calls, with the replicas split equally over the processes
        (one process: all of them here), stopping between calls once `deadline` (wall-clock time) has passed. The chunk program
        is compiled once, here, for one process's share of the replicas. Calls are sized by `_call_sizes` from the time a scan
        took in the last call, so that the time limit is checked about every CALL_SECONDS, or after every scan when one scan
        takes longer. Returns the carry, each call's outputs, and whether time ran out."""
        executor = self.runner.executor
        R, n_rungs = carry[0].shape[0], len(carry[4])
        while True:   # loading a program can shrink the pool for lack of memory, which changes each process's share: then again
            W = len(executor)
            r = R // W
            parts = [_take_replicas(carry, slice(k * r, (k + 1) * r)) for k in range(W)]
            leaves, treedef = jax.tree.flatten(parts[0])
            name = ("chunk", id(self), n_rungs, r)   # one program per sampler, rung count and share of replicas
            for other in self._out_keys:               # earlier ones (other rung counts or shares) wait unloaded
                if other != name:
                    self.runner.unload(other)
            if executor.loaded(name):
                executor.reload(name)
            else:
                chunk = self._chunk_fn(n_rungs, CHUNK)
                out_keys = sorted(jax.eval_shape(chunk, parts[0], jax.random.key(0), 0, 1, True, True)[1])

                def flat(*args, chunk=chunk, treedef=treedef, out_keys=out_keys):
                    new, out = chunk(jax.tree.unflatten(treedef, args[:-5]), jax.random.wrap_key_data(args[-5]), *args[-4:])
                    return tuple(jax.tree.leaves(new)) + tuple(out[k] for k in out_keys)

                raw = np.asarray(jax.random.key_data(jax.random.key(0)))
                self.runner.ensure(name, flat, *leaves, raw, np.int64(0), np.int64(1), np.bool_(True), np.bool_(True))
                self._out_keys[name] = out_keys
            if len(executor) == W:
                break
        keys = [np.asarray(jax.random.key_data(jax.random.fold_in(key, k))) for k in range(W)]
        states, outs, done = [jax.tree.leaves(p) for p in parts], [], 0
        while done < n_scans:
            if done and time.time() > deadline:   # one call at least, as a worker takes one step at least: some draws to return
                break
            sizes = _call_sizes(n_scans - done, self._scan_seconds.get(name))
            starts = first_scan + done + np.cumsum([0] + sizes[:-1])
            steps = [[[keys[k], np.int64(s), np.int64(n), np.bool_(adapt), np.bool_(accumulate)] for s, n in zip(starts, sizes)]
                     for k in range(W)]
            tic = time.monotonic()
            results = executor.iterate(name, states, steps, deadline)
            taken = min(len(outputs) for _, outputs in results)
            if taken:
                self._scan_seconds[name] = (time.monotonic() - tic) / sum(sizes[:taken])
            states = [state for state, _ in results]
            for i in range(taken):   # each call's outputs, cut to the scans it ran and joined over the processes
                pieces = [[outputs[i][j][:sizes[i]] for _, outputs in results] for j in range(len(self._out_keys[name]))]
                outs.append({k: (np.concatenate(p, axis=1) if p[0].ndim >= 2 else np.sum(p, axis=0))
                             for k, p in zip(self._out_keys[name], pieces)})
            done += sum(sizes[:taken])
            if time.monotonic() - self._reported > PROGRESS_SECONDS:
                self._reported = time.monotonic()
                log.info("%s: %d of %d scans done", "warm-up window" if adapt else "block of draws", done, n_scans)
            if taken < len(sizes):
                break
        carry = _join_replicas([jax.tree.unflatten(treedef, state) for state in states])
        return carry, outs, done < n_scans

    def unload(self):
        """Free the memory this sampler's compiled programs take in the processes (they are loaded again if it runs again)."""
        for name in self._out_keys:
            self.runner.unload(name)

    def _peaks_among_chains(self, draws, positions, rhat: float, deadline: float):
        """How many separate peaks the chains are in, checked only when they disagree (R-hat over the window at least the
        warm-up limit) and a valley lies between their window means: then the number of certified peaks reached by climbing
        from the chains' positions. None when not checked. Climbing first, rather than testing the means directly, keeps a
        single curved peak (where the straight line between two of its points can dip) from counting as several."""
        if rhat < self.warmup_rhat or self.climber is None or _group_peaks(draws.mean(axis=1), self.logp_batch, self.climber.valley)[1] < 2:
            return None
        return self.climber.count_peaks(positions, deadline)

    def _needs_ladder(self, history) -> str | None:
        """After a slow warm-up window without a ladder: does the evidence call for one?"""
        if (history[-1].get("peaks") or 0) >= 2:
            return f"the chains settled in {history[-1]['peaks']} separate peaks during warm-up"
        slow = sum(h["scans"] for h in history if h["window"] == "slow")
        if slow >= self.ladder_after and history[-1]["rhat"] > self.warmup_rhat:
            return f"the chains still disagreed after {slow} warm-up scans (R-hat {history[-1]['rhat']:.2f})"
        return None

    def _result(self, record, betas, step_size, cost, history, track, rule, phase, verdict=None, keep_ladder=True) -> Posterior:
        draws = record.draws()
        n_rungs = len(betas)
        trips = int(np.sum(np.asarray(track[2]))) if track is not None else 0
        if isinstance(rule, _FixedLength):
            draws = draws[:, :rule.n_draws]
        R, n, d = draws.shape
        if verdict is None:
            verdict = rule.verdict(draws, trips, n_rungs, self.names)
        ladder, swap_acceptance, barrier = None, (), None
        if n_rungs > 1:
            accept = record.swap_acceptance()
            swap_acceptance = tuple(float(a) for a in accept)
            barrier = float(np.sum(1.0 - accept))
            if keep_ladder:
                ladder = Ladder(np.asarray(betas), record.ratios()[:, :n], self.reference.name)
        note = _divergence_note(record.divergences, record.outside, record.scans * R)
        status = rule.status(verdict, phase, record.scans) + (f"; {note}" if note else "")
        stopped_by = ("converged" if verdict["converged"] else "fixed length" if isinstance(rule, _FixedLength)
                      else "time limit" if rule.out_of_time() else "separate peaks seen")
        return Posterior(draws.reshape(-1, d), np.full(R * n, 1.0 / (R * n)), None,
                         f"mcmc ({self.step}, {n_rungs} rung{'s' if n_rungs > 1 else ''})",
                         {"chains": draws, "replicas": R, "step": self.step, "rungs": n_rungs, "betas": tuple(float(b) for b in betas),
                          "reference": self.reference.name if self.reference is not None else None, "swap_acceptance": swap_acceptance,
                          "round_trips": trips if n_rungs > 1 else None, "barrier": barrier, "divergences": record.divergences,
                          "divergences_outside": record.outside, "divergence_note": note,
                          "gradient_evaluations": cost["gradients"], "density_evaluations": cost["densities"],
                          "step_sizes": np.asarray(step_size), "mass_matrix": "full" if self.dense else "diagonal",
                          "warmup": tuple(history), "ladder": ladder, "draws_per_chain": record.scans, "draws_kept_per_chain": n,
                          "thinned_by": record.stride, "phase": phase,
                          "stopped_by": stopped_by, "status": status, "timings": {"warm-up": cost.get("seconds", 0.0),
                                                                                  "sampling": cost.get("sampling_seconds", 0.0)}, **verdict})
