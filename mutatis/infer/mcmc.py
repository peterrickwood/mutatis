"""General MCMC, built from interchangeable parts: a step rule, a tempering ladder, independent replicas, starts, and a
stopping rule. By default each part is chosen from the problem itself and the hardware (decision 42): chains start at the
peaks a search finds, with the curvature there as their shape (decision 80), and there is a ladder only when the search or
warm-up finds separate peaks (decision 82).

- **Step rule**: how one chain moves. `nuts` (the No-U-Turn Sampler: gradient-based, chooses its own trajectory length),
  `hmc` (gradient-based, random trajectory length up to `hmc_max_steps`), or `random_walk` (no gradients; `random_walk_steps`
  Metropolis steps per scan). Each chain tunes its own step size at each rung (dual averaging, as in Stan), so that
  trajectories are accepted at the rate `target_acceptance` on average (0.8 unless given). One step size has to serve the
  whole posterior, and where the posterior is strongly curved a step that suits most of it is too big for the rest:
  trajectories that head there break down, and the chains stay out. So, where the caller has not set the rate, the
  sampler watches the trajectories that break down where the density is finite (the other kind, which reach a point with
  no density, say nothing about the step). If at a convergence check they are more than 1 in 500 of the draws kept so
  far, and at least 10, the steps are tuned again to an acceptance of 0.95, which makes them smaller, the draws so far are
  dropped, and sampling starts again; once only (decision 120). A trajectory grows until it turns back, to at most
  1,023 gradients (`MAX_DOUBLINGS`); a run counts those stopped at that length and says so, since each costs that much and
  moves less far than it could have, which is what a step far too small for the posterior looks like. Each rung has a
  shape (the mass matrix), shared by the chains, which stretches the steps to the posterior's shape: a full matrix (scales
  and correlations) up to `dense_limit` unknowns, one scale per unknown above that. It is estimated again after each slow
  warm-up window from the draws of all the chains; a window too short to determine a full matrix adjusts the shape before
  it instead of replacing it (`_window_shape`, decision 79).
- **Starts**: `search` (the default) climbs from prior draws to the nearest peak (`_climb`, decision 125): a walk uphill on
  gradients (L-BFGS) with no limit on its steps, over when it has stopped gaining; then the Hessian, which certifies the
  end point a peak (the density falls in every direction there: minus the Hessian is positive definite; and the predicted
  further rise, half the Newton decrement, is below 1e-8), or gives a Newton step towards one, or a step off a saddle from
  which the walk goes on. A walk that ends at a peak already certified needs no Hessian. End points that cannot be
  certified are not peaks and are left out. Certified peaks are told apart by the posterior density between them: two are separate when it dips by more
  than `valley` (2) log units on the straight line from one to the other. How long the search goes on is the caller's statement of
  what it may miss (decision 110): a peak reached from the share `smallest_peak` of starting draws is to have at most the
  chance `miss_probability` of being missed by every climb, which is N climbs with (1 - smallest_peak)^N <=
  miss_probability (69 at the defaults, 1 in 100 and an even chance; 299 for a chance of 1 in 20). It stops sooner only
  when `max_seconds` runs out. Every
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
  reference^(1 - beta) x posterior^beta, so beta = 1 is the posterior and beta = 0 the reference: the prior, or
  ("fitted") normal distributions at the peaks that matter, one for each with the covariance of the normal approximation
  there made wider, taken together with equal weights; or, where no peak was found, one normal fitted to Pathfinder's
  draws. `reference="auto"` (the default) is the prior, except that a ladder across two or more peaks the search found is
  fitted to them, as is any ladder where the prior is improper (decision 137): the reference decides how often a state
  arrives in each peak, and between two peaks of unequal width 1 arrival from the prior in 170 landed in the narrow one,
  where 6 in 10 from the fitted reference did, and the run took a three-hundredth of the draws. What that gives up: the
  prior reaches every part of the space, the fitted reference only the peaks found. The beta = 0 rung draws exactly from the reference. After every scan, neighbouring rungs propose to exchange
  their states, alternating even and odd pairs (the non-reversible scheme of Syed, Bouchard-Cote, Deligiannidis and Doucet,
  JRSS B 2022). During warm-up the betas are respaced so that every exchange is rejected about equally often, and with
  automatic rungs their number is set from the estimated "communication barrier" (the sum of rejection rates along the
  ladder; about twice it is enough).
  **Arrivals** (decision 136). With a ladder the weights between separate peaks are learned only by states that come from
  the reference end to the posterior end and land in a peak: between such arrivals the posterior rung only passes among the
  states the ladder already holds, so the peaks' shares of its draws are those of where the chains were started, and the
  chains, started alike, agree with each other. On two peaks of unequal width every other test has passed with the wrong
  weights while one peak had had 0 to 4 arrivals. So each arrival at the posterior rung of a state that has been at the
  reference since it was last there is counted, for the peak it lands in (the peak whose normal approximation gives the
  point the highest density), and the tests are not met until each peak that matters has had enough of them for the
  precision asked: 2 p (1 - p) / precision^2, p being the peak's share of the posterior rung's draws, and never fewer than
  `PEAK_ARRIVALS` (20). A share learned from N arrivals is off by about sqrt(2 / N) in proportion, which puts an error of
  at most sqrt(2 p (1 - p) / N) posterior standard deviations in a mean; the effective sample size does not show it
  (decision 138: with 20 for every peak, a peak with 0.02 of the probability passed with its share half as large again).
  Not checked where the run knows fewer than two peaks (a ladder added because the chains disagreed).
  `rungs="decide"` (the default): no ladder unless the data call for one: the search found two or more peaks that matter,
  or during warm-up the chains settle in separate peaks, or still disagree after `ladder_after` (1,000) scans of warm-up. Plain chains
  cannot weigh separate peaks, and on strongly curved peaks they have been confidently wrong (decision 43), which is why
  `rungs="auto"` (always a ladder, with an automatic number of rungs) was the default before; it costs every scan one
  trajectory per rung, too much where a gradient is expensive (decision 82). A whole number fixes the rungs; 1 is
  ordinary MCMC.
- **Replicas and processes**: independent copies of the whole ladder (or independent chains). `replicas="auto"` chooses from
  the hardware: on a CPU, one replica per usable core (at least 4, at most 64), each group of replicas run in its own process
  pinned to one CPU of its own core (`mutatis.numerics.parallel`; in one process, chains do not spread over the cores). Cores
  are counted, not CPUs: where a core lists two CPUs (its two threads), two processes on it each run at about half speed,
  which lengthens warm-up, the part chains cannot share (decision 122). `processes` set by the caller is taken as given,
  on different cores as far as they go. With one usable core, 4 replicas in this process. On a GPU or TPU, 64 replicas in this process (a rule of thumb, not measured). The search's
  climbs and the Pathfinder runs are spread over the same processes. Every program is compiled once, here, and sent to the
  processes compiled.
- **Stopping**: never a fixed number of draws. Warm-up runs in windows (Stan's: a first window, slow windows doubling in
  length, a last window) and ends after a slow window in which the chains agree (R-hat below `warmup_rhat`, 1.05) and the ladder's rung
  count has settled. Sampling then runs in blocks, each at least half as long as all before it, until every unknown has
  rank-normalised split R-hat below `rhat` (1.01), a bulk effective sample size of at least (1 / precision)^2 (so the Monte Carlo
  error of each posterior mean is at most `precision` posterior standard deviations; 400 at the default 0.05, decision 83),
  a tail effective sample size of at least `tail_ess` (400; together the minimum Vehtari and others, 2021, recommend), a
  standard deviation whose own standard error is at most `precision` of it (`convergence.spread_error`: the spread known as
  well as the mean, which on a heavy-tailed unknown takes many more draws; decision 142), and, with a
  ladder, at least `round_trips` (2) round trips per replica from the reference end to the posterior end and back. A ladder across
  two or more peaks that matter must also have brought at least 20 states from the reference into each of them (see "Arrivals" below). If `max_seconds` runs out first, the draws so far are returned with `converged` False, a
  `status` saying what was not met, and a `NotConvergedWarning`. At most `max_kept` (50,000; or "all", for no limit) draws per chain are kept: past that the
  kept draws are thinned to every second one (and every second scan from then on), so a long run's memory stays bounded;
  the tests are then judged on the thinned draws, which only makes them stricter. Slow warm-up windows stop doubling at
  3,200 scans.

Decisions that change the sampler are all taken during warm-up; draws are kept only after the last change, since adapting
while keeping draws would break the guarantee that the draws come from the posterior. Making the steps smaller after
sampling has begun (above) is a return to warm-up: the draws made before it are not kept.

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
import optax
from blackjax.adaptation.step_size import dual_averaging_adaptation

from mutatis import _jax_config  # noqa: F401
from mutatis.infer.convergence import bulk_ess, counted_diagnostics, split_rhat, spread_error, tail_ess
from mutatis.infer.posterior import Posterior, SettingError
from mutatis.numerics.batching import hessian, one_at_a_time
from mutatis.numerics.parallel import Local, Workers, compile_program, usable_cores, usable_cpus

log = logging.getLogger(__name__)   # progress, for whoever listens (the command line shows it)

STEPS = ("nuts", "hmc", "random_walk")
STARTS = ("search", "pathfinder", "prior")
TARGET_ACCEPTANCE = {"nuts": 0.8, "hmc": 0.8, "random_walk": 0.234}
RHAT_LIMIT = 1.01             # the default of the setting `rhat`: every unknown, over the kept draws
WARMUP_RHAT_LIMIT = 1.05      # the default of the setting `warmup_rhat`. Over one warm-up window: the chains have found the same distribution
TAIL_ESS = 400                # the default of the setting `tail_ess` (Vehtari and others, 2021)
ROUND_TRIPS_PER_REPLICA = 2   # the default of the setting `round_trips`. With a ladder: states have travelled from the reference end to the posterior end and back
PEAK_ARRIVALS = 20            # with a ladder across peaks: the fewest arrivals from the reference each peak that matters must have had before the tests are met (decisions 136 and 138)
VALLEY = 2.0                  # the default of the setting `valley`: the log-density dip on the line between two points that puts them in different peaks
SEARCH_BATCH = 8              # starting draws are made this many at a time
MINOR_PEAK = 1e-4             # the default of the setting `minor_peak`: a peak with less than this share of the probability (normal approximation at each peak) gets no chains
HESSIAN_BATCH = 8             # directions of the Hessian computed at once (mutatis.numerics.batching: the fastest measured)
MISS_PROBABILITY = 0.5        # the defaults of the settings `miss_probability` and `smallest_peak`: the search makes the climbs that leave a peak
SMALLEST_PEAK = 0.01          # reached from 1 in 100 starting draws an even chance of being missed by all of them (69 climbs; `climbs_needed`; decision 125)
LBFGS_MEMORY, LINE_SEARCH = 10, 50   # a climb's walk: the steps L-BFGS remembers, and the most trial points of one line search
FLAT_STEPS, FLAT_GAIN = 5, 0.01      # a climb's walk is over when this many steps together gain less than this much log density, and again after its memory is wiped
STEP_FRACTIONS, OFF_SADDLE = 12, 6   # trial points of a step that uses the Hessian: halvings of the full step; and halvings, each way, along the most upward-curving direction
PEAK_TOLERANCE = 1e-8         # certified when half the Newton decrement (the predicted further rise in log density) is below this
NEAR_PEAK = 0.1               # a walk that ends this near a peak already certified needs no Hessian: the fall in log density from the peak, and the fall its normal approximation gives for that distance
KNOWN_PEAKS = 8               # the most certified peaks (the highest) that a walk's end is compared with
UNSETTLED = 5.0               # a climb is set aside once it has taken this many times the work of the typical climb that a Hessian ended
MOST_WORK = 1_000_000         # the most evaluations in one compiled call of a climb
NEEDLE_GAIN, NEEDLE_SHARE = 50.0, 0.5   # a walk is checked for a needle when it has gained this much log density since the last check; the check fails when height + room rose by less than this share of the gain
NEEDLE_CHECKS, NEEDLE_EVERY = 2, 5      # this many failed checks in a row end the climb; a check is made no sooner than this many times its own cost in evaluations after the last (a fifth more work at most)
WALKING, TESTING, ENDED, CHECKING = 0, 1, 2, 3                            # what a climb does next
CERTIFIED, AT_KNOWN, NOT_A_PEAK, STEP_FAILED, NOWHERE, NO_GAIN, AT_EDGE, NEEDLE = 1, 2, 3, 4, 5, 6, 7, 8   # how a climb ended (0 while it goes on)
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
HELD, BROKE_INSIDE, BROKE_OUTSIDE, CUT_OFF = 0, 1, 2, 3   # how a trajectory ended: it held together; or it broke down (a divergence) with the density
                                              # finite along it, or by reaching a point where the density is not finite (as where a model has no
                                              # solution); or it held together and was stopped at the longest length allowed before it turned back
MAX_DOUBLINGS = 10                            # a NUTS trajectory doubles in length until it turns back, at most this many times: 1,023 gradients for one
                                              # draw at the most (the usual value, Stan's and BlackJAX's). Without a limit a trajectory that never turns
                                              # back, as along a direction in which the density does not fall, would never end
BROKEN_SHARE, BROKEN_COUNT = 1 / 500, 10      # the step is too big somewhere when more than this share of the kept draws' trajectories, and at least this many,
RAISED_ACCEPTANCE = 0.95                      # broke down where the density is finite: it is then tuned again, to this acceptance (decision 120)
RETUNE_WINDOW = 75                            # scans in which it is tuned again (the length of the window in which a step is first found)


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

    How strict the convergence tests are: `rhat` (R-hat below it, for every unknown), `precision` (the bulk effective sample
    size, and the standard error of each standard deviation) and `tail_ess` (the tail effective sample size), and with a
    ladder `round_trips` (for each chain). How hard the peak search looks:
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
    work done on the draws afterwards; "all" keeps every draw, however many (decision 111).

    `target_acceptance`: the rate at which trajectories are to be accepted, which the step size is tuned to. Left unset it is
    0.8 (0.234 for the random walk), raised once to 0.95 if during sampling more than 1 in 500 trajectories, and at least 10,
    break down where the density is finite; the draws before that are dropped (`smaller_steps` in the diagnostics says so,
    and `status`). Set, it is kept whatever happens (decision 120)."""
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
    if reference not in ("auto", "prior", "fitted"):
        raise SettingError(f"unknown reference {reference!r}: use auto, prior or fitted")
    reference = "fitted" if reference == "auto" and not proper else reference   # "auto" from here on: the prior, unless the ladder is across peaks the search found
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
    cpus = min(hw["usable_cores"], MAX_PROCESSES) if processes == "auto" else processes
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
    start = shape = fit = initial = None   # fit: the centres and covariances a fitted reference is made from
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
                shape, fit = np.maximum(np.var(pooled, axis=0), 1e-12), _fit_to_draws(pooled)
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
        across = search is not None and len(search.matter) >= 2   # a ladder across peaks the search found
        if ladder and (reference == "prior" or (reference == "auto" and not across)):
            ref, ell_fn = Reference("prior", problem.log_prior, problem.draw_prior), problem.log_likelihood
        elif ladder:
            if fit is None:         # prior draws were the starts, so nothing has been fitted yet
                pooled = _pathfinder(runner, key_starts, log_target, initial, min(R, PATHFINDER_RUNS), rule.wall_deadline())[1]
                if pooled is None:
                    raise MCMCError("Pathfinder failed from every start, so no reference can be fitted")
                fit = _fit_to_draws(pooled)
            ref = _fitted_reference(*fit)
            ell_fn = lambda z: log_target(z) - ref.log_density(z)
        accept = TARGET_ACCEPTANCE[step] if target_acceptance is None else target_acceptance
        raised = RAISED_ACCEPTANCE if target_acceptance is None and step != "random_walk" else None   # a rate the caller set is kept
        return _Sampler(problem.size, step, ref, ell_fn, log_target, accept, hmc_max_steps, random_walk_steps,
                        dense=problem.size <= dense_limit, names=_unknown_names(problem), logp_batch=logp_batch, runner=runner,
                        climber=climber, warmup_rhat=tests.warmup_rhat, ladder_after=ladder_after, max_kept=max_kept, raised_acceptance=raised,
                        peaks=search if ladder and search is not None and len(search.matter) >= 2 else None)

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
    # separate peaks, a fitted reference covers the peaks it was fitted to, and a ladder that did not know of a peak did not
    # count the arrivals in it; so if the climbs find more peaks that matter than the chains were started at, the chains
    # are run again with a ladder across all of them, and the search then goes on (decisions 114 and 137).
    first, again, unweighed = None, 0, None
    more_peaks = lambda so_far: len(so_far.matter) > max(started_at, 1)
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
    unconstrained unknowns when the prior is improper), each end point certified a peak or not (`_climb`), until the
    climbs that `miss_probability` and `smallest_peak` ask for have been made (`climbs_needed`), or `max_seconds`. The draws returned come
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
        search = _Climber(problem, log_target, logp_batch, _Runner(executor), valley=valley, minor_peak=minor_peak).search(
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
                   "status": f"{search.n_peaks} certified peak{'s' if search.n_peaks != 1 else ''}; the draws are from the normal approximation there, not from the posterior; "
                             "an unknown with a restricted range is searched transformed, so for such an unknown the peak is not the highest point of its own density"}
    return Posterior(particles, np.full(n_draws, 1.0 / n_draws), None, "peak (normal approximation)", diagnostics)


def hardware() -> dict:
    """What the sampler runs on: the platform JAX uses, its device count, and the CPUs this process may use, with the number
    of cores they are threads of."""
    devices = jax.devices()
    platform = devices[0].platform
    return {"platform": platform, "devices": len(devices), "usable_cpus": len(usable_cpus()), "usable_cores": usable_cores(),
            "accelerator": platform != "cpu"}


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


def _fit_to_draws(draws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What a fitted reference is made from where no peak was found: one centre and one covariance, those of the draws."""
    return np.mean(draws, axis=0)[None], np.atleast_2d(np.cov(draws, rowvar=False))[None]


def _fitted_reference(centres, covs, variance_inflation: float = 4.0) -> Reference:
    """Normal distributions with the given centres (components, unknowns) and the given covariances inflated, taken together
    with equal weights. Inflated because approximations made at a peak (the normal approximation there, Pathfinder's) tend
    to be too narrow, and a reference narrower than the posterior makes other parts harder to reach. One at each peak,
    rather than one over all of them, because the reference decides how often a state arrives in each peak, and one normal
    over a wide peak and a narrow one seldom lands in the narrow one (decision 137). Equal weights, rather than the peaks'
    shares by their normal approximations, which are rough: on the case measured they did as well."""
    centres = jnp.asarray(np.asarray(centres, dtype=float))
    n, d = centres.shape
    chols = jnp.asarray(np.linalg.cholesky(variance_inflation * (np.asarray(covs, dtype=float) + 1e-9 * np.eye(d))))
    constants = -jnp.sum(jnp.log(jnp.diagonal(chols, axis1=1, axis2=2)), axis=1) - 0.5 * d * jnp.log(2 * jnp.pi) - jnp.log(n)

    def log_density(z):
        u = jax.vmap(lambda chol, centre: jax.scipy.linalg.solve_triangular(chol, z - centre, lower=True))(chols, centres)
        return jax.scipy.special.logsumexp(constants - 0.5 * jnp.sum(u**2, axis=1))

    def draw(k):
        if n == 1:   # the key is used whole, as it was when a fitted reference was always one normal: such runs keep their draws
            return centres[0] + chols[0] @ jax.random.normal(k, (d,))
        k_which, k_normal = jax.random.split(k)
        which = jax.random.randint(k_which, (), 0, n)
        return centres[which] + chols[which] @ jax.random.normal(k_normal, (d,))

    return Reference("fitted", log_density, draw)


# ------------------------------------------------------------------------------------------------------------ peak search

def _climb(log_target, d: int):
    """A climb from a starting point to a peak, as a program that can be run a part at a time (decision 125).

    1. **The walk**: uphill on gradients (L-BFGS with a line search, Optax's), with no limit on the number of steps. It is
       flat when `FLAT_STEPS` steps together gained less than `FLAT_GAIN` in log density (an absolute amount: a difference
       in log density means the same whatever its size). The walk then returns to its highest point, forgets what it has
       learned of the surface's shape and walks on; if the `FLAT_STEPS` steps after that gain as little, it is over.
       (A walk can stop gaining on a steep slope because the direction it has learned is bad; forgetting cures that.)
    2. **Near a peak already certified** (`NEAR_PEAK`; the peaks are given to the program), the climb ends there: it has
       found that peak again, and needs no Hessian.
    3. **The Hessian.** Where minus the Hessian is positive definite (the density falls in every direction): the point is
       certified a peak once half the Newton decrement (the further rise predicted) is below `PEAK_TOLERANCE`; until then
       Newton steps are taken (the full step, halved until the density rises by at least a quarter of the rise predicted),
       each followed by a new Hessian; if `FLAT_STEPS` of them together gain less than `FLAT_GAIN` and the certificate
       is still not met, the climb ends, not certified (a ridge that rises ever more slowly and never comes down, which
       Newton steps would follow without end). Where it is not (a saddle, a ridge): one step off, the best of the halvings along
       the Newton direction with each curvature replaced by its size and of steps each way along the most upward-curving
       direction, and back to 1. A step off must gain `FLAT_GAIN`; where none does, or no Newton step rises, the climb
       ends, not certified. If the density is then not finite even at the shortest trial step, the climb is said to
       have ended at an edge of the region where the density is finite (`AT_EDGE`): a climb pinned against such an edge,
       as where a model stops having a solution, with the density still rising towards it, cannot go on, because every
       point it tries lies beyond the edge. (It may not be the highest point along the edge: the climb does not slide.)
    4. **Up a needle** (decision 140). A density can rise without limit and hold no probability where it does: where a
       scale can go to zero (a measurement error, with every hidden value fitted exactly), it grows as the space around
       the point shrinks. A walk up such a needle never ends, and gains ever more slowly. The sign is in the Hessian.
       The *room* at a point is minus half the sum of the logs of its downward curvatures: the log of the volume a normal
       distribution fitted there would have, so that height + room is the log of the probability it would hold. On the
       way to a peak that holds probability the room hardly changes and height + room rises with the height (by 0.76 of
       the gain or more at 84 checks on 47 climbs to certified peaks of 30 targets); up a needle the room falls as fast
       as the height rises (-0.2 to 0.06 of the gain). So each time the walk has gained `NEEDLE_GAIN` in log density
       since the last check, and has made `NEEDLE_EVERY` times a check's cost in evaluations since then, the Hessian
       is taken where the walk is (the walk itself is not disturbed), and the check fails if height + room rose by less
       than `NEEDLE_SHARE` of the gain in height. `NEEDLE_CHECKS` failures in a row end the climb, not certified
       (`NEEDLE`). Two, because the walk into a narrow peak that stands on a wide base loses room once, where it enters
       the peak. The first check only takes the measure the second is compared with.

    From a start where the density is not finite (for instance where the model has no solution) nothing is tried.

    Returns `begin` and `advance`. `begin(x0)` is the state of a climb at its start, a dictionary of arrays.
    `advance(*leaves, budget, peaks, precisions, values, count)` takes that state as its leaves (in the order of
    `jax.tree_util.tree_leaves`), goes on with the climb until it has ended or has made `budget` more evaluations of the
    density (a Hessian counts as two for each unknown, about what it costs), and returns the new leaves. `peaks`,
    `precisions` and `values` are `KNOWN_PEAKS` certified peaks, the inverses of their covariances and their log
    densities, of which the first `count` are used. So the time limit can be checked within a climb, and how a climb goes
    does not depend on how it is cut into calls.

    Written to hold little memory (decision 76): the walk's step and the Hessian each appear once in the program (XLA
    copies the code of every place a function is called), and the Hessian is computed `HESSIAN_BATCH` directions at a time."""
    minus = lambda x: -log_target(x)
    solver = optax.lbfgs(memory_size=LBFGS_MEMORY, linesearch=optax.scale_by_zoom_linesearch(max_linesearch_steps=LINE_SEARCH))
    value_and_gradient_at = optax.value_and_grad_from_state(minus)    # from the line search that led here, where there was one
    gradient, hess, values = jax.grad(log_target), hessian(log_target, HESSIAN_BATCH), jax.vmap(log_target)
    fractions = 0.5 ** jnp.arange(STEP_FRACTIONS)
    each_way = jnp.concatenate([0.5 ** jnp.arange(OFF_SADDLE), -(0.5 ** jnp.arange(OFF_SADDLE))])
    whole, real = jnp.zeros((), jnp.int64), jnp.zeros(())
    hessian_work = 2 * d + STEP_FRACTIONS + 2 * OFF_SADDLE + 1      # what a step that takes the Hessian costs, in evaluations

    def begin(x0):
        x0 = jnp.asarray(x0, real.dtype)
        return {"x": x0, "f": real - jnp.inf, "best_x": x0, "best_f": real - jnp.inf, "walk": solver.init(x0), "gains": jnp.zeros(FLAT_STEPS),
                "n_gains": whole, "since_wiped": whole, "wiped": jnp.zeros((), bool), "next": whole + WALKING, "ended": whole, "at": whole - 1,
                "cov": jnp.zeros((d, d)), "work": whole, "hessians": whole,
                # the last check for a needle: the height there, height + room, the work done by then, and the failures in a row
                "check_f": real - jnp.inf, "check_sum": real, "check_work": whole, "check_fails": whole, "checked": jnp.zeros((), bool)}

    def advance(*arguments):
        leaves, (budget, peaks, precisions, peak_values, n_peaks) = arguments[:-5], arguments[-5:]
        state = jax.tree_util.tree_structure(begin(jnp.zeros(d))).unflatten(leaves)
        stop_at = state["work"] + budget

        def walk_step(s):
            value, g = value_and_gradient_at(s["x"], state=s["walk"])
            f_here = -value

            def step(_):
                updates, walk = solver.update(g, s["walk"], s["x"], value=value, grad=g, value_fn=minus)
                return optax.apply_updates(s["x"], updates), walk

            new, walk = jax.lax.cond(jnp.isfinite(f_here), step, lambda _: (s["x"], s["walk"]), None)
            f_new = -optax.tree.get(walk, "value")
            work = s["work"] + 1 + optax.tree.get(walk, "num_linesearch_steps").astype(whole.dtype)
            nowhere = ~jnp.isfinite(f_here)             # only at a start: every later point has a finite density
            lost = ~jnp.isfinite(f_new)
            x, f = jnp.where(lost, s["x"], new), jnp.where(lost, f_here, f_new)
            here_higher = f_here > s["best_f"]
            best_x, best_f = jnp.where(here_higher, s["x"], s["best_x"]), jnp.where(here_higher, f_here, s["best_f"])
            higher = f > best_f
            best_x, best_f = jnp.where(higher, x, best_x), jnp.where(higher, f, best_f)
            gains = jnp.where(lost, s["gains"], jnp.roll(s["gains"], 1).at[0].set(f_new - f_here))
            n_gains = jnp.where(lost, s["n_gains"], jnp.minimum(s["n_gains"] + 1, FLAT_STEPS))
            since_wiped = s["since_wiped"] + 1
            flat = lost | ((n_gains == FLAT_STEPS) & (jnp.sum(gains) < FLAT_GAIN))
            over = flat & s["wiped"] & (since_wiped <= FLAT_STEPS)       # the walk with its memory wiped gained as little
            wipe = flat & ~over
            x, f = jnp.where(flat, best_x, x), jnp.where(flat, best_f, f)
            walk = jax.tree.map(lambda fresh, old: jnp.where(wipe, fresh, old), solver.init(x), walk)
            apart = x - peaks
            fall_predicted = 0.5 * jnp.einsum("ki,kij,kj->k", apart, precisions, apart)
            fall = peak_values - f
            near = (jnp.arange(KNOWN_PEAKS) < n_peaks) & (fall_predicted < NEAR_PEAK) & (fall < NEAR_PEAK) & (fall > -PEAK_TOLERANCE)
            at_known = over & jnp.any(near)
            check = ~flat & jnp.isfinite(f) & (f - s["check_f"] >= NEEDLE_GAIN) & (work - s["check_work"] >= NEEDLE_EVERY * hessian_work)
            return {"x": x, "f": f, "best_x": best_x, "best_f": best_f, "walk": walk, "gains": jnp.where(flat, 0.0, gains),
                    "n_gains": jnp.where(flat, 0, n_gains), "since_wiped": jnp.where(wipe, 0, since_wiped), "wiped": s["wiped"] | wipe,
                    "next": jnp.where(nowhere | at_known, ENDED, jnp.where(over, TESTING, jnp.where(check, CHECKING, WALKING))),
                    "ended": jnp.where(nowhere, NOWHERE, jnp.where(at_known, AT_KNOWN, 0)), "at": jnp.where(at_known, jnp.argmax(near), -1),
                    "cov": s["cov"], "work": work, "hessians": s["hessians"],
                    "check_f": s["check_f"], "check_sum": s["check_sum"], "check_work": s["check_work"], "check_fails": s["check_fails"], "checked": s["checked"]}

        def hessian_step(s):
            x, f = s["x"], s["f"]
            g, H = gradient(x), hess(x)
            A = -0.5 * (H + H.T)
            finite = jnp.all(jnp.isfinite(A)) & jnp.all(jnp.isfinite(g))
            sizes, vectors = jnp.linalg.eigh(jnp.where(finite, A, jnp.eye(d)))
            concave = finite & (sizes[0] > 0)
            scale = jnp.maximum(jnp.abs(sizes), 1e-10 * jnp.max(jnp.abs(sizes)) + 1e-300)
            direction = vectors @ ((vectors.T @ g) / scale)             # the Newton step where the density falls in every direction
            rise = g @ direction
            certified = concave & (rise / 2 < PEAK_TOLERANCE)
            trial = x + jnp.concatenate([fractions[:, None] * direction, each_way[:, None] * (vectors[:, 0] / jnp.sqrt(scale[0]))])
            f_trial = values(jnp.where(finite, trial, x))
            f_trial = jnp.where(jnp.isfinite(f_trial), f_trial, -jnp.inf)
            enough = f_trial[:STEP_FRACTIONS] >= f + 0.25 * fractions * rise
            newton, off = jnp.argmax(enough), jnp.argmax(f_trial)
            newton_step = concave & ~certified & enough[newton]
            step_off = finite & ~concave & (f_trial[off] >= f + FLAT_GAIN)
            to = jnp.where(newton_step, newton, off)
            moved = newton_step | step_off
            edge = finite & ~certified & ~moved & (f_trial[STEP_FRACTIONS - 1] == -jnp.inf)   # not finite even at the shortest trial step
            # Newton steps that stop gaining before the certificate is met (the walk's own rule): a ridge that never comes down
            gains = jnp.where(newton_step, jnp.roll(s["gains"], 1).at[0].set(f_trial[to] - f), s["gains"])
            n_gains = jnp.where(newton_step, jnp.minimum(s["n_gains"] + 1, FLAT_STEPS), s["n_gains"])
            no_gain = newton_step & (n_gains == FLAT_STEPS) & (jnp.sum(gains) < FLAT_GAIN)
            work = s["work"] + hessian_work
            # the check for a needle (the walk asked for it): the same Hessian, read for the room; the walk is left as it was
            down = sizes > 0
            height_and_room = s["f"] - 0.5 * jnp.sum(jnp.where(down, jnp.log(jnp.where(down, sizes, 1.0)), 0.0))
            failed = s["checked"] & (height_and_room - s["check_sum"] < NEEDLE_SHARE * (s["f"] - s["check_f"]))
            fails = jnp.where(failed, s["check_fails"] + 1, 0)
            needle = finite & (fails >= NEEDLE_CHECKS)
            checked = {**s, "next": jnp.where(needle, ENDED, WALKING), "ended": jnp.where(needle, NEEDLE, 0), "work": work, "hessians": s["hessians"] + 1,
                       "check_f": jnp.where(finite, s["f"], s["check_f"]), "check_sum": jnp.where(finite, height_and_room, s["check_sum"]), "check_work": work,
                       "check_fails": jnp.where(finite, fails, s["check_fails"]), "checked": s["checked"] | finite}
            x, f = jnp.where(moved, trial[to], x), jnp.where(moved, f_trial[to], f)
            tested = {"x": x, "f": f, "best_x": x, "best_f": f, "walk": jax.tree.map(lambda fresh, old: jnp.where(step_off, fresh, old), solver.init(x), s["walk"]),
                      "gains": jnp.where(step_off, 0.0, gains), "n_gains": jnp.where(step_off, 0, n_gains),
                      "since_wiped": jnp.where(step_off, 0, s["since_wiped"]), "wiped": s["wiped"] & ~step_off,
                      "next": jnp.where(step_off, WALKING, jnp.where(newton_step & ~no_gain, TESTING, ENDED)),
                      "ended": jnp.where(certified, CERTIFIED, jnp.where(no_gain, NO_GAIN, jnp.where(moved, 0, jnp.where(edge, AT_EDGE, jnp.where(concave, STEP_FAILED, NOT_A_PEAK))))), "at": s["at"],
                      "cov": jnp.where(certified, vectors @ (vectors.T / scale[:, None]), 0.0), "work": work, "hessians": s["hessians"] + 1,
                      "check_f": s["check_f"], "check_sum": s["check_sum"], "check_work": s["check_work"], "check_fails": s["check_fails"], "checked": s["checked"]}
            return jax.tree.map(lambda a, b: jnp.where(s["next"] == CHECKING, a, b), tidy(checked, s), tidy(tested, s))

        def tidy(new, old):   # the same types whichever step was taken
            return jax.tree.map(lambda a, b: jnp.asarray(a, b.dtype), new, old)

        state = jax.lax.while_loop(lambda s: (s["next"] != ENDED) & (s["work"] < stop_at),
                                   lambda s: jax.lax.cond(s["next"] == WALKING, lambda s: tidy(walk_step(s), s), lambda s: tidy(hessian_step(s), s), s), state)
        return tuple(jax.tree_util.tree_leaves(state))

    return begin, advance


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
    n_again: int = 0              # of the certified, climbs whose walk ended at a peak already certified (no Hessian of their own)
    n_unsettled: int = 0          # climbs set aside: many times the work of a typical climb and not ended
    n_edge: int = 0               # climbs that ended, not certified, at an edge of the region where the density is finite
    n_needle: int = 0             # climbs that ended, not certified, up a needle: the density rising as fast as the room for probability shrank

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

    def nearest(self, points: np.ndarray) -> np.ndarray:
        """Which of the peaks that matter each point belongs to, as an index into `matter`: the peak whose normal
        approximation gives the point the highest density (the log density at the peak, less half the squared distance
        from it in its own standard deviations). Rough, where the peaks are far from normal."""
        order = self.matter
        apart = np.asarray(points, dtype=float)[:, None, :] - self.points[order][None]
        distance = np.einsum("nki,kij,nkj->nk", apart, np.linalg.inv(self.covs[order]), apart)
        return np.argmax(self.values[order][None] - 0.5 * distance, axis=1)

    @property
    def detection_limit(self) -> float | None:
        """The share of starting draws from which a peak is reached that leaves it the chance `miss_probability` of being
        missed by every climb made: p with (1 - p)^climbs = miss_probability. A peak reached from a smaller share is missed
        more often than that."""
        return float(1.0 - self.miss_probability ** (1.0 / self.n_starts)) if self.n_starts else None

    def summary(self) -> dict:
        return {"starts": self.n_starts, "finite": self.n_finite, "certified": self.n_certified, "found_again": self.n_again,
                "unsettled": self.n_unsettled, "at_edge": self.n_edge, "up_a_needle": self.n_needle, "peaks": self.n_peaks,
                "peak_log_densities": self.values.tolist(), "peak_shares": self.shares.tolist(), "detection_limit": self.detection_limit,
                "seconds": self.seconds, "stopped": self.stopped, "skipped": self.skipped}


def _search_statement(search: "_Search | None", starts: str, proper: bool) -> str:
    """What the peak search can and cannot vouch for, in a sentence."""
    if search is None:
        return f"no peak search (starts='{starts}'): peaks the chains did not reach could have been missed"
    if search.skipped:
        return f"no peak search ({search.skipped}): peaks the chains did not reach could have been missed"
    if not search.n_starts:
        return "no climb of the peak search ended in the time it had: peaks the chains did not reach could have been missed"
    draws = "prior draws" if proper else "standard normal draws"
    found = (f"{search.n_peaks} peak{'s' if search.n_peaks != 1 else ''} found" if search.n_certified
             else "no climb ended at a certified peak")
    minor = search.n_peaks - len(search.matter)
    if minor:
        found += f", {minor} of them with less than 1 in {1.0 / search.minor_peak:,.0f} of the probability by the normal approximation at each peak"
    if search.n_unsettled:
        found += f"; {search.n_unsettled} climb{'s' if search.n_unsettled != 1 else ''} set aside after {UNSETTLED:g} times a typical climb's work without ending"
    if search.n_edge:
        found += (f"; {search.n_edge} climb{'s' if search.n_edge != 1 else ''} ended at an edge of the region where the density is finite "
                  "(for instance where the model stops having a solution), not at a peak")
    if search.n_needle:
        found += (f"; {search.n_needle} climb{'s' if search.n_needle != 1 else ''} ended up a needle, not at a peak: the density went on rising, but the room "
                  "around the point shrank as fast, so no probability is held there (as where a scale can go to zero: a prior that keeps it away from zero would give a peak)")
    return (f"searched {search.n_starts:,} starts ({found}): a peak reached from fewer than 1 in "
            f"{1.0 / search.detection_limit:,.0f} {draws} could have been missed (one reached from that share is missed with probability {search.miss_probability:g})")


def climbs_needed(miss_probability: float, smallest_peak: float) -> int:
    """The climbs, each from its own starting draw, after which a peak reached from the share `smallest_peak` of starting draws
    has been missed by all of them with probability at most `miss_probability`: the smallest N with
    (1 - smallest_peak)^N <= miss_probability. 69 for an even chance of missing a peak reached from 1 in 100 draws, 299 for
    a 1 in 20 chance."""
    return int(np.ceil(np.log(miss_probability) / np.log1p(-smallest_peak)))


@dataclass(frozen=True)
class _Tests:
    """How strict the convergence tests are (the settings `rhat`, `tail_ess` and `round_trips` of `mcmc`), and how closely
    the chains must agree over a warm-up window for warm-up to end (`warmup_rhat`)."""
    rhat: float = RHAT_LIMIT
    tail_ess: int = TAIL_ESS
    round_trips: int = ROUND_TRIPS_PER_REPLICA
    warmup_rhat: float = WARMUP_RHAT_LIMIT
    peak_arrivals: int = PEAK_ARRIVALS   # the fewest for any peak; not a setting of `mcmc`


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
    """Climbs to peaks (`_climb`) through the runner, and groups the certified ones."""

    def __init__(self, problem, log_target, logp_batch, runner, valley: float = VALLEY, minor_peak: float = MINOR_PEAK):
        self.problem, self.log_target, self.logp_batch, self.runner = problem, log_target, logp_batch, runner
        self.valley, self.minor_peak = valley, minor_peak
        self.d, self.proper = problem.size, getattr(problem, "proper", True)
        self._draw = jax.jit(jax.vmap(problem.draw_prior)) if self.proper else None
        self._seconds = None      # the last calls' time per evaluation
        self._typical = []        # the work of each climb that a Hessian ended
        self._begin, self._advance = _climb(log_target, self.d)
        self._begin = jax.jit(self._begin)
        self._at = jax.tree_util.tree_structure(self._begin(jnp.zeros(self.d))).unflatten(range(len(jax.tree_util.tree_leaves(self._begin(jnp.zeros(self.d))))))

    def _state(self, x0) -> list:
        return [np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(self._begin(jnp.asarray(x0)))]

    def _known(self, peaks: "_Peaks | None") -> tuple[list, list]:
        """The highest certified peaks found so far: as `_climb`'s program takes them, and each one's point, log density and
        covariance."""
        points, precisions, values = np.zeros((KNOWN_PEAKS, self.d)), np.zeros((KNOWN_PEAKS, self.d, self.d)), np.zeros(KNOWN_PEAKS)
        known = [] if peaks is None else sorted((g for g in range(len(peaks.points)) if peaks.covs[g] is not None), key=lambda g: -peaks.values[g])[:KNOWN_PEAKS]
        for k, g in enumerate(known):
            points[k], precisions[k], values[k] = peaks.points[g], np.linalg.inv(peaks.covs[g]), peaks.values[g]
        return [points, precisions, values, np.int64(len(known))], [(peaks.points[g], peaks.values[g], peaks.covs[g]) for g in known]

    def _climb(self, points: np.ndarray, deadline: float, peaks: "_Peaks | None" = None):
        """Climbs from `points`: as many at a time as there are processes, each in compiled calls of about CALL_SECONDS by
        the last calls' time per evaluation (one walk step each while that is not known), with `deadline` (wall-clock
        time) checked between calls. A climb whose walk ends at one of `peaks` (certified peaks found before) ends there.
        A climb that has taken `UNSETTLED` times the work of the typical climb that a Hessian ended is set aside, so that
        one that never settles cannot take all the time; it counts as made, with the highest point it reached, not
        certified. Climbs not ended at the deadline are dropped. Returns how many climbs were made, their end points, log
        densities, certificates and covariances, and how many of them ended at a known peak, how many were set aside,
        how many ended at an edge of the region where the density is finite, and how many ended up a needle."""
        points = np.asarray(points, dtype=float).reshape(-1, self.d)
        known, known_peaks = self._known(peaks)
        self.runner.ensure("climb", self._advance, *self._state(np.zeros(self.d)), np.int64(1), *known)
        at, waiting, going, made, again, unsettled, edge, needle = self._at, list(range(len(points))), {}, {}, 0, 0, 0, 0
        while waiting or going:
            while waiting and len(going) < len(self.runner):
                i = waiting.pop(0)
                going[i] = self._state(points[i])
            budget = np.int64(1 if self._seconds is None else min(max(CALL_SECONDS / self._seconds, 1), MOST_WORK))
            order, tic = list(going), time.monotonic()
            outs = self.runner.map("climb", [[*going[i], budget, *known] for i in order], deadline)
            reached = [(i, o) for i, o in zip(order, outs) if o is not None]
            work = sum(int(o[at["work"]]) - int(going[i][at["work"]]) for i, o in reached)
            if work:
                self._seconds = (time.monotonic() - tic) * min(len(self.runner), len(reached)) / work
            for i, o in reached:
                going[i], ended = o, int(o[at["ended"]])
                if int(o[at["next"]]) == ENDED:
                    if ended == AT_KNOWN:
                        made[i], again = (*known_peaks[int(o[at["at"]])], True), again + 1
                    else:
                        made[i] = (points[i], -np.inf, None, False) if ended == NOWHERE else (o[at["best_x"]], float(o[at["best_f"]]), o[at["cov"]], ended == CERTIFIED)
                        edge, needle = edge + (ended == AT_EDGE), needle + (ended == NEEDLE)
                        if int(o[at["hessians"]]):
                            self._typical.append(int(o[at["work"]]))
                    del going[i]
            if self._typical:
                for i in [i for i in going if int(going[i][at["work"]]) > UNSETTLED * np.median(self._typical)]:
                    made[i], unsettled = (going[i][at["best_x"]], float(going[i][at["best_f"]]), None, False), unsettled + 1
                    del going[i]
            if time.time() > deadline:
                break
        done = sorted(made)
        cov = lambda c: np.zeros((self.d, self.d)) if c is None else np.asarray(c)
        return (len(done), np.array([made[i][0] for i in done], dtype=float).reshape(-1, self.d), np.array([made[i][1] for i in done], dtype=float),
                np.array([made[i][3] for i in done], dtype=bool), np.array([cov(made[i][2]) for i in done], dtype=float).reshape(-1, self.d, self.d), again, unsettled, edge, needle)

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
        _, x, value, certified, cov, _, _, _, _ = self._climb(points, deadline)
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
        self.n_again, self.n_unsettled, self.n_edge, self.n_needle = 0, 0, 0, 0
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
            made, x, value, certified, cov, again, unsettled, edge, needle = c._climb(starts, deadline, self.peaks)   # the peaks certified in earlier rounds
            self.n_starts, self.n_finite, self.n_certified = self.n_starts + made, self.n_finite + int(np.isfinite(value).sum()), self.n_certified + int(certified.sum())
            self.n_again, self.n_unsettled, self.n_edge, self.n_needle = self.n_again + again, self.n_unsettled + unsettled, self.n_edge + edge, self.n_needle + needle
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
                       np.asarray(self.peaks.covs).reshape(-1, d, d)[order], self.seconds, self.stopped, self.skipped, self.miss_probability, self.climber.minor_peak,
                       self.n_again, self.n_unsettled, self.n_edge, self.n_needle)


def _starts_at_peaks(search: _Search, key, n: int, logp_batch):
    """n starting points drawn from the normal approximations at the peaks that matter (round robin over them, the largest
    share of the probability first), each a draw at which the density is finite (the peak itself if 10 draws give none);
    the shape to start with, the covariance at the peak with the largest share; and those peaks' centres and the covariances
    of their normal approximations, from which a fitted reference is made."""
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
    return jnp.asarray(starts), search.covs[order[0]], (search.points[order], search.covs[order])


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
                 tests: "_Tests | None" = None, arrivals: np.ndarray | None = None, shares: np.ndarray | None = None) -> dict:
    """The convergence tests on the kept draws (chains, draws, unknowns): which are met, and the numbers behind them. With
    `counted` (chains, draws), the tests are on the counted draws alone, and the result says how many those are. `tests`:
    how strict they are (the defaults if not given). `arrivals`: with a ladder across peaks, how many states have come from
    the reference into each peak that matters (None where that is not counted); `shares`: each of those peaks' share of the
    posterior rung's draws, which sets how many arrivals it needs (`_arrivals_wanted`; the fewest for any peak if not given)."""
    tests = tests or _Tests()
    R, n, d = draws.shape
    names = names or tuple(f"z[{i}]" for i in range(d))
    none = {"converged": False, "max_rhat": float("inf"), "min_ess": 0.0, "min_tail_ess": 0.0, "max_spread_error": float("inf")}
    if n < 4:
        return none | {"findings": [f"only {n} draws per chain"]} | ({} if counted is None else {"counted": int(np.sum(counted))})
    if counted is not None and np.sum(counted) < 4:
        return none | {"findings": [f"only {int(np.sum(counted))} of the {R * n} draws are counted"], "counted": int(np.sum(counted))}
    rhat, ess, tail = (split_rhat(draws), bulk_ess(draws), tail_ess(draws)) if counted is None else counted_diagnostics(draws, counted)
    rhat, ess, tail = np.where(np.isnan(rhat), np.inf, rhat), np.nan_to_num(ess, nan=0.0), np.nan_to_num(tail, nan=0.0)
    spread = spread_error(draws, counted)
    need = (1.0 / precision) ** 2
    unmet = []
    if np.max(rhat) >= tests.rhat:
        unmet.append(f"R-hat {np.max(rhat):.3f} for {names[int(np.argmax(rhat))]} (want below {tests.rhat:g}; "
                     f"{int(np.sum(rhat >= tests.rhat))} of {d} unknowns above)")
    if np.min(ess) < need:
        unmet.append(f"bulk effective sample size {np.min(ess):.0f} for {names[int(np.argmin(ess))]} (want at least {need:.0f})")
    if np.min(tail) < tests.tail_ess:
        unmet.append(f"tail effective sample size {np.min(tail):.0f} for {names[int(np.argmin(tail))]} (want at least {tests.tail_ess:g})")
    if np.max(spread) > precision:
        unmet.append(f"the standard deviation of {names[int(np.argmax(spread))]} has a standard error of {np.max(spread):.1%} of itself (want at most "
                     f"{precision:.1%}; {int(np.sum(spread > precision))} of {d} unknowns above)")
    if n_rungs > 1 and trips < tests.round_trips * R:
        unmet.append(f"{trips} round trips between the reference and the posterior (want at least {tests.round_trips * R})")
    wanted = None if arrivals is None else _arrivals_wanted(shares, len(arrivals), precision, tests.peak_arrivals)
    if arrivals is not None and np.any(arrivals < wanted):
        short = int(np.argmin(arrivals / wanted))
        share = "" if shares is None else f", which has {shares[short]:.3g} of the draws"
        unmet.append(f"{int(arrivals[short])} arrivals from the reference in peak {short + 1} of the {len(arrivals)} that matter{share} (want at least "
                     f"{int(wanted[short])}; every peak: {', '.join(f'{int(a)} of {int(w)}' for a, w in zip(arrivals, wanted))}): until then the "
                     "weights between the peaks are not known to the precision asked")
    return ({"converged": not unmet, "findings": unmet, "max_rhat": float(np.max(rhat)), "min_ess": float(np.min(ess)), "min_tail_ess": float(np.min(tail)),
             "max_spread_error": float(np.max(spread))}
            | ({} if counted is None else {"counted": int(np.sum(counted))}) | ({} if wanted is None else {"peak_arrivals_wanted": wanted.tolist()}))


def _arrivals_wanted(shares: np.ndarray | None, n_peaks: int, precision: float, fewest: int = PEAK_ARRIVALS) -> np.ndarray:
    """How many arrivals from the reference each peak must have had for its weight to be known to the precision asked: with
    the share p of the draws, 2 p (1 - p) / precision^2, and never less than `fewest`. The reason: a weight learned from N
    arrivals is off by about sqrt(2 / N) of itself (the count of arrivals varies as its square root, and how long each
    arriving state then stays varies about as much again), a change of dp in a peak's weight moves a mean by at most
    dp / sqrt(p (1 - p)) posterior standard deviations (the peaks being what spreads the posterior), and the mean is to be
    right to `precision` of them."""
    if shares is None:
        return np.full(n_peaks, fewest, dtype=int)
    shares = np.asarray(shares, dtype=float)
    return np.maximum(fewest, np.ceil(2.0 * shares * (1.0 - shares) / precision**2)).astype(int)


def _steps_too_big(inside: int, trajectories: int) -> bool:
    """Whether so many of `trajectories` broke down where the density is finite (`inside` of them) that the step is too big
    for part of the posterior."""
    return inside >= BROKEN_COUNT and inside > BROKEN_SHARE * trajectories


def _cut_off_note(cut_off: int, trajectories: int) -> str | None:
    """What a run says of the trajectories on the posterior that were stopped at the longest length allowed before they turned
    back; None if none was. Their draws stand: the cost is work (1,023 gradients each) and draws that are closer to the
    last than they could be."""
    if not cut_off:
        return None
    return (f"{cut_off:,} of {trajectories:,} trajectories were stopped at the longest length allowed, {2 ** MAX_DOUBLINGS - 1:,} gradients, before they "
            f"turned back ({cut_off / trajectories:.1%}): their draws stand, but each cost that much and moved less far than it could have, as when the "
            "steps are far too small for the posterior")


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

    def verdict(self, draws, trips, n_rungs, names, arrivals=None, shares=None) -> dict:
        return _convergence(draws, trips, n_rungs, self.precision, names, None if self.counted is None else self.counted(draws), self.tests, arrivals, shares)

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

    def verdict(self, draws, trips, n_rungs, names, arrivals=None, shares=None) -> dict:
        return _convergence(draws[:, :self.n_draws], trips, n_rungs, self.precision, names, arrivals=arrivals, shares=shares)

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
    to at most `limit` per chain (the setting `max_kept`; None for no limit); and totals over every scan for the swap acceptance and the divergences.
    With `peaks` (a search that found two or more peaks that matter, and a ladder): how many states have arrived from the
    reference in each of those peaks, and how many of the posterior rung's draws were in each, over every scan."""

    def __init__(self, ladder: bool, divergences: bool, limit: int | None = MAX_KEPT, peaks: "_Search | None" = None):
        self.ladder, self.count_divergences, self.limit = ladder, divergences, limit
        self.peaks = peaks if ladder else None
        self.arrivals = None if self.peaks is None else np.zeros(len(self.peaks.matter), dtype=int)
        self.visits = None if self.peaks is None else np.zeros(len(self.peaks.matter), dtype=int)   # the posterior rung's draws in each peak
        self.top, self.ell, self.index = [], [], []
        self.stride, self.scans, self.accept_sum, self.divergences, self.outside = 1, 0, 0.0, 0, 0   # outside: the divergences that are BROKE_OUTSIDE
        self.cut_off = 0   # trajectories that are CUT_OFF

    def add(self, outs):
        for o in outs:
            top = np.asarray(o["top"])
            index = self.scans + np.arange(top.shape[0])
            keep = index % self.stride == 0
            self.top.append(top[keep])
            self.index.append(index[keep])
            if self.arrivals is not None:
                where = self.peaks.nearest(top.reshape(-1, top.shape[-1])).reshape(top.shape[:2])
                self.visits += np.bincount(where.reshape(-1), minlength=len(self.visits))
                self.arrivals += np.bincount(where[np.asarray(o["arrived"])], minlength=len(self.arrivals))
            if self.ladder:
                self.ell.append(np.asarray(o["ell"])[keep])
                self.accept_sum = self.accept_sum + np.asarray(o["accept_prob"]).sum(axis=0)    # (replicas, rungs - 1)
            if self.count_divergences:
                ended = np.asarray(o["divergent"])[:, :, -1].astype(int)
                self.divergences, self.outside = self.divergences + int(np.sum((ended == BROKE_INSIDE) | (ended == BROKE_OUTSIDE))), self.outside + int(np.sum(ended == BROKE_OUTSIDE))
                self.cut_off += int(np.sum(ended == CUT_OFF))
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

    def shares(self) -> np.ndarray | None:
        """Each peak's share of the posterior rung's draws so far (None where arrivals are not counted)."""
        return None if self.visits is None else self.visits / max(int(self.visits.sum()), 1)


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
                 warmup_rhat: float = WARMUP_RHAT_LIMIT, ladder_after: int = ESCALATE_AFTER, max_kept: int | None = MAX_KEPT,
                 raised_acceptance: float | None = None, peaks: "_Search | None" = None):
        """`raised_acceptance`: the acceptance the steps are tuned to again if too many trajectories break down during sampling
        (`_steps_too_big`); None for never. `peaks`: the search whose peaks that matter (two or more) a ladder is across, for
        the count of arrivals in each (`_Record`); None where there are fewer."""
        self.peaks = peaks
        self.size, self.step, self.reference, self.ell_fn, self.log_target = size, step, reference, ell_fn, log_target
        self.accept, self.raised_accept = target_acceptance, raised_acceptance
        self.da_init = dual_averaging_adaptation(target_acceptance)[0]   # the starting state does not depend on the acceptance aimed at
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
        (`HELD`, `BROKE_INSIDE`, `BROKE_OUTSIDE` or `CUT_OFF`), and the number of gradient and density evaluations. `inv_mass` is a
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
            state, info = blackjax.nuts.build_kernel()(key, state, log_density, step_size, inv_mass, MAX_DOUBLINGS)
            ends = jnp.stack([info.trajectory_leftmost_state.logdensity, info.trajectory_rightmost_state.logdensity])   # a trajectory that breaks ends at the point where it broke
        else:
            k_length, key = jax.random.split(key)
            length = jax.random.randint(k_length, (), 1, self.hmc_max_steps + 1)
            state, info = blackjax.hmc.build_kernel()(key, state, log_density, step_size, inv_mass, length)
            ends = info.proposal.logdensity
        rate = jnp.where(jnp.isnan(info.acceptance_rate), 0.0, info.acceptance_rate)
        cut_off = (info.num_integration_steps >= 2 ** MAX_DOUBLINGS - 1) if self.step == "nuts" else False   # every doubling made, and the last did not end it
        ended = jnp.where(info.is_divergent, jnp.where(jnp.all(jnp.isfinite(ends)), BROKE_INSIDE, BROKE_OUTSIDE), jnp.where(cut_off, CUT_OFF, HELD))
        return state.position, rate, ended, info.num_integration_steps + 1, jnp.array(0)

    # one chunk of scans, all replicas and rungs ------------------------------------------------------------------------
    def _chunk_fn(self, n_rungs: int, length: int):
        """A compiled call running `length` scans. Its switches `adapt` (tune step sizes by dual averaging) and `accumulate`
        (sum the draws for new mass matrices) are run-time arguments, so one program serves warm-up and sampling; the work
        of a switch that is off is skipped, not done and discarded. `accept`, the acceptance the tuning aims at, is a
        run-time argument too, so raising it compiles nothing."""
        cache_key = (n_rungs, length)
        if cache_key in self._chunk_fns:
            return self._chunk_fns[cache_key]
        moved = slice(1, n_rungs) if n_rungs > 1 else slice(0, 1)  # rung 0 of a ladder draws exactly from the reference
        single = n_rungs == 1
        move = jax.vmap(jax.vmap(lambda k, z, b, e, m: self._move(k, z, b, e, m, single)))
        ell_all = None if single else jax.vmap(jax.vmap(self.ell_fn))
        draw_ref = None if single else jax.vmap(self.reference.draw)
        dense = self.dense

        def scan_one(carry, inputs, adapt, accumulate, accept):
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
                da_new = jax.vmap(jax.vmap(dual_averaging_adaptation(accept)[1]))(jax.tree.map(lambda a: a[:, moved], da), rate)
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
                out["arrived"] = last_end[rows, top] == BOTTOM   # at the posterior rung, having been at the reference since it was last there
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
        def chunk(carry, key, start, count, adapt, accumulate, accept):
            """Scans number `start` to `start + count - 1` (`count` at most `length`); the outputs of the remaining places
            are zeros. Scan s draws from fold_in(key, s), so how the scans are split into calls does not change the draws."""
            one = lambda c, s: scan_one(c, (jax.random.fold_in(key, s), s % 2), adapt, accumulate, accept)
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
        state = {"key": key, "scan": 0, "accept": self.accept}   # accept: the acceptance the steps are being tuned to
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
            carry, outs, out_of_time = self._run_chunks(carry, next_key(), state["scan"], n_scans, adapt, accumulate, rule.wall_deadline(), state["accept"])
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
                record = _Record(len(betas) > 1, self.step != "random_walk", peaks=self.peaks)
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
        record = _Record(len(betas) > 1, self.step != "random_walk", None if isinstance(rule, _FixedLength) else self.max_kept, self.peaks)
        n_scans, smaller = rule.first_block(), None
        while True:
            carry, new, out_of_time = run_scans(carry, n_scans, False, False)
            record.add(new)
            track = carry[5:8]
            inside = record.divergences - record.outside
            if self.raised_accept is not None and smaller is None and not out_of_time and _steps_too_big(inside, record.scans * R):
                # The step is too big for part of the posterior, so chains that pass every test may still have stayed out of
                # it: back to warm-up for smaller steps, and the draws so far are dropped (decision 120).
                before = cost["gradients"]
                state["accept"] = self.raised_accept
                old_step = float(np.mean(np.asarray(carry[1])[:, -1]))
                carry, outs, out_of_time = run_scans(carry_for(carry[0], carry[1], carry[2], betas, track), RETUNE_WINDOW, True, False)
                z, _, inv_mass, da, _, labels, last_end, trips, _ = carry
                step_size, track = jnp.exp(da.log_step_size_avg), (labels, last_end, trips)
                smaller = {"after_draws": record.scans, "broke": inside, "of": record.scans * R, "acceptance": self.raised_accept,
                           "step_before": old_step, "step_after": float(np.mean(np.asarray(step_size)[:, -1]))}
                history.append({"window": "smaller steps", "planned": RETUNE_WINDOW, "scans": sum(np.asarray(o["top"]).shape[0] for o in outs),
                                "rungs": len(betas), "gradients": cost["gradients"] - before})
                log.info("sampling: %d of %d trajectories broke down where the density is finite, so the steps are tuned again to an acceptance of %g "
                         "(mean step %.3g, was %.3g) and the %d draws per chain so far are dropped", inside, record.scans * R, self.raised_accept,
                         smaller["step_after"], old_step, record.scans)
                cost["seconds"], began = cost["seconds"] + time.monotonic() - began, time.monotonic()
                if out_of_time:   # no draws with the smaller steps: what there is are the retuning's own
                    record = _Record(len(betas) > 1, self.step != "random_walk", peaks=self.peaks)
                    record.add(outs)
                    return self._result(record, betas, step_size, cost, history, track, rule, "warm-up", keep_ladder=False, smaller=smaller)
                carry = carry_for(z, step_size, inv_mass, betas, track)
                record = _Record(len(betas) > 1, self.step != "random_walk", None if isinstance(rule, _FixedLength) else self.max_kept, self.peaks)
                n_scans = rule.first_block()
                continue
            verdict = rule.verdict(record.draws(), int(np.sum(np.asarray(track[2]))), len(betas), self.names, record.arrivals, record.shares())
            log.info("sampling: %d draws per chain%s, largest R-hat %.3f, smallest effective sample size %.0f, largest standard error of a standard "
                     "deviation %.1f%% of it, %.0f s of sampling so far%s",
                     record.scans, f" ({verdict['counted']} draws counted, which the tests are on)" if "counted" in verdict else "",
                     verdict["max_rhat"], verdict["min_ess"], 100.0 * verdict["max_spread_error"], time.monotonic() - began, "; converged" if verdict["converged"] else "")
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
        return self._result(record, betas, step_size, cost, history, track, rule, "sampling", verdict=verdict, smaller=smaller)

    def _run_chunks(self, carry, key, first_scan, n_scans, adapt, accumulate, deadline, accept: float | None = None):
        """`n_scans` scans from scan number `first_scan`, in compiled calls, with the replicas split equally over the processes
        (one process: all of them here), stopping between calls once `deadline` (wall-clock time) has passed. The chunk program
        is compiled once, here, for one process's share of the replicas. Calls are sized by `_call_sizes` from the time a scan
        took in the last call, so that the time limit is checked about every CALL_SECONDS, or after every scan when one scan
        takes longer. `accept`: the acceptance the steps are tuned to when `adapt` (default: the sampler's own). Returns the
        carry, each call's outputs, and whether time ran out."""
        accept = np.float64(self.accept if accept is None else accept)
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
                out_keys = sorted(jax.eval_shape(chunk, parts[0], jax.random.key(0), 0, 1, True, True, accept)[1])

                def flat(*args, chunk=chunk, treedef=treedef, out_keys=out_keys):
                    new, out = chunk(jax.tree.unflatten(treedef, args[:-6]), jax.random.wrap_key_data(args[-6]), *args[-5:])
                    return tuple(jax.tree.leaves(new)) + tuple(out[k] for k in out_keys)

                raw = np.asarray(jax.random.key_data(jax.random.key(0)))
                self.runner.ensure(name, flat, *leaves, raw, np.int64(0), np.int64(1), np.bool_(True), np.bool_(True), accept)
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
            steps = [[[keys[k], np.int64(s), np.int64(n), np.bool_(adapt), np.bool_(accumulate), accept] for s, n in zip(starts, sizes)]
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

    def _result(self, record, betas, step_size, cost, history, track, rule, phase, verdict=None, keep_ladder=True, smaller=None) -> Posterior:
        draws = record.draws()
        n_rungs = len(betas)
        trips = int(np.sum(np.asarray(track[2]))) if track is not None else 0
        if isinstance(rule, _FixedLength):
            draws = draws[:, :rule.n_draws]
        R, n, d = draws.shape
        if verdict is None:
            verdict = rule.verdict(draws, trips, n_rungs, self.names, record.arrivals, record.shares())
        ladder, swap_acceptance, barrier = None, (), None
        if n_rungs > 1:
            accept = record.swap_acceptance()
            swap_acceptance = tuple(float(a) for a in accept)
            barrier = float(np.sum(1.0 - accept))
            if keep_ladder:
                ladder = Ladder(np.asarray(betas), record.ratios()[:, :n], self.reference.name)
        note = _divergence_note(record.divergences, record.outside, record.scans * R)
        cut_note = _cut_off_note(record.cut_off, record.scans * R)
        status = rule.status(verdict, phase, record.scans) + (f"; {note}" if note else "") + (f"; {cut_note}" if cut_note else "")
        if smaller is not None:
            status += (f"; the steps were made smaller (tuned to an acceptance of {smaller['acceptance']:g}) after {smaller['broke']:,} of the first "
                       f"{smaller['of']:,} trajectories broke down where the density is finite, and those draws are not used")
        stopped_by = ("converged" if verdict["converged"] else "fixed length" if isinstance(rule, _FixedLength)
                      else "time limit" if rule.out_of_time() else "separate peaks seen")
        return Posterior(draws.reshape(-1, d), np.full(R * n, 1.0 / (R * n)), None,
                         f"mcmc ({self.step}, {n_rungs} rung{'s' if n_rungs > 1 else ''})",
                         {"chains": draws, "replicas": R, "step": self.step, "rungs": n_rungs, "betas": tuple(float(b) for b in betas),
                          "reference": self.reference.name if self.reference is not None else None, "swap_acceptance": swap_acceptance,
                          "round_trips": trips if n_rungs > 1 else None, "peak_arrivals": None if record.arrivals is None else record.arrivals.tolist(),
                          "barrier": barrier, "divergences": record.divergences,
                          "divergences_outside": record.outside, "divergence_note": note, "smaller_steps": smaller,
                          "trajectories_cut_off": record.cut_off, "cut_off_note": cut_note,
                          "acceptance_target": self.accept if smaller is None else smaller["acceptance"],
                          "gradient_evaluations": cost["gradients"], "density_evaluations": cost["densities"],
                          "step_sizes": np.asarray(step_size), "mass_matrix": "full" if self.dense else "diagonal",
                          "warmup": tuple(history), "ladder": ladder, "draws_per_chain": record.scans, "draws_kept_per_chain": n,
                          "thinned_by": record.stride, "phase": phase,
                          "stopped_by": stopped_by, "status": status, "timings": {"warm-up": cost.get("seconds", 0.0),
                                                                                  "sampling": cost.get("sampling_seconds", 0.0)}, **verdict})
