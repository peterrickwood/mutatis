# Parked questions

Questions raised in discussion and set aside, to come back to. When one is settled, record the outcome in
[decisions.md](decisions.md) or [PLAN.md](../../PLAN.md) and remove it here.

The list was gone through one item at a time from 2026-12-17 to 2026-12-20. Closed, with the decision that records
each: item 1, how the forward-looking solve reports failure (118); item 3, computing power (122 and 123); item 4, the
review of the optimisation methods (124, its two tidy-ups in 134); item 6, the review of 2026-11-30 (129); items 7 and
8, the two models' differences from their papers (127 and 128); item 9, bias at the edge of the solvable region (130);
item 10, the peak method (131). What was accepted as a limit of the sampler and of the peak search, to reopen if it is
met in use, is in decisions 121, 132 and 134. The items below keep their numbers, which PLAN.md and decisions.md refer
to; each holds only what is still open.

2. **The default sampler: what is still open.**
   - **Between two peaks of unequal width a ladder can stop too early, with the wrong weights (measured 2026-12-20; a
     decision is needed).** The test: two_peaks_d5 (weights 0.3 wide and 0.7 narrow; the narrow peak reached from 1
     prior draw in 8,800), the default with the search asked for a peak that rare (40,524 climbs, 30 s), which finds
     both peaks, after which the chains are run again with a ladder (11 rungs). Seed 0: converged after 1,012 draws a
     chain, 65 s in all, weights 0.14 and 0.86, a mean 0.34 standard deviations off, spreads 0.76 of the truth:
     confidently wrong. Seed 1: converged after 996,768 draws a chain, 450 s, weights 0.303 and 0.697, everything within
     the limits. In November it was the same: one seed stopped as converged at 0.25 and 0.75, the other ran long. What
     the two logs show: in seed 0 the effective sample size grew in step with the draws (170, 353, 501, 837, 1,302,
     2,184) and the tests passed; in seed 1 it fell as draws were added (206, 141, 92), a slow movement having shown
     itself, and the run went on until it was right. Round trips were as frequent in both (about 1 for every 7 to 9
     draws). So the run that was right needed about a thousand times as many draws as the one that stopped, and the
     convergence tests cannot see a slow movement that did not happen to show in the draws they had (likely the known
     weakness of tempering between peaks of unequal width: Woodard, Schmidler and Huber 2009). Not tried: requiring the
     tests to pass in consecutive blocks; a test on the share of draws in each peak; comparing the chains' shares with
     the shares the search's normal approximations give (0.3 and 0.7 exactly here), and not calling a run converged
     where they disagree.
   - **Two benchmark results that are confidently wrong with no known cause.** The small stochastic volatility model,
     both seeds: one spread 18% too wide, as in November (21 to 25% then), where the reference spread may itself be off;
     no broken trajectory. Student t in 10 dimensions, one seed of two: one spread 17% too wide against a limit of 10%
     (the other seed 8%); no broken trajectory; possibly noise in a heavy-tailed target's spread, not checked. (The
     third, the Brownian motion with unknown scales, was the reference's error: decision 135.)

5. **The peak search: what is still open.**
   - **A density with no peak: the first climbs can take the whole time limit (measured 2026-12-20; a decision is
     needed).** On the benchmark's hidden-level model with sampled shocks the density has no highest point: the shocks
     can put the level through every observation, and the density then rises without limit as the measurement noise
     shrinks (a spike of no width, which holds almost no probability, so the sampler is right to ignore it). Climbs
     there never settle: 3,600 to 28,000 steps and up to 2,400 Hessians each before no step gains, and the guard does
     not catch them, because it compares a climb with climbs already finished and all are alike. On the toy as it is
     this costs 37 s for 69 climbs. The measurement: the same toy made slow to evaluate (9 ms a gradient, by work that
     changes nothing), a limit of 180 s. Default, 4 processes: the first climbs took all 180 s, 1 of them ended, not at
     a peak; the run returned after 252 s with 1 draw a chain, not converged, and said that the search stopped at the
     time limit. One process (where the first climb has no guard at all, decision 125): the same, no climb ended. Chains
     started from prior draws, no search: 51 draws a chain in the same time, also not converged (the model is too slow
     for 180 s either way). So the run does not hang and says what happened, but the search can leave the chains no
     time. The first climbs have the run's whole time limit as their deadline. Not tried: a share of the time for the
     first climbs, after which the chains start without a peak and the search goes on as it does after a first answer.

Also deferred, recorded in PLAN.md: the larger benchmark suites, and the written reports.
