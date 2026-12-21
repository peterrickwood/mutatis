# Parked questions

Questions raised in discussion and set aside, to come back to. When one is settled, record the outcome in
[decisions.md](decisions.md) or [PLAN.md](../../PLAN.md) and remove it here.

The list was gone through one item at a time from 2026-12-17 to 2026-12-20. Closed, with the decision that records each:
item 1, how the forward-looking solve reports failure (118); item 3, computing power (122 and 123); item 4, the review
of the optimisation methods (124, its two tidy-ups in 134); item 6, the review of 2026-11-30 (129); items 7 and 8, the
two models' differences from their papers (127 and 128); item 9, bias at the edge of the solvable region (130); item 10,
the peak method (131). What was accepted as a limit of the sampler and of the peak search, to reopen if it is met in
use, is in decisions 121, 132 and 134. The ladder between peaks of unequal width, open until 2026-12-21, is closed by
decisions 136 to 139 (not tried: peaks close enough to overlap). The items below keep their numbers, which PLAN.md and
decisions.md refer to; each holds only what is still open.

2. **The default sampler: what is still open.**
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
     time. The first climbs have the run's whole time limit as their deadline. A rule to recognise such a climb was
     designed and set aside (2026-12-21): end a climb when one of its unknowns is further outside the range of 1,000
     prior draws than 5 times their spread, in the sampler's coordinates, with the density still rising. On the toy it
     would end the climbs after about 830 to 2,550 steps (SciPy's L-BFGS standing in for the walk), where a margin of 10
     takes up to 28,000 and one of 20 is never reached. But it is not safe: in stored runs of the larger DSGE and its
     housing expansion the posterior's median is 4.5 to 5.7 such spreads outside the prior draws' range for some
     unknowns, and single draws up to 8.7 (in the housing expansion the worst are the four `slope_pi_w`, with priors
     centred near 45 and posteriors near 0.1), so the rule would end climbs towards real peaks. No sign has been found
     that tells a climb with no peak ahead from a slow climb to a far one while it is still going. Not tried: a share of
     the time for the first climbs, after which the chains start without a peak and the search goes on as it does after
     a first answer (it needs no judgement about the model); stopping the search when no climb of a round ends at a
     peak; and, once there are draws, saying how far above every draw the climbs' highest points are (460 and more
     against draws near -90 on the toy, where a peak that held the probability would be about half the number of
     unknowns above them).

Also deferred, recorded in PLAN.md: the larger benchmark suites, and the written reports.
