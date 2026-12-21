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
   - **A ladder across peaks: how many arrivals to ask for, and whether the fitted reference should keep the prior in it
     (measured 2026-12-21; decisions needed).** Done: a ladder across peaks has not converged until each has had 20
     arrivals from the reference (decision 136), and such a ladder is fitted to the peaks, one wider normal at each
     (decision 137), which took a three-hundredth of the draws the prior took on two peaks of unequal width. Two things
     are open. (a) The 20 is too few for a peak with a small share that lies far from the rest. On peaks with 0.02 and
     0.98, 10 apart, runs passed every test with 21 to 34 arrivals in the small peak and its share at 0.015 to 0.030,
     and the spreads up to 15% off (17% with the prior as reference): a share from N arrivals is off by about the square
     root of 2 / N in proportion, which the effective sample size does not show. The error this puts in a mean is at
     most the square root of 2 p (1 - p) / N posterior standard deviations, p the peak's share, so the arrivals to ask
     for would be 2 p (1 - p) / precision^2 for each peak (672 for a share of 0.7 at the benchmark's precision, which is
     what the right runs had when they passed; 63 for 0.02; 3 for 0.001), and never fewer than some floor. Not built;
     the factor 2 is from a rough argument and two targets. (b) A reference fitted to the peaks found reaches only
     those: a peak the search missed is not reached through the ladder either, where a ladder to the prior does reach it
     in time. The prior could be one more component of the fitted reference, with the same weight as each peak (where
     the prior is proper): one arrival in K + 1 would then start from the prior. Not tried. Not tried either: peaks
     close enough to overlap.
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
