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
   - **The reference of a ladder across peaks (measured 2026-12-21; a decision is needed).** A ladder between peaks of
     unequal width no longer stops early with the wrong weights: it has not converged until each peak has had 20
     arrivals from the reference (decision 136). What is left is the cost. The reference decides how often a state
     arrives in each peak, and a proper model's ladder takes the prior. Measured on two_peaks_d5 (weights 0.3 wide and
     0.7 narrow), 8 seeds, the benchmark's precision, in a scratch copy of the sampler. The prior: 11 rungs, 1 arrival
     in 170 in the narrow peak, the tests rightly passed after 665,000 to 1,000,000 draws a chain. One normal fitted
     over both peaks, which is what an improper model's ladder takes (`reference="fitted"`): 7 rungs, 1 arrival in 13,
     passed after 25,929 to 38,893 draws, every seed right. A mixture of the normal approximations at the two peaks,
     each inflated as the single normal is, with equal weights: 5 rungs, 6 arrivals in 10, passed after 2,277 to 3,415
     draws, every seed right (largest error in a share 0.026). The same with the search's shares as the weights: 7
     arrivals in 10, the same number of draws. So against the prior a fitted normal needs about 25 times fewer draws and
     a mixture about 300 times fewer. The target is itself a mixture of normals, so a mixture reference is at its best
     here. Not decided: whether a ladder across peaks the search found takes the mixture as its reference whatever the
     prior. Against it: the prior reaches every part of the space, and a reference fitted to the peaks found reaches
     only those. Not tried: peaks far from normal; more than two peaks; a peak with a small share.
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
