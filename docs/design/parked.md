# Parked questions

Questions raised in discussion and set aside, to come back to. When one is settled, record the outcome in
[decisions.md](decisions.md) or [PLAN.md](../../PLAN.md) and remove it here.

Agreed 2026-12-01: items 2, 5, 6 and 9 (the general approach to sampling, optimisation and estimation) are taken up
together after the demonstrations are done, not before. Item 10 joins them (2026-12-03). They are being gone through
one at a time since 2026-12-17.

Item 1 (how the forward-looking solve reports failure) was settled on 2026-12-17 (decision 118) and removed, item 3
(computing power for DSGE-sized estimation) on 2026-12-18 (decisions 122 and 123), and item 7 (the mutatis version of
the housing model does not have the authors' posterior) was written up on 2026-12-19 (decision 127), as was item 8 (the
base model's posterior differs from its paper's for 13 of 45 parameters; decision 128). Item 6 (the review of
2026-11-30 of why the sampler could not estimate the housing model) was closed on 2026-12-19 (decision 129), and what
it left open moved into item 2. Item 9 (is there bias where trajectories leave the region where the model can be solved?)
was closed on 2026-12-19 by a test on curved walls (decision 130). The other items keep their numbers, which PLAN.md
and decisions.md refer to.

2. **The default sampler: what is still open (raised 2026-11-26; rewritten 2026-12-17 after the benchmark rerun of that
   day).** Settled since it was parked: no ladder unless separate peaks are found or the chains disagree (decision 82); SMC
   removed (decision 104); a first answer, then the rest of the search (decision 114); smaller steps when trajectories break
   down (decision 120); and the bullets closed by decisions 119 and 121. The evidence below is from the reruns of
   2026-12-17 with the current default, 2 seeds, 4 chains on 4 processors (`benchmarks/samplers/results/short-6` and
   `held-out-4`; `short-5` and `held-out-3` are the same without decision 120's rule), except where a November run is named.
   - **A peak the search does not find (accepted, decision 121).** On two_peaks_d5 and two_peaks_d20 the narrow peak holds
     70% of the probability and is reached from about 1 prior draw in 8,800 (in 9 x 10^13 at 20 dimensions). The default's
     climbs (299 then, 69 since decision 125) find only the wide peak; the run converges on it and states that a peak reached from fewer than 1 in 100
     draws could have been missed. All four runs are confidently wrong by the benchmark's count. A harder search is the
     caller's setting (`smallest_peak`). Not tested since November, because it needs a search that finds the narrow peak:
     whether the ladder between peaks of unequal width still stops too early (in November one seed stopped as converged
     with weights 0.25 and 0.75 against 0.3 and 0.7, and the other ran to the time limit; likely the known weakness of
     tempering between peaks of unequal width, Woodard, Schmidler and Huber 2009; to try: requiring the tests to pass in
     consecutive blocks).
   - **The ladder, where one is used: where it starts, and what the round-trip check asks.** Low priority: both matter
     only with a ladder, and there is no evidence newer than November (`short-4`). Where it starts: from a normal fitted
     by Pathfinder (`reference="fitted"`) it was right on both two_peaks_d5 seeds, but confidently wrong on 3 of 4 banana
     runs (spread 8 to 23% too narrow: a normal fitted at the peak does not reach the curved arms), and needed 64 rungs on
     scales_d20 (barrier 13 against 6.6 from the prior). Untested: the two-leg version, one leg from the prior and one
     from the fitted normal (Surjanovic, Syed, Bouchard-Cote and Campbell, NeurIPS 2022); a start built from the peaks
     the search certified. The round-trip check: round trips fall well below the formula for exact moves (0 against
     about 46 on a 49-rung ladder). Investigated 2026-11-27; not a defect. Mainly, trips are counted only within the
     1,000 sampling scans, from a fresh start, and on a 49-rung ladder one state needs about 4,200 scans per trip on
     average: with exact moves the same ladder also gives 0 and 2 trips over 1,000 draws, and 85 to 87% of the formula
     over 20,000. Secondly, NUTS moves do not fully refresh a rung's state between exchanges (lag-1 autocorrelation of
     the log likelihood about 0.27, against 0 for exact moves), which gives 67 to 83% of the formula's trips over 5,000
     draws at 2 and 10 unknowns, against 95 to 97% for exact moves. So the check asks for more trips than a long ladder
     can show in 1,000 draws, even when it works as the theory says; what it should compare against is open.
   - **Starting at a peak where the posterior is far from normal (from item 6; decision 129 has the measurements).** The
     funnel's peak is in its neck, 13 standard deviations from where the probability is, and chains started there do not
     leave it in 10 minutes; started from prior draws they sample the funnel badly, but they do sample it. Both ways the
     run says it has not converged. Not decided: whether the sampler should check that a peak is a fair place to start
     before it starts there (for instance by whether draws from the normal approximation at the peak have the densities
     that approximation predicts), and start from prior draws when it is not. The bananas are no longer a case (5 of 6
     runs accurate since decision 120).
   - **Two costs of how scans are run, not measured (from item 6).** One scan cannot be interrupted, so a run can pass its
     time limit by one scan: at most 1,023 gradients for each chain (decisions 78 and 129). And the worker processes
     finish a call together, so in every scan each chain waits for the longest trajectory among them.
   - **Pathfinder as the start where no climb ends at a certified peak (from item 6).** On the housing model it was a poor
     start (35 minutes, chains left 190 to 2,100 below the settled level in log density). It is now only the fallback;
     whether prior draws alone would do better there was not tried.
   - **The search's limits.** No search above 200 unknowns (the certificate needs the full Hessian): the 501-unknown
     item-response target ran without one and was accurate. Compiling is serial, in the main process.
   - **Confidently wrong runs with no known cause** (as of 2026-12-17: 5 of the 13 confidently wrong among the 60; on
     2026-12-19, with decision 125's climb, 12 were confidently wrong, `short-7` and `held-out-5`; the others are the four
     above and four banana runs, decision 120). Brownian motion with unknown scales, both seeds: the mean of one unknown
     (x[31]; the observation noise, by November's note) 0.29 to 0.31 sd off and spreads down to 0.81 of the truth, the same in November,
     and the same with the steps tuned to an acceptance of 0.95 and of 0.99; 5 and 8 of 13,660 trajectories broke down.
     The small stochastic volatility model, both seeds: one spread 18% too wide, as in November (21 to 25% then), where
     the reference spread may itself be off; no broken trajectory. Student t in 10 dimensions, one seed of two: one
     spread 17% too wide against a limit of 10% (the other seed 8%); no broken trajectory; possibly noise in a
     heavy-tailed target's spread, not checked.
   - **The larger suites, not run.** Before the project is finished, on a machine with many more cores: the full held-out
     check and the long suite (the Inference Gym targets with every main method, 4 seeds, including the 2,519-unknown
     stochastic volatility model).

4. **Two tidy-ups left over from the review of the optimisation methods (the review itself closed 2026-12-18, decision
   124: no single optimisation layer).** Neither changes a result; neither is planned.
   - **Three searches for the ranges over a rotation** (`infer/identification.py`): the exact one-column method, the
     barrier search (decision 45) and the softened search (decision 53). On Restriction (6) the barrier search alone
     stopped short on 25 of 504 bounds and the softened search on none, so the barrier search may not be needed. That is
     one set of restrictions; to judge it, the ranges of every set would be found again with and without it. To take up
     if work on ranges resumes.
   - **The peak search sits in the sampler's module** (`infer/mcmc.py`, about 345 of its 1,605 lines), though the peak
     method uses it too. A module of its own would be a move of code only.

5. **The peak search: what is left open (raised 2026-11-29; rewritten 2026-12-19 after decision 125, which settled its
   budget, its stopping rule and its time on expensive models).** Settled since it was parked: how many climbs (a
   statement of what may be missed, decisions 110 and 125: 69 by default); when they are made (one for each process before
   the chains, the rest after the first answer, decision 114); how a climb ends (decision 125: a walk with no step limit
   that is over when it stops gaining, then the Hessian, with a step off a saddle and no Hessian for a peak found again).
   Still open:
   - **A climb pinned against the edge of the region where the model has a solution does not slide along it.** This is
     the housing climb that ended 2,583 below the peak (1 of 16; decision 126 has what was found, and the run now names
     such a climb). With the unknowns that lead through the edge held, 450 of log density was there to gain. Whether
     sliding would lead to the main peak or to a top on the edge is not known. To take up if such climbs prove common.
   - **One slow climb holds back the first answer: accepted (Peter, 2026-12-19: "that is fine we live with it").** The
     chains wait for every one of the first climbs. On the housing model 1 climb in 16 crossed saddles and needed 9
     Hessians: 15 minutes alone, where a typical climb takes about 4, and under the guard's 5 times.
   - **The walk gives up early where the scales differ widely.** On the benchmark's normal target with standard
     deviations from 0.001 to 100 in 20 dimensions, the walk ended 17 to 19 below the peak in log density (6 starts),
     2 to 3 standard deviations away in the wide directions. The Hessian's Newton step then reaches the peak, so the
     result is right, but no walk ends near enough to a known peak to do without the Hessian (0 of 69 climbs there; 15 to
     21 of 69 on the held-out ill-conditioned normal). Cause not established; a guess is that after its memory is wiped
     the walk's first steps are taken up by the steep directions. Not tried: using a certified peak's Hessian to scale
     the walk.
   - **A density with no peak costs more to search.** On the benchmark's hidden-level model with sampled shocks the
     density has no highest point: the shocks can put the level through every observation, and the density then rises
     without limit as the measurement noise shrinks (a spike of no width, which holds almost no probability, so the
     sampler is right to ignore it). Five climbs traced there took the noise's size from about 1 to 0.0000014 and the
     log density from -133 to about 550, over 3,600 to 28,000 steps and up to 2,400 Hessians each, before no step
     gained. The guard does not catch them, because every climb there is like that. In the benchmark the later climbs
     took 37 s for 69, where 299 of the old ones (200 steps at most) took 2 s; on a model that is slow to evaluate only
     the run's time limit would stop them.
   - **The first climb with one process has no guard** (the guard compares with climbs already finished; decision 125).
   - **Three Hessians for a peak found for the first time.** The first already shows that the density falls in every
     direction, with 0.004 to 0.04 of log density left to gain on the housing model; the other two only bring the point
     within the certificate's 1e-8. Accepting the first as the certificate was not taken up (decision 125).
   - **Memory.** If the worker processes cannot all hold the climb's program, the pool shrinks for the whole run: stopped
     workers do not come back for the sampling (decision 75), and each worker takes an equal share of the chains, so the
     pool can only shrink to a number that divides them. Not seen since the default became one process for each core
     (decision 122: 6.1 GB at the peak with 4 processes on the housing model).

10. **The peak method: what is left open (built "for now" 2026-12-03, decision 90; rewritten 2026-12-19).** MARTIN's
   equations are estimated by least squares, which is the posterior peak under flat priors, and some are not linear in
   their coefficients, so the exact formula does not apply. The peak method (`mutatis.infer.mcmc.peak`) is the sampler's
   own search run alone, with draws from the normal approximation at the peaks it certifies. Settled 2026-12-19
   (decision 125): the sampler and the peak method make the same climb, which goes on from a point where the density
   does not fall in every direction; the peak method's own option for that (`through_saddles`) is gone. Still open:
   where climbs should start when the prior is improper (standard normal draws of the unconstrained unknowns are
   arbitrary: on the first equation tried they put the shock's size near 1 where the answer is 0.005; EViews takes
   starting values); whether unknowns should be rescaled before climbing (curvatures there span nine orders of
   magnitude, and near a zero adjustment coefficient the density does not depend on the long-run coefficient it
   multiplies); whether to use that most coefficients enter as a straight line once the few that multiply others are
   fixed; that the certificate can pass far out on a ridge that never comes down (seen on a test function, a point 2
   million away; on two of the demonstration's parts the density has such a ridge, and the climb that follows it now
   ends, not certified, when its Newton steps stop gaining: decision 125); that the peak reported is the peak in the sampler's coordinates, which for an unknown with a
   restricted range is not the peak of its own density; and whether the normal approximation's draws should be offered
   as a posterior at all (the summary marks them, and reports no convergence).

Also deferred, recorded elsewhere: the written report on the replication of Read (2022) (PLAN.md, end of stage 1).
