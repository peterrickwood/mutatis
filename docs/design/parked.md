# Parked questions

Questions raised in discussion and set aside, to come back to. When one is settled, record the outcome in
[decisions.md](decisions.md) or [PLAN.md](../../PLAN.md) and remove it here.

Agreed 2026-12-01: items 2, 5, 6 and 9 (the general approach to sampling, optimisation and estimation) are taken up
together after the demonstrations are done, not before. Item 10 joins them (2026-12-03).

Item 1 (how the forward-looking solve reports failure) was settled on 2026-12-17 (decision 118) and removed, and item 3
(computing power for DSGE-sized estimation) on 2026-12-18 (decisions 122 and 123). The other items keep their numbers,
which PLAN.md and decisions.md refer to.

2. **The default sampler: what is still open (raised 2026-11-26; rewritten 2026-12-17 after the benchmark rerun of that
   day).** Settled since it was parked: no ladder unless separate peaks are found or the chains disagree (decision 82); SMC
   removed (decision 104); a first answer, then the rest of the search (decision 114); smaller steps when trajectories break
   down (decision 120); and the bullets closed by decisions 119 and 121. The evidence below is from the reruns of
   2026-12-17 with the current default, 2 seeds, 4 chains on 4 processors (`benchmarks/samplers/results/short-6` and
   `held-out-4`; `short-5` and `held-out-3` are the same without decision 120's rule), except where a November run is named.
   - **A peak the search does not find (accepted, decision 121).** On two_peaks_d5 and two_peaks_d20 the narrow peak holds
     70% of the probability and is reached from about 1 prior draw in 8,800 (in 9 x 10^13 at 20 dimensions). The default's
     299 climbs find only the wide peak; the run converges on it and states that a peak reached from fewer than 1 in 100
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
   - **The search's limits.** No search above 200 unknowns (the certificate needs the full Hessian): the 501-unknown
     item-response target ran without one and was accurate. Compiling is serial, in the main process.
   - **Confidently wrong runs with no known cause** (5 of the 13 confidently wrong among the 60; the others are the four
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

6. **Why the sampler could not estimate the housing model: findings of the review of 2026-11-30 (to take with items 2, 4 and
   5, when optimisation and sampling are discussed; Peter wants to discuss the approach to optimisation in more detail).**
   Everything below was measured on the housing model (58 unknowns; one likelihood value 0.148 s, one gradient 0.431 s, on
   one CPU) with scratch scripts, not kept in the repo. What was changed afterwards is in decisions 79 to 83.
   - **The cause: warm-up replaced a good shape by a collapsed one.** The sampler learned the posterior's shape as a full
     58 x 58 matrix, separately for each chain, from each slow warm-up window alone (25 scans, then 50, 100, 200). 25 or 50
     draws cannot determine 58 x 58 numbers: fed exact standard normal draws in 58 dimensions, the estimator collapsed 34 of
     58 directions from 25 draws and 9 from 50, and the sampler then sees a posterior about 200 times longer than wide (6 from
     100 draws, 3 from 200, 2 from 400). On the model, started at the peak with the curvature there as its shape, NUTS took
     about 13 gradients a draw for the first 100 scans, then 1,023 (the most a trajectory may take) on most scans, from the
     scan after the first 25-scan window: 100 scans in 15 minutes, the next 11 in 63. With the shape never replaced: 14
     gradients a draw throughout. At 1,023 gradients a draw the 50-scan and 100-scan windows alone take about 18 hours a
     chain. Stan's schedule (which this copies) was made for one scale per unknown, where 25 draws do. The sampler's tests
     did not show it: few unknowns, densities that cost microseconds.
   - **What the sampler does once past that** (4 chains, 75 minutes on 2 cores each, about 25 of them compiling and starting):
     on the reproduction (the authors' posterior) 968 draws, bulk effective sample size 1,302 for the median unknown and
     216 for the worst, R-hat at most 1.025; on the mutatis version 1,028 draws, 1,438 and 260, R-hat at most 1.021. In
     likelihood evaluations per effective draw (a gradient counted as 2.9): 30 for the median unknown and 181 for the worst
     on the reproduction, against 270 and 2,411 for the authors' own chains (Dynare: the mode, then random-walk Metropolis
     from it, 2 chains of 50,000, about 2 hours in 2017; their chains by our tests: effective sample size 371 for the median
     unknown, 41 for the worst, R-hat 1.054). So on the same posterior gradients are about 9 to 13 times cheaper per
     effective draw. Both runs were handed the peak and its curvature. The changed default, which must find them, then
     estimated the mutatis version in 2 h 40 min (8 chains on 4 cores: search 27 min, warm-up 71, sampling 62): 2,400 draws,
     R-hat at most 1.009, smallest bulk effective sample size 2,070, no divergences, 13 to 16 gradients a draw throughout.
   - **Pathfinder was a poor start here.** 35 minutes on 4 workers, and chains left at log densities of -5,318 to -7,229
     where the settled level is about -5,130; its pooled variances also set the first scales. A climb to the peak from a
     chain's position took 9 to 14 minutes with compiling (most of it compiling) and the Hessian there 2 to 4. NUTS chains
     reached the settled level within about 10 scans all the same; three of four random-walk chains had not after 12,000
     proposals.
   - **The mutatis version of the housing model has at least two peaks, and its main peak is not the authors' answer.** See
     item 7.
   - **The machine has 4 cores, not 8.** `lscpu`: 4 cores, 2 threads each; CPUs 0 to 3 share cores with CPUs 4 to 7. Eight
     workers do about 4 cores' work (a likelihood value cost 0.275 s in a worker with its sibling busy, against 0.148 s
     alone). Settled 2026-12-18 (decision 122): the sampler counts cores, so 4 replicas in 4 workers here.
   - **Starting costs that do not suit an expensive model.** The 200 prior draws tried for starting points are evaluated
     together in the main process (84 to 483 s). One scan cannot be interrupted (decision 78). Workers finish a call
     together, so every chain waits for the longest trajectory among them.
   - Not established: that the collapsed shape was the main cause of the 8-hour run's failure (that run also paid for the
     search, Pathfinder and an 8-rung ladder, and could not be looked into while it ran).
   Questions for the discussion: what the optimisation layer should be (the climbs, their certificate, their budget, item 5);
   whether the start should be a climb at all for posteriors that are far from normal (the funnel, the bananas of item 2);
   whether the ladder should come back as the default where it is cheap (decision 82 took it out of the default); the most
   gradients a trajectory may take on an expensive model; counting cores instead of CPUs.

7. **The mutatis version of the housing model does not have the authors' posterior (found 2026-11-30; an economics question,
   separate from the sampler).** The mutatis version solves the long run exactly at every draw (decision 67); the authors used
   fixed long-run values that miss their targets. At the authors' mode the log likelihood is -4,909.7 in the reproduction and
   -5,004.1 in the mutatis version (already in decision 67). New: the mutatis version's posterior then peaks somewhere else.
   Its main peak (log density -5,101.99 in the sampler's coordinates, certified, reached by climbs from three chains) has
   technology shocks 3 to 11 times larger than the authors' mode and much less persistent (the second sector's: size 6.6
   against 0.57, persistence 0.21 against 0.98; `pricing.slope_pi[m]` 1.6 against 9.2); there the mutatis version's log
   likelihood is -4,880.9 and the reproduction's -4,925.4 (both at a chain's mean near the peak). A second certified peak, 47
   lower (-5,149.20), has the authors' kind of answer (size 0.69, persistence 0.96); by the normal approximation at each peak
   it holds about e^-46 of the probability. The changed default's search (16 climbs from prior draws, 15 certified) ended at
   the main peak 11 times, at -5,149.20 3 times and at a third point, -5,126.33, once (share about 4e-12). It did not count
   -5,149.20 as a separate peak: at 20 points on the straight line from it to a higher peak the density never fell more than 2
   below it. So it is a low bump with a small barrier on that line, which should not hold a sampler, but a single climb, as
   the authors ran, ends there about 1 time in 5 from prior draws. In the reproduction, a climb from the mutatis version's
   main peak rose from -5,152.2 to -5,109.3, 8 below the authors' peak (-5,101.2) and up to 7 standard deviations from it, and
   was not certified a peak (one direction still curves upward): a second peak or a slope back to the authors' peak, not known
   which. Chains started only at the mode, as the authors ran, could not show either. Compared 2026-12-01, parameter by
   parameter, with the authors' stored chains (second half of each, 50,000 draws): our draws on the reproduction (368, started
   at the authors' mode) have means within 0.35 of the authors' posterior standard deviations for every parameter (median
   0.07), so the reproduction is their model across the posterior, not only at the mode; its `rho_a[m]` has a thin tail down
   to 0.18 that their chains do not have (theirs stop at 0.78). The mutatis version's posterior (the converged default run,
   2,400 draws) is within 1.4 of those standard deviations for 51 of 58 parameters; the other 7 are the technology shocks of
   three sectors and one price slope: sizes 3.9, 6.6 and 8.8 against 1.4, 0.7 and 3.8 (non-traded, manufacturing, housing),
   persistence 0.37, 0.20 and 0.57 against 0.72, 0.96 and 0.71, and `pricing.slope_pi[m]` 1.6 against 9.3; commodities' are
   unchanged. Why the exact long run moves these is not known. Two checks proposed and left for when this is taken up
   (2026-12-01): which data series the large technology shocks explain at each answer; and the model estimated again with
   manufacturing's measurement error (fixed at 0.354 by the authors) given a prior, to see whether its technology shock
   shrinks back, which would say the shock was absorbing noise in that series. To settle: which answer the data support and
   why exact long-run values move it; whether the stage-4 comparison with the published posterior should use the reproduction;
   whether the authors' own posterior has a second peak. Added 2026-12-03 (decision 85): the reproduction's full run, compared
   with the authors' chains, differs in the tails of three parameters (`rho_a[m]`, `sd_a[m]`, `sd_xi_house`) and nowhere else,
   and its density equals Dynare's at their draws: the thin tail above is real (2.5% of draws below 0.7) and their
   chains do not reach it. Whether it holds a peak of its own was not checked: the search's first climbs ended twice at a
   point 5 below the main peak, which its valley test joined to the main peak.

8. **The base model's posterior differs from its paper's for 13 of 45 parameters, cause not established (found 2026-12-01;
   recorded as not reproduced, decision 84).** Estimated jointly on our reassembled data, 13 of the 45 posterior means the
   paper prints are outside our central 80% interval (turned around, our mean is inside the paper's printed 90% interval for
   37 of 45). Foreign block, paper against ours: the foreign price slope `kappa_star` 3.79 against 0.50; the foreign inflation
   shock's size 0.20 against 0.33; the trend growth shock's size `sd_mu` 0.15 against 0.32; `rho_xi_star` 0.98 against 0.95
   (the paper's 0.98 is outside its own printed interval, 0.93 to 0.97: a misprint); `rho_r_star` 0.93 against 0.96;
   `rho_e_star` 0.33 against 0.21; `rho_deltay_star` 0.13 against 0.20; `sd_p_star_z` 5.70 against 5.11. Domestic block: the
   public demand shock's size `sd_g` 2.20 against 1.73; the non-traded price slope 0.28 against 0.09; the policy response to
   output growth 0.05 against 0.01 and to output 0.12 against 0.21; the non-traded price shock's size 0.22 against 0.27. The
   first three are 4 to 12 of our standard deviations away, the rest 1.5 to 3. Tested, each with a converged run of the
   default sampler or a direct check (all in scratch, 2026-12-01 and 02): (a) the paper's second stage, the 14 foreign
   parameters held at its printed means: the same five domestic exceptions, with the same values (26 of 31 inside), so they
   are not a knock-on from the foreign block; (b) the paper's first stage, the foreign block on the four foreign series alone:
   8 of 14 still outside, `kappa_star` 0.42 (10% to 90%: 0.13 to 0.80), so estimating in two stages against jointly does not
   explain the foreign exceptions; (c) the foreign price equation against the paper's (36) and (A34): identical, with the
   division by 100; (d) the base model on the housing paper's data sheet (the same team's, a later vintage, 1992Q2 to 2013Q4,
   each measurement error again 10% of its series' variance): worse, 27 of 45 inside, because that sheet's series are not the
   paper's either (its foreign inflation is far smoother than ours, correlation 0.27 with ours, and its public demand growth
   has a spread of 1.59 against our 2.44, correlation 0.28); there `kappa_star` is 0.60, the foreign inflation shock 0.06 and
   `sd_g` 1.16, so the estimates move by several standard deviations with the data; (e) the national accounts as released in
   March 2014 against the June 2026 release we use: public demand growth, built as the paper's Appendix B says, has the same
   spread in both (2.44 and 2.47) though the two correlate only 0.58 quarter by quarter, so revisions do not obviously explain
   `sd_g`: the paper's 2.20 with its persistence of 0.35 implies a series with a spread near 2.8. Not ruled out: the paper's
   data (trading partners' GDP and its G7 inflation are not public; ours are G7 GDP and a consumer price index that is not
   seasonally adjusted); a difference between the paper's code and its printed equations (the appendix leaves equations out,
   and public demand's measurement equation is ours). To settle: the paper's data or code from its authors; failing that, the
   foreign series rebuilt closer to the paper's. The edit lists of runs (a), (b) and (d) are not in the repository: (a) fixes
   the 14 parameters of the paper's Table 3 at its means; (b) removes the 13 domestic series and fixes the Table 4 parameters
   at its means; (d) is the housing demonstration's data manifest with the sample cut at 2013Q4.

9. **Trajectories that leave the region where the model can be solved: is there bias at the edge? (found 2026-12-01, on the
   base model; to take with items 2, 4, 5 and 6).** In every run of the base model that sampled the policy rule, about 1 draw
   in 9 to 1 in 5 was flagged as a divergence (264 of 2,400 jointly; 392 of 3,600 with the foreign block fixed; 494 of 2,400
   on the housing paper's data sheet), and the run reported "converged" with no finding. Followed in scratch, on the run with
   the foreign block fixed: of 200 trajectories of 16 steps from posterior draws, at the sampler's step size, 40 broke, every
   one at a point where the solver reports many stable solutions, with the policy response to inflation between 0.75 and 0.98
   (about 1.00 one step earlier, where the model still solved). The posterior reaches that edge (5% of our draws are below
   1.04; the paper's own 5% bound is 0.99). The run of the foreign block alone, where that response is fixed, had none. A hard
   edge costs rejected trajectories and should not bias the draws, and each run passed its convergence tests; that there is no
   bias was not checked against a second sampler, and the joint run's divergences were not followed themselves. Settled 2026-12-15 (decision
   113): the sampler tells a trajectory that reached a point where the density is not finite from one that broke down
   where it is finite, and a run that has either says so in its status; neither counts against convergence. Still to
   settle: whether to check for bias at such an edge with a sampler that does not use trajectories.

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
