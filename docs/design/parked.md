# Parked questions

Questions raised in discussion and set aside, to come back to. When one is settled, record the outcome in
[decisions.md](decisions.md) or [PLAN.md](../../PLAN.md) and remove it here.

Agreed 2026-12-01: items 2, 4, 5, 6 and 9 (the general approach to sampling, optimisation and estimation) are taken up
together after the demonstrations are done, not before. Item 10 joins them (2026-12-03).

1. **How the forward-looking solve reports failure (parked 2026-11-26).** Counting the model's roots, to tell "no stable
   solution" from "many stable solutions", is 85 to 90% of the solve's time: the complex eigenvalues of a 2n × 2n matrix (40
   variables: 1.10 s of 1.24 s for 100 solves; 80 variables: 5.51 s of 6.75 s). Judging the outcome from the solution itself
   would make the solve about 4.5 times faster at 80 variables, but when cyclic reduction does not settle it cannot say which
   of the two failures happened. Options: a single status "no unique solution" during estimation (both failures make the
   likelihood minus infinity anyway), with the full root count kept as a separate check run when diagnosing a model; or a
   fallback to counting roots for the failing draws only. Suggested: the first. Source: the numerical audit, decisions 34
   and 35.

2. **The default sampler: what was left open when it was settled (raised 2026-11-26; default settled 2026-11-27, decision
   43; parked so that the project moves on).** Settled: the general sampler (decision 41); its data-driven settings (decision
   42); always a ladder, after the peak search (decision 43). Settled 2026-12-12 (decision 104): SMC is removed, and
   `estimate()`'s automatic choice is the exact formula where it applies, otherwise the general sampler, sampled shocks
   included (decision 106). Still open: the rest of this item. Evidence below is from the short suite
   (`benchmarks/samplers/results/short-4`, report there) and the small held-out suite (`results/held-out-2`).
   - **An early stop between peaks of unequal width.** On two_peaks_d5 (weights 0.3 and 0.7, the heavier peak narrow), seed
     1 stopped as converged after 1,025 draws per chain, with 2,570 effective draws, and weights 0.25 / 0.75. Seed 0, same
     settings, ran 200,075 draws per chain to the time limit: weights right (0.303), but only 359 effective draws. So moving
     weight between the peaks is slow, the short run did not see it, and the stopping rule took the first passing check. Likely
     the known weakness of tempering between peaks of unequal width (Woodard, Schmidler and Huber 2009); not tested. To try:
     requiring the tests to pass in consecutive blocks. The ladder from a fitted normal got both seeds right (not understood).
   - **Long ladders from the prior.** The barrier grows with how much the data narrow the prior, about as the square root of
     the number of unknowns (normal means: 3.9, 9.8, 22.3 at 2, 10, 50 unknowns). The rung count starts at 8 and doubles
     whenever an exchange is rejected more than 90% of the time; on normal_means_d50 and conjugate_regression_n2_p4 warm-up
     reached 64 rungs and did not finish in 600 s; on conjugate_regression_n2_p1 it went to 64, then back to 22, with 444 of
     527 s in warm-up. Why a 64-rung scan is so slow was not measured. Each change of rung count also recompiles.
   - **Where the ladder starts.** From a normal fitted by Pathfinder (`reference="fitted"`), short-4: 10 rungs and right on
     normal_means_d50 in about 230 s, and both two_peaks_d5 seeds right; but confidently wrong on 3 of 4 banana runs (spread 8
     to 23% too narrow: a normal fitted at the peak does not reach the curved arms), and 64 rungs on scales_d20 (barrier 13
     against 6.6 from the prior). Untested: the two-leg version, one leg from the prior and one from the fitted normal
     (Surjanovic, Syed, Bouchard-Cote and Campbell, NeurIPS 2022); a start built from the peaks the search certified.
   - **The funnel** (funnel_d10): every MCMC method wrong or out of time; the default reports not converged on both seeds.
   - Round trips fall well below the formula for exact moves (0 against about 46 on the 49-rung ladder). Investigated
     2026-11-27; not a defect. Mainly, trips are counted only within the 1,000 sampling scans, from a fresh start, and on a
     49-rung ladder one state needs about 4,200 scans per trip on average: with exact moves the same ladder also gives 0
     and 2 trips over 1,000 draws, and 85 to 87% of the formula over 20,000. Secondly, NUTS moves do not fully refresh a
     rung's state between exchanges (lag-1 autocorrelation of the log likelihood about 0.27, against 0 for exact moves),
     which gives 67 to 83% of the formula's trips over 5,000 draws at 2 and 10 unknowns, against 95 to 97% for exact
     moves. So the round-trip check asks for more trips than a long ladder can show in 1,000 draws, even when it works as
     the theory says; what the check should compare against is for the design session.
   - **The search's limits.** No search above 200 unknowns (the certificate needs the full Hessian). On expensive models the
     10% time cap leaves it weak: 8 starts on the 103-unknown stochastic volatility model of the held-out set (could miss a peak
     reached from 1 in 3 prior draws), 64 on the forward-looking model. Compiling is serial, in the main process. Changed
     2026-12-15 (decision 114): the cap is gone; one round of climbs is made before the chains and the rest after the first
     answer, in all the time left.
   - **The 20-dimension narrow peak** (two_peaks_d20): beyond every method, and beyond any search from prior draws (its
     catchment holds 1 in 9 x 10^13 prior draws), as the detection limit states.
   - **SMC is dropped as a default candidate (2026-11-27).** At 2,000 particles it was confidently wrong on 13 of 34 runs
     in short-1, and it has no convergence test of its own. The test of whether 10 times the particles changes that: 4
     independent runs of 20,000 particles each, pooled, with a convergence test across the runs (R-hat across runs below
     1.01, and the pooled mean's standard error, from the spread of the runs' means, at most 0.025 sd: the default's
     tests). It ran on the 7 targets where SMC had failed (two peaks in 5 and 20 dimensions, funnel, hidden level with
     sampled shocks, Student t, mild banana in 10 dimensions, correlated normal with condition number 10,000), seeds 0
     and 1, against the new default's runs in short-2. Criterion, fixed before running: no more confidently wrong runs
     and no fewer accurate runs than the default. Result over the 14 runs: SMC ×10 accurate 3, flagged by its test 8,
     confidently wrong 3 (Student t seed 1, and two peaks in 20 dimensions twice); the default accurate 8, flagged 2,
     confidently wrong 4 (two peaks in 5 and in 20 dimensions). The errors did not shrink with 10 times the particles
     (the funnel's scale unknown off by 1.8 to 1.9 sd, the hidden level's noise size by 0.9 to 1.0 sd, Student t's spread
     65 to 80% too wide), so they come from SMC's moves, not from too few particles. Worth keeping from it: comparing
     independent runs caught 8 of SMC ×10's 11 wrong answers, including both two-peak runs in 5 dimensions that the
     default got confidently wrong. The test was a scratch script, not kept in the repo.
   - **Held-out check.** The small held-out suite (`python -m benchmarks.samplers --suite held_out`, 11 Inference Gym targets,
     2 seeds) was run with decision 42's rule only (`results/held-out-2`): 7 accurate, 4 accurate but out of time, 6 wrong and
     reported not converged, 5 confidently wrong (banana seed 0; Brownian motion with unknown scales, both seeds, the
     observation noise's mean off 0.26 to 0.32 sd; the small stochastic volatility model, both seeds, the spread of the
     Cauchy-prior mean 21 to 25% too wide, where the reference spread may itself be off). Not yet rerun with the default of
     decision 43 (agreed 2026-11-27 not to now). Before the project is finished, on a machine with many more cores: the full
     held-out check, the Inference Gym targets in the long suite (all four main methods, 4 seeds, including the 2,519-unknown
     stochastic volatility model).

3. **Computing power for DSGE-sized estimation (raised 2026-11-26).** At 50 states one likelihood gradient costs about 21 ms
   per particle on this machine's CPU, so an SMC run on a DSGE of that size would take hours. Options to weigh before
   stage 4: a GPU, fewer particles or moves, a cheaper filter (see decision 39), or accepting overnight runs.

4. **The optimisation methods and workarounds now in the code, to review together (raised 2026-11-27).** Several searches
   and fixes have been added one problem at a time. To go through them as a whole: which are general mechanisms and which
   are fixes for one case, which could be merged, and whether there should be one optimisation layer that they all use.
   What is in place as of 2026-11-27:
   - Ranges over a rotation: the exact one-column method, for restrictions on one column only; the general search
     (decision 45): Newton steps on rotations through the Cayley map, with a barrier that keeps every step allowed, started
     from the best few of 20,000 random allowed rotations, with negative-curvature fixes and a first phase when no random
     rotation is allowed; restrictions that are linear in the rotation fitted as matrices so the search compiles once; and
     the softened search (decision 53), which treats the restrictions as a penalty, hardens it step by step from random
     starts, then makes the answer exactly allowed. The bound reported is the more extreme of the searches' results that
     passes the exact check. Found by experiment on Restriction (6): the barrier search alone stopped short on 25 of 504
     bounds, SLSQP over whole rotations on 2, the softened search on none.
   - Rejection draws of rotations, screened with the fitted matrices before the exact check.
   - The default sampler's peak search and ladder (decisions 42 and 43; item 2 above).
   - Newton's method for the steady state, from the values the specification gives (decision 50).
   - The forward-looking solve's iteration and its count of roots (item 1 above).

5. **The initial peak search and its budget (raised 2026-11-29; to take with items 2 and 4, when optimisation and sampling
   are discussed).** The general sampler first searches for the posterior's peaks: climbs from prior draws (L-BFGS, then up
   to 20 Newton steps, each needing the full Hessian, until a peak is certified), sized to find any peak reached from 1 in
   10,000 prior draws (about 30,000 starts), within 10% of the run's time limit, compiling included (decision 42; since
   2026-12-15, decision 114, one round of climbs before the chains and the rest after the first answer, with no cap). Found on
   the housing model (58 unknowns), decisions 75 and 76:
   - Time: one Hessian takes 32 s on one CPU (37.6 s before decision 76), about 100 gradients' worth (0.32 s each), so one
     climb can take minutes; compiling the search's program, 368 s (676 s before). In an 8-hour run the search has 48 minutes,
     so it can make few starts, and its statement of what it could have missed is weak (item 2 already notes 8 starts on the
     103-unknown stochastic volatility model).
   - Memory: the search's program is the largest the sampler loads into each worker (89 MB serialized and more than 4 GB
     loaded before decision 76; 63 MB serialized now, its loaded size not yet measured). If the workers cannot all hold it,
     the pool shrinks for the whole run: stopped workers do not come back for the sampling, even after the search's program is
     unloaded (decision 75).
   - Equal shares: each worker takes an equal share of the replicas, so the pool can only shrink to a number that divides
     them. In the second housing run (2026-11-29) the search's program cost 2.66 GB to load and 0.15 GB to run per worker,
     memory afforded 7 of 8 workers, and the run went on with 4 (8 replicas), for the whole run.
   - L-BFGS gives a start a different end point batched than alone (by up to 1.3 on funnel_d10), cause not found (decision 76).
   - Overrunning its share: the time limit is checked only between batches of 8 climbs. In the third housing run
     (2026-11-29, 8-hour limit) the search's share ended at 11:13, but the first batch ran until about 11:40 (57 to 67
     minutes of each worker's time): on this model one batch of climbs takes about an hour.
   - Is the Hessian needed at all? (Raised by Peter 2026-11-29.) The sampler's moves use first derivatives only, and so does
     the climbing (L-BFGS, which estimates curvature from the gradients along its path). The full Hessian is used for two
     things at a climb's end: the certificate that the end point is a peak (the density falls in every direction, which a
     zero gradient cannot tell from a saddle or an unfinished climb; without it the search reported false peaks, decision
     42), and the peak's spread (from the inverse Hessian). L-BFGS's own curvature cannot certify, since it knows only the
     directions its path explored. Cheaper certificates, none built or measured: finite differences of gradients (59
     gradients, about 19 s for the housing model against 32 s for the Hessian, less accurate); the least-negative curvature
     by Lanczos with Hessian-vector products (typically a few dozen, each about 2 to 3 gradients); Newton steps by conjugate
     gradients, never forming the Hessian.
   Questions: whether the search is worth its time on expensive models; whether its budget should follow from the measured
   cost of a climb rather than a fixed share, and be checked within a batch; whether certifying a peak needs the full Hessian
   (above); whether the pool should grow back after the search.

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
     alone). The sampler counts 8 usable CPUs and runs 8 replicas in 8 workers; whether it should count cores is open.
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

10. **The peak method, and climbs that step through saddles (built "for now" 2026-12-03, decision 90; for the optimisation
   discussion with items 2, 4, 5, 6 and 9).** MARTIN's equations are estimated by least squares, which is the posterior peak
   under flat priors, and some are not linear in their coefficients, so the exact formula does not apply. The peak method
   (`mutatis.infer.mcmc.peak`) is the sampler's own search run alone, with draws from the normal approximation at the peaks
   it certifies. What was found on the first equation tried (household consumption, 8 unknowns, flat priors): with the
   sampler's climb as it is, none of 16 climbs from standard normal starts ended at a certified peak. L-BFGS (200 iterations)
   stopped with gradients of 50 to 40,000 at points where the density still rises in one direction, and the Newton stage
   stops at such points by design. The curvatures there span nine orders of magnitude (0.1 to 1e8), and near a zero
   adjustment coefficient the density does not depend on the long-run coefficient it multiplies. So the peak method's climbs
   carry an option, `through_saddles`: at a point that is not concave they step along the Newton direction with each
   curvature replaced by its size, for up to 500 steps. With it 7 of 8 climbs ended at the same certified peak, the
   least-squares estimate; the eighth ran along the zero-adjustment line to a long-run coefficient of 1,088, not certified.
   The sampler's own search does not use the option. To settle: whether the sampler's search should use it (on the toy
   equation in logs of `tests/infer/test_at_data.py` it certifies 12 of 16 climbs against 7); where climbs should start
   when the prior is improper (standard normal draws of the unconstrained unknowns are arbitrary: here they put the shock's
   size near 1 where the answer is 0.005; EViews takes starting values); whether unknowns should be rescaled before
   climbing; whether to use that most coefficients enter as a straight line once the few that multiply others are fixed;
   that the certificate can pass far out on a ridge that never comes down (seen on a test function, a point 2 million
   away); that the peak reported is the peak in the sampler's coordinates, which for an unknown with a restricted range is
   not the peak of its own density; and whether the normal approximation's draws should be offered as a posterior at all
   (the summary marks them, and reports no convergence).

Also deferred, recorded elsewhere: the written report on the replication of Read (2022) (PLAN.md, end of stage 1).
