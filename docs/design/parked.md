# Parked questions

Questions raised in discussion and set aside, to come back to. When one is settled, record the outcome in
[decisions.md](decisions.md) or [PLAN.md](../../PLAN.md) and remove it here.

The list was gone through one item at a time from 2026-12-17 to 2026-12-20. Closed, with the decision that records each:
item 1, how the forward-looking solve reports failure (118); item 3, computing power (122 and 123); item 4, the review
of the optimisation methods (124, its two tidy-ups in 134); item 6, the review of 2026-11-30 (129); items 7 and 8, the
two models' differences from their papers (127 and 128); item 9, bias at the edge of the solvable region (130); item 10,
the peak method (131). What was accepted as a limit of the sampler and of the peak search, to reopen if it is met in
use, is in decisions 121, 132 and 134. The ladder between peaks of unequal width, open until 2026-12-21, is closed by
decisions 136 to 139 (not tried: peaks close enough to overlap). Item 5, the density with no peak whose first climbs
took the whole time limit, is closed by decision 140: a climb up a needle is recognised and ended. The two benchmark
results with no known cause are explained by decision 141, which left the two questions below. The item below keeps its
number, which PLAN.md and decisions.md refer to; it holds only what is still open.

2. **The default sampler: what is still open.**
   - **Whether the convergence tests should cover the spread.** They cover means; a run can stop with a spread known far
     less well than its means (decision 141: Student t in 10 dimensions, outside the benchmark's 10% limit on a spread in
     about a quarter of runs). Measured on one run each of 25 targets at the benchmark's standard (2026-12-21; one of them
     stopped by its time limit, the machine being shared): for a squared deviation a draw is worth 0.12 to 0.8 of what it
     is worth for a mean on 21 of them. Asking for as many effective draws for the spread as for the mean (1,600) would
     lengthen 19 of the 25 runs: over all 25 by a median of 1.7 times, and at most by 3.75 (Student t); on the long
     Student-t run cut into runs stopped by that rule, 1 of 15 fails the limit where 4 of 15 do now. Asking instead that
     the spread's own standard error be within the precision asked for (2.5% of the spread) would lengthen 13 of 25: seven
     by 1.6 times or less, two by about 2, the three bananas by 6 to 8 times and Student t by 8 or more (0 of 15 then
     failing); over all 25 the median is 1.07 times. That rule rests on the fourth moment, which on a heavy-tailed target
     is itself poorly known. Without either, on a target that is close to normal the spread is known about as well as the
     mean (to 2 to 3.5% of itself, where the mean is known to 2.5% of the spread). Not decided.
   - **A run whose trajectories keep breaking down can still say "converged" and be wrong.** Met once (decision 141):
     the small stochastic volatility model written through standard normal shocks, 1.1% of trajectories broken after the
     steps were made smaller, one spread 27% too narrow, every test passed; the run's warning ("the chains may not have
     entered part of the posterior") was true. No sign in the broken trajectories tells that run from accurate ones
     (measured 2026-12-21 on it and on six other runs, five of them accurate): not their share (accurate runs up to 0.57%,
     and decision 113's 6.3% before steps were made smaller); not where they start (in every run they start far out along
     one unknown, 2 to 5 standard deviations); not how closed that region is (of the trajectories started in the worst 1%
     tail of one unknown, 27% broke in that run, 23% in an accurate one, 12 to 15% in three other accurate ones, and 2 to
     3% on the strong banana, one of whose two runs was wrong). Meanwhile the warning stays as it is (decision 113). Not
     tried: whether still smaller steps would have let that run in. Not decided.

Also deferred, recorded in PLAN.md: the larger benchmark suites, and the written reports.
