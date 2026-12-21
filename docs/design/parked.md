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
took the whole time limit, is closed by decision 140: a climb up a needle is recognised and ended. The item below keeps
its number, which PLAN.md and decisions.md refer to; it holds only what is still open.

2. **The default sampler: what is still open.**
   - **Two benchmark results that are confidently wrong with no known cause.** The small stochastic volatility model,
     both seeds: one spread 18% too wide, as in November (21 to 25% then), where the reference spread may itself be off;
     no broken trajectory. Student t in 10 dimensions, one seed of two: one spread 17% too wide against a limit of 10%
     (the other seed 8%); no broken trajectory; possibly noise in a heavy-tailed target's spread, not checked. (The
     third, the Brownian motion with unknown scales, was the reference's error: decision 135.)

Also deferred, recorded in PLAN.md: the larger benchmark suites, and the written reports.
