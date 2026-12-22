# Decisions made during implementation

Decisions taken while building, without stopping to ask, as agreed on 2026-11-26. Each says what was decided, why, and what
the alternative was, so it can be reviewed and reversed. Decisions agreed in discussion are recorded in
[specification-sketches.md](specification-sketches.md) and [PLAN.md](../../PLAN.md) instead.

## Stage 0

**1. Distributions are a thin layer over `jax.scipy.stats` and `jax.random`, not NumPyro.** The set needed is small (about
a dozen families), each is a few lines over JAX's own functions, and every one is tested against SciPy. NumPyro would bring a
whole probabilistic-programming framework for this one use. Alternative: `numpyro.distributions`.

**2. Equations use mutatis's own small parser and syntax tree, not sympy.** Equations need time shifts (`x(-1)`), marked
expectations (`E(...)`), elements and slices of vectors (`y[a]`, `B[l]`), and sums over sets (`sum(l in lags: ...)`). Sympy's
parser handles none of these directly. Owning the tree also gives every node its position in the text, which `name_number` needs
to rewrite one number without disturbing the rest. JAX evaluates the tree directly, and derivatives come from JAX's automatic
differentiation, so neither sympy nor sympy2jax is needed. PLAN.md's library table expected sympy for trees and derivatives;
sympy remains available if symbolic work is needed later (deriving equations from optimisation problems, for example).

**3. A block's equations may use only its own ports' variables.** Any variable an equation mentions must be one of the block's
inputs or outputs. This makes the ports a complete statement of what a block depends on, which is what `replace_block` and
*isolate* rely on.

**4. Block names and data series names must be distinct.** A target such as `y.sigma_eps` then names one thing: a block's
parameter or a data link's parameter.

**5. Parameters and shocks declared in a template block are shared by all its instances.** This matches how the RBA housing model
is written: one investment-adjustment cost for non-traded, manufacturing and commodity investment, and one investment shock. An
instance gets its own value with `untie`; a shock or parameter that differs by element is declared with the set as its shape
(`"u[sectors]"`) and used as `u[j]`.

**6. Numbers that state structure are not offered for naming.** `find_numbers` leaves out time shifts (the 1 in `x(-1)`), element
positions, ranges and dates. A lag length is changed with `replace_equation`.

**7. `diff` gives back the same edit for every single edit except `name_number`.** Naming a number shows up as an added parameter
and a replaced equation, which has the same effect. Making it recognise `name_number` would mean guessing intent from text.

**8. Every value from the future must be written inside `E(...)`.** `p(+1)` outside an expectation is an error. The
expectation schemes work by rewriting `E(...)` terms, so an unmarked future value would silently escape them. A Dynare
importer will wrap leads in `E(...)` automatically. Leads of more than one period, and leads of shocks or outside variables,
are not supported yet.

**9. Lags longer than one period become chains of extra variables, named `x@lag1`, `x@lag2`, ...; a shock or outside variable
that appears lagged first gets a copy in the state, `b@now`.** This is the standard reduction to a system with one lag, and it
keeps the solved model's step simple: next state from this state, this period's shocks and this period's outside variables.

**10. The discounting factor of `discounted(m)` must be a model-level parameter.** It applies to every expectation in every
block, so it belongs to the model, not to one block.

**11. Compiled equations are evaluated by walking the syntax tree inside JAX, not by generating code.** JAX traces the walk once
when a function is compiled, so there is no cost per evaluation, and the same tree serves for evaluation, derivatives (by
automatic differentiation) and counting equations.

**12. Solved models carry their own noise: the shock and measurement-error distributions, built for the parameter values.**
Contract 1 then answers everything estimation needs from one object, including the optional abilities "linear" and "normal
noise" that select the Kalman filter.

**13. Whether shocks and measurement errors are normal with mean zero is decided from the specification's text, before any
parameter values exist.** `normal(0, sigma)` qualifies; `normal(m, sigma)` with a parameter m does not, even if m happens to
be zero. The choice of method must not depend on a parameter value, or it could change during estimation.

**14. Starting distribution, for now:** the `initial` priors if every variable has one (they must be normal for now); otherwise
the long-run distribution, when every shock is normal and the model has no outside variables; otherwise none, and estimation
must start from the data. Giving `initial` for some variables but not others is an error.

**15. The posterior problem gets its solver as an argument (a function from parameter values to a solved model).** This keeps
the estimation layer independent of how models are solved, as the import rules require. The wiring lives in
`mutatis/versions/pipeline.py`, the one module that knows every layer.

**16. The method for handling shocks is chosen automatically from the specification and the data alone:** read the shocks off
the data if every series is observed exactly, there are as many shocks as series, the starting state can be read from the data,
and nothing is missing; otherwise the Kalman filter if the model is linear with normal noise; otherwise sample the shocks if
every series has measurement error. A method can also be forced, which is how the methods are tested against each other.

**17. The starting state is read from the data whenever it can be** (every part of it is a variable observed exactly, an
outside variable, or a lag of one), and the model explains the periods after it. Otherwise it comes from the model's starting
distribution. This matches standard practice for VARs and equation-by-equation models, and lets read_off and Kalman be
compared on exactly the same periods.

**18. When the shocks are sampled and the starting state is not read from the data, the sampler moves a standard normal vector
u, and the state is mean + L u.** The starting covariance is often singular (the price in the forward-looking toy is an exact
multiple of demand), so a density for the state itself need not exist. L is a Cholesky factor with a jitter of 1e-12 relative
to the largest variance.

**19. The stationary covariance uses a fixed 60 doubling steps instead of a loop that stops when settled.** JAX cannot
differentiate backwards through a loop whose length depends on the data, and gradient samplers need these derivatives.

**20. Choosing a sampler:** sequential Monte Carlo when every prior is proper; the exact regression formula when a prior is
improper (flat or Jeffreys) and the model qualifies; otherwise an error that says why. SMC cannot start from an improper prior,
because it draws from it.

**21. Whether the exact regression formula applies is checked numerically on the model, not inferred from its kind.** The checks:
shocks read off the data; one-step-ahead errors exactly linear in the flat-prior coefficients (compared at a second random
point); every coefficient used by exactly one series' error; every series using the same regressors; the errors' covariance equal
to the one covariance parameter. This keeps the formula free of any notion of "VAR" while covering VARs and SVARs.

**22. A stored result is keyed by the specification after edits, a fingerprint of the data, every sampler setting including the
defaults in force, and the seed.** Running the same thing again returns the stored result. Including the defaults matters: a
cached result must not be reused after a default changes, which happened once during development (the number of SMC moves).

**23. SMC defaults: 5 Hamiltonian moves of 5 leapfrog steps per temperature step.** Down from 10 and 10, which took 5 minutes on
the three-parameter forward-looking toy (150 periods, 1,000 particles); now 1.5 minutes, with the same posterior and the sampler
tests on known answers still passing. Most of the remaining time is the Kalman filter's gradient (0.35 s per gradient over 1,000
particles), so speed is a known issue for later stages.

**24. Data transforms are expressions in the raw series `x`,** such as `"100 * log(x)"` or `"d(log(x))"`, instead of a fixed list
of named transforms. Read (2022) needs 100 × log, and a fixed list would keep growing.

**25. Data are not stored in the repository; a demonstration's manifest says where to download them.** The manifest gives a URL,
a checksum, the file inside a zip, the sheet, and the sample. Files are cached outside the repository (~/.cache/mutatis). The
first case is Read's VARData.xlsx: the RBA licenses its papers under CC BY 4.0 but excludes third-party material, and the file
compiles ABS, US and academic series. Checksums must be quoted in the YAML, because a checksum made only of digits would
otherwise be read as a number.

**26. Problems with sampled shocks use NUTS chains, not SMC; their marginal likelihood is not reported.** Evidence (risk
experiment 1, `experiments/sample_route_diagnosis.py`): on the hidden-level toy with 200 periods, a NUTS chain on the sampled-shock
posterior matched the Kalman route (sigma_eta 0.232 against 0.233), while SMC gave 0.097, 0.132 and 0.172 with moves of 5x5,
20x10 and 50x20 steps. On a 200-dimension normal target SMC's posterior was roughly right but its log marginal likelihood was off
by +19.7. Standardising the shocks (now done anyway) did not change this. The cost: NUTS does not move between separated peaks
and gives no marginal likelihood, so versions estimated this way cannot be compared by marginal likelihood until SMC improves.

## Stage 1

**27. Whether ranges can use the exact one-column method is checked by evaluating at rotations only, never by derivatives in
every direction.** Read's sign normalisation reads a row of the inverse impact matrix, (chol(Sigma) Q)^-1 = Q' chol(Sigma)^-1,
which depends on one column of Q only because Q is orthogonal. Derivatives with respect to unrestricted changes in Q show it
depending on every column, which is what the first version of the check did, wrongly refusing Read's model. The check now fits
each function as linear in one column by least squares at n + 6 random rotations, and verifies the fit at fresh ones.

**28. Read's published range results are exactly zero at some horizons where ours are slightly positive; ours are taken as
correct.** Under Restriction (1), the set of posterior means for the cash rate's response starts at exactly 0 in Read's figure
data at horizons 0 to 3; here it starts at 0.0009, 0.0043, 0.0003 and 0.0001. The bounds computed here are exact: each is attained
by an allowed unit vector (tested), and an independent optimiser (SciPy's SLSQP from 200 starting points) found exactly the same
minima on every draw checked, for example 0.026 rather than 0 for one draw at horizon 1. Read's `analyticalBounds.m` tests
`v == 0` with exact floating-point equality where a restricted response's value function is zero in theory but about 1e-17 in
practice, and then uses a direction computed from rounding noise; it also writes the zero-value case into the slot for no
active restrictions (`fMax(hh,1,ii)`) inside the loop over active sets. Either could produce exact zeros (moderate confidence;
MATLAB was not available to step through it). The stage 1 test accepts only this kind of difference, and prints each one.

**29. An edit file may include another (`- include: restriction1.yaml`),** so a restriction set built on another is written as
"that set plus these", not copied.

**30. Interval summaries follow Read's definitions exactly** (shortest centred interval over the draws; robust credible interval
on a 1,000-point grid of centres; MATLAB's percentile definition, "hazen" in NumPy), so results can be compared number for number.
Tolerances for comparing with a reference come from sampling error on both sides; the ends of 68% intervals use the standard
error of the 16th and 84th percentiles of a normal (1.51 sd / sqrt(N)). Observed on Restriction (1): posterior means agree with
standardised differences of sd 0.82; interval ends with sd 1.7, which suggests this standard error understates the noise of
shortest-interval ends.

**31. README's paragraph on the contract between a model and its estimation now describes what was built:** separate log prior
and log likelihood functions, prior draws, and a layout of the unknowns, instead of one joint-probability function. This was
flagged on 2026-11-25 as out of date after the plan changed the contract, and had no answer; it was updated under the instruction
to decide, document and move on.

**32. Stage 1's test for range results requires our bounds to be exact, not to match Read's published range statistics; this
changes PLAN.md's acceptance criterion for ranges (confirmed in discussion 2026-11-27: exact bounds; where Read's are found by
random rotations, as for Restriction (6), ours must contain his).** Evidence (`experiments/read2022_differences.py`):
under Restriction (2), on 15 posterior draws and 6 horizons, an independent optimiser never found an allowed value outside our
bounds (largest gap 1.8e-11), while Read's published lower ends at restricted horizons are about 0 where the exact bounds are
clearly positive (0.276 in one draw for the exchange rate at horizon 2). Since his range numbers are not the exact bounds, they
cannot be the standard. The comparison with them is still printed for every run, so the size of the difference stays visible.

**33. Comparison tolerances come from a bootstrap over our own stored draws, not a formula.** The formula used before (1.51 sd /
sqrt(N) for the ends of 68% intervals) understated the noise about threefold: across five seeds, our own interval ends for
Restriction (3) moved with sd 0.025, 0.022 and 0.016 where the formula said 0.0078, 0.0078 and 0.0059. Draws of every reported
quantity are now stored with each result (`quantities.npz`) for this.

## Numerical audit (2026-11-26)

**34. The derivative of the forward-looking solve solves its matrix equation by doubling, not by forming an n² × n² matrix.**
Differentiating A P² + B P + C = 0 gives (A P + B) dP + A dP P = R. It was solved by building the n² × n² matrix of that map
and factoring it, whose cost grows with n⁶ and memory with n⁴ (328 MB for one model of 80 variables). It is now rewritten as
dP = G + F dP P and summed by doubling (`numerics.linear_re.solve_sylvester`), using only n × n products; the sum converges
exactly when the solution's roots have a gap at the unit circle, which the solve needs anyway, and takes about as many steps
as cyclic reduction (8 for well-separated roots, 24 for roots 1e-6 apart around 1). Evidence
(`experiments/forward_looking_solve_cost.py`): one solve with its gradient took 1,320 ms at 80 variables and 69 ms at 40
before, 58 ms and 14 ms after, so the gradient now adds 6% or less to the solve; 1,000 solves with gradients at 20 variables
took 4.6 s before and 1.5 s after; at 80 they now take 65 s, and before they did not fit in memory. Against the dense form,
the answers differ by at most 0.6 machine epsilon times the larger of the dense system's condition number and the series'
error amplification, on 12 cases from 1 to 20 variables with root gaps down to 1e-4. The alternative was Bartels–Stewart
through Schur decompositions, also n³, but JAX's Schur decomposition runs only on the CPU and in a sequential loop over a batch.
The dense form stays only as a test reference (`tests/numerics/reference.py`).

**35. The forward-looking solve is checked against SciPy's ordered QZ (Klein's method) at up to 80 variables; where the two
largest-and-smallest roots are 1e-4 apart around the unit circle, only the residual is required.** Medium-tier test
`test_agrees_with_ordered_qz`: complex roots, static equations and unlagged variables, unit roots, root gaps of 1e-2 to 1e-4,
and both kinds of failure, at 10, 40 and 80 variables. In a wider scratch run (144 cases, 2 to 80 variables), the
classification agreed every time and P agreed with QZ to 1e-8 relative except at gaps of 1e-4, where it differed by up to
3.6e-8. That difference is the problem's, not either method's: computing the exact answer for those systems (Newton's method
with residuals in 40-place arithmetic) put this solve 1e-9 to 7e-9 and QZ 1e-9 to 3e-8 away from it, with the derivative's
equation having condition numbers of 1e10 to 1e13. Elsewhere this solve is less accurate than QZ at 40 to 80 variables: 1e-10
to 1e-9 away from the exact answer where QZ was 4e-12 to 9e-11, with residuals about 50 times larger. That is far below what
estimation can notice, and one Newton step did not reliably improve it, so it is recorded rather than fixed.

**36. The Kalman filter recomputes each period's step when taking derivatives, instead of storing its intermediate
matrices.** Reverse-mode derivatives through the filter kept about seven n × n matrices per period per particle. Evidence (XLA's
own memory estimate of the compiled program): for 50 states, 150 periods and SMC's default 2,000 particles, the gradient needed
43 GB of working memory, more than this machine's 30 GB, so estimating a model of DSGE size would have failed. With
`jax.checkpoint` on the period step it needs 6.5 GB (one covariance per period, plus a little). Time was unchanged at 20 and 50
states (4.66 s against 4.68 s, 4.31 s against 4.28 s for a batch of gradients) and 7% slower on the 2-state toy; gradients
agreed to 1e-13 relative. A fast test checks the compiled program's memory so this cannot silently return. The alternative,
evaluating particles in smaller batches, would bound memory too, but it lives in the sampler and leaves each gradient's
memory as large.

**37. The stationary covariance stops when settled and takes its derivatives from the equation it solves; this replaces
decision 19.** Decision 19 fixed 60 doubling steps so that reverse-mode derivatives could pass through the loop, which meant
storing every step: for 50 states and 2,000 particles the gradient needed 9.9 GB and 7.4 s. Now the sum stops once a block no
longer changes it (`linear_re.sum_by_doubling`, the same routine the forward-looking solve's derivative uses), and the
derivative solves dX = T dX T' + dT X T' + T X dT' + dW by the same doubling (a custom derivative rule, as for the
forward-looking solve). Evidence: 0.36 GB and 0.93 s for that gradient; the value took 0.48 s instead of 1.38 s. Accuracy
against SciPy's solve_discrete_lyapunov is unchanged (residuals at rounding level up to a largest root of 0.99999).
Derivatives match finite differences and agree between forward and reverse mode (fast tests), and are zero, not NaN, where
the covariance does not exist.

**38. Why SMC fails with many unknowns, as far as found; SMC is left unchanged pending a design decision.** Evidence on
Gaussian targets with a known marginal likelihood (`experiments/smc_dimension_study.py`, `tests.infer.targets.NormalMean`, 2,000
particles, 3 seeds): the log marginal likelihood is right to within 0.4 up to 50 unknowns, then +27 to +29 too high at 100 and
+4 to +21 at 200, while posterior means stay within 0.08 posterior standard deviations. Found, one change at a time (scratch
experiments, recorded in the audit report; 100 unknowns and one seed unless stated):
- *Not the adaptive temperatures:* fixing the schedule from an earlier run gave +27 to +31 (4 seeds).
- *Not the moves' validity:* BlackJAX's HMC move left exact draws of the tempered posterior unchanged (spread 100.00 against
  100), and one SMC step from exact draws kept the spread within 0.3%.
- *The trajectory length:* the step size settles near 0.65 to 0.85, so 5 leapfrog steps make a trajectory of 3.3 to 4.3, close to
  half the orbit period (pi) of a normal posterior in the mass matrix's units. A move then nearly reflects each particle through
  the centre and keeps its distance from it: after 5 moves that distance's correlation with its starting value was 0.87 (0.00 for
  a trajectory of 1.5). The acceptance rate swings between 0.4 and 0.95 as the step size crosses this, so the step-size rule
  oscillates. The cloud ends up 3 to 10% too close to the centre (squared standardised distance) and each step's increment
  comes out +0.1 to +0.6 too high. With the exact mass matrix and a fixed step: a 3.25 trajectory gave -17 to -33 (high
  variance), a 1.5 trajectory -0.07 to -0.23 (3 seeds each).
- *A random trajectory length is not enough:* drawing each move's number of leapfrog steps uniformly from 1 to ceil(pi / step
  size) gave -1.73, -2.37 and +0.22 at 100 unknowns and within 0.7 at 1 to 50, but +39 to +47 at 200 (3 seeds), worse than now.
  At 200 the cause is the mass matrix copying each unknown's spread from the particles: with the exact mass matrix, or the
  particles' spread averaged over unknowns, the same run gave -5.2, while 8,000 particles did not help (+33). A plausible reading
  (not proven): an unknown in which the cloud is by chance too narrow gets shorter moves and so stays narrow.
- *The sampled-shock route (decision 26) fails differently:* random lengths alone changed nothing (sigma_eta 0.127 against 0.232
  from the Kalman route). A full covariance mass matrix from the particles, with random lengths, gave 0.193 with 5 moves and
  0.215 with 20 (log marginal likelihood -210.9 against -210.3): the posterior ties sigma_eta to all 200 standardised shocks,
  which a diagonal mass matrix cannot follow.
Nothing is changed in SMC: every fix tried helps one case and not another, and the remaining choices (full covariance mass
matrices, regularising the per-unknown scales, a number of moves set by a measure of mixing, or NUTS for these problems) change
every SMC result and need a decision.

**39. The Kalman filter's covariance update: switch from the Joseph form to the standard form only if the standard form
passes checks with exactly observed series (agreed in discussion 2026-11-26; checked 2026-11-26: it failed, so the Joseph form
stays).** The audit found that the standard update makes likelihood gradients 1.6 to 1.7 times faster at 20 to 50 states. The
Joseph form is in use because it keeps the covariance positive semi-definite when some series are observed exactly, where the
standard form can lose that through rounding. So the switch is made only if, on cases with exactly observed series, singular
state noise, roots near the unit circle and long samples, the standard form keeps the covariance valid and gives the same
likelihood and gradients as the Joseph form. Otherwise the Joseph form stays.
The check (scratch; the standard form written as P - U'U with U = L^-1 Z P, F = L L'): 160 cases with 2, 20 and 50 states, 1 to 49
exactly observed series, state noise of rank 1 to full, largest roots 0.99 to 0.99999, 1,000 and 5,000 periods, none or 20%
missing, starting from the stationary covariance. Required in advance: every filtered covariance's smallest eigenvalue at least
-1e-10 times its largest; likelihood within 1e-9 and gradients within 1e-7 of the Joseph form's; nothing NaN or infinite.
- *Covariance: failed.* In 11 cases the standard form broke the limit where the Joseph form did not. Worst: 20 states, 19 observed
  exactly, noise of full rank, root 0.99999, 1,000 periods. Smallest eigenvalue -1.2e-8 times the largest, and past the limit
  in 153 of the 1,000 periods, not only the first; the Joseph form's worst there was -4.5e-16. Also 50 states with 49 observed
  exactly: -7.0e-10 (full-rank noise), -6.0e-9 (rank 49).
- *Cause:* the standard form subtracts from the predicted covariance, so its rounding error is a fraction of the predicted
  covariance (at most 7.4e-13 of it in the 11 cases). Exactly observed series can leave a filtered covariance a thousand to a
  million times smaller than that, and then the same error is large next to it. The Joseph form's error stays proportional to
  its result.
  One update checked against 50-digit arithmetic (2 states, root 0.99999; the exact smallest eigenvalue is 0): Joseph +2e-19,
  standard -1.0e-11 (-1.07e-10 of its largest), and the textbook way of writing it, P - K Z P, -1.7e-11.
- *Where both fail:* with as many exact series as shocks, the filtered covariance can shrink towards zero as the state becomes
  known, and then both forms break the limit (19 cases). In one such case per size, the Joseph form did so only in periods where
  the filtered covariance was below 2e-13 (2 states), 1e-10 (20) or 5e-10 (50) of the predicted one; the standard form already
  at 1.3e-6, 5.2e-6 and 2.5e-6. With more exact series than shocks the model has no likelihood; both forms gave NaN within 7
  periods.
- *Likelihood, gradients, NaN: passed.* Likelihoods agreed to 1.8e-12 relative; gradients to 4.6e-8 of each block's largest
  entry; nothing NaN or infinite. Entry by entry, small gradient entries differ by up to 4.4e-4 of themselves; finite
  differences were too coarse to say which form is right there.
- *Speed* (gradient with respect to T, W, Z and H, vmapped over 2,000 parameter values, 150 periods): 0.73 s against 0.49 s at 2
  states, 9.1 s against 5.8 s at 20, 43.1 s against 28.6 s at 50 (Joseph against standard: 1.5 to 1.6 times). Compile times
  similar (0.4 to 1.9 s).
Revisit if gradient time at DSGE size becomes the limit. Alternative: the standard form, 1.5 times faster, with covariances
accurate relative to the predicted covariance rather than to themselves.

## General sampler (2026-11-26)

**40. The evidence from a tempering ladder uses a geometric bridge between neighbouring rungs, and standard errors come from
effective sample sizes, not from the spread of replicas.** First version: the average of the one-sided "forward" and
"backward" stepping-stone estimates. On a 5-unknown normal target with exact draws at every rung it was 0.098 below the exact
log evidence with a reported standard error of 0.021. Per pair of rungs, the forward estimates summed to an error of -0.004 and
the backward ones to -0.162. Cause: the backward average, of exp(-dbeta x ell) over the hotter rung's draws, has infinite
variance unless that rung's beta minus dbeta stays above about -1/(n x prior variance) (here -2e-4), which a ladder spaced
to even out its exchanges breaks at most pairs. The geometric bridge (exp(+dbeta/2 x ell) over the cooler rung, exp(-dbeta/2 x
ell) over the hotter) has finite variance on both sides whatever the spacing, and both sides see only places with positive
likelihood, so the reference end needs no special case. Over 8 seeds its errors were -0.059 to +0.060. Second finding: a
standard error from the spread of 4 replicas has 3 degrees of freedom and is itself too noisy (one seed gave 3.5 standard
errors by chance); the delta method with each rung's effective sample size uses all the draws. Bridge sampling likewise uses
Fruhwirth-Schnatter's (2004) error approximation. Alternative: forward-only stepping stones (Xie and others, 2011), which
also has finite variance here but uses one side of each pair.

**41. The general sampler: step rule x tempering ladder x replicas and starts x checks (agreed in discussion 2026-11-26).**
`mutatis.infer.mcmc.mcmc`. Defaults, chosen to work rather than to be fast: NUTS steps; a parallel-tempering ladder whose
spacing and number of rungs are set during warm-up from the communication barrier (non-reversible exchanges, Syed and others
2022), ending at the prior when it is proper and otherwise at a normal distribution fitted by Pathfinder (variance inflated
fourfold); 4 replicas started from Pathfinder draws; 1,000 warm-up and 1,000 recorded scans. Checks: rank-normalised R-hat
above 1.01, bulk effective sample size below 100 per replica, any divergent trajectory at the posterior rung, fewer than 2
round trips per replica, fewer rungs than twice the barrier; any finding sets `converged` False. NUTS as usually run is the
named setting `nuts` (one rung, prior starts), replacing the separate NUTS module. The evidence is a separate, optional step
(`mutatis.infer.evidence`, decision 40). SMC is kept, for comparison. Not yet changed: `estimate()`'s automatic choice
(exact regression, NUTS for sampled shocks, otherwise SMC), pending the benchmark. Alternatives: SMC with better moves; NUTS
alone, which cannot weigh separated peaks.

**42. The sampler's default settings are chosen from the problem and the hardware, and it never stops on a draw count (a
try-out, 2026-11-27, pending review of the short benchmark suite).** Asked for in discussion: as many choices as possible from
the data; stopping only by convergence tests, with a time limit that, when reached, returns the results loudly marked as
suspect; the hardware used to the full. In `mutatis.infer.mcmc.mcmc`, by default:
- *What counts as a peak* (revised 2026-11-27 after the first short suite): a climb from a prior draw (L-BFGS, then Newton
  steps) whose end point is certified: minus the Hessian is positive definite there, so the density falls in every direction,
  and half the Newton decrement, the further rise the curvature predicts, is below 1e-8. End points that cannot be certified
  are left out. The first try-out counted every optimiser end point, and reported false peaks: 2 or 3 on the strong banana and
  6 on the 21-unknown regression, from optimisations that had stopped partway (5 of the 6 had log densities of -843 to -1,023
  against -393.7 at the true peak). With the certificate: 1 peak on the bananas, the funnel and the regression, 2 on
  two_peaks_d1 (tests/infer/test_mcmc.py). On the sampled-shocks model (hidden_level_shocks_T50) no climb is certified (0 of
  1,024): climbs stall where the observation noise is tiny (sd 0.004 to 0.009) at log densities of 127 to 160, a different
  value for each start, against about -5,000 at prior draws. That fits a density that rises without bound as the noise goes
  to zero with the hidden path matching the data (likely, not proven); no peak is reported rather than a false one. The certificate needs the full Hessian, so there is no search above 200 unknowns (the same limit
  as the full mass matrix); a matrix-free certificate (Newton steps by conjugate gradients) would lift that, not built.
- *Telling peaks apart*: two certified peaks are separate if the log posterior density dips more than 2 below the lower of
  the two somewhere on the straight line between them (or is not finite there). 2 log units is a factor of about 7 in
  density: small enough to separate peaks that matter, large enough that the ripples of one peak do not count. Because only
  certified peaks are compared, a single curved peak (one highest point) cannot count as several, though the straight line
  between two of its other points can dip.
- *How much to search*: climbs in rounds spread over the processes, until there have been enough starts to find, with 95%
  probability, any peak reached from at least 1 in 10,000 prior draws (N = ln 20 / 10^-4, about 30,000) and the last round
  found no new peak; or until 10% of `max_seconds` has gone (time for compiling the climb included). The reason for sizing
  it from a detection limit rather than a fixed count: the number of starts then says what the search can promise. With N
  starts, a peak whose catchment (the prior draws from which a climb reaches it) holds a share p of the prior is missed by
  every start with probability (1 - p)^N, at most exp(-p N); so a peak with p of at least ln 20 / N is found with 95%
  probability. Every result states it: "searched N starts: a peak reached from fewer than 1 in M prior draws could have been
  missed" (M = N / ln 20), or that there was no search. The narrow peak of two_peaks_d5 holds 1 in 8,800 prior draws, so
  30,000 starts find it with about 97% probability; in 20 dimensions it holds 1 in 9 x 10^13, beyond any search from prior
  draws, and the statement says so. Cost, measured: 30,000 climbs took 10 s on two_peaks_d1 in one process (climb
  compiled once, 2.6 s), 8 s in 8; about 0.2 to 0.6 ms a climb on the cheap targets, 30 ms on the 21-unknown regression, and
  0.4 s on the forward-looking model (whose climb takes 28 s to compile), where the 10% cap, not the count, ends the search.
- *Ladder or not* (replaced as the default by decision 43; kept as `rungs="decide"`): plain chains if the search found one peak or none; the ladder (as decision 41) if it found several, with the
  replicas started round robin over the peaks. During warm-up without a ladder, the ladder is switched on (and warm-up
  restarts from the chains' positions) if the chains' window means lie in separate peaks by the same valley test, or if
  after 1,000 scans of slow windows they still disagree (R-hat over the window above 1.05). Only during warm-up, so that no
  kept draw comes from a sampler that was still changing. Rung count and spacing: as decision 41.
- *Mass matrix*: full (correlations included) up to 200 unknowns, one scale per unknown above that; Stan's regularisation.
- *Warm-up length*: Stan's windows, open-ended: first 75 scans, slow windows from 25 doubling up to 3,200, last 50; warm-up
  ends after a slow window (at least two) in which the chains agree (R-hat over the window below 1.05) and the automatic rung
  count has settled (changed by no more than 1 rung or 10%). Without the cap, chains that never agree (NUTS in two peaks)
  had planned windows of 13 million scans.
- *Chains without a ladder seen in separate peaks*: after a slow window in which the chains disagree (R-hat over the window
  at least 1.05) and the valley test puts their window means in separate peaks, the sampler climbs from each chain's position
  and counts the certified peaks reached. Testing the window means directly, as first tried, switched the ladder on for the
  mild banana (one curved peak) in both seeds. With `rungs="decide"` two or more peaks switch the ladder on; where no ladder
  is allowed (`nuts`, `rungs=1`) the run is reported as not converged, because such chains cannot weigh peaks, and chains
  that later all fall into one peak would pass every other test (seen in the benchmark: NUTS on two peaks in one dimension
  did exactly that once windows were capped).
- *Memory*: at most 10,000 draws are kept per chain; past that the kept draws are thinned to every second one, and every
  second scan is kept from then on (doubling again as needed). The tests are judged on the kept draws, which can only make
  them stricter; divergences and swap acceptance are counted over every scan. Without this, cheap targets that do not
  converge kept millions of draws per chain within 600 s (3.6 to 4.1 GB per run, and later steps on them took longer than
  the run).
- *Run length*: blocks of at least 100 scans, each at least half of all before it, until every unknown has R-hat below 1.01,
  bulk effective sample size at least (1 / precision)^2 = 1,600 at the default precision 0.025 (Monte Carlo error of every
  posterior mean at most 2.5% of its posterior sd, chosen by Peter so that the benchmark's accuracy threshold of 0.1 sd is
  four Monte Carlo errors), tail effective sample size at least 400, and with a ladder at least 2 round trips per replica,
  counted from the ladder's last respacing (not reset at the start of sampling; see parked item 2 on why the old count ran
  short). `max_seconds` (default 3,600, the whole run): when reached, the draws so far are returned with `converged` False, a
  `status` naming the unmet tests, and a `NotConvergedWarning` starting "NOT CONVERGED — RESULTS ARE SUSPECT"; the versions
  summary records the status and the command line prints it in a banner.
- *Chains and cores*: one replica per usable CPU (at least 4, at most 64), each group of replicas in its own process pinned
  to its own CPU (`mutatis.numerics.parallel`); 4 in this process when there is one CPU; 64 in this process on a GPU or TPU (a
  rule of thumb, not measured). Measured on 8 CPUs (4 cores with 2 threads each): in one process, vmapped chains do not
  spread over the cores (time per chain-step flat from 1 to 64 chains, CPU over wall time 1.0); splitting them over XLA host
  devices in one process was slower than one device for a Kalman-filter likelihood (4 chains on 4 devices 1.0 s, against
  0.17 s for one chain alone), because its small linear-algebra calls contend between threads (a loop of 2 x 2 Cholesky
  solves: 4 devices from one thread 4 times as long as one, from 4 threads 6 times); separate pinned processes ran at full
  speed (one chain 0.17 s alone; 7 or 8 at once 0.23 to 0.42 s each).
  Programs are compiled once, in the main process, and sent compiled (`jax.experimental.serialize_executable`); the search's
  climbs and the Pathfinder runs go through the same processes. The first try-out sent each worker a `jax.export`ed program
  to compile itself, and a whole run with 6 workers was no faster than with one process. Measured cause, on the forward-
  looking model: export 4.9 s, then compiling took 17 s in one pinned worker and 29 s in each of 6 compiling at once, against
  12 s in the unpinned main process. Not the warm-up windows: chunks always have 25 scans, so a run with one rung needs one
  program. Loading the compiled program takes a worker 0.5 to 0.8 s, and it gives bit-identical results. Two things the
  workers need: LAPACK loaded before the first call (JAX loads it when it compiles a linear-algebra call; a worker that only
  loads compiled programs crashed without it), and programs compiled with JAX's persistent compilation cache bypassed (a
  program loaded from the cache is sent incompletely, and fails in the worker with "Function ... not found"). So with
  workers there is no reuse of compiled programs between runs; in one process the cache is used as configured.
  Whole runs (max_seconds 600, as in the benchmark), one process (4 chains) against 8 (8 chains):
  normal_means_d10 69 s against 28 s (search 58 s for 30,200 starts against 18 s for 32,704);
  hidden_level_shocks_T50 92 s against 57 s (search stopped by its 60 s cap after 15,824 starts, against 32 s for 32,704);
  forward_looking 195 s against 142 s (search capped at 60 s either way: 64 starts against 192; sampling 67 s against 35 s
  for more draws, about 2.5 times the throughput; warm-up 44 s against 26 s). The rest is serial: compiling the climb (28 s
  on the forward-looking model), Pathfinder (13 s) and chunk (12 s) programs in the main process, one after another; and
  sampling speeds up by about 2.5, not 8, because 8 CPUs are 4 cores with 2 threads each and each chunk waits for the
  slowest worker. Not yet tried: compiling the programs side by side while the search runs.
- The stopping rule is a parameter of the one sampling loop: a fixed-length rule exists only for the unit tests of the
  ladder's machinery, which compare against formulas for fixed lengths.
- *The convergence diagnostics* (R-hat, bulk and tail effective sample sizes) are computed in NumPy
  (`mutatis.infer.convergence`), a port of BlackJAX's that matches it to 1e-9 on independent, autocorrelated, tied, stuck
  and constant draws (tested). BlackJAX's JAX versions compiled afresh for every new number of draws, about 11 s a call
  (7 s under `jax.jit`), which made the checks after each block cost more than the sampling on cheap targets; NumPy takes
  milliseconds.
Named settings: `nuts(problem, key)` (one rung, prior starts, 4 replicas) and the previous default as `mcmc(rungs="auto",
starts="pathfinder")`, both with the same stopping. `estimate()`'s automatic choice is still unchanged (parked item 2).
Alternatives: a fixed draw count (rejected in discussion); one replica count for all hardware; running chains on several XLA
devices in one process (slower for the Kalman filter, as measured).

**43. The default sampler always uses a ladder, and keeps the peak search (agreed in discussion 2026-11-27, after the short
benchmark suite).** In `mutatis.infer.mcmc.mcmc`, `rungs="auto"` is now the default; decision 42's rule (a ladder only if
the search finds several peaks, or warm-up sees the chains in separate peaks) stays available as `rungs="decide"`. Why:
correctness before speed. In the short suite (`benchmarks/samplers/results/short-3`, 38 runs per method), decision 42's rule
was confidently wrong on 5 runs: the 20-dimension narrow peak twice (every method was), the 5-dimension narrow peak once
(both peaks found and a ladder used, but weights 0.25 / 0.75 against 0.3 / 0.7, in a run that stopped as converged after
1,025 draws per chain), and each banana once. On the bananas the certified search rightly found one peak, so there was no
ladder, and plain chains passed every convergence test with the spread 13 to 14% too narrow (with 186 to 450,900 divergent
trajectories, which the tests do not count); in the run before, false peaks had switched the ladder on and all four banana
runs were right. On the held-out Inference Gym targets (`results/held-out-2`) the same rule was confidently wrong on the
banana (one seed of two), Brownian motion with unknown scales (both seeds: the observation noise's mean off by 0.26 to 0.32
sd, the scales' spread about 20% too narrow) and the small stochastic volatility model (both seeds, in the spread of one
quantity with a Cauchy prior, whose reference spread may itself be off). A ladder always (decision 41's default) was
confidently wrong in short-3 only on the 20-dimension narrow peak. Cost: a ladder in every run, about 1.75 times decision
42's total run time in short-3 (2.6 h against 1.5 h); where the prior is much wider than the posterior the ladder needs
many rungs (barrier 22 on 50 normal means, about 47 rungs), and on two short-suite targets warm-up did not finish in 600 s
(open: how many rungs, and where the ladder starts; parked item 2). The search is kept: it puts the starts on the peaks found
and states its detection limit, at a cost of at most 10% of `max_seconds`. When this was decided, the search with a ladder
always had not been benchmarked together; the short suite is rerun with it, against the same with the ladder from a fitted
normal (`reference="fitted"`). Alternatives: decision 42's rule with divergent trajectories also switching the ladder on
(not tried; it would switch it on for the sampled-shocks model too, where the ladder takes about 4 times as long); a ladder
always without the search (decision 41).

**44. The exact regression formula works block by block, each block with its own sample (agreed in discussion 2026-11-27, for
Read's Restriction (6)).** `mutatis.infer.regression` reads each block's errors from its own equations at the data, with its
shocks set to zero, instead of from the solved model's one-step-ahead errors. Conditions, each checked numerically on the model:
every variable can be read from the data; within a block the errors are linear in coefficients with flat priors and every
equation uses the same regressors; each block's errors have a covariance parameter of their own (Jeffreys or inverse Wishart)
and are independent of other blocks'; each block's equations give its outputs one for one, and no blocks depend on each other's
current values in a circle (so the change of variables from errors to data has a Jacobian of one); anything else leaves the
likelihood unchanged. A block uses the periods in which every value it needs is present; a variable with missing values must be
an output of one block, used by it only in the current period and by no other block, so that leaving out that block's periods
drops exactly the missing values' densities. A VAR is the one-block case (all earlier tests unchanged). Checked: with a series
missing in 40 of 159 periods, the product of the block densities equals the Kalman filter's likelihood of the whole model to
1e-8, for a VAR with a survey block and for a chain of two single-equation blocks (MARTIN's kind of model); for Read's model the
VAR block (140 quarters, 32 regressors) and the proxy block (1994Q1 to 2018Q4, 100 quarters, 36 regressors) match his own
construction to 1e-12. The same mechanism is meant for *isolate* (stage 5) and MARTIN's equation-by-equation estimation
(stage 6). Alternative: a special path for a first-stage regression, rejected as model-specific.

**45. Ranges whose restrictions involve several columns of the rotation come from a search over rotations.** When the exact
one-column method does not apply, `mutatis.infer.identification.rotation_bounds` finds each bound by a log-barrier method with
Newton steps on the rotations themselves (local coordinates Q cayley(theta), re-centred after each step; positive curvature has
its sign flipped), from the best few of 20,000 random rotations that satisfy the restrictions, or, if none does, from a first
phase that maximises the smallest restriction value. Restrictions and quantities linear in the rotation (every SVAR restriction
met so far) are fitted as matrices per draw, so the search is compiled once. Checked against the exact one-column method where
both apply (agreement to 2e-12, never outside), against an exact reduction of Read's proxy restrictions to a convex problem in
the first column (an orthonormal completion with |a'q_j| <= a'q_1 exists exactly when a'q_1 >= |a| / sqrt(n)), including which
sets are empty, and on a set holding about one rotation in a million (found by the first phase). It replaces the earlier
SLSQP prototype (`optimised_bounds`), which used the matrix exponential and recompiled for every call. A bound can still be
missed where every start leads to a lower local best, and on Restriction (6) it was (decision 53 adds a second search); an
allowed set too small for the search is reported as empty.

**46. Read's published results for Restriction (6) come from replication code that pairs the proxy with the wrong quarters; the
demonstration follows the paper, and the stage 1 test reproduces his figure by giving the same pairing as data.** In
`mainfile_proxy.m` the proxy is first shortened to its 100 values (`proxy = proxy(~isnan(proxy))`), and the next line selects
the VAR's rows with `YY(~isnan(proxy),:)`: a mask of 100 true values, which MATLAB applies to the first 100 of the 140 rows. So
the first-stage regression pairs the proxy for 1994Q1-2018Q4 with the VAR's values for 1985Q1-2009Q4, 36 quarters earlier. The
paper describes the aligned regression ("use the sample over which the proxy is available to estimate the first-stage
regression"). Evidence: a line-by-line NumPy port of his code (`mainfile_proxy.m`, `drawQ0.m`, `genVMA.m`; a scratch script,
not kept), 400 draws: aligned, plausibility 0.83 and impact responses cash rate 0.28, GDP -0.20, TWI 2.42, as our model gives
(0.876; 0.287, -0.195, 2.40); misaligned, plausibility 0.40 (20,000 rotations per draw) and cash rate 0.16, 0.21, 0.20, 0.23 at
horizons 0 to 3, GDP -0.16 and -0.31 at 0 and 8, against his figure's 0.15, 0.19, 0.20, 0.23 and -0.14, -0.30, and the paper's
plausibility of "around 45 per cent". Through the generic path, with the proxy moved 36 quarters earlier in the data (the same
pairing), all 252 conventional statistics of his figure 6 agree within sampling error and the plausibility is 0.454; aligned,
101 of 252 disagree. The model in `demos/read2022/edits/restriction6.yaml` pairs them as the paper describes; the test gives
the published pairing as data, so it checks that our machinery reproduces his published numbers. Fewer rotation tries per draw
were ruled out as the cause first: they lower the plausibility (0.45 at about 70 tries) but leave the responses unchanged.

**47. A specification's restrictions truncate the prior, in every sampler.** Until now only the exact regression formula applied
restrictions (to the unknowns the likelihood ignores); every other sampler silently ignored them, and so did the formula for a
model without such unknowns. Now the posterior problem evaluates them (`PosteriorProblem.restriction_values`): the log prior is
minus infinity wherever one fails, `draw_prior` draws until all hold (at most 10,000 tries per draw), and the regression formula
drops the draws that break restrictions on what it estimates. The ranges step uses the same evaluation. The truncated prior is
not renormalised, so a marginal likelihood computed with restrictions leaves out log P(restrictions hold under the prior).
Checked on the forward-looking toy with a restriction on the price's response (`tests/infer/test_restrictions.py`): the log prior
is unchanged where it holds and minus infinity elsewhere, prior draws follow the truncated prior, and by SMC the restricted
posterior is the plain posterior cut down (medium tier); and on a VAR whose restriction involves only its coefficients.
Alternative: refusing to run when a sampler cannot apply restrictions (safe, but leaves restricted models without a sampler).

**48. Ranges with any sampler (agreed in discussion 2026-11-27).** For a model the exact regression formula does not cover,
whose only unknown without a prior is a rotation the likelihood ignores (checked at prior draws), and whose other unknowns have
proper priors: those are sampled by the chosen sampler with the rotation held fixed and the restrictions left out, and for each
of `n_draws` posterior draws the ranges are computed as the formula computes them (`mutatis.infer.restricted.ranges_posterior`;
`estimate()` routes there). Checked on a forward-looking model whose two shocks are mixed by a rotation with no prior: the
bounds of the price's response equal the closed form rho^h sqrt(S11) / (1 - a rho) and 0 at every draw, to 1e-9. Ranges over
unknowns that are not rotations remain unsupported.

**49. Stage 2's textbook model is Herbst and Schorfheide's small New Keynesian model (agreed in discussion 2026-11-27).**
`demos/herbst_schorfheide2016`: the model of "Bayesian Estimation of DSGE Models" (Princeton University Press, 2016), chapters
1.1 and 4, written from the book's equations and the authors' public code (none of their files is copied), with their data
downloaded from the book website by the manifest (no licence for redistribution is stated). Checked against the authors' own
code, run in Octave 10.3: the log-likelihood and the log prior density at two parameter points agree to 1e-12
(`reference/likelihood.csv`). The model is also written in Dynare's language (`model.mod`); Dynare 6.5's first-order solution
of it at the authors' posterior mode agrees with ours, all 56 coefficients to 1e-10 (`reference/dynare_solution.csv`). The
posterior from the default sampler agrees with the authors' random-walk Metropolis-Hastings run, 200,000 draws in Octave
(`reference/posterior.csv`): every parameter's mean and standard deviation within 5 standard errors of the difference (the
largest, 1.2 for a mean and 2.7 for a standard deviation), in 35 minutes on 4 processes. Dynare 6.5 runs here from its source
release in a separate conda environment (Octave 10.3 with its statistics package; the preprocessor built from the same
release, since conda-forge's writes code for a different Dynare version; compiled helpers not built, Dynare's own Octave
fallbacks standing in, enough for first-order work). Nothing of Dynare is in the repository.

**50. Nonlinear models are solved to first order around their steady state, found from values the specification gives.** A
block may state `steady_state` values for its outputs: expressions in parameters and in the values given before them, where
Newton's method starts (`mutatis.numerics.rootfind`, derivatives through the implicit function theorem). The linear solve then
takes its derivatives at that point instead of at zero, with the constant f - (A + B + C) x_ss, so linear models are unchanged
and a nonlinear model's solution rests at its steady state; observation equations are linearised at the same point. Every
solution is therefore linear for now, and the choice of route no longer asks whether the equations are. Checked: a growth model
k = (1 - delta) k(-1) + s k(-1)^alpha + e against its closed form (steady state, persistence, linearised log observation, and
the derivative of the steady state with respect to s); a real business cycle model whose Euler equation takes the expectation
of a nonlinear expression, against Dynare 6.5 (steady state and solution, 20 values to 1e-9). Not yet: `steady_state` in
template blocks; nonlinear models with outside variables.

**51. Dynare files are imported through Dynare's own preprocessor (`mutatis.io.dynare`).** The preprocessor (GPL, a separate
program found from $MUTATIS_DYNARE_PREPROCESSOR or the path) writes the parsed file as JSON, which becomes a specification: one
block holding every equation (a Dynare file does not say which equation determines which variable); leads x(1) as E(x(+1)),
the same to first order; parameters fixed at the file's values or given its `estimated_params` priors (beta, gamma, normal,
uniform, and the inverse gamma for standard deviations, whose (s, nu) are found from Dynare's mean and standard deviation);
`steady_state_model` or `initval` as steady-state values; `varobs` as data series of the same names, with the measurement
errors the shocks block declares. Checked: the imported real business cycle model solves as Dynare does and as the
hand-written specification does (to 1e-12); the imported Herbst and Schorfheide model gives the authors' log-likelihood (to
1e-12) and log prior density (to 1e-8, through Dynare's mean-and-sd form of the inverse gamma). Not yet: leads beyond one
period, auxiliary variables, shocks given by variances or correlations, shifted priors.

**52. Two smaller additions for stage 2.** The prior family `inverse_gamma_sd(s, nu)`, a standard deviation whose square is
inverse gamma (Schorfheide's IG(s, nu), Dynare's `inv_gamma_pdf`), tested against SciPy and the authors' formula; and data
manifests for CSV files with no date column (`first_date`: rows are consecutive quarters from it).

**53. The search over rotations also treats the restrictions as a penalty that hardens step by step (agreed in discussion
2026-11-27).** On Restriction (6) the barrier search of decision 45 fell short of the exact bound on 25 of 504 bounds (3
posterior draws, 84 responses, both ends), by up to 11% of the range's width. There the extreme lies where every proxy
restriction binds at once (a'q1 = |a| / 2), and a barrier, which keeps every step allowed, pushes the search away from such
places: all 232 allowed starts of one draw ended at the same lower local best. (Read's own method for this set, the smallest and
largest response over 5,000 random allowed rotations, falls short by 10% of the width on average; his paper's Appendix A.2 says
it is too narrow.) `rotation_bounds` now also runs a softened search from 16 random rotations per bound, allowed or not
(`_soften`): the restrictions become a penalty, half the sum of squares of each one's shortfall below a margin of 1e-6 (in units
of its spread over random rotations); the quantity is divided by a weight that rises from 1 to 10^8 in nine stages; the steps
are decision 45's Newton steps on rotations (`_newton_on_rotations`, now shared by both searches). The end point, inside every
restriction by about the margin, is finished by the barrier search with a small barrier, so every reported bound is attained at
an allowed rotation. For each bound the more extreme allowed result of the two searches is reported. Evidence (scratch
experiments, not kept): on the 504 bounds, SLSQP over whole rotations from 20 random starts fell short on 2 and the softened
search (BFGS, then SLSQP) on none, 94% of its starts reaching the exact bound (68% on the 25 hard ones); the built-in version
falls short on none (largest gap 4.5e-11 of the width). Tests: two random cases with proxy restrictions where the barrier search
alone falls short by more than 1e-3 now match the exact reduction to 1e-8. Alternatives, rejected in discussion: an exact rule
for proxy restrictions (specific to one kind of restriction), and accepting bounds that may be too narrow (they understate
uncertainty without saying so). The optimisation methods were reviewed together on 2026-12-18 (decision 124).

**54. Dynare files are imported as published, at full size; the housing model's likelihood equals Dynare's (stage 4, first
part).** The importer (decision 51) now handles what Gibbs, Hambur and Nodari's (2018) code uses: files included with
`@#include` (read from the model file's folder) and macro variables; model-local variables (`#`) as the block's definitions;
estimated shock standard deviations as parameters named `stderr_<shock>` with their priors; parameter values worked out
statement by statement in the file's order, as Dynare does, with values the file computes in MATLAB code (here 31, from a
steady-state solve) supplied by the caller, for example from the authors' stored results (`stored_parameter_values`); a
declared shock that no equation uses left out (as Dynare's `nostrict` does); `initval` entries for shocks ignored; and the
model read as it stands at the `estimation` statement (this file's later calibration checks reset two shock sizes).
`import_dynare_source` imports a model from a published archive described by a small YAML file; the archive is downloaded into
the data cache and nothing of it enters the repository. Data manifests gain an unnamed date column and `demean: true`
(Dynare's `prefilter=1`). Checked (`tests/test_stage4_gibbs_hambur_nodari2018.py`, slow tier): 150 variables, as in Dynare (its
7 auxiliary variables come from our own lag handling); every fixed value equals the stored `M_.params`; at the stored posterior
mode the log-likelihood (-4909.6624259464) and the log prior density equal Dynare 6.5's to 8e-11 and 1e-10. Dynare was run with
the stored parameter values (`demos/gibbs_hambur_nodari2018/reference/README.md`): its own solve of the steady state, which is
singular in one direction, moves the log-likelihood by 1.4e-6. A small file with all these features solves as the same model
written by hand, to 1e-14 (fast tier). The stored run used 99 quarters, 1992Q2 to 2016Q4, not the paper's 1992Q1 start. Not
yet: the steady state and calibration as part of a specification (the values are taken as computed); the model written as
blocks, and the step from the base model; estimation at this size (parked item 3).

**55. The root finder's derivative is our own implicit-function rule, so that a failed steady-state search stays a status.**
Optimistix's own rule raised an error ("a linear solver received non-finite input") when a gradient passed through a search
that had run off to values that are not finite, or whose root had a Jacobian that is not finite: the real business cycle toy at
a capital share of 0.98 or more, which prior draws reach, stopped SMC and NUTS (found while building stage 3). Now
`mutatis.numerics.rootfind.find_root` treats a root or Jacobian that is not finite as a failure: the status is NOT_CONVERGED,
the value is a finite stand-in (the start, with entries that are not finite set to zero), and the derivative, dx = -J^-1
(d fn / d args) dargs, is zero there. Downstream, the log-likelihood is minus infinity and its gradient not finite, which the
samplers already treat as a rejected move. Checked: first and second derivatives of a root against the closed form; a failed
search, alone and batched, gives a zero derivative without raising; SMC now runs on the real business cycle toy.

**56. The web inspector is a top layer, `mutatis.web`, started by `python -m mutatis inspect STORE` (stage 3).** It may import
every other layer; only the command line imports it, since the `inspect` command starts the server. The family-name rule
applies to it. The server is the standard library's `ThreadingHTTPServer`, GET only (other methods are refused), listening on
localhost by default; it serves plain HTML, CSS and JavaScript with no build step, and a JSON API (`/api/runs`,
`/api/runs/<key>/{model,parameters,fit,quantities}`, `/api/compare/<a>/<b>`). Each answer is computed on first request and
kept, once even under concurrent requests; static files are served only from `static/`; NaN becomes null in the JSON; a run's
key is its folder name. Everything shown is computed in Python and tested there; the browser only draws it. Alternative: a
separate entry point for the server.

**57. Each run keeps its data, as `data.npz` (dates, names, values), checked against the run's fingerprint when loaded.** The
inspector may read only the store, and `run.json` held only a fingerprint. npz rather than CSV because it is bit-exact (a CSV
round trip turns -NaN into NaN, which breaks the fingerprint check; tested). `save_result` is split out of `run`, so any
posterior can be stored through the store's own code (the fast tests store draws from the prior; no sampler runs in them);
`load_data`, `load_posterior` and `problem_of` read a run back. Runs stored before this show their summaries and priors, with a
note saying why the rest is missing. Alternative: storing the manifest's path (fails for CSV data, breaks when files move).

**58. "Fitted" means the one-step-ahead prediction of each observed series** (`mutatis.infer.states.one_step_predictions`),
from the route's estimate of the state one period earlier, with that period's shocks and measurement errors at zero: kalman,
the filter's predicted state (`routes.kalman_run`, now shared by the likelihood, the smoother and this); read_off, the state read
exactly from the data; sample, the state the sampled shocks imply (drawn given all the data, which the page says). Shown as
the median and a 90% band over 200 posterior draws spaced evenly through the stored draws; draws with no usable solution are
dropped and counted. The band is parameter (and, when sampled, state) uncertainty only, not next period's shocks; including
those would need a particle filter whenever shocks are not normal. Alternative rejected: smoothed values, which equal the data
for any series observed exactly.

**59. Priors against posteriors, element by element.** The posterior is a 40-bin histogram of the stored draws in the
parameter's own values. A prior that acts element by element and needs no estimated parameter is drawn as its exact density on
a 121-point grid; any other proper prior (the even prior over rotations, inverse Wishart, a prior with estimated arguments) as a
histogram of 4,000 draws (`draw_prior`); flat and Jeffreys priors are not drawn, with a note. The axis is the posterior's
0.1-99.9% range plus 15% each side, widened to the prior's central 96% unless that is more than 12 times wider (then flagged),
clipped to allowed values. Up to 16 elements get a panel each, a matrix parameter laid out as its matrix; larger ones (the
SVAR's 64 lag coefficients) become a filterable table with a small chart per row. The summary numbers come from
`summary.json`, as `compare` prints them.

**60. Equations are written as LaTeX in Python from our own expression trees (`mutatis.spec.latex`), not with sympy.** Sympy
reorders terms and has no notion of time shifts or expectation terms. Variables carry the period (x(-1) is x_{t-1}, E(...) is
E_t[...]); Greek names become Greek letters; brackets appear only where the order of operations needs them (checked on 400
random expressions by evaluating the LaTeX back). KaTeX 0.16.9 is loaded from cdnjs with integrity hashes; without it the page
shows the specification's text.

**61. The block graph is laid out in Python, layered (Sugiyama style).** Series that feed the model come first, observed and
restriction-only series last; blocks are placed by longest path after loops are broken (Eades-Lin-Smyth); long edges pass
through slots of their own (tested: no edge crosses a box); four barycentre sweeps order each column. One node per
specification block (a template's instances are listed in it). The same specification always gives the same layout. Known
limits: edge labels can overlap lines in dense graphs, and a loop arc can cross a box below its source in the same column.

**62. Comparing two runs** shows the edits from `diff`; which blocks, series, restrictions, shared parameters, sets and
expectations setting differ (found by comparing the two specifications directly); the second version's graph with the changed
parts marked; parameters side by side with a 90%-interval chart per row; the reported quantities both runs have, overlaid; and
both log marginal likelihoods, with the caveat about prior widths. It warns when the data differ, and says so when `diff`
refuses because the two are not versions of one model. Reported quantities also have a tab of their own for a single run.

## Stage 4 (2026-11-28)

**63. The base of the housing expansion is Rees, Smith and Hall (2015) rebuilt in full from its paper (agreed in discussion
2026-11-28).** The path is: RSH as printed (its Appendix A, with the equations the appendix leaves out filled in from the housing
model's code and marked as such), then the housing paper's revisions of that base as edits (sticky wages, price indexation, the
foreign block, the policy rule, interest parity, the productivity process, the current-account ratio, the hours weights), then
the housing edits, ending at the housing model, which is checked exactly against the imported one. RSH's code is not public and
its data have been revised, so RSH itself is matched only approximately, against its published estimates; the middle model
(RSH plus revisions) only against the three-sector impulse responses stored in the housing archive. Alternative: start from the
housing paper's own three-sector comparison model, which would make the edit list short but skip the published base.

**64. A replacement block keeps the outputs of the block it replaces; its inputs may change (agreed in discussion
2026-11-28).** `replace_block` used to require identical inputs and outputs. The housing instances of three sector equations
read things the template does not (the housing stock and a housing-demand shock; a housing investment shock instead of the
shared one), so they were refused. Now only the outputs must match, so whatever used the old block still finds them; whether
each input is produced by some block, fed by data or a calendar variable is checked with the rest of the model
(`mutatis.spec.checks`), so the edit that adds its producer may come before or after the replacement. Alternatives: give
every sector its own investment shock from the start, tied together, and untie housing's (covers only the shocks, not the
housing stock); write housing as a separate block outside the sector lists (housing would no longer be one more sector).

**65. Calibration is a kind of block: its equations hold in the long run, and its outputs are parameters (agreed in discussion
2026-11-28: targets in the specification, solved inside the model).** A block with `calibration: true` has no shocks, starting
values or time shifts; its outputs are parameters, which every block and data link may use by name like model-level ones; its
inputs are outputs of other calibration blocks; its `steady_state` entries are where the search starts. All calibration blocks
are solved together by Newton's method every time the model is solved (`mutatis.solve.calibration`), before the steady state and
the solution; derivatives pass through by the implicit function theorem, and a failed search is a status (the draw is rejected),
as for the steady state. The targets are ordinary parameters, so a target can be fixed or have a prior. Reusing blocks means that
templates over sets, `extend_set`, `replace_block`, `untie` and `diff` work on the calibration exactly as on the model: adding a
sector to a set adds its long-run conditions and its terms in sums. Holding a parameter at a calibrated value (as a model
computed once at calibrated values does, for example habit at 0.8 while habit itself is estimated) needs nothing new: the
calibration block gets a parameter of its own with that name, fixed, which shadows the model's inside that block; releasing it
is `remove_parameter`. The exact regression route declines models with calibration blocks. Second consumer: the calibrated
growth toy (`tests/models/rbc_calibrated.yaml`), whose discount factor, depreciation rate and capital come from an interest-rate
target and an investment-share target, checked against the closed form, with derivatives, holding and releasing, an impossible
target, and a template over a set that grows. Known limit: Newton's method is local, so starting values matter (the toy's
first guess of capital failed from 40 at a capital share of 0.3, and works from a rough formula). Alternatives: a separate
section of named parameter groups with their own edits (a second vocabulary for the same thing); least-squares calibration,
which would reproduce the housing model's stored values but treats equilibrium conditions like targets (rejected, option (a) of
the discussion, see `stage4-gate.md`, Section 6.3).

**66. The housing model written by hand as blocks (`demos/gibbs_hambur_nodari2018/model.yaml`), checked exactly against Dynare.**
Sectors are templates over two sets, `production` (n, m, z, h) and `priced` (n, m, h); with imports (f), the priced sectors are
the goods people buy. Each economic function is its own template (wages, technology, output, investment supply, investment
demand, capital, factor demand, the return on capital, relative prices, price setting), so a sector that behaves differently is
a small replacement of one instance: the commodity sector, which takes its price from the world, replaces four; housing replaces
three (investment supply and capital, for its own investment shock, decision 64; investment demand, for housing in utility) and
unties two parameters. The long run is 21 calibration blocks (decision 65) holding the authors' steady-state system with the
housing-utility weight Ah solved for (decision 63's option (a); the authors' system has no exact solution, `stage4-gate.md`,
Section 6.3); the search starts from the authors' values to three significant figures (from rough values Newton's method did not
converge; from the authors' values rounded to two figures it does). Checked (slow tier): with the calibration blocks replaced by
the authors' stored values, the log-likelihood and log prior density at the published mode equal Dynare's (differences 4e-11
and 3e-11); with its own calibration (Ah = 0.1077), its log-likelihood at the mode (-5004.0616) equals the imported model's with
the same long-run values put in, so the two transcriptions of the dynamics agree away from the authors' numbers too. Found:
releasing habit from its calibrated 0.8 to the estimated value leaves the likelihood unchanged (to 2e-14 relative), because
with every target met habit only rescales long-run marginal utility, which Ah and the labour weights absorb. Series the authors
compute but do not observe, the always-zero aggregate technology shock and the zero land input are left out; none affects the
likelihood. Added for it: inside a template instance, the instance's own element in a replaced instance's ports (`inve[h]`) runs
over the template's set even when the element belongs to other sets too (`h` is in both sets).

**67. mutatis takes the general route. Reproducing a paper exactly may use code that is not general, and every such
reproduction has a mutatis version beside it (agreed in discussion 2026-11-29).** In mutatis everything is estimation
(sampling) with priors, restrictions and constraints, and data with error distributions. There are no separate calibration
steps or special solves that can leave parameters inconsistent with the rest of the model: a constraint on the long run
(decision 65) is solved again with every draw. For a few papers we reproduce the published numbers exactly, or as closely as we
can, to show that we can. There we may follow what the authors did with code that is not general (their stored values, their
solver's compromise, their estimation procedure); that code lives in the tests and demonstration folders, never in the package.
Each such reproduction has a mutatis version: the same paper, as close as the general mechanisms get, with the difference
reported, which is a result in itself. So far: the housing model's reproduction puts the authors' stored long-run values (a
least-squares compromise computed once, with habit at 0.8) in place of its long-run blocks, inside its test only. Holding a
parameter at a calibrated value inside a long-run block (decision 65) is such a device too: it belongs to a reproduction,
not to a mutatis version. Where this is meant to go, later: error distributions on data, including long-run aggregates (sized,
for example, by how much those aggregates get revised), and priors or ranges on some constants that are now fixed. Alternative:
make the package reproduce each paper's own procedure (rejected: per-paper special cases in the framework).

**68. The base model's long run is computed from the shares the paper says it matched, with the other-tradeables sector's
labour and capital shares taken as 0.61 and 0.31, not the printed 0.6 and 0.32 (agreed in discussion 2026-11-29).** Rees,
Smith and Hall print parameter values (their Table 1) and the long-run shares those values imply (Table 2); their text says
public spending `g`, the foreign-asset level, the demand weights and the parameters governing exports were set to match data
shares. Found in scratch computations on a transcription of their equations (to be checked by the base model's test): solved
from Table 1 as printed, with the one level the paper does not report (the weight on hours in utility) set to hit mining's
share, Table 2 is missed by up to 4.7 percentage points (public demand 27.1% of GDP against 22.5%), because `g` is an amount,
not a share, and the share it gives depends on the size of the economy. Computing `g`, the demand weights (which sum to one) and
the world resource price from the four shares the paper matches to its data (public demand 22.5% of GDP, non-tradeables 64.0%
of value added, imports 20.6% of GDP, resource exports 40.1% of exports) leaves two numbers that no share can see (the hours
weight and the level of foreign demand for other tradeables: changing them moves no share, to 1e-14), so they are fixed as
units. With Table 1's other values, Table 2's other rows then miss by up to 0.65 points, all in investment by sector. A check
that needs none of the computed parameters (each sector's investment follows from its share of value added and its production
shares) passes for the non-traded and mining sectors and fails for other tradeables, whose capital use per unit of value added
comes out 3% too high. With shares 0.61 and 0.31, seven of those eight rows are within 0.05 points, the table's rounding, and
investment in the non-traded sector is 58.346% against 58.4 (0.054 off); no pair on a grid of 0.005 does better (the next best
misses by 0.12), so no round pair reproduces Table 2 exactly, and something else small differs too. (In discussion this was
first reported as every row within 0.05, from a value printed to two decimals; corrected the same day.) Whether Table 1 has a
misprint or the authors' code differs in a way with the same effect cannot be told without their code, which is not public. Even so, no value of the unreported hours weight makes the printed `g`, demand weights,
resource price and foreign demand reproduce Table 2 (the nearest values that do differ from them by 3 to 11 per cent),
presumably because these are amounts whose size depends on settings the paper does not print. For this model the reproduction
and the mutatis version (decision 67) share the long run, since the paper publishes nothing about it beyond Table 2.
Alternative: Table 1 as printed, with the misses above.

**69. Calibration blocks are renamed long-run blocks: `long_run: true` in place of `calibration: true` (agreed in discussion
2026-11-29).** The name suggested a separate calibration step, computed once, which is what decision 67 rules out of mutatis
versions. What the block is: equations that must hold in the long run (a long-run constraint, such as "public demand is 22.5% of
GDP"), solved with the rest of the model every time it is solved, so the parameters it computes are always consistent with every
other parameter of that draw. Renamed throughout: the field and YAML key, `mutatis.solve.long_run` (was `calibration`), `System.long_run`
and `LongRun`, the messages, and the toy `tests/models/rbc_targets.yaml` (was `rbc_calibrated.yaml`). Decisions 65 and 66 keep
the old name as written. Also, by decision 67, the housing model file is now its mutatis version: habit in its long run is the
estimated one; holding it at the authors' 0.8 is done in the test only (the likelihood at the mode is unchanged either way, to
1e-12; the housing-utility weight is 0.1079 instead of 0.1077). Alternative: keep the name and explain it.

**70. The base model written by hand as blocks (`demos/rees_smith_hall2015/model.yaml`), from its paper.** Its blocks follow the
housing model's (decision 66) block for block, with templates over `production` (n, m, z) and `priced` (n, m), so that the step
to the housing model is a list of edits. The equations are Appendix A's, with its misprints corrected (the sign of the bond Euler
equation, capital on the left of A16, capital in place at t in A4, next quarter's inflation in A9) and mining using land as the
text says; the model's equations that Appendix A leaves out are filled in from the housing paper's code and marked (value added
of the non-traded and other tradeable sectors, the export price and its Phillips curve, the investment shock process, the
public-demand series, and indexation of prices with one parameter, which the text and Table 4 have). Priors are Tables 3 and 4's
(the paper estimated the foreign block first, on its own: a procedure of the reproduction, not of this version). The long run
is decision 68's. Not yet: the measurement errors (10% of each series' variance, so they need the data). Checked (slow tier,
`tests/test_stage4_rees_smith_hall2015.py`): the model passes the checks and reads back as written; at the paper's posterior
means it has one stable solution; Table 2 as in decision 68 (computed by mutatis's long-run solve, equal to the separate scratch
transcription of the same steady state); and total hours and foreign demand only set units (changing them moves no share, to
1e-12 points, and no coefficient of the solved model, to 1e-11). Found: from foreign demand of 1.0 instead of 2.5 the long-run
search does not converge from the model's starting values, though from 2.0 to 2.6 it does: Newton's method is local
(decision 65's known limit).

**71. The step from the base model to the housing model is two lists of edits (`demos/gibbs_hambur_nodari2018/edits/`), and
applying them to the base model gives the housing model file exactly.** `revisions.yaml` (137 edits) turns the base model into
the three-sector model the housing paper compared itself with, grouped by theme as `stage4-gate.md` (Section 5.1) found them:
sticky wages with a labour-supply shock, persistent productivity growth, weighted hours, prices indexed sector by sector, the
foreign block (fixed at the authors' first-stage means), the policy rule, interest parity and the current account, the housing
paper's own long run (the discount factor from the cash rate, hours and value-added shares as targets, exports' share, sector
depreciation, mining's tiny own input in place of land), its priors, and its measurement errors. That model's code is not public;
here it is the housing model's code without its housing sector, with the non-traded sector's targets including housing's (0.64
of value added, 0.67944 of hours) and its own starting values for the long-run search (from the housing model's it does not
converge). `housing.yaml` (36 edits) adds housing: it extends the two sector lists, gives housing's entries in the vectors and
splits the targets, replaces three housing instances (rent and utility, its investment shock twice), unties two parameters,
adds the housing long-run block, its shocks and its four series. Checked (slow tier, `tests/test_stage4_gibbs_hambur_nodari2018.py`):
the result equals the housing model file (`diff` empty and the models equal; only the name is set back, since edits change a
model, not its name); the three-sector model passes the checks, and at the housing model's posterior mode without housing's own
parameters its long run is found and it has one stable solution. Changed for it: (a) `add_block` takes a template block, named
as in a model file (`"wages[j in production]"`), and writes it back the same way (before, it took the brackets as part of the
name, and writing out an added template lost the set it runs over); one parser for those names, `mutatis.spec.model.parse_block_key`,
serves the model reader and the edit; (b) the housing model's long run puts its two housing-only conditions (the investment
share, which sets the housing weight Ah, and the housing stock's value) in a block of their own, `housing_ss`, so the housing step
adds it whole (results unchanged, to the printed digits). The housing model file and the edit lists both hold the new blocks'
text: the test makes them agree. Alternative: build the housing model file from the base model and the edits, with no file of
its own (rejected: the file is what is checked against Dynare, and stays readable on its own).
Checked approximately, in scratch (decision 63's check of the middle model): the housing archive stores the authors' three-sector
model's responses of 6 variables (GDP, its growth, CPI inflation, the cash rate, the real exchange rate, foreign assets) to all 21
of its shocks over 40 quarters (`Bayesian IRFs/bayes_irfs_three_sector.mat`, at a parameter point the file does not record); its
21 shocks are this three-sector model's 21. At the housing model's mode the shapes mostly agree (correlations mostly above 0.9,
signs mostly the same) and the sizes differ, as expected from different estimates. Fitting all 44 estimated parameters to the
5,040 stored numbers did not reproduce them: the best fit found leaves a root-mean-square misfit of up to half of a series' peak
(largest for the foreign shocks, and for the real exchange rate and foreign assets), spread over every shock, so no single
equation stands out. Freeing the non-traded sector's technology, depreciation and targets as well did not move the fit (each such
step failed, probably in the long-run search). So the three-sector model is the housing paper's in structure as far as can be
judged, but it is not reproduced exactly, and why is not known: the assumed long-run settings of an unpublished model, a fit stuck
away from the best, or a structural difference are all possible.

**72. A long-run observation is a data link whose expression has no variable: it observes one number, with an error (agreed in
discussion 2026-11-29: option (b), data with an error in the likelihood, rather than a density on a quantity in the prior).** For
example `public_demand: {observes: "g_ss / y_nva_ss", error: "normal(0, 0.01)"}`, where `g_ss` and `y_nva_ss` are computed by
long-run blocks, or any expression in parameters. Nothing new was needed in the likelihood: such a link's row of the observation
matrix is zero and its constant is the model's long-run value, so its data series holds the observed number at the sample's last
date and is missing elsewhere (`Dataset.with_values`), and the Kalman filter's handling of missing values adds exactly the
error's log density at the observed number minus the model's. The last date, because the first periods may serve only to read
the starting state from the data (a first try at the first date lost the observation in a VAR; the test caught it). A data
manifest gives such numbers under `values:`, each a number or the mean of a series over the sample, taken before any demeaning.
The check requires an error distribution on such a link: to hold a long-run value exactly is a long-run block's job (decision
65), and an exact observation of a constant would make the filter's covariance singular. A consequence: a model whose other series
are observed exactly, whose shocks were read off the data, moves to the Kalman filter when it gains one. Second consumers
(`tests/infer/test_long_run_observations.py`): the growth toy with long-run targets observing its computed capital, and the
two-variable VAR observing a parameter; in both the likelihood changes by exactly that one term. With this, the soft version of a
target (decision 67's direction) is a target parameter with a prior plus a long-run observation of what it sets, or of a share
that no long-run block targets (Table 2's rows that the base model does not match, for example). Alternative: a density on a
quantity added to the prior ("priors on behaviour"), which differs in bookkeeping and in how a sampler that brings the data in
gradually treats it.

**73. No compilation cache for users (decided 2026-11-29: a cache would have to be managed); the run command offers every sampler.**
Measured on the housing model: turning a specification into a posterior problem takes 1.3 s, compiling the likelihood 8 s and its
gradient 13 s, once per process; at the posterior mode one likelihood then takes 0.15 s and its gradient 0.55 s (8 CPUs). The
tests and sampler benchmarks keep their own JAX cache (`.jax_cache`, ignored by git). `python -m mutatis run --method` now offers
`mcmc`, the general sampler of decision 43, with `--max-seconds` for its time limit; a test keeps the command's list equal to
`mutatis.infer.estimate.SAMPLERS`. The automatic choice is unchanged (parked item 2).

**74. A data manifest may assemble a dataset from several public sources; the base model's data are reassembled that way, with
substitutes where the paper's series are not public (agreed in discussion 2026-11-29).** `sources:` lists files, each pinned
by its checksum, each naming the columns it supplies (by the row of series identifiers that the ABS and the RBA print above
their data, or, for the long tables of SDMX services such as the OECD's and the BIS's, by a key column); monthly or daily data
become quarterly by a stated rule (`quarterly: mean`, `last` or `sum`); `series:` defines each data series as an expression in
those columns, the same expressions as data-link transforms, generalised from one series `x` to named ones, with
`either(a, b)` to join a series that stops onto one that starts. When an agency revises a file in place, loading fails on the
checksum, and updating it, which changes the data, is a deliberate step; a run's record keeps a fingerprint of the data it
used. Found on the way: the RBA's spreadsheets record their size as one cell, so the reader resets it. The base model's data
(`demos/rees_smith_hall2015/data.yaml`): 17 series, 1992Q1 to 2013Q4 (the paper's 88 quarters), demeaned, from the ABS (June
2026 national accounts), the RBA, the BIS and the OECD (FRED, the first choice for the foreign series, did not answer from
this machine). Its header lists every difference from the paper's data, for the write-up: foreign GDP is the G7's (the
paper's is trading partners', from the RBA, not public); foreign inflation is the OECD's G7 consumer prices, not seasonally
adjusted; foreign policy rates are the BIS's for the United States, Japan and Germany or the euro area, with Japan's taken
as zero where the BIS gives none (while the Bank of Japan's target was not an interest rate); the exchange rate is the
BIS's narrow effective rate (the RBA's index before 2023 is only in an old spreadsheet format); public demand and the sectors'
value added are sums of chain volumes, which do not add exactly, where the paper weights growth rates by shares; and the data
have been revised since 2014. The paper's own text and appendices disagree on whether the exchange rate is observed; it is.
With the data, the base model gained its measurement errors, each with 10% of its series' variance as the paper says
(without them GDP growth is an exact weighted sum of the sectors' value added, and the likelihood is minus infinity); their
sizes come out close to the housing paper's, which suggests the same rule there. At the paper's posterior means the
log-likelihood is -2471.9 (the paper does not print one to compare). Checked (`tests/measure/test_data.py`): an agency-style
spreadsheet with a monthly CSV averaged into quarters, long tables, SDMX dates, either(), and the errors for a missing heading,
a missing name and several rows per quarter; (`tests/test_stage4_rees_smith_hall2015.py`, slow) the base model's data are
complete and demeaned, with a finite likelihood. Alternative: unpinned sources, with the fingerprint kept only in each run.

**75. Worker processes are only as many as the free memory can hold, counting both loading a program and running it; programs
are unloaded when not needed; threads in one process are no substitute (measured 2026-11-29; asked for in discussion the same
day).** The first run of the general sampler on the housing model ran this 32 GB machine out of memory. Measured cause, on
JAX 0.12.1 (CPU): every worker process holds its own copy of each program, and a copy costs far more than its file. Loading
is not compiling again (the housing model's gradient program loads in 1.0 s against 20 s to compile; its Hessian in 3.6 s
against 43 s), but what it builds is large and all data, not machine code: the gradient, 6.9 MB serialized, took 261 MB in a
fresh process; the Hessian, 18 MB, 528 MB (1.0 GB at the peak while loading); the peak search's program, 89 MB, more than 4 GB.
Running a program needs its working memory as well, which XLA states when it compiles (its temporary buffers): 910 MB for the
Hessian, against 970 MB measured in one run in a fresh process (a second run adds only 20 MB: the space is reused); 7.3 GB
for the peak search, and 22.2 GB for Pathfinder (decision 76). A second run under the first form of this decision, which
counted loading only, kept 4 of 8 workers and was stopped by an outside guard at 28 GB, 40 s into the search.
So (`mutatis.numerics.parallel`):
- A program whose working memory is more than the free memory less a reserve is refused (`NotEnoughMemory`), in worker
  processes or in this one: it could not run even once.
- `Workers.load` sends a program to one process first, which measures what its copy holds once loaded and how much more at
  its peak while loading (from before the program arrives; the peak reset first). The others then load it one at a time, so
  that only one is ever at its peak: for the peak search's program, 2.9 GB while loading against 0.8 GB once loaded. If the
  free memory less the reserve cannot hold a loaded copy and its running in every other process, one loading peak, and the
  first's running, the pool shrinks to the largest number of processes the caller can use that fits, with a warning; the
  run's diagnostics record why (`process_notes`). The sampler can use any number that divides its replicas
  (each process takes an equal share); when the pool shrinks as a sampling program loads, that program is compiled again for
  the new share.
- A program can be unloaded, and reloaded later without compiling (its serialized form is kept here). The sampler unloads the
  search's program after the search (and after the chains' peaks are checked), Pathfinder's after Pathfinder, and a sampling
  program when another replaces it. A worker hands freed memory back to the machine only when asked (the C library's
  `malloc_trim`): the Hessian program after one run held 2,160 MB, dropped 1,668 MB, and 405 MB once returned.
  In the third housing run a worker held 0.96 GB with the search's program and 0.81 GB just after unloading it; after
  Pathfinder's program was then loaded, run and unloaded, 0.23 GB, about what a worker holds on starting.
- The reserve is a fifth of the machine's memory, a rule of thumb: it must cover compiling in the main process (at the peak,
  4.7 GB for the housing model's search and Pathfinder programs; 7.2 GB before decision 76) and everything else on the machine.
Threads instead of processes, so that one copy of a program serves all workers, were measured and rejected. One copy of the
housing model's gradient program, called from Python threads: 1.8 calls a second from 1 thread, 1.0 from 4, 0.5 from 8; the
same program in separate processes pinned to their own CPUs: 2.8, 10.8 and 12.3. Not Python's lock (JAX releases it while a
program runs): XLA spreads each call's many small operations over one pool of threads shared by the whole process, whose
threads spin (8 threads kept all 8 CPUs busy for 0.6 calls a second; even 1 unpinned thread kept about 6 busy, and was slower
than a pinned process, 0.54 s a call against 0.32 s). No setting helped: calls run in the calling thread, XLA's Eigen
threading off, its concurrency-optimised scheduler off (programs compiled with them). Starting JAX pinned to one CPU makes the
pool one thread, which stops the spinning (0.33 s a call) but runs every thread's calls through it, one at a time (3.0, 3.1
and 3.2 calls a second from 1, 4 and 8 threads). Sharing memory between processes is no way out either: a loaded program is
XLA's own data in each process's heap, which shared memory cannot hold, and forking workers after loading copies a process
whose other threads may hold locks. Checked (`tests/numerics/test_parallel.py`): the rule on numbers; a pool of 2 that
shrinks to 1 when the free memory holds exactly what the first needs to run a program, and keeps both when there is room; a
program needing more working memory than is free is refused, in workers and here; an unloaded program reloads without
compiling and gives the same results; (`tests/infer/test_mcmc.py`, medium) a run whose pool shrinks while the sampling program
loads gives the right posterior. Alternative: a fixed cap on processes for large models, which needs a size threshold that no
measurement supports.

**76. Programs hold less at once: what is evaluated together is evaluated in turn, where that needs less memory and gives the
same results (measured 2026-11-29; asked for in discussion the same day).** The peak search's working memory, 7.3 GB, was the
Hessian's 910 MB for each of 8 climbs run together; Pathfinder's, 22.2 GB, was 6,200 log densities evaluated together
(blackjax scores each of its 31 path points with 200 draws). Changes of implementation only, the method unchanged
(`mutatis.numerics.batching`, `mutatis.infer.mcmc`):
- `one_at_a_time(f)`: `f`, but evaluated one point at a time wherever it is batched, at any depth, with its own derivatives.
  Given to blackjax's Pathfinder in place of the log density, so blackjax is unchanged.
- `hessian(f, batch)`: the Hessian, `batch` directions at a time, padded to a multiple of `batch` (an uneven last batch
  compiles as a second copy of the code). For the housing model on one CPU: all 58 at once, 910 MB and 37.6 s; 8 at a time,
  183 MB and 32.3 s; 1 at a time, 32 MB and 56.2 s; all equal to `jax.hessian` to rounding (at most 4e-12 relative to the
  largest entry). The search uses 8.
- The search's climbs run one after another within a batch, not together, and its Newton step appears once in the program,
  not twice (XLA copies the code of every place a function is called).
On the benchmark targets, from the same 64 starts, the new search certifies exactly the same climbs, reaches the same log
densities to within 8e-9, and is faster (per batch of 8: two_peaks_d1 1.3 ms before, 0.2 after; funnel_d10 4.4 and 1.1;
conjugate_regression_n2_p4 161 and 96): together, every climb waited for the slowest. End points differ by up to 2e-4 where
the density is flat. Isolated: the batched Hessian moves them by 1e-14; running in turn moves them, through L-BFGS, which
gives a start different end points batched (as before) than alone (as now), by up to 1.3 on funnel_d10, though the log
density and its gradient are bit-identical batched or not, and a start's batched result does not depend on its batch-mates;
cause not found. The new search gives exactly what each climb gives alone.
For the housing model (58 unknowns), XLA's figures before and after: the search's working memory 7,314 MB and now 155 MB,
its serialized program 89 MB and now 63 MB, compiled in 676 s and now 368 s; Pathfinder's working memory 22,203 MB and now
52 MB, serialized 52 MB and now 42 MB, compiled in 156 s and now 164 s; this process's peak while compiling both, 7.2 GB and
now 4.7 GB. Checked (`tests/numerics/test_batching.py`): values, gradients and Hessians equal under nested batching, and a
batch of 1,000 holding 0.63 MB one at a time against 635 MB together; the Hessian in batches of 1, 3, 7 and 8 equal to
`jax.hessian`.

**77. XLA's matrix products are kept off the YNNPACK library, whose memory grows inside long calls in a process pinned to one
CPU; about 30% more time per gradient (measured 2026-11-29; investigated as asked in discussion the same day).** A third run
of the housing model, after decisions 75 and 76, loaded the search's program into 4 workers as budgeted (2.66 GB each at the
loading peak, 0.15 GB to run), then each worker grew by about 0.18 GB a second until an outside guard stopped the run at 27
GB. Reproduced in one pinned process: about 175 MB a second. The C library's own accounts (`mallinfo2`) showed memory in use
growing only about 4 MB a second, and memory freed but kept about 170 MB a second: freed memory was not reused within the call
(after the call it was). Tried on the C library's side: one memory pool (`MALLOC_ARENA_MAX=1`) delayed the growth by about a
minute; trimming every 2 s held memory to 1.2 to 2.1 GB but cost a growing share of the CPU; giving blocks of 64 or 96 KB
their own mapping stopped it (128 KB and more did not), 40% slower on L-BFGS alone, or no slower together with one pool. That
left memory held until the call ends: about 2.1 MB for each gradient of the housing model's log density, 61 kB for each value.
Taken apart: nothing held by loops, loops in loops, branches, Cholesky, solves, eigenvalues, or gradients of small loops; the
model's solution (34 kB a gradient) and starting covariance (55 kB) little; the Kalman filter's gradient all of it (2.1 MB,
and 2.6 MB with `jax.checkpoint` off, so not that). A loop of 122 x 122 matrix updates (the filter's size) held about 1 MB a
gradient, from about 90 x 90 up (64 x 64: almost none); without gradients, products whose left operand is transposed (A'P,
A'P', which every gradient of A P contains) held 0.44 MB per 99, and A P and A P' nothing. XLA compiles these products to
YNNPACK fusions (`ynn_fusion`). With `--xla_cpu_experimental_ynn_fusion_type=` (empty: none) nothing is held and nothing
piles up, with the C library's defaults: L-BFGS on the housing model stayed at 1,303 MB (against 7 to 8 GB), and the search's
program ran for 4 minutes at 954 MB in a pinned process (against 11 GB after 80 s). The holding happens only when the
process is pinned to one CPU (the same call: 0.7 MB unpinned, 72 MB pinned), and worker processes are pinned (decision 42).
Cost: a gradient of the housing model takes 0.429 s against 0.327 s, the gradients equal to 3.5e-13 relative to the largest
entry; the fast tests took 537 s against 435 s. Settled: `mutatis._jax_config`, imported by every layer before JAX is used,
adds the setting to `XLA_FLAGS` before JAX starts (a value already there is kept; if JAX started first, a warning). Checked
(`tests/test_jax_config.py`): products compile without YNNPACK; 14,850 transposed products in one call in a pinned process
hold 0.2 MB, and 36 MB with YNNPACK given them again (the control: if it stops holding memory, a later JAX has fixed it and
the setting may go). Cause inside YNNPACK not found; not reported upstream. Alternatives: YNNPACK on, with one memory pool and
64 KB mappings set for workers, and a limit on how much each call computes (faster, more machinery, and it depends on the
size of the memory held per gradient); workers not pinned (YNNPACK then holds nothing, but unpinned processes are slower,
decision 42; the combination not measured).

**78. The sampler checks its time limit about every 10 seconds, or after every scan when one scan takes longer; its draws no
longer depend on how the scans are split into calls (2026-11-29; agreed in discussion the same day).** The third run of the
housing model (8-hour limit, started 10:25, with decisions 75 to 77 in place) was still running at 20:20, 1 h 55 min past its
limit, and was stopped. The limit was checked only between compiled calls of 25 scans, and on this model one call can take
hours: NUTS takes up to 1,023 gradient steps a scan, each worker moves 7 rungs of its ladder together (so a scan waits for the
longest of 7 trajectories), and a gradient costs 0.43 s: at worst about 51 minutes a scan and 21 hours a call. Memory stayed
at exactly 11,034 MB from 12:11, when the sampling program loaded, to the stop. A change of rung count after the first warm-up
window would have loaded a new program, so the run probably never finished that window (75 scans), but this was not confirmed
directly. Settled: a call runs `count` scans (at most `CHUNK`, 25), given at run time; the places past `count` are skipped by
a branch, so one compiled program serves every size. Calls are sized from the last call's time per scan to take about
`CALL_SECONDS` (10 s), and at least one scan; a program's first call runs one scan, to measure it. Scan s draws from
fold_in(key, s), not from a split of each call's key, so the draws do not depend on the calls' sizes (checked bit for bit:
calls of 1 scan against calls of 25). Warm-up windows and sampling blocks now run exactly the scans planned, not rounded up to
a multiple of 25. As before, at least one call is made, so a run out of time still returns some draws. The same seed gives
different draws than before this change. Measured on a target made slow on purpose (five normal means, each density evaluation
also doing 40 products of 120 x 120 matrices; one process, 8 rungs, starts from the prior) with a 40 s limit: the run took
161.7 s before this change and 53.4 s after. A run can still overrun by up to one call, and a call can be one scan, which
cannot be interrupted: on the housing model, up to about 51 minutes by the estimate above. Not changed: the peak search's
batches of 8 climbs, checked only between batches (parked item 5). The underlying problem, a sampler that can need hundreds of
gradients a scan on a model whose gradient costs 0.43 s, is for the sampler discussion (parked items 2, 4 and 5).
Alternatives: reading the clock inside the compiled call through a callback to Python, which is finer but untried in programs
serialized and sent to worker processes; chunk programs compiled for several lengths, which means one compile for each length
(minutes each on this model).

**79. Warm-up estimates each rung's shape from all the chains together, and a window too short for a full matrix adjusts the
shape it was given instead of replacing it (2026-11-30; asked for by Peter after the review of that day, parked item 6).** The
flaw: the shape (mass matrix) was a full matrix for each chain, estimated after each slow warm-up window from that window's
draws of that chain alone (25 scans, then 50, 100, 200: Stan's schedule, which was made for one scale per unknown). 25 or 50
draws cannot determine a 58 x 58 matrix: fed exact standard normal draws in 58 dimensions, the estimate left 34 of 58
directions with no width from 25 draws and 9 from 50, and the sampler then sees a posterior 172 and 203 times longer than wide
(6 from 100 draws, 3 from 200). On the housing model, started at the peak with the curvature there as the shape, NUTS took
about 13 gradients a draw for 100 scans and then 1,023, the most a trajectory may take, on most scans (100 scans in 15
minutes, the next 11 in 63); with the shape never replaced, 14 throughout. Settled (`_window_shape`): the (co)variance is
taken around each chain's own mean and averaged over the chains, then regularised as Stan does (towards 1e-3 with the weight
of 5 draws), counting the draws of all the chains. With one scale per unknown that is the shape. A full matrix takes its
scales from it and its correlations from a blend of the window's and the old shape's, with weight min(1, N / (5 d)) on the
window's (N the draws of all the chains, d the unknowns): so a window with 5 draws per unknown or more decides the shape
alone, as before, and a shorter one adjusts what it was given. Every chain at a rung now has the same shape (step sizes stay
each chain's own); all of it is settled before the kept draws begin. Measured with the estimator alone, 58 unknowns, 4 chains,
exact standard normal draws, windows of 25, 50, 100, 200 and 400 scans: handed the right shape, the posterior looks 1.7, 2.1,
2.1, 1.7 and 1.5 times longer than wide (5 seeds within 0.2 of these); handed scales only for a strongly correlated truth
(4,778 from scales alone), 2,393 and 1,014 after the first two windows, then 2.1, 1.7, 1.5 (with 8 chains, 2.1 from the second
window). The weight's constant was tried at 10, 5, 3 and 2 draws per unknown: 10 keeps a right shape closest (at most 1.7) but
leaves a wrong one in place a window longer; 3 and 2 give up to 3.3 and 3.9 on a right shape. The warm-up history now records
each window's gradients. Checked (`tests/infer/test_mcmc.py`): the estimator against the regularised covariance over all
chains, and on the 58-unknown case; and a whole run on 60 correlated unknowns (a normal about 30 times longer than wide,
started in it with its covariance as the shape) that counts gradients per chain per scan in every warm-up window and in
sampling: 11 to 15 throughout, where the estimate before this decision gives 958 in the window after the 25-scan one. The
sampler's tests until then used a full matrix on at most 10 unknowns, where the same estimate wastes seconds and later windows
repair it. Not changed: a start with scales only on a strongly correlated posterior is no better than scales until a window
has 5 draws per unknown; a trajectory may still take 1,023 gradients. Alternatives: no full matrix until enough draws (the
blend is the gradual form of this); blending covariances instead of correlations (slow to forget a starting scale that is
wrong by orders of magnitude); shapes learned from gradients as well as draws (nutpie's, which needs fewer draws; not tried);
one scale per unknown, as Stan's default (the housing model's peak is about 50 times longer than wide after scaling).

**80. Chains start at the peaks the search finds, and the curvature at the main peak is their starting shape; Pathfinder is
kept only for where no peak is certified (2026-11-30; asked for by Peter after the review, parked item 6).** Before: the
search's peaks were used only to choose prior draws for Pathfinder runs, whose draws gave the starts and one starting scale
per unknown. On the housing model Pathfinder took 35 minutes on 4 workers and left chains at log densities of -5,318 to
-7,229, where the settled level is about -5,130; a climb to the peak took 9 to 14 minutes with compiling and its Hessian 2 to
4, and from the peak with the curvature there as the shape NUTS took 13 to 14 gradients a draw from the first scan. This is
also what the usual practice for these models hands its sampler: the mode and the Hessian there. Settled: a climb returns the
covariance of the normal approximation at its end point (the inverse of minus the Hessian, already computed for the
certificate). Each peak's share of the probability is taken from those approximations (height times volume; rough where a peak
is far from normal). Chains start from draws of the normal approximations at the peaks with at least 1 in 10,000 of the
probability, in turn, the largest share first; a draw where the density is not finite is drawn again, and after 10 the chain
starts at the peak itself. The starting shape is the covariance at the peak with the largest share. A fitted reference for a
ladder (needed when the prior is improper) is a normal with the mean and covariance of those approximations taken together
with equal weights, inflated 4 times as before. Where no climb ends at a certified peak, where there is no search (more than
200 unknowns), and with `starts="pathfinder"`, Pathfinder runs from prior draws as before. The timing reported as "pathfinder"
is now "starts". Checked: shares, the peaks that get chains, the starts' means and spreads, the shape and the fitted
reference's moments on a made-up search result; the default on 10 normal means starts in the posterior and finishes warm-up in
four windows with fewer than 12 gradients a draw. Known limits: chains started from draws of the normal approximation are no
more spread out than the posterior, so R-hat has less to catch a peak that is far from normal with; a peak with a tiny share
by the normal approximation gets no chain even if the approximation is badly off. Alternatives: Pathfinder from the peaks (its
draws were poor here, and it costs minutes); starts at the peak itself (chains that start together say less about agreement);
starts spread wider than the approximation (not tried).

**81. How long the peak search goes on follows from what its climbs cost; it checks its time limit between climbs (2026-11-30;
asked for by Peter after the review; takes up part of parked item 5).** Before: about 30,000 climbs or 10% of the time limit,
in compiled calls of 8 climbs with the limit checked only between calls; on the housing model one call took about an hour.
Settled: one compiled program climbs from the first `count` of a batch of 8 starts, `count` given at run time (as the
sampler's scans, decision 78); calls are sized from the last calls' time per climb to take about 10 s (one climb each until
that is known). From a start where the density is not finite nothing is tried: the start comes back uncertified with a log
density of minus infinity, for the cost of one evaluation. The search stops at 10% of `max_seconds` whatever it has found; or
when it has made the starts that find, with 95% probability, a peak reached from 1 in 10,000 prior draws (about 30,000) and
the last round found no new peak; or, once it has used 1% of `max_seconds`, as soon as it has made 16 climbs from starts where
the density is finite. So a search whose climbs are cheap still makes thousands, and one whose climbs take minutes makes 16
(which find, with 95% probability, a peak reached from 1 start in 5 or more). What every result states is unchanged: with N
starts, a peak reached from fewer than 1 in N / ln 20 prior draws could have been missed. Checked: a call for 3 climbs gives
the same as the first 3 of a call for 8; a start without a density; a search past its free time stops at 16 such starts, on a
target where half the prior draws have no density. Still open in parked item 5: whether the certificate needs the full
Hessian; the pool of workers not growing back after the search; the search's compiling (368 s for the housing model); one
climb cannot be interrupted. Alternatives: 16 climbs always (gives up cheap insurance on cheap models); a budget set against
the sampling's expected cost (not known before sampling).

**82. No ladder by default: only where the search finds two or more peaks that matter, or warm-up finds the chains in separate
peaks. Reverses decision 43 (2026-11-30; chosen by Peter after the review).** `rungs="decide"` is the default again;
`rungs="auto"` (always a ladder) stays available. A peak matters when its share of the probability, by the normal
approximation at each peak, is at least 1 in 10,000 (decision 80). Why: with a ladder every scan makes one trajectory at each
moved rung (7 of the 8 a run starts with) and each worker waits for the longest of them, so a draw costs at least 7 times as
many gradients as without, before the rungs grow; on a model whose gradient costs 0.43 s the 8-hour run of the housing model
did not get through warm-up (how much of that was the ladder and how much decision 79's flaw was not separated). What is given
up, by decision 43's own evidence: plain chains passed every convergence test with the spread 13 to 14% too narrow on both
banana targets, and were confidently wrong on three held-out targets, where a ladder always was not. The benchmark suites have
not been run with this default, nor with decisions 79 to 81, which change every method; "default" in
`benchmarks/samplers/methods.py` now means this, and decision 43's default is there as "search_then_ladder". For the
discussion (parked items 2 and 6): whether the ladder should come back as the default where it is cheap, and what should
switch it on for one curved peak. Alternatives: always a ladder with fewer rungs for expensive models (still several
gradients' cost per draw); a ladder when trajectories diverge (decision 43's untried alternative).

**83. The default convergence standard asks for a bulk effective sample size of 400, not 1,600; the likelihood itself is not
made faster yet (2026-11-30; the standard agreed by Peter after the review, to be closer to published practice).** `precision`
now defaults to 0.05: the Monte Carlo error of each posterior mean is at most 0.05 posterior standard deviations, which needs
(1 / 0.05)^2 = 400 effective draws; with R-hat below 1.01 and a tail effective sample size of 400, both unchanged, this is the
minimum that Vehtari, Gelman, Simpson, Carpenter and Burkner (2021) recommend. For comparison, the housing paper's own chains
have, by our tests, an effective sample size of 371 for the median unknown and 41 for the worst, and R-hat 1.054. The
benchmark suites keep 0.025, stated in `benchmarks/samplers/methods.py`, so their stored results and report stay comparable.
The likelihood (0.148 s a value and 0.431 s a gradient for the housing model, one CPU: the solve 41 ms, the starting
covariance 10 ms, the Kalman filter 96 ms) has two known savings, neither taken here. The filter on the 74 of 122 states that
carry anything from one period to the next or that the data load on takes 31 ms and gives the same log likelihood (difference
2.6e-11); but which states those are must come from the model's structure, which the solved model's contract does not state,
and changing a contract is for discussion (PLAN.md, rule 5). Counting the model's roots is 85 to 90% of the solve's time and
is parked item 1, which changes how failures are reported. Alternatives for the standard: R-hat 1.05, as much published work
uses (not taken: at 400 effective draws R-hat below 1.01 costs little more).

**84. The base model is recorded as estimated and compared with its paper, not reproduced; stage 4's reproduction rests on the
housing model (2026-12-02; chosen by Peter).** The criterion agreed before the first run (PLAN.md, stage 4) was that each
posterior mean the paper prints lies inside our central 80% interval, with every exception listed and explained. Estimated
jointly on our reassembled data (decision 74), with the default sampler, the model converged in 51 minutes (2,400 draws, R-hat
at most 1.009, smallest bulk effective sample size 743): 32 of the 45 printed means are inside, 13 are outside, and the
exceptions could be listed but not explained, because the paper's data and code are not public. What was tested and ruled out,
and what would settle it, is parked item 8. Why this choice: the housing model has the authors' data and code, its likelihood
equals Dynare's at their mode (decision 54) and our posterior on the reproduction matches their stored chains parameter by
parameter (parked item 7), so the claim "reproduced" can be made there and tested; the base model keeps its role as the start
of the edit path to the housing model (decision 71), with its equations checked against the paper's text and its long run
against the paper's Table 2 (decisions 68 and 70). Alternatives: ask the authors for the paper's data or code, which would
settle it in one run (still open to anyone who can); rebuild the foreign series closer to the paper's (seasonally adjusted G7
inflation, trading partners' GDP), costly and no help with the domestic exceptions; widen the criterion until it passes (not
taken: a tolerance is not loosened to make a comparison pass).

**85. The housing reproduction's test asserts that the posterior density equals Dynare's at the authors' draws; the
comparison of our chains with theirs is printed with no pass mark (2026-12-03; chosen by Peter).** The test first written
(every parameter's mean and standard deviation within 5 standard errors of the authors' stored chains, the rule of stage 2)
failed for 3 of 58 parameters, all on the standard deviation: `rho_a[m]` 0.100 against 0.029, `sd_a[m]` 0.225 against 0.161,
`housing_shocks.sd_xi_house` 0.817 against 0.561 (default sampler, 3,600 draws, R-hat at most 1.005, smallest bulk effective
sample size 1,799). The two posteriors are the same function: our log prior plus log likelihood equals the log posterior
Dynare stored beside each draw, at more than 600 of the authors' draws including the furthest out, to about 1e-9 in 5,000.
The chains differ in where they went: 2.5% of our draws have `rho_a[m]` below 0.7 (all 8 chains, 57 visits, down to 0.04, at
ordinary log-posterior levels); none of the authors' 100,000 draws does (lowest 0.78), and their chains move 0.0024 a draw in
that parameter against our 0.10, with 113 effective draws of 50,000. So the authors' chains probably under-sample the tails of
these three parameters (moderate to high confidence; not shown directly, which would take a random-walk Metropolis run at
their settings on our density). A test asking our chains to equal theirs should then fail, and its tolerance is not widened.
The exact statement, same density wherever their chains went, is deterministic and is what "reproduced" means for the housing
model; the chain comparison stays as a report beside the long run, which asserts only convergence. This qualifies the
sentence in decision 84 and parked item 7 that our posterior "matches their stored chains parameter by parameter": it does
for 55 of 58, and for the centre of the other three. Alternatives: keep the chain comparison as a known failure (a failing
test nobody can make pass); run the direct experiment first (several hours of machine time, scratch code; still open).

**86. MARTIN's data are read from the RBA's public workfile, downloaded into the cache (2026-12-03; agreed by Peter).** The
public workfile that accompanies RDP 2019-07 holds the series the published equations were estimated on (about twenty of them
replaced by simulated series in the public version). Its read-me allows "academic and personal use only", which this is. A
data manifest names the file's address and checksum, as for every other demonstration, and nothing from the file is stored in
the repository: no series, no equation text, no code. Reading it needs a reader for EViews workfiles (built:
`mutatis/measure/workfile.py`, beside the spreadsheet and CSV readers that manifests already use). Why: the
base model of stage 4 showed what data reassembled from today's public sources cost (13 differences that could not be
explained, decision 84); here the estimation data themselves are public. Alternative: reassemble from ABS and RBA sources
(rejected for that reason).

**87. Estimating equation by equation is a setting of the whole model's likelihood, not fifty separate models (2026-12-03;
agreed by Peter "for now").** With the setting on, each block's part of the likelihood is computed with the block's inputs
read from the data as given, and the whole model's likelihood is the product of the blocks' parts: one posterior for the whole
model, so responses, comparison and the inspector see an ordinary posterior. With it off the likelihood is the joint one,
which accounts for equations that determine each other within a period. A parameter used by two blocks belongs, under the
setting, to the block that estimates it; the other takes it as given. *Isolate* as PLAN.md describes it (cut a block out at
its ports and feed its inputs from data, giving a small model) stays, as a way to look at one block and for a block that has
no inputs from the rest; posting estimates back as priors stays a separate, optional tool. Why: every model of this kind is
estimated equation by equation, and the comparison this project exists for is then one switch (the same model estimated the
published way and jointly). How it sits in the posterior-problem contract is to be worked out and brought back if a contract
has to change (PLAN.md, rule 5). Alternative: a transformation that makes one small model per block, estimates each and posts
the estimates back (what PLAN.md first described; fifty results to assemble by hand, and no joint counterpart).

**88. MARTIN is written whole, in steps, from the public appendix; what "reproduced" means is fixed before anything is run
(2026-12-03; agreed by Peter).** Steps: the four-block excerpt of the specification sketches, then the core, then every
equation; a block not yet written is held on its data path. Equations that cannot be re-estimated from the public file (those
using simulated series, the one estimated by two-stage least squares, those estimated with a Kalman filter) take their
published coefficients at first. The criterion has three parts. (1) Exact, no estimation: at the published coefficients and
the workfile's data every identity holds, and each estimated equation's residuals have the standard error of regression the
appendix prints. (2) Re-estimation: for the least-squares equations that use no simulated series, our posterior peak under
flat priors equals the printed coefficients to the printed digits, every exception listed; printed standard errors are not
part of the criterion, since the workfile's estimates use robust standard errors. (3) The response to a rise in the cash
rate, computed as the public program does, is compared with the paper's published graph data and reported with no pass mark,
because the read-me says the public version will not reproduce the paper exactly. Alternative: a fixed core subset
(PLAN.md's first wording, "core equations"; kept as the second step, not the end). Amended 2026-12-03 (agreed by Peter), after
the first equation was estimated in scratch and before any test was written: part (1) is for identities only, and the printed
regression statistics (standard error of regression, R-squared, Durbin-Watson) are reported beside ours with no pass mark.
Why: the appendix prints coefficients to two decimals, so residuals "at the published coefficients" are not the published
residuals (rounding the consumption equation's constant alone moves them by as much as their spread); and for that equation
the printed standard error of regression (0.006) is not ours (0.0047) even at our own estimates, which reproduce all seven
printed coefficients and the printed R-squared.

**89. The block-by-block likelihood is a fourth route, `by_block`; a block may give its own sample (2026-12-03; how decision 87
was built, the first part).** `mutatis.infer.at_data` extends what the exact regression formula already did (decision 44:
each block's errors read from its own equations at the data) to any equations and any priors. Each block's part is the log
density of its shocks, read from its equations with every value taken from the data, plus the log of the change of variables
from those shocks to the block's own outputs; the likelihood is the sum of the parts. Nothing is solved, so the equations
need not be straight lines in their variables (an equation for the change in a logarithm works as written). Neither contract
changed: the posterior problem has one more way of computing its likelihood, and no solved model is involved. Conditions,
checked on the model: no expectation terms, no long-run blocks (for now), every variable read from the data, each block with
as many shocks as equations or none, shocks entering as a straight line, each shock in one block. A block uses the periods in
which every value its equations need is present; and `sample: {first: 1993Q1, last: 2018Q2}` on a block, new in the
specification, narrows that to the block's own estimation sample (models of this kind are published with one sample per
equation). Other routes refuse a model whose blocks give samples. A block without shocks (an identity) adds nothing; how far
it is from holding at the data is reported (`identity_gaps`), not refused, since taking the data as given is the point.
Checked (`tests/infer/test_at_data.py`): equal to reading the shocks off the whole model for the two-variable VAR and the
error-correction toy, with equal gradients; equal to the Kalman filter's likelihood for the two chains of blocks of decision
44 with 40 periods missing in one series; for two equations that determine each other within the period, different from the
joint likelihood by exactly the periods times log|1 - p q|, the term for how they determine each other; and an equation in
logs against a hand calculation. Not built yet: the joint counterpart for a model that is not linear (the same shocks, with
the change of variables taken over all blocks at once), which is the other position of the "one switch" for MARTIN;
one-step-ahead predictions on this route (the inspector's fit page); a way to find the peak under flat priors when an
equation is not linear in its coefficients (built since, decision 90; this sentence first said the samplers need priors they
can draw from, which was wrong: the general sampler takes improper priors and starts from standard normal draws).
Alternative: a transformation producing one small model per block (see decision 87).

**90. A peak method: the sampler's own search run alone, with the normal approximation at the peaks it certifies
(2026-12-03; agreed by Peter "for now", to be reviewed in the optimisation discussion, parked item 10).** `peak` is a fourth
method beside `smc`, `nuts`/`mcmc` and `exact_regression`, asked for by name. It makes the climbs the general sampler makes
before its chains (prior draws as starts, or standard normal draws of the unconstrained unknowns when the prior is improper;
each end point certified a peak or not), stops after 16 climbs from starts with a finite density, and returns draws from the
normal approximations at the peaks that matter, in proportion to their shares. Under flat priors the peak is the
least-squares (maximum-likelihood) estimate, which is what "reproduce the published coefficients" needs for equations that
are not linear in their coefficients. Every run that searched, by this method or by the general sampler, now stores each
parameter's value at the highest certified peak beside its draws (`peak` in the summary). Its climbs differ from the
sampler's in one option, `through_saddles` (parked item 10 says why): at a point where the density does not fall in every
direction they do not stop but step along the Newton direction with each curvature replaced by its size. What is certified
is unchanged, and the sampler's own search is unchanged. Checked: on a normal target the peak is the posterior mean and the
draws have the posterior's mean and spread; on a two-peaked target both peaks are found and the draws are shared 0.3 to 0.7;
on an equation in logs with two coefficients multiplied, under flat priors, the peak equals nonlinear least squares computed
separately (to 1e-6), through an ordinary run; a climb through a saddle region reaches the peak where the sampler's stops,
and an exact saddle is still not certified. On MARTIN's household consumption equation (workfile data, flat priors, the run
command with `--route by_block --method peak`) the peak reproduces all 7 printed coefficients to the printed digits; the
normal approximation's standard deviations (0.10, 0.007, 0.023, 0.17, 0.002, 0.049, 0.025) are near the printed standard
errors (0.12, 0.01, 0.02, 0.15, 0.00, 0.05, 0.03) and not equal to them, as expected if the printed ones are the robust kind.
Alternative: wide proper priors in the demonstration and the default sampler (not flat, and slow unless blocks are estimated
separately).

**91. A model that is not linear is stepped by solving its equations in every period; a scenario is variables held on paths
with shocks that adjust, written in the specification and computed through the step of any solved model (2026-12-03; built
on Peter's go-ahead for stage 6).** Two parts.
The step (`mutatis.solve.step`): for a system without expectation terms that is not linear and gives no steady state, the
solved model's step solves the period's equations for this period's variables, all at once, by Newton's method with exact
derivatives, starting from last period's values; derivatives of a step come from the implicit function theorem; a period that
cannot be solved gives a state that is not a number. It implements contract 1 as it stands (no change to the contract), with
no starting distribution: such a model starts from the data. Systems that are linear, have expectation terms or give a
steady state are solved as before. The shock and measurement-error methods every solved model needs moved to one shared
class (`mutatis.solve.noise`). Ordering the equations is not built: a speed-up, left until a model needs it. Checked: on four
toys whose equations are straight lines, a step equals the linear solve's (and its derivatives); an equation in logs and an
identity written as a quadratic, against a formula, with the derivative through the solve.
The scenario: `scenarios:` in the specification, each with a number of periods, an optional first quarter, and a list of
holds: the variable, the shock that adjusts, and its path as the baseline value times `scale` plus `add`, for a number of
periods (`{variable: NCR, adjusting: cash_rate.e, add: 1, periods: 4}`). The baseline is the model stepped with every shock
zero, from the state the data give just before the first quarter and with the outside variables from the data; or, with no
first quarter, from zero with outside variables zero, which serves models whose steps are straight lines. In each period the
adjusting shocks take the values at which the model's step puts the held variables on their paths (Newton's method on the
step; exact in one iteration for a straight-line step), so nothing anticipates what is held later. It uses contract 1 only,
which is what stage 7 needs: one definition for the SVAR, the DSGE and MARTIN. As quantities: `scenario(name, variable)` and
`baseline(name, variable)`, each a path, so a response is their difference or ratio, and a run that reports one gets it for
every posterior draw. Edits: `add_scenario`, `remove_scenario`. Checked (`tests/test_scenarios.py`): on the two-variable VAR
against the recursion, and held for one period it is the existing response to a unit shock; on the forward-looking toy the
price each quarter is what that quarter's demand alone implies; on a model in logs from a date in the data, against a
recursion written out; through a stored run, where the reported response has a spread across draws. Alternatives: paths
given as expressions in `baseline` (a third small expression evaluator; `add` and `scale` cover the published experiments);
solving the path for all periods at once with the holds anticipated (a different experiment; not what the public MARTIN
program does); a separate scenario tool per model family (what stage 7 exists to avoid).

**92. Under the block-by-block likelihood, unknowns that nothing ties together are estimated separately and their draws put
side by side (2026-12-03).** The likelihood is then a product over blocks and the prior a product over unknowns, so the
posterior is a product over groups of unknowns that share no block's part of the likelihood and no prior (a prior that names
another parameter ties the two). `PosteriorProblem.components()` finds the groups from the equations and the priors
themselves, and gives each as a problem of its own, the other unknowns held where nothing uses them; `estimate` runs the
method on each and joins the results into one posterior for the whole model: draws side by side (any pairing of independent
draws is a draw of the whole), the peak part by part, diagnostics the worst over the parts. Why: MARTIN has about 95
estimated equations; one search over all their unknowns at once would be slow and is refused above 200 unknowns, while each
equation alone has a handful. Not split: a problem on any other route, one with restrictions (they can tie anything), and
the exact regression formula, which already works block by block. Checked: two blocks with their own parameters give two
parts whose log posteriors sum to the whole's; estimated separately the peak equals the peak found at once (to 1e-5) and
the spreads agree; a model-level parameter used by one block and named in the prior of another's parameter ties them into
one part. The parts could run in separate processes; they run one after another for now.

**93. Where MARTIN's printed appendix and the public workfile's model differ, the specification follows the workfile, and
each difference is recorded in words (2026-12-03; agreed by Peter).** Decision 88 said the model is written from the public
appendix. In the first eleven equations the appendix and the workfile's own model differed in six places (a dummy's date; in
one equation the interest rate, the timing of expected inflation and the first quarter of the sample; the units of the saving
ratio; the inflation rate in the cash-rate rule), and each time the workfile's version is the one that reproduces the printed
coefficients: equation (9) as printed gives -0.29, -1.06 and -0.27 against the printed -0.28, -1.94 and -0.26. So every
equation is read against both sources. The workfile's model text and stored estimation output are read in scratch, to decide
each equation's form and sample; what goes in the repository is the specification in our own notation and, in the
demonstration's `reference/README.md`, one sentence per difference stating the fact. No equation text, series or code from
the workfile is stored (decision 86 stands). Alternative: the appendix alone (does not reproduce the published numbers, and
the reason would stay unknown).

**94. How the whole of MARTIN is written, where the appendix leaves a choice (2026-12-03).** Rules applied to all 152
equations, each a consequence of decisions 86, 88 and 93. (a) An equation the appendix prints with a shock but which holds
exactly at the data, and which the workfile has as an identity, is written as an identity: a shock whose every value is zero
has no size to estimate. (b) An estimated equation that cannot be re-estimated from the public workfile (a simulated series
in it, or another estimation method) has its coefficients fixed at the printed values, to the printed decimals; the workfile's
own full-precision values are not copied (decision 86). (c) A long-run value the appendix names but does not print (the
neutral rate's, the world real rate's, three others) is a parameter with a flat prior, so it takes the value at which that
equation's residuals average zero; the two long-run growth rates, which are recognisable in the workfile as 1.5 and 1.25
per cent a year, are fixed at those. (d) Every shock's standard deviation has a flat prior: the appendix prints none. (e) The
workfile's reporting identities (growth rates, a few ratios nothing else uses) are not written. (f) The data manifest's
sample runs to 2029Q4: the series end in 2019Q1, but the dummies and time trends the model takes as given continue, and the
scenario needs them. (g) The paper's experiment is a `scenarios:` entry with the public program's own set-up: which
variables are held, for how long, and from when. Alternatives: for (b), estimating on the simulated series (numbers with no
meaning); for (c), zero or a guess; for (f), a way to say how an outside variable continues past the data (a new part of
the specification, not needed while the workfile has the values).

**95. A block's sample may be several spans (agreed 2026-12-03; changes the specification, so it was put to discussion first,
rule 5).** `sample` on a block is one span as before, `{first: 1986Q1, last: 2018Q2}`, or a list of spans for a sample with
gaps, `[{first: 1986Q1, last: 1997Q4}, {first: 1998Q3, last: 1999Q3}, {first: 2000Q2, last: 2018Q2}]`. The spans are in
order of time and do not overlap; only the first may leave out its first quarter and only the last its last. Inside the
package a sample is always a tuple of spans (one representation; a single span is written back as it was read). The
block-by-block likelihood uses the quarters inside any span in which every value the block's equations need is present; the
other routes still refuse a model whose blocks give samples (decision 89). Why: equation (106) of MARTIN was estimated leaving
out four quarters inside its sample, and with one span two of its coefficients could not be reproduced (-0.28 and -0.07
against the printed -0.32 and -0.06; with the three spans, -0.318 and -0.063). Leaving out quarters around a tax change or a
break in a series is common in equations of this kind. Checked: read, written and compared, with seven wrong forms refused
(`tests/spec/test_model_io_and_checks.py`); a hand calculation over two spans, equal to the sum of the two spans' likelihoods
taken one at a time (`tests/infer/test_at_data.py`). Alternatives: one span with a list of quarters left out (the same
information; spans are how such samples are usually stated, and a long gap is one entry, not many); a dummy variable for each
quarter left out (gives the same coefficients, but adds parameters the published equation does not have and changes its
degrees of freedom).

**96. The flagship: shared names, two experiments, attribution within a family; its criterion (agreed by Peter 2026-12-03,
before anything was run; the `concepts:` section "for now").** Stage 7 answers "what does a rise in the cash rate do to
output and inflation?" in the SVAR, the DSGE and MARTIN. (a) Shared names: a `concepts:` section in a specification gives a
name to an expression in that model's variables, or to one of its shocks, so that one scenario and one report serve every
model (the three measure the cash rate, output and inflation differently: a percentage or a quarterly decimal; a level, a log
level or a log deviation; a price index or a quarterly rate). This changes the specification, so it was put to discussion
first (rule 5). (b) Two experiments. A, the benchmark's: the cash rate 1 point up for one quarter, then each model's own
rule. B: the same path for the whole horizon. In the benchmark's own data the cash rate still in place by the fourth quarter
is -0.05 in MARTIN, 0.47 in the DSGE and 0.97 in the VAR, so under A a difference in the GDP response mixes how the economy
reacts with how the rule moves the rate afterwards (the article says so); B removes the second. (c) Attribution, which needs
a list of edits from one version to the other with a working model at each step, is done within a family. Between families
there is no such list, so the answers are shown side by side and one assumption at a time is made the same where that is
possible (the rule, by B; expectations, by one edit to the DSGE). (d) Held paths are surprises in a forward-looking model;
a path known in advance is a different assumption and a new solve, not built. (e) The SVAR's scenario paths are under its
conventional prior. The criterion is in PLAN.md, stage 7. Alternatives: a common path held for four quarters and then each
model's rule (like for like only for the first year); a statement of the form "x per cent of the gap between two families is
due to assumption y" (not available: no path of edits between families).

**97. How shared names work, and reporting on a stored run (2026-12-03; how decision 96 (a) was built).** A specification's
`concepts:` section maps a name to an expression in the model's variables and numbers (`cash_rate: "400 * r"`,
`output: "100 * log(Y)"`, `inflation: "y[cpi] - y[cpi](-1)"`) or to one of its shocks (`policy_shock: cash_rate.e`). Rules:
(a) Adding a shared name never changes the model that is estimated. It is compiled as an observation is, a function of one
period's state, and may reach back only as far as the model's own equations already carry a variable; a deeper lag would add
to the state, so it is refused. No parameters: a shared name is not estimated. (b) It may not take the name of a variable or
a shock of the model, since it is read where those go; a parameter of the same name is no clash (the housing DSGE has a
parameter called cash_rate). (c) Where it can be used: as the variable in the quantities `scenario` and `baseline`; as a
scenario's held variable (the hold is then on the expression's value, found by the same search on the adjusting shock) and
as its adjusting shock; and wherever a quantity takes a shock. Not yet as the variable of `response` and the other
quantities. (d) Edits `add_concept` and `remove_concept`; the difference between two specifications includes them. A new
quantity, `sum_last(x, n)`, adds each period's value to the n - 1 before it along a path, counting periods before the path
as zero: with it the gap in inflation over the year is the same expression in a model that has a price level and in one that
has only quarterly inflation. Reporting on a stored run (`mutatis report`, `mutatis.versions.run.report_on`): quantities from
a stored run's own draws under edits that add scenarios or shared names, with nothing estimated again; any other difference
from the stored specification is refused, since the draws would not be that model's. Why: scenarios and shared names are
the only parts of a specification that cannot change a posterior, and the larger models take hours to estimate. Checked
(`tests/test_concepts.py`): one scenario and one report on a VAR and on a forward-looking toy, against formulas; a shared
name held in a model that is not linear; the lag rule; and a report on a stored run equal to a fresh run of the edited model.
Alternatives: renaming each model's variables to common names (changes every published specification, and units would still
differ); a table of names outside the specifications (a second place that must be kept in step with each model).

**98. Scenarios: a path that changes over time, a path taken from another scenario, and where an undated scenario begins;
summaries carry the median and count draws without a value (2026-12-03; the first two and the median agreed by Peter, the
start left to my recommendation).** (a) A hold's `add` is one number or one number for each period held, so a variable can be
1 above baseline for four quarters and then at baseline: experiment B of decision 96 needs it. (b) A hold may say
`as_in: other`, and the variable then keeps the path it takes in that other scenario of the specification, which must start
when this one does and last as long. The benchmark's exchange-rate exercise is this: the cash rate on the path it took in
the first exercise, the exchange rate at baseline. (c) A scenario with no start begins from zero when the model's steps are
straight lines or it is solved around a resting point, as before; in a model stepped by solving its own equations, where
zero means nothing, it begins as late as the data allow: the last quarter with every variable's value before it and the
outside variables' values for the scenario's length. One undated scenario file can then serve every model. Alternatives for
(c): a start date in each specification (a second thing to keep in step with the data); a date in the shared file (the
linear models' hidden states cannot be read from the data at a date). (d) Every reported quantity's summary now has its
median, and the number of draws in which it has no value, which are left out of the statistics. Why: scaled to a 1 point
rise in the cash rate, the SVAR's response is enormous in draws where the policy shock barely moves the cash rate (values
near 900 in single draws under experiment A), so its mean is not usable while its median is stable; and under experiment B
about 4 per cent of its draws give no path at all (holding the cash rate on a path with a shock that hardly moves it takes
shocks that drive the other variables into the millions, until the search for them fails). Evidence: in 600 draws the
policy shock's impact on the cash rate had a median of 0.21 over all draws and 0.03 over the 35 without a path. (e) A report
on a stored run with the specification given drops the scenarios and shared names the run itself added, so the run can be
asked about another scenario of the same name. Checked: `tests/test_scenarios.py` (a changing path and a followed path on
the VAR against formulas, with what is refused; the undated start against the same scenario dated), `tests/test_versions.py`
(draws without a value), `tests/test_concepts.py` (the median; a run asked about another scenario).

**99. MARTIN: wide priors on three long-run coefficients, and no experiment B (2026-12-04; both decided by Peter, the
priors' values my choice).** (a) In the equations for services export prices (114) and other export prices (115) the
long-run coefficients (`beta1`, `beta2`; `beta1`) now have priors normal(0, 1), normal(0, 1) and normal(0.5, 1) in place of
flat ones. Why: those coefficients enter only multiplied by the speed of adjustment `gamma`, so where `gamma` is zero the
data say nothing about them, and under a flat prior that region holds unbounded probability. The peak method found it as a
second peak, and since a peak's share of the draws is its height times its width, it took every draw of equation (114) and
95 of 200 of equation (115): `gamma` within a few millionths of zero and long-run coefficients up to tens of millions. The
model could not be stepped at 162 of the 200 draws, so no scenario could be reported over draws. With the priors there is
one region: the estimates still print as the appendix does (-0.24, -0.03, 0.76), the draws' spreads are close to the
appendix's standard errors (0.010, 0.009 and 0.087 against 0.01, 0.01 and 0.09), and the model steps at all 200 draws.
The priors are a hundred times and eleven times as wide as those standard errors, and move the three estimates by 0.00002,
0.00001 and 0.002. Alternative, not taken: have the peak method draw only from the highest peak when a prior is flat, which
changes a building block for the sake of one model. Other equations of the same form (an adjustment speed times a long-run
relation) keep flat priors: no second peak was found in them, in 16 starts each. (b) Experiment B of decision 96 (the cash
rate 1 point above baseline for four quarters, then at baseline) is not reported for MARTIN. With the cash rate pinned at
baseline and its rule switched off for good, MARTIN's output does not return: at the estimates it is 0.80 per cent below
baseline in quarter 5 and 1.36 below in quarter 20, still falling. Experiment B stays for the SVAR and the DSGE models;
between MARTIN and the others the comparison is experiment A.

**100. Attribution along a path of edits; a report computes a scenario once (2026-12-04; attribution as agreed in decision
96 (c), the details my choice).** (a) `attribute` (`mutatis.versions.run`, and `python -m mutatis attribute`) takes a model,
edits to start from, and steps, each a named list of edits applied together. The versions are the start and the model after
each step. Every version's reported quantities are summarised, and a step's movement is the change in each quantity's median
and mean from the version before, so the movements add up to the change from the first version to the last. A step is a
list and not one edit because a working model is needed at every version, and most single edits of a real expansion leave
none (a block added before the equations that use it are replaced). (b) Nothing is estimated that need not be. A version is
estimated without its scenarios and shared names, which cannot change a posterior, through the ordinary run, so a result
already in the store is used; and a step that changes only scenarios and shared names keeps the posterior of the version
before it, draw for draw. The benchmark's exchange-rate exercise is such a step after experiment A
(`demos/cash_rate_rise/exchange_rate_held.yaml`). (c) The movements depend on the order of the steps; a different order
is a different question, and nothing averages over orders (that needs every version of every order estimated). Where two
versions have different posteriors their draws are not paired, so a movement is a difference of summaries, with no interval
of its own. (d) A report computes all its quantities from one solved model and one context for each draw, so a scenario
several quantities read is computed once; before, each quantity solved the model and computed the scenario again. Found on
MARTIN: every computation of its scenario is compiled anew and leaves about 15,000 memory mappings in the process (measured:
1,140 before, 16,408, 31,564 and 46,720 after one, two and three; back to 1,246 once JAX's compiled programs are cleared),
and the operating system allows a process 65,530, so a report of three quantities on the exchange-rate exercise (two
scenarios each) stopped with "cannot allocate memory". Still so: a scenario is compiled again each time it is computed, so
one process holds about four of MARTIN's; and storing a run computes its reported quantities twice. Checked:
`tests/test_attribution.py` (a VAR by the exact formula and through the command; a model that is not linear, block by
block: each version equals running it alone, movements are the changes and add up, a scenario-only step estimates
nothing), `tests/test_concepts.py` (a two-quantity report computes its scenario once). Alternatives for (a): one edit a
step (no working model in between); a comparison of first and last only (what `compare` does, with no credit to steps).


**101. A block may have its own expectations setting (2026-12-06; agreed by Peter, the details my choice).** A block's
`expectations:` says how the expected future values in its own equations are computed; a block without one follows the
model's setting, as before. A replaced instance of a template follows its own setting, else the template's, else the
model's. A long-run block has none. The edit `set_expectations` takes an optional `target`, a block; with a target and no
scheme the block goes back to following the model. A discounting factor is still a model-level parameter. The setting goes
by whose equation an expectation is written in, not by what is expected: the world block's expectation of technology
growth follows the world block's setting. Why: the flagship's step from rational to discounted expectations on the housing
model (`demos/cash_rate_rise/discounted_expectations.yaml`). At the stored rational estimates, with nothing estimated
again, a discount of 0.9 on every expectation raises the log likelihood by 381. Split by block it is +433 for the world
block's expectations alone and -60 for every other block's alone. The world block's parameters are all fixed, and it
predicts foreign output growth a quarter ahead with a standard deviation of 0.12 where the data's is 0.62 (the errors are
beyond three predicted standard deviations in 33 of 99 quarters), so anything that widens that prediction gains, and a
discount happens to. One discount for the whole model, estimated, would be fitted to the world block and say nothing
about expectations at home. With the setting per block, `demos/cash_rate_rise/discounted_at_home.yaml` discounts
everywhere and sets the world block back to rational. Checked: `tests/compile/test_system.py` (two blocks that look ahead
under different settings; a replaced instance; a block's own setting on three models that only look back changes
nothing), `tests/spec/` (the edit, its removal, diff, reading and writing, the checks); and on the housing model the
per-block setting gives the log likelihoods that a multiplier written by hand on each expectation gives (-4444.45 for the
world block alone, -4936.78 for the rest alone, at a discount of 0.9). Alternatives: free the world block's shock sizes
first (with its demand shock five times larger, which alone raises the log likelihood by 745, the world block's discount
still gains 110); fix the discount instead of estimating it (no estimate, and the world block's misfit then only cancels if
the two parts of the likelihood separate, which was not checked); a setting per equation (finer than anything asked for).

**102. The time a run may take is not part of its key; progress is logged (2026-12-08; asked for by Peter, the details my
choice).** Changes decision 22 in one respect. A run's key still takes in the specification after edits, the data, the seed
and every sampler setting including the defaults in force, except the settings that say how long the run may take
(`BUDGET` in `mutatis/versions/run.py`: `max_seconds`). The time allowed is recorded with the run as before. A stored run
answers a request whatever the time allowed, unless it stopped short of its convergence tests and the request allows more
time than it had; then it is run again and replaces the stored one, under the same key. So a key no longer names one
result for ever: a run that did not converge can be replaced by one that had longer. Why: asking for a path of versions
with a longer limit, because its last version had not converged, estimated every earlier version again (four converged
estimations, 8 hours), since the limit was part of each key. A limit says how long to wait, not what to estimate. It was
never a setting that fixed the result either: where a run stops when its time runs out depends on the machine. A
converged run does depend on the limit in one way, which this rule ignores: the peak search may use up to a tenth of it,
so a longer limit can mean more starts. Runs stored under the old keys are not found under the new ones; a store is
brought across by renaming its folders, not by estimating again. Progress: the sampler and the store report what they
are doing through Python's `logging` (the search's rounds, each warm-up window, each check of the draws, and within a
long window or block about every ten minutes; for a run, whether it was taken from the store), and the command line shows
it on standard error. Before, a run printed nothing until it ended, and a long estimation could not be told from a stuck
one. Checked: `tests/test_versions.py` (the rule, with a stand-in for the sampler), `tests/infer/test_mcmc.py` (the
messages of a search, of warm-up and sampling, and within a block). Alternatives: keep the limit in the key and look for a
stored run that differs only in it (a search through the store at every request); leave the limit out and never run again
(a run that did not converge would then be final); a progress callback passed to every sampler (a contract change, where
logging needs none).

**103. SciPy's OpenBLAS library is told to use one thread (2026-12-12; asked for by Peter, the details my choice).**
`mutatis/_jax_config.py` sets `OPENBLAS_NUM_THREADS=1` before JAX is imported, unless the setting is there already. Why:
on CPU, JAX's factorisations, eigenvalues and solves run in SciPy's OpenBLAS, which starts a thread for every CPU when it
is loaded. The matrices of these models are small, so the threads do no useful work, and idle ones spin. Measured, each
run alone on the machine (8 CPUs): a report on 500 draws of the housing model, 32.6 s and 150 s of processor time by
default, 31.7 s and 66.5 s with the setting, the same numbers to the last digit printed; with the setting made by the
package and nothing given, 33.3 s and 66.9 s. Earlier (2026-12-04): MARTIN's estimation 6 min 7 s by default and 6 min 8 s
with one thread; a report on 2,400 draws of the housing model 5 min 50 s and 31.5 processor-minutes by default, 5 min 27 s
and 11 with one thread. Two jobs side by side with the default slowed each other more than tenfold (16 draws in 153 s,
against 12 s with one thread), which stalled two runs for three hours. The sampler's worker processes are not affected:
each is pinned to one CPU before it loads the library, which then takes one thread by itself (checked). It is a setting
for the whole process: NumPy's own copy of OpenBLAS reads the same variable, so NumPy's linear algebra has one thread too
when NumPy is imported after mutatis. The library reads the setting when it is loaded, at the first use of SciPy's linear
algebra; if that came before mutatis was imported, nothing is changed and a warning says so. Not measured: whether any
long sampling run would be faster with more threads in the main process, which only gathers the workers' results.
Checked: `tests/test_jax_config.py` (the library itself is asked for its thread count: one by default, a given setting
kept, a warning when it was loaded first). Alternatives: the `threadpoolctl` package, which sets the count at run time
whatever the order of imports (a new dependency); leaving it to whoever starts a run (the stall above).

**104. Sequential Monte Carlo is removed; the automatic choice is the general sampler (2026-12-12; decided by Peter).**
`mutatis/infer/smc.py` is gone, with the method name `smc`, the command line's `--particles`, and the SMC column of the
sampler benchmark (`benchmarks/samplers`). Where the automatic choice was SMC (proper priors, shocks not sampled) it is
now `mcmc`, the general sampler; the exact regression formula (improper priors, where it applies) and NUTS chains from
prior draws (shocks sampled as unknowns) are chosen as before. Why: no result of any demonstration came from SMC (every
stored run is the exact formula, `mcmc` or `peak`); it was dropped as a candidate for the default on 2026-11-27, after
being confidently wrong on 13 of 34 runs of the short benchmark suite at 2,000 particles, with errors that did not shrink
at ten times the particles (decision 119); it has no convergence test of its own; and yet the automatic choice still
led to it. A method that is not needed and is worse than what is used has no place in the package. What goes with it:
the log marginal likelihood as a by-product of a run. No remaining sampler sets it, so a stored run's summary and the
comparison of two runs say it is not defined, as they already did for every `mcmc` run; it is computed from the draws
by `mutatis.infer.evidence` (stepping stones with a ladder, bridge sampling without), a separate, optional step, left
as it is for now. Results stored by SMC can still be read (a posterior is draws with weights, as before), and the
benchmark's recorded SMC runs stay in its result files; a report written from them leaves them out and says how many.
Tests that used SMC as their sampler or as a reference now use NUTS chains (`tests/infer/test_restrictions.py`, one test
of `tests/infer/test_mcmc.py`); its calibration test went with it (NUTS's and the general sampler's remain). **What
this lost, found on removal:** a posterior cut by a restriction on a quantity, in a model the exact formula does not
cover, when the restriction removes most of the posterior. In the medium test of that case in
`tests/infer/test_restrictions.py` (the forward-looking toy; the restriction keeps 5% of the plain posterior, a thin
strip along the restriction's edge) SMC passed in under 3 minutes; NUTS chains from prior draws had R-hat 1.19 after
240 s, and the general sampler had not converged after 300 s. Decision 105 is the answer. Not
removed: the weights of a posterior, which every remaining sampler sets equal; they are part of what a posterior is
(stored with each run, used when draws are picked or averaged), so dropping them is a change of contract, not dead
code. Alternatives: keep SMC as a named method only (still something to maintain that nothing uses); keep it in the
benchmark alone as a baseline (the comparison is on record).

**105. A sampler's draws are kept where the restrictions hold; its convergence is judged on the kept draws (2026-12-12;
decided by Peter).** Changes how decision 104's remaining samplers meet the specification's restrictions. Before, a
sampler was given the prior cut off where a restriction fails (log prior minus infinity), so its chains had to stay
inside the allowed region at every step. Chains that move by gradients do that badly when the restriction cuts away
most of the posterior: what is left is a thin strip against a hard edge, steps that cross the edge are thrown away,
and the step length shrinks until the chain crawls (the case of decision 104: effective sample size 16 after 240 s).
Now `estimate()` gives the sampler the problem without its restrictions and keeps the draws where they hold
(`_where_restrictions_hold`), as the exact regression formula already did. The kept draws are draws from the
restricted posterior, because where the restrictions hold the two densities are the same function. The share kept is
reported as `plausibility`, as by the exact formula. Three things go with it. (1) **Convergence is judged on the kept
draws.** `mcmc` and `nuts` take `counted`, a function saying which draws the caller will use, and apply R-hat and the
bulk and tail effective sample sizes to those (`mutatis.infer.convergence.counted_diagnostics`; the effective number of
counted draws is the share counted times the effective sample size of the series "counted x (value - counted mean)"),
so sampling goes on until the kept draws are enough. Without that a run can pass every test and hold too few kept
draws: on the test case, 641 effective draws in all and 75 among the kept. (2) **The peak** a sampler reports is the
unrestricted problem's. It is reported only if it meets the restrictions, when it is the restricted posterior's peak
too; otherwise none is, and the status says so. (3) **The chains and ladder** the sampler stores are not passed on,
since they belong to the unrestricted problem and the evidence step would take them for the restricted one's. The
truncated prior stays in the posterior problem (`log_prior`, `draw_prior`), for prior draws and for anything given the
problem directly. Measured on the test case (2026-12-12, one CPU): NUTS chains 195 s to convergence with 1,102 kept
draws, the general sampler 155 s with 1,070; the mean impact response 1.7097 and 1.7101 against 1.7097 (standard error
0.0002) from 400,000 prior draws weighted by the likelihood, which is the medium test's reference now. Cost: the draws
outside the allowed region are made and thrown away, 95% of them there; a restriction that keeps a far smaller share
would need far more draws than is practical. Alternatives: soften the restriction outside the allowed region only,
sample that, and keep the draws inside (exact, and it raises the share kept, from 5% to 36% at the best width tried, but
the extra kept draws were mostly copies of each other and it was no faster per effective draw than plain keeping; it is
the same mechanism with one more setting, to add if a restriction that keeps very little calls for it); two runs, the
second lengthened by the share kept (no change to the sampler, the first run wasted); bring SMC back for this case.

**106. One sampler with settings: `nuts` is no longer a method (2026-12-12; decided by Peter).** Completes decision
104. The method `nuts` was the general sampler called with three settings (no peak search, never a ladder, 4 chains
from prior draws), offered under a second name and chosen automatically when shocks are sampled as unknowns. That rule
dated from when the alternative was SMC, which was wrong with that many unknowns (risk experiment 1). The name and the
rule are gone: the methods are `mcmc`, `peak` and the exact formula, and the automatic choice is the exact formula
where it applies and `mcmc` otherwise. Plain chains are a setting of `mcmc` (`rungs=1, starts="prior"`), as the
benchmark's "nuts" entry always was. Why: one mechanism with settings is easier to reason about and to maintain than
two names for it, and the general sampler's extras (the peak search, the ladder when chains disagree) are what guard
against a wrong answer from several peaks. Measured before the change (2026-12-12, the hidden-level toy with every
shock sampled, 53 and 203 unknowns, two seeds each, 600 s limit, suite precision): the general sampler at its defaults
was accurate and converged on all four runs, without a ladder, in 35 to 39 s; plain chains in 19 to 30 s. The
difference is the peak search (8 to 9 s at 53 unknowns, where no climb ended at a certified peak; skipped above 200
unknowns) and Pathfinder's starting points (12 to 13 s). The search's free share is 1% of the time limit, so this
overhead grows with the limit, not with the model. Not done: the settings are not yet offered on the command line,
which takes only the method, the number of draws and the time limit; that belongs with the "effort" setting still
under discussion. Alternative: keep the automatic rule for sampled shocks until more sampled-shocks models have been
tried (the evidence is one toy at two sizes).

**107. A method's settings can be given on the command line; one it does not have is an error; what `estimate()` hands
a sampler is not a setting (2026-12-12; decided by Peter).** Follows decision 106, which left the general sampler's
settings out of reach of `python -m mutatis`. (1) `run` and `attribute` take the settings a user would reasonably change
as options of their own (`--starts`, `--rungs`, `--replicas`, `--precision`, `--processes`, beside `--max-seconds` and
`--draws`), and any setting of any method as `--set NAME=VALUE`, which may be repeated (the specialist ones: the step
rule, the ladder's reference and sizes, the acceptance target, the limit for a full mass matrix). A setting given twice
is refused. (2) `estimate()` refuses an option the chosen method does not have (`SettingError`, naming the method's
settings), before anything is estimated or stored; the command line prints the message and exits with status 2.
Before, such an option failed inside the sampler as an unexpected argument. (3) `mutatis.infer.estimate.settings(method)`
is the one statement of a method's settings and their defaults, used for that check and for a run's recorded settings,
from which its key is made (decision 102). It leaves out `HOOKS`: arguments `estimate()` itself supplies, at present
`counted` (decision 105). Without that, `counted` had entered every run's settings the day it was added, and all 19
stored runs would have had other keys; found before anything was re-run, and
`test_a_run_s_settings_are_its_method_s_and_do_not_change_unnoticed` now writes the general sampler's settings out, so
that the next change to them is decided and not discovered. Not settled here: whether the numbers fixed in the sampler's
code (the R-hat limit, the tail effective sample size, the number of climbs of the peak search and its share of the
time) become settings too, and whether `processes`, which changes how the work is spread and not what is estimated,
should be part of a run's key. Alternative: an option for each of the 14 settings (a long help text for settings few
will touch).

**108. A run's parameters are summarised from its draws themselves (2026-12-12; decided by Peter).** The summary of each
parameter (mean, spread, 5%, 50% and 95% points) was computed from 4,000 draws picked at random, with replacement, from
the run's draws. That was for SMC, whose draws carried unequal weights; every sampler left gives equal weights
(decision 104), so the picking only added noise: a run with 8,832 draws was summarised from a random 4,000 of them, one
with 1,070 from each of its draws about four times over, and the parameters rested on other draws than the reported
quantities, which already used every draw once. Now both use the draws as they are when the weights are equal
(`_equal_weight_draws`), and pick by weight only when they are not (a posterior read from an older store). Runs already
stored keep the summaries they have; a new run's parameter numbers differ from what the old code would have given, by
its picking error.

**109. How the work is spread over the machine is not part of a run's key (2026-12-13; decided by Peter).** Changes
decision 22 as decision 102 did for the time limit. The setting `processes` (how many worker processes the chains are
spread over) is recorded with a run and left out of its key (`SPREAD` in `mutatis/versions/run.py`), so a stored run
answers a request that differs only in that. Why: it says how the work is done, not what is estimated, and with it in
the key a model estimated with 4 processes was estimated again when asked for with 8, hours of work for the same
posterior. Checked first (2026-12-12; the forward-looking toy at the defaults, with plain chains and with a ladder,
and a normal target; 1, 2 and 4 processes, the same seed and settings): the draws are not the same for different
numbers of processes (other draws, and in most cases another number of them), every run converged, and the posterior
means are close (1.534, 1.495 and 1.535 for one unknown at the defaults; their Monte Carlo errors were not worked out). So a run that answers for another is a different sample of the same
posterior, as a run given more time is. The key did not pin the draws down before either: the default is recorded as
"auto", which is as many processes as the machine has CPUs, and the default number of chains is one for each CPU. Why
the number of processes changes the random draws was not looked into. The 17 stored runs with this setting were renamed
to their new keys (none coincided); nothing was estimated again. Not changed: `replicas`, the number of chains, stays
in the key, although its default also depends on the machine.

**110. How strict the convergence tests are and how hard the peak search looks are settings; the search's length is a
statement of what it may miss (2026-12-13; decided by Peter).** Changes decisions 81 and 90. Seven numbers that were
fixed in the sampler's code are now settings of `mcmc`, each with the value it had as its default except where said:
`rhat` (1.01), `tail_ess` (400) and `round_trips` (2, for each chain, with a ladder) for the convergence tests;
`miss_probability`, `smallest_peak`, `search_share` (0.1 of the time limit, as before) and `search_limit` (no search
above 200 unknowns, as before) for the peak search. The peak method takes the three of them that apply to it. All have
options on the command line.

The search's length. Before (decision 81): at least 16 climbs from starts with a finite density, more for as long as
the search had used less than 1% of the time limit, up to about 30,000. So how hard it looked followed from what a
climb cost and how long the run was allowed, and the caller could not say what they wanted. Now the caller states what
may be missed: a peak reached from the share `smallest_peak` of starting draws (prior draws, or standard normal draws
under an improper prior) is to have at most the chance `miss_probability` of being missed by every climb. Each climb
starts from its own draw, so N climbs all miss such a peak with probability (1 - smallest_peak)^N, and the search makes
the smallest N that brings this to `miss_probability` or below (`climbs_needed`). The defaults are 1 in 100 and 1 in 20:
299 climbs. It goes on past that only while a round still finds a new peak, and stops sooner only at its share of the
time limit, when it states the smaller guarantee it reached. The statement in every result is now exact,
1 - miss_probability^(1/N), where it was the approximation ln 20 / N.

Two things the statement is not. It is about how many starting draws lead to a peak, not about how much of the
posterior the peak holds: a peak with most of the probability that few starting draws lead to can still be missed, and
no number of climbs from prior draws rules that out. And all starting draws count, also those where the density is not
finite (the earlier minimum counted only the others): they lead to no peak, so the statement holds as it stands.

What changes in use. A cheap model's search used to make thousands of climbs in its 1% of an hour and now makes 299;
a costly model's used to make 16 and now makes 299, unless a tenth of the time limit ends it first. The peak method
made 16 climbs and now makes 299 in each separately estimated part. Measured on the demonstration with 101 such parts
(the peak method, 200 draws, one process, through the new command-line options): 355 s with 16 climbs in each part
(`--smallest-peak 0.171`), which gave the stored run's peaks exactly, and 751 s with 299; the peaks of the two agree
to within 2.3 parts in a million for all 228 parameters that have one, and the longer search found in one part a
second peak that the shorter did not, with less than 1 in 10,000 of the probability by the normal approximation.

Stored runs. The new settings are part of a run's key, so the 17 stored runs of these two methods were renamed, each
record given the new settings at their defaults and a note. For the convergence settings that is what the runs were
judged by. For the search it is not what they did: 12 of the 17 made 16 climbs, two 24, and one each 156, 191 and 407,
so all but the last vouch for less than a run made now at the defaults would. Each run's own statement of what its
search could have missed is unchanged and says so. Alternative: record each run under the share its search did reach,
so that a request at the defaults estimates the model again; not taken, because those are hours of work each and the
draws themselves come from chains that passed the convergence tests.

Not made settings (the other fixed numbers of the sampler: what counts as a peak, the warm-up schedule and the
decision to add a ladder, and housekeeping such as batch sizes): still to be discussed.

**111. Five more of the sampler's fixed numbers are settings (2026-12-13; decided by Peter).** Follows decision 110,
which left the rest of the fixed numbers to be discussed. Now settings of `mcmc`, each with the value it had as its
default and an option on the command line: `valley` (2: two certified peaks are separate when the log density dips by
more than this on the straight line between them), `minor_peak` (1 in 10,000: a peak with a smaller share of the
probability, by the normal approximation at each peak, gets no chains and does not count towards a ladder),
`warmup_rhat` (1.05: warm-up ends once the chains agree this closely over a window), `ladder_after` (1,000: chains that
still disagree by more than `warmup_rhat` after this many warm-up scans get a ladder). The peak method takes the first
two. A fifth, `max_kept`, is the most draws kept for each chain, past which the kept draws are thinned to every second
one; its default goes from 10,000 to 50,000, and "all" keeps every draw. Why these: the first two decide how many peaks are reported and which get chains, the next two decide when a
ladder appears, and the last bounds memory and the work done on the draws afterwards (the reported quantities are
computed for every kept draw). What thinning costs, in the test that covers it (random-walk chains of one step a draw
on a normal target, 4 chains of 1,518 draws): thinned to 95 draws a chain, the smallest effective sample size is 193,
against 208 with every draw kept. Why 50,000 and not 10,000: the limit is a guard for runs that go badly, not
something a run should meet, and at 10,000 the draws themselves are small (8 chains of 10,000 draws of 59 unknowns
are about 38 MB; at 50,000, about 190 MB). What the reported quantities cost for each kept draw was not measured. No
stored run has been thinned: the largest has 8,832 draws over all its chains.

Left fixed: the lengths and tolerances of a climb (200 quick steps, 20 exact ones, 500 for the peak method, a predicted
further rise below 1e-8, certified points closer than 0.01 coincide); the warm-up schedule, which is Stan's (windows of
75, then 25 doubling up to 3,200, then 50); the number of chains and processes chosen for the machine when those are
"auto"; Pathfinder's 4 runs of 200 draws; and housekeeping (block and batch sizes, how often progress is logged).
Alternative: every fixed number a setting; not taken, because nothing yet shows a need to change those, and each
setting becomes part of every run's key. The 17 stored runs of the two methods were renamed again, their records given
the new settings at their defaults. Those are the values the runs were made with, except `max_kept`: the 14 sampler
runs were made with 10,000 and are recorded with 50,000, which gives the same draws because none was thinned.

**112. A setting given a value it cannot take is one kind of error, raised before anything is estimated, and the
command line prints its message alone (2026-12-13; asked for by Peter).** Before: a value a method refused (R-hat
limit 1.0, 1 chain) ended the command with the sampler's own error and a traceback, and a value of the wrong kind (a
word where a number belongs) failed somewhere inside the method with an error that did not name the setting. Now both
are a `SettingError` (in `mutatis/infer/posterior.py`, beside what every sampler returns), as a name the method has no
setting for already was (decision 107): `estimate()` checks each given value against the type the method states for
that setting in its signature, plain types only (`_check_types`), and the checks the sampler and the peak method make
of their own settings raise it. The command line prints the message and ends with status 2. Added with it: checks that
the numbers of rungs and of steps are at least 1, that `dense_limit` is not negative and that `target_acceptance` is
between 0 and 1, which nothing checked. Not changed: errors that are not about a setting (a method that does not apply
to the problem, a search that finds no peak) keep their own types and still end the command with a traceback.
Alternative: catch every error of the sampler on the command line; not taken, because an error from inside a run that
has gone wrong needs its traceback.

**113. Trajectories that break down are a warning a run states, told apart by where they broke, and not a convergence
test (2026-12-15; decided by Peter; settles the divergence point of parked item 2 and most of parked item 9).** A
divergence is a trajectory whose simulation breaks down. Before: the sampler counted them and did nothing else, so a
run with thousands could say "converged" with no remark. Considered: counting them against convergence, as Stan's
practice of distrusting any run with one suggests. Not taken, on the recorded benchmark runs that have a count (428
records in the short and held-out suites, some of them the same run in two suites): of 58 confidently wrong, 37 had
none; accurate runs had up to 6.3% of their trajectories break down; on the strongly curved banana one seed was
accurate at 3.3% and another confidently wrong at 1.9%; and every accurate run of the hidden-level model with sampled
shocks had some (0.1 to 0.9%). So they mark a posterior with a difficult shape and do not say the answer is wrong. A
test on them would also be one that more sampling cannot meet: their share does not fall as a run goes on, so a run
that failed it would only use up its time limit. What is done instead: a run that has any says so at the end of its
status, with their number and share, and the stored summary and the inspector carry that sentence. The count is split
in two (`divergences_outside` beside `divergences`): trajectories that reached a point where the density is not finite,
as where a model has no solution, and trajectories that broke down where it is finite. The first kind is a rejection
at an edge of the posterior, which costs work and in theory does not bias the draws; the second is the one that can
mean chains did not enter part of the posterior. They are told apart by the density at the ends of the trajectory,
which the sampler library returns (a trajectory that breaks ends where it broke); checked on a target with no density
below zero (every broken trajectory of the first kind) and on a funnel (every one of the second, bar the odd overflow
under the fixed-length step rule). No setting was added. Not done: the check proposed in parked item 9, that draws at
such an edge agree with those of a sampler that does not follow trajectories. Not fixed by this: the confidently wrong
banana runs, which divergences cannot catch; that is the stopping rule's question (parked item 2).

**114. A first answer as soon as possible, then what gives confidence in it, in the time left; the time limit is the
effort, and `search_share` is removed (2026-12-15; decided by Peter; changes the order of work of decisions 80 to 82
and 110).** Before: the whole peak search ran first, in at most a tenth of the time limit (`search_share`), and only
then the chains. On the housing model that tenth bought 44 of the 299 climbs asked for, while most of the eight hours
went unused by the search; and a run stopped by its time limit during the search or warm-up had nothing to show.
Considered and not taken: an "effort" setting (low, medium, high) moving the precision, the convergence limits and the
search together. It would have added nothing a caller cannot set, and its low level would have said "converged" by a
weaker standard. Peter's design instead: the caller gives a time limit, and the sampler races to a converged answer
and then spends what is left on confidence. As built: (1) before the chains, the first round of the search only, one
climb for each process, which costs about one climb of time; (2) if those climbs already show two or more peaks that
matter, a ladder from the start, as before; otherwise chains started at the best peak, run to the usual convergence
standard (one standard: the first answer is not judged by a looser one); (3) then the rest of the climbs asked for
(`miss_probability`, `smallest_peak`), until they are made and a round finds no new peak, or the time runs out; (4) if
they find more peaks that matter than the chains were started at, and the chains had no ladder (or a ladder whose
reference was fitted to the peaks known then), the chains are run again with a ladder across all the peaks, started
as it would have been had the search found them first, and the search then goes on. The search pauses for that as
soon as the extra peak is found, so the ladder gets the time, not the remaining climbs. The first chains' draws are
not used in that case: chains in separate peaks cannot be pooled, since nothing says how much weight each peak has
(weighting them by the normal approximation at each peak was considered and not built: that approximation is rough,
and the case has not occurred in any stored run, all 14 of which have one peak that matters). In every other case
nothing is thrown away. A ladder to the prior stands whatever is found later. With the ladder ruled out (`rungs=1`), or
with no time left for one, a later peak that matters makes the run not converged, and its status says why. If the time
runs out during the later climbs, the result is the converged draws with the peak statement the climbs made can give,
and the status says the search stopped short. `first_answer` in the diagnostics records when the first answer came,
with how many climbs behind it, and whether it was superseded; it is logged when it comes, and shown and stored
(decision 115). The search is one mechanism made in parts
(`_Searching`), the same climbs from the same seed whether made at once (the peak method) or in parts. `search_share`
is gone from the settings and so from the run key. Where no climb of the first round ends at a certified peak the
chains start from Pathfinder, as before; with one process that is one climb, so it happens more often than when the
whole search came first. Measured on toys (one process): a normal target in 10 unknowns gives its first answer at 11
s and is done at 11 s; two peaks under the default give a first answer at 7 s, in one peak, which the later climbs
supersede, and the ladder's answer at 30 s (weights 0.68 and 0.32 against 0.7 and 0.3); with 4 processes the first
round finds both peaks and the ladder is there from the start.

**115. The first answer is shown and stored while the run goes on (2026-12-15; decided by Peter: "do both").** After
decision 114 a run logged that its first answer was in, with no numbers: the sampler holds draws of the transformed
unknowns, and what turns draws into named estimates is the layer that stores a run. On the housing model that would
have meant a converged answer in hand for five hours with nothing to read. Now the sampler takes a function,
`first_answer`, and hands it the first answer as a posterior like the one it returns, whose status says the peak
search goes on. `estimate()` passes it through, and where the specification has restrictions it hands on the draws
that meet them, as for the result. `run()` supplies the function: it stores the first answer in the run's own folder,
with `provisional` in its summary, and logs each parameter's mean and standard deviation; the inspector shows the run
with a note that it is a first answer. The final result is stored over it. This changes the run store's contract in
one way: a stored run may be provisional. Such a run answers no request (a run stopped after its first answer is made
again, not taken for finished). The reported quantities are computed once when the final draws are the first
answer's, which they are unless a later peak superseded it. Not done: a first answer for a model estimated in
independent parts, or with ranges over a rotation; each would need its own way of putting a whole answer together
early, and neither is a case where a run is long. Alternative: keep a stopped run's first answer as its result; not
taken, because nothing would then distinguish it from a run that ended.

**116. A rotation with a prior is drawn apart from the sampler, as one without a prior already was (2026-12-16; decided
by Peter).** Found while explaining when the exact formula applies: a model with a rotation under the even prior and
proper priors on everything else had no method. The automatic choice was the general sampler, which refused (no smooth
map takes ordinary numbers onto all rotations, so no gradient move can change one) and pointed to the exact formula;
the formula refused because the model is not regressions with flat priors. A VAR with informative priors on its
coefficients is such a model, and so is the forward-looking toy with two shocks, which the inspector's test had been
storing from prior draws for this reason. Removing the rotation's prior made the same model estimable, as ranges
(decision 48). Now the route of decision 48 covers both: where the likelihood ignores the rotation (checked at prior
draws) and every other prior is proper, the chosen sampler draws the rest with the rotation held fixed and the
restrictions left out, and each draw then gets its rotation: from its prior where the restrictions hold, or, with no
prior, as ranges (`rotation_apart`, which was `ranges_posterior`; the per-draw step is the one the exact formula
uses). It works with every sampler, the peak method included. The convention is the exact formula's: for each draw of
the rest, rotations are drawn until one meets the restrictions, so a draw of the rest is not given less weight for
having few rotations that suit it. The result now states the sampler's account of itself as its own (converged,
R-hat, effective sample size, the peak search's statement), which the ranges route had kept one level down, so a
stored run of either kind shows whether it converged. Checked on two models of different families: Q[0, 0] under the
restriction has the mean the even prior gives it (2/pi), every draw meets the restriction, and with chains everything
but the rotation is, draw for draw, what the ranges route gives. Not changed: a model whose likelihood depends on the
rotation still has no method, and is told so. Through `run()` the new case works: stored, with its
convergence and its reported quantities. Not fixed, found on the way and older than this change: the ranges case
(no prior) on a model that is not regressions works through `estimate()` and not through `run()`. With the sampler
named, `run()` passes the report to the exact formula only, and ranges of nothing fail with an index error; with the
automatic choice, `run()` names the exact formula itself, so `estimate()` does not fall back to the sampler. And the
exact formula named for a model with proper priors refuses with a message about improper priors.

**117. Three faults around the rotation's route, found with decision 116, fixed (2026-12-16; decided by Peter).** (1)
Ranges on a model that is not regressions worked through `estimate()` and not through `run()`. `run()` passed the
report only to the exact formula; it now passes it to whatever takes it (`takes`, which says what settings a method
takes for a problem, the rotation step's among them). And `run()` chooses the method itself, so `estimate()` never
saw "auto" and never fell back from the formula to the sampler; the fallback is now in `choose_method`: for a model
whose only unknown without a prior is a rotation that can be dealt with apart, the formula is the choice only where
it applies (`regression_form` is tried), otherwise the general sampler. Ranges of nothing are now refused with a
plain message (the results are ranges of the reported quantities: report at least one), by either route, where there
was an index error. (2) The exact formula named for a model with proper priors refused with a message about improper
priors chosen automatically; the message now says that only where a prior is improper. (3) The inspector's slow test
estimates the two-shock toy by the general sampler like every other toy; it had stored prior draws for it as a toy
no gradient sampler can estimate.

**118. The forward-looking solve keeps its count of roots, and with it the two kinds of failure (2026-12-17; decided by
Peter; closes parked item 1).** The parked proposal was to stop counting roots during estimation and report one status,
"no unique solution", because the count was 85 to 90% of the solve's time. Measured on the two larger models' own
matrices, on one processor: the count is 4.6 ms of a 13.3 ms solve at 81 variables (the base model) and 12.8 ms of
40.8 ms at 122 (the housing model), about a third; cyclic reduction is 8.1 and 26.5 ms. Of one gradient of the log
posterior (143 and 482 ms) the count is about 3%. A stand-in for the count that costs nothing gave the same log
likelihood and the same order of saving (a gradient 3 to 6% faster, a likelihood value 7 to 12%), and a stand-in that
puts every root inside made the likelihood minus infinity, so the stand-ins were in use. The earlier 85 to 90% came
from batches of 100 solves of test systems at 40 and 80 variables (decisions 34 and 35's audit); why the share is
smaller on these models was not looked into. Why keep the count: 3% is below the run-to-run variation of an
estimation; "every solution explodes" and "more than one stable solution" mean different things to someone
diagnosing a model; and one status for estimation with the full count kept for diagnosis would be two code paths to
keep in agreement. Alternatives: the single status (not taken, for those reasons); counting roots only for the draws
where cyclic reduction fails (not taken: the same second path, for less than the 3%).

**119. Two bullets of parked item 2 are closed: the narrow peak in 20 dimensions, and SMC (2026-12-17; decided by
Peter).** Neither had anything left to decide. (1) The narrow peak of two_peaks_d20 is beyond every method and beyond
any search from prior draws (its catchment holds 1 in 9 x 10^13 prior draws: decision 42's evidence). That is a limit
of searching from prior draws, not a defect to fix, and a run states its own limit (the smallest share of prior draws
a missed peak could have, at the odds asked for). (2) SMC was removed by decision 104. The evidence that was kept
only in the parked bullet, moved here: the test of whether ten times the particles would rescue it (2026-11-27) was 4
independent runs of 20,000 particles each, pooled, with a convergence test across the runs (R-hat across runs below
1.01, and the pooled mean's standard error, from the spread of the runs' means, at most 0.025 sd). It ran on the 7
targets where SMC had failed at 2,000 particles (two peaks in 5 and 20 dimensions, funnel, hidden level with sampled
shocks, Student t, mild banana in 10 dimensions, correlated normal with condition number 10,000), seeds 0 and 1,
against the then default's runs in short-2. Criterion, fixed before running: no more confidently wrong runs and no
fewer accurate runs than the default. Result over the 14 runs: SMC at ten times the particles accurate 3, flagged by
its test 8, confidently wrong 3 (Student t seed 1, and two peaks in 20 dimensions twice); the default accurate 8,
flagged 2, confidently wrong 4 (two peaks in 5 and in 20 dimensions). The errors did not shrink with the particles
(the funnel's scale unknown off by 1.8 to 1.9 sd, the hidden level's noise size by 0.9 to 1.0 sd, Student t's spread
65 to 80% too wide), so they came from SMC's moves, not from too few particles. Worth keeping from it: comparing
independent runs caught 8 of its 11 wrong answers, including both two-peak runs in 5 dimensions that the default got
confidently wrong. The test was a scratch script, not kept in the repo.

**120. The sampler makes its steps smaller, once, when too many trajectories break down where the density is finite
(2026-12-17; asked for by Peter after the benchmark rerun of that day; the numbers my proposal).** The rerun of the
short and held-out suites with the current default (`benchmarks/samplers/results/short-5` and `held-out-3`: default
method only, 2 seeds, one run at a time on 4 processors with 4 chains) was confidently wrong on 14 of 60 runs, 5 of
them on the three banana targets (spread 4 to 36% too narrow; 1 of 6 banana runs accurate). The step size is tuned to
one acceptance rate (0.8) for the whole posterior, and on a strongly curved posterior a step that suits most of it is
too big for the rest: trajectories that head there break down, and chains that pass every convergence test have
stayed out. Tuned to 0.9, 0.95 and 0.99 instead, the banana runs were accurate 3, 5 and 5 times of 6 (narrowest
spread, average over the six: 0.81 at 0.8, then 0.89, 0.95 and 0.94), at 11 to 24, then 14 to 35, 17 to 38 and 26 to
99 gradients a draw. The rule: where the caller has not set `target_acceptance` and the step rule follows trajectories,
at each convergence check during sampling, if more than 1 in 500 of the kept draws' trajectories, and at least 10,
broke down where the density is finite (`BROKEN_SHARE`, `BROKEN_COUNT`; the kind that reaches a point with no
density says nothing about the step and is not counted), the acceptance aimed at is raised to 0.95
(`RAISED_ACCEPTANCE`), the steps are tuned again over 75 scans (`RETUNE_WINDOW`), the draws so far are dropped and
sampling starts again. Once only: 0.99 was no better on these runs at about twice the gradients a draw. The run says
so (`status`; `smaller_steps` and `acceptance_target` in the diagnostics; a warm-up window "smaller steps"). The
acceptance aimed at is a run-time argument of the compiled scan program, so raising it compiles nothing, and where
the rule does not fire the draws are the same as before to the last bit (checked on a normal target). Why these
numbers: among the 54 runs of the rerun that converged, the shares at 0.8 were 0.45 to 2.7% on the five wrong banana
runs and at most 0.11% on the 46 runs the rule leaves alone; it also fires on three accurate runs (one banana, 1.9%;
the hidden-level model with sampled shocks twice, 0.47 and 0.48%, where at 0.95 the spread of one seed went from
0.912 of the truth to 0.985 and the gradients used were 21% fewer for one seed and 42% more for the other), which is 3
of 40 accurate runs slowed. It is not a cure for everything that breaks trajectories: Brownian motion with unknown
scales (5 and 8 broken of 13,660; wrong since November) has the same error at 0.95 and 0.99 (the mean of one unknown
0.27 to 0.30 sd off in all four runs), cause unknown; and at 0.95 the banana spreads are still about 5% narrow on
average. The threshold was chosen on the runs it is judged by, 2 seeds a target. Measured afterwards, the suites
rerun with the rule (`short-6`, `held-out-4`): confidently wrong 13 of 60, from 14 (short 28 accurate, 8 confidently
wrong, 2 not converged, as before; held-out 13, 5 and 4, from 12, 6 and 4), not the 10 or so the two-seed test had
suggested. The rule fired on 10 runs: the six banana runs (two became accurate, one accurate run became wrong, three
stayed wrong), the hidden-level model twice (accurate before and after, 36% and 78% more gradients, 2 s longer each)
and two funnel runs with a ladder (not converged either way). Of the other 50 runs, 47 have the same draws as before
and three stopped at their time limit after a different number of draws. Then 8 seeds a target on the three banana
targets, 24 runs each way (`banana-seeds-2026-12-17`, scratch scripts kept with it): accurate 9 with the acceptance
fixed at 0.8, 15 with the rule, 17 with it fixed at 0.95 from the start; the narrowest spread on average 0.88, 0.91
and 0.92 of the truth. So raising it during the run gives about what raising it from the start gives, and that is less
than the first six runs showed: the gym banana 1, 6 and 6 of 8, the mild banana 5, 7 and 7, but the strong banana 3, 2
and 4, where smaller steps do not help and after the raise too few trajectories break down for anything to notice
(spreads 0.74 to 0.89 in the six wrong runs). The rule costs no time on these targets (median 12 s a run against 14). Not done, and why: a check at the end of warm-up (the threshold was measured on
sampling's counts, and nothing was measured for warm-up's); the three numbers as settings (a new setting changes the
key of every stored run: `versions.run._settings`); raising the acceptance for every run (39 of the 60 runs had no
broken trajectory at all, and smaller steps cost gradients on every model: 12 to 17% more for each effective draw
on eight schools). Alternatives: a ladder whenever such trajectories persist (November's always-a-ladder default got
4 of 4 banana runs right, at 8 to 12 rungs' work a draw); refusing "converged" while they persist (decision 113
decided they are a warning, not a test). Tests: fast, on a banana and a funnel with fixed lengths (60 of 4,000
trajectories broken, then 0; 161, then 48), and that a normal target's draws and a caller's own acceptance are left
alone; medium, the benchmark's strong banana through `mcmc`.

**121. Parked item 2 after the benchmark rerun: three bullets closed, one accepted as a limit (2026-12-17; decided by
Peter).** The short and held-out suites were rerun with the current default (default method only, 2 seeds, one run at
a time on 4 processors with 4 chains in 4 processes, the suites' own precision of 0.025): `short-5` and `held-out-3`,
and with decision 120's rule `short-6` and `held-out-4`. November's runs (`short-4`, `held-out-2`) had one processor a
run and, in the short suite, a default with always a ladder. Short suite, of 38: 28 accurate, 8 confidently wrong, 2
wrong and reported not converged, in 33 minutes of runs (November: 28 accurate, 3 accurate but out of time, 3
confidently wrong, 4 not converged, in 141 minutes). Held-out, of 22: 13, 5 and 4 with the rule (12, 6 and 4 without;
November 7, 4 out of time, 5 and 6). Closed: (1) **long ladders from the prior.** A run with one peak no longer has a
ladder (decision 82): normal_means_d50 and the two conjugate regressions, which reached 64 rungs and ran out of time
or took 400 s in November, are accurate in 12 to 25 s; where the search found two peaks the ladders had 7, 10 and 16
rungs and all six runs were accurate. (2) **The funnel.** All four runs (ours and Inference Gym's) are wrong and say
not converged, as in November; that is the honest answer, and the cure is writing the model differently, which is
the modeller's. A known limit, not a defect. (3) **The held-out check** with the current default is done (the figures
above); the larger suites stay listed in the parked item. Accepted as a limit: (4) **a peak the search does not
find.** The narrow peak of two_peaks_d5 and two_peaks_d20 is reached from fewer starting draws than the default
search is asked to cover (1 in 100, 299 climbs), so it is not found, and the run converges on the other peak; its
peak statement says what could have been missed, and a harder search is a setting. The benchmark counts those four
runs as confidently wrong. What November's bullet asked (an early stop between peaks of unequal width) cannot arise
until the peak is found, and stays in the parked item as untested. Also in the parked item: the two ladder questions
as one bullet of low priority, and the five confidently wrong runs with no known cause.

**122. The automatic number of processes is the number of cores, not of CPUs (2026-12-18; decided by Peter).** Many
machines list two CPUs for each core, its two threads; this one has 8 CPUs on 4 cores. The sampler counted CPUs and
ran 8 chains in 8 processes, two to a core, each at about half speed (a likelihood value of the housing model 0.275 s
in a worker whose core's other thread was busy, against 0.148 s alone). The housing model's reproduction estimated
both ways (2026-12-15 with 8 processes and an 8-hour limit; 2026-12-17 with 4 chains in 4 processes and a 14-hour
limit, `results/housing_4_chains_2026-12-17`): warm-up 73 minutes with 8 and 44 with 4; the first answer after 3 hours
50 and after 2 hours 27 (675 draws a chain both times; at least 2,254 and 1,428 effective draws); the later climbs 63
s each and 71 s; peak memory 8.7 and 6.1 GB; in all, 8 hours with 51 of the 299 climbs unmade (about 54 minutes
more), against 8 hours 17 complete. So fewer, faster chains get through warm-up sooner, which chains cannot share,
and the climbs, which can be shared, lose about 13%. Now: `processes="auto"` is the number of cores the usable CPUs
are threads of (`numerics.parallel.usable_cores`, from Linux's own list of the CPUs sharing each core; where the
operating system does not say, every CPU counts as a core, as before), and `usable_cpus` lists CPUs on different
cores first, so the processes land on different cores however the machine numbers its CPUs, also when the caller
sets `processes` (which is taken as given: 8 here still gives 8). `replicas="auto"` follows as before: one for each
process, at least 4. The hardware in a run's diagnostics says both counts. Thin evidence, stated: one run each way,
and for roughly 80 minutes of the 4-process run other work shared its cores (which can only have slowed it).
Alternatives: leave the count and set `processes=4` by hand on such machines (not taken: the default should not
depend on knowing the machine); chains on cores and climbs on every thread (not taken: two pools for 13% on one
part). Not rerun with it: the benchmark suites, whose runs of 2026-12-17 were each given 4 CPUs on 4 different cores,
so they would run as they did.

**123. Estimation of DSGE-sized models: the computing cost is paid; no cheaper filter, no other hardware (2026-12-18;
decided by Peter; closes parked item 3).** Where it stands: one gradient of the housing model's log posterior costs
0.43 to 0.48 s on one processor, and its estimation takes about 8 hours on this machine's 4 cores, complete (decision
122 has the timings: the first answer after 2 hours 27 minutes, then the rest of the 299 climbs). Runs of this length
are accepted, with a time limit long enough to let them finish (14 hours was given). Not taken: (1) the Kalman filter
on only the states that carry something from one period to the next or that the data load on (74 of the housing
model's 122; 31 ms in place of 96 ms of a 148 ms likelihood value, the same log likelihood to 2.6e-11; decision 83's
note). It needs the solved model's contract to say which states those are, and the contract is not to be complicated
for speed; the saving on a gradient was never measured. (2) A GPU, and SMC with fewer particles or moves, which the
item listed when it was raised before stage 4: dropped from consideration (SMC is gone: decision 104). What was done
for speed instead is decision 122 (cores, not threads).

**124. No single optimisation layer: the searches are three different jobs, each with one shared mechanism (2026-12-18;
decided by Peter; closes the review that was parked item 4).** The worry of 2026-11-27 was that searches and fixes had
been added one problem at a time. Reviewed as a whole, what is in the code is three jobs. (1) **Solving a set of
equations**: one Newton root-finder (`numerics.rootfind.find_root`), used for steady states, long-run values, the
solve within a period of a step-forward model, and the shocks that make a scenario hold. (2) **Climbing to a peak of
a posterior and proving it is one**: one climb (L-BFGS, then Newton steps, with a certificate), used for the
sampler's starts and by the peak method (decision 90). (3) **The extremes of a quantity over rotations that satisfy
restrictions**: the searches of `infer.identification`, used for ranges. Two more stand alone: the forward-looking
solve's own iteration, which belongs to that equation's structure (decision 118), and Pathfinder, a library routine
that gives starting points where no peak was certified. The three jobs share nothing an abstraction could hold: a
square system with a root; an unconstrained maximum that needs a certificate; a constrained optimum on the rotations
where every step must stay allowed. A layer under all of them would have one user for each of its parts. The first
two jobs already have one mechanism with several users each, which is what the review was to check. Left as they
are, and noted in the parked list: the ranges have three searches for one task, of which the barrier search may not
be needed (one restriction set's evidence); and the peak search's code sits in the sampler's module.

**125. A climb ends when it stops gaining and the Hessian agrees, with no limit on its steps; 69 climbs by default
(2026-12-19; decided by Peter: the stopping rule "should be based on whether or not we have hit an approximate
plateau/peak", with no maximum number of steps, and "a better than even chance of 'finding' a 1 in 100 peak").**
*What was wrong.* The climb walked uphill with a library routine written for another purpose, and we had set only
its step limit (200). Its own stopping rule was left at its default: stop when one step gains less than 1e-5 of the
size of the log density. On the housing model's reproduction (decision 67; log density about -5,000 to -9,000) that ended a walk as soon as one
step gained less than about 0.05, far below the peak, and the Newton steps that followed (at most 5, each needing a
Hessian that costs as much as 120 gradients) could not make up the distance: of 16 climbs from prior draws, 11 ended
at a certified peak. A second cause was found in the same measurements: some walks take a step that gains exactly
nothing on a steep slope, and wiping the walk's memory of past steps often gets them moving.
*The climb now* (`_climb` in `infer/mcmc.py`). (1) **Walk** uphill on gradients (L-BFGS, now from Optax directly), with
no limit on the steps. The walk is flat when 5 steps together gain less than 0.01 of log density (an absolute amount:
0.01 changes no posterior, whatever the size of the log density). Once flat, it goes back to its highest point, wipes
its memory and walks on; if the 5 steps after that gain as little, the walk is over. (2) **A walk that ends at a peak
already certified ends there**, with no Hessian: within 0.1 of that peak in log density, both as measured and as that
peak's normal approximation gives for the distance. (3) Otherwise **the Hessian decides**. If the density falls in
every direction, Newton steps are taken until the certificate of decision 90 is met (the tolerance, 1e-8, is
unchanged). If it does not, the climb steps off along the Hessian's own directions and walks on; if no such step
gains, it ends, not certified. (4) Newton steps obey the walk's rule too: 5 that together gain less than 0.01 without
meeting the certificate end the climb, not certified. This was found on the stage 6 demonstration, where on two of the
101 parts the density rises for ever, ever more slowly, as one coefficient runs off; the Newton steps followed that
ridge until the time ran out, which the old limits on their number had hidden.
*How long, and how many.* The time limit of the run is the only cap (decision 114): the climb is a program that can
be stopped and resumed, called for about 10 seconds at a time, and the deadline is looked at between calls. One climb
for each process is made before the chains start, as before. After the first answer, climbs go on until 69 are made:
enough that a peak reached from 1 in 100 starting points is found with probability one half (0.99^69 < 0.5). Both
numbers stay the caller's (`smallest_peak`, `miss_probability`); 0.05 gives the 299 of before. The peak method has the
same default. No time allowance is given to the later climbs: they are made, or the time limit stops them, and the run
says which. *A guard*: a climb that has done 5 times the work of the typical climb on this model is set aside, counted
as made and not certified, and the run says how many were. Work is counted in evaluations of the density, not in
seconds, so that the same run gives the same result on a busy machine. The guard needs one finished climb to compare
with, so the first climb of a run with one process has none.
*What else changed.* The sampler's climbs now leave a point where the density does not fall in every direction (only
the peak method's did; its option `through_saddles` is gone). A time limit that passes before any climb ends leaves
no climb at all, where the step limit used to return whatever point had been reached: the run then says "no climb of
the peak search ended in the time it had", and the peak method refuses. `optax` is a direct dependency.
*Measured.* The housing model's reproduction, the same 16 prior draws, 4 processes: 15 end at a certified peak (11 before), in 1,901 s
(3,778 s before); the same two peaks are found, and 10 of the 12 climbs made with a peak known needed no Hessian. The
stage 6 demonstration's peak method reproduces its coefficients as before. Sampler benchmark, default method: short
suite 28 accurate, 8 confidently wrong, 2 not converged of 38 (the same counts as before; 4 runs changed side, 2 each
way, each ending within 0.035 of the limit it crossed); held-out suite 14, 4 and 4 of 22 (13, 5, 4 before; one run
changed side). The suites took 33 and 78 minutes (33 and 84 before).
*Not taken.* Accepting the first Hessian that shows a peak as the certificate (it would save two of three Hessians
for a peak found for the first time; set aside until the cost of the weaker check is known). A share of the run's
time for the later climbs. Any limit on the number of steps. What the measurements left open is in the parked list
(items 5 and 10).

**126. A climb pinned against the edge of the region where the density is finite is named as that, and the climb is
not changed (2026-12-19; decided by Peter: "no change to the climb, just notify").** *What was found.* On the housing
model's reproduction (decision 67) 1 climb in 16 from prior draws ended 2,583 below the main peak in log density, not certified. At the point where
it ends the model has one stable solution, and a move of 1e-12 uphill gives a model with many, where the likelihood is
minus infinity: the point lies against the edge of the region where the model has a solution, and the density is
still rising towards the edge (slope 1,800). The cash-rate rule's response to inflation there is 1.0007, where the
prior is centred on 1.5 and the main peak has 1.54, which suggests (not checked further) that the edge is where the
rule stops responding to inflation more than one for one. Every direction the climb tries has a part that leads
through the edge, so every trial point has no density: the walk's steps gain nothing (and are slow, up to 50 trial points each), and so does the step that uses the
Hessian. A plain uphill step halved 40 times gains nothing either. The point is not the highest along the edge: with
the unknowns that lead through the edge held, a step along the slope in the others gains 450. On the straight line to
the main peak the model has a solution all the way, and the density first falls by 390. *What is done.* The step that
uses the Hessian, when it finds no step, looks at its shortest trial step: if the density is not finite there, the
climb's end is "at an edge" (`AT_EDGE`). The search counts such climbs (`at_edge` in its summary) and the run's
statement says "N climb(s) ended at an edge of the region where the density is finite (for instance where the model
stops having a solution), not at a peak". Such a climb counts as made and is not certified, as before. *Not done.*
Sliding along the edge (dropping from a step the part that leads through it). It would get this climb moving, at
the price of a second kind of step, for a point that carries no probability; to take up if such climbs prove common
on other models (parked item 5).

**127. The mutatis version of the housing model has a different posterior from the authors', and that is recorded as a
finding, with nothing further to do (2026-12-19; decided by Peter: "We get a different answer by (I would argue) solving
the thing more properly. Just write it up and move on"; closes parked item 7).** *What stands.* The reproduction (the
authors' fixed long-run values, decision 67) is the authors' model across the whole posterior (decision 85), so the
claim "reproduced" rests on it. The mutatis version differs from it in one thing, that it solves the long run exactly at
every draw, and its posterior differs for 7 of 58 parameters: the technology shocks of three sectors are larger and much
less persistent, and one price slope is smaller. That difference is reported beside the reproduction as a finding of the
demonstration, and the flagship uses the mutatis version. *What is and is not claimed.* Claimed: the two versions are
the same model but for the long run; the mutatis version is the one whose long run meets its own targets; near its peak
it fits the data better than the authors' model does at the authors' mode (log likelihood -4,880.9 against -4,909.7).
Not claimed: that the mutatis version's answer is the better description of the economy. Peter's reading (2026-12-19):
the authors' answer is the more believable one, but it is reached only with long-run values that miss their own targets,
and an answer that rests on a convenience of the estimation is itself in question; that the consistent estimation gives
a less believable answer calls the model into question, not the estimation. *Does it matter for the flagship's question?
Hardly (checked 2026-12-19 on the two stored runs, through the generic report: the mutatis version's 2,400 draws and the
reproduction's 2,700).* The response to a cash-rate rise is nearly the same at the two answers. One quarter 1 percentage
point higher, then the rule: output's lowest point is -0.44% in quarter 6 at ours (68% of draws from -0.52 to -0.36) and
-0.41% in quarter 5 at the authors' (-0.46 to -0.33); year-ended inflation's is -0.24 points in quarter 4 at ours (-0.27
to -0.19) and -0.28 at the authors' (-0.33 to -0.23). The same four-quarter path: output -0.61% against -0.59%,
inflation -0.32 against -0.38, all in quarter 4. Each difference is within about one posterior standard deviation; ours
has output coming back more slowly (-0.26% against -0.19% in quarter 20 after the one-quarter rise). So the two answers
disagree about the technology shocks and not about what a cash-rate rise does. Technology shocks that large and that
short-lived may be taking up noise in the data, and why the exact long run moves these parameters is not known. *Not
done, and not needed for the framework:* which data series the large technology shocks explain at each answer; the model
estimated again with manufacturing's measurement error (fixed at 0.354 by the authors) given a prior, to see whether its
technology shock shrinks back; whether the authors' own posterior has a second peak. *The record, as it stood in the
parked list.* The mutatis version solves the long run exactly at every draw (decision 67); the authors used fixed
long-run values that miss their targets. At the authors' mode the log likelihood is -4,909.7 in the reproduction and
-5,004.1 in the mutatis version (already in decision 67). New: the mutatis version's posterior then peaks somewhere
else. Its main peak (log density -5,101.99 in the sampler's coordinates, certified, reached by climbs from three chains)
has technology shocks 3 to 11 times larger than the authors' mode and much less persistent (the second sector's: size
6.6 against 0.57, persistence 0.21 against 0.98; `pricing.slope_pi[m]` 1.6 against 9.2); there the mutatis version's log
likelihood is -4,880.9 and the reproduction's -4,925.4 (both at a chain's mean near the peak). A second certified peak,
47 lower (-5,149.20), has the authors' kind of answer (size 0.69, persistence 0.96); by the normal approximation at each
peak it holds about e^-46 of the probability. The changed default's search (16 climbs from prior draws, 15 certified)
ended at the main peak 11 times, at -5,149.20 3 times and at a third point, -5,126.33, once (share about 4e-12). It did
not count -5,149.20 as a separate peak: at 20 points on the straight line from it to a higher peak the density never
fell more than 2 below it. So it is a low bump with a small barrier on that line, which should not hold a sampler, but a
single climb, as the authors ran, ends there about 1 time in 5 from prior draws. In the reproduction, a climb from the
mutatis version's main peak rose from -5,152.2 to -5,109.3, 8 below the authors' peak (-5,101.2) and up to 7 standard
deviations from it, and was not certified a peak (one direction still curves upward): a second peak or a slope back to
the authors' peak, not known which. Chains started only at the mode, as the authors ran, could not show either. Compared
2026-12-01, parameter by parameter, with the authors' stored chains (second half of each, 50,000 draws): our draws on
the reproduction (368, started at the authors' mode) have means within 0.35 of the authors' posterior standard
deviations for every parameter (median 0.07), so the reproduction is their model across the posterior, not only at the
mode; its `rho_a[m]` has a thin tail down to 0.18 that their chains do not have (theirs stop at 0.78). The mutatis
version's posterior (the converged default run, 2,400 draws) is within 1.4 of those standard deviations for 51 of 58
parameters; the other 7 are the technology shocks of three sectors and one price slope: sizes 3.9, 6.6 and 8.8 against
1.4, 0.7 and 3.8 (non-traded, manufacturing, housing), persistence 0.37, 0.20 and 0.57 against 0.72, 0.96 and 0.71, and
`pricing.slope_pi[m]` 1.6 against 9.3; commodities' are unchanged. Why the exact long run moves these is not known.
Added 2026-12-03 (decision 85): the reproduction's full run, compared with the authors' chains, differs in the tails of
three parameters (`rho_a[m]`, `sd_a[m]`, `sd_xi_house`) and nowhere else, and its density equals Dynare's at their
draws: the thin tail above is real (2.5% of draws below 0.7) and their chains do not reach it. Whether it holds a peak
of its own was not checked: the search's first climbs ended twice at a point 5 below the main peak, which its valley
test joined to the main peak.

**128. The base model's differences from its paper are recorded as not reproduced, cause not established, and the
question is closed until the paper's data or code are to hand (2026-12-19; decided by Peter; closes parked item 8).**
Decision 84 already records the base model as estimated and compared, not reproduced. What could still be done was
weighed. (1) The paper's data or code from its authors: the one thing that would settle it, and not something the
project can do by itself; the question is to be opened again if either is obtained. (2) The foreign series rebuilt
closer to the paper's: not taken up, because on the same team's later data sheet the largest difference stayed (the
foreign price slope 0.60 against the paper's 3.79), so data nearer the paper's did not bring it back. (3) Our own
machinery: checked on the housing model, whose reproduction has Dynare's density at the authors' own draws (decision
85), so the solve and the likelihood are right on a model of this family. That leaves the paper's data and the equations
its appendix leaves out. *The record, as it stood in the parked list.* Estimated jointly on our reassembled data, 13 of
the 45 posterior means the paper prints are outside our central 80% interval (turned around, our mean is inside the
paper's printed 90% interval for 37 of 45). Foreign block, paper against ours: the foreign price slope `kappa_star` 3.79
against 0.50; the foreign inflation shock's size 0.20 against 0.33; the trend growth shock's size `sd_mu` 0.15 against
0.32; `rho_xi_star` 0.98 against 0.95 (the paper's 0.98 is outside its own printed interval, 0.93 to 0.97: a misprint);
`rho_r_star` 0.93 against 0.96; `rho_e_star` 0.33 against 0.21; `rho_deltay_star` 0.13 against 0.20; `sd_p_star_z` 5.70
against 5.11. Domestic block: the public demand shock's size `sd_g` 2.20 against 1.73; the non-traded price slope 0.28
against 0.09; the policy response to output growth 0.05 against 0.01 and to output 0.12 against 0.21; the non-traded
price shock's size 0.22 against 0.27. The first three are 4 to 12 of our standard deviations away, the rest 1.5 to 3.
Tested, each with a converged run of the default sampler or a direct check (all in scratch, 2026-12-01 and 02): (a) the
paper's second stage, the 14 foreign parameters held at its printed means: the same five domestic exceptions, with the
same values (26 of 31 inside), so they are not a knock-on from the foreign block; (b) the paper's first stage, the
foreign block on the four foreign series alone: 8 of 14 still outside, `kappa_star` 0.42 (10% to 90%: 0.13 to 0.80), so
estimating in two stages against jointly does not explain the foreign exceptions; (c) the foreign price equation against
the paper's (36) and (A34): identical, with the division by 100; (d) the base model on the housing paper's data sheet
(the same team's, a later vintage, 1992Q2 to 2013Q4, each measurement error again 10% of its series' variance): worse,
27 of 45 inside, because that sheet's series are not the paper's either (its foreign inflation is far smoother than
ours, correlation 0.27 with ours, and its public demand growth has a spread of 1.59 against our 2.44, correlation 0.28);
there `kappa_star` is 0.60, the foreign inflation shock 0.06 and `sd_g` 1.16, so the estimates move by several standard
deviations with the data; (e) the national accounts as released in March 2014 against the June 2026 release we use:
public demand growth, built as the paper's Appendix B says, has the same spread in both (2.44 and 2.47) though the two
correlate only 0.58 quarter by quarter, so revisions do not obviously explain `sd_g`: the paper's 2.20 with its
persistence of 0.35 implies a series with a spread near 2.8. Not ruled out: the paper's data (trading partners' GDP and
its G7 inflation are not public; ours are G7 GDP and a consumer price index that is not seasonally adjusted); a
difference between the paper's code and its printed equations (the appendix leaves equations out, and public demand's
measurement equation is ours). To settle: the paper's data or code from its authors; failing that, the foreign series
rebuilt closer to the paper's. The edit lists of runs (a), (b) and (d) are not in the repository: (a) fixes the 14
parameters of the paper's Table 3 at its means; (b) removes the 13 domestic series and fixes the Table 4 parameters at
its means; (d) is the housing demonstration's data manifest with the sample cut at 2013Q4.

**129. The review of 2026-11-30 is closed; a run counts the trajectories stopped at the longest length allowed; the
funnel shows what starting at a peak can cost (2026-12-19; decided by Peter; closes parked item 6).** *What the review
left, and where it went.* Its cause (warm-up replacing a good shape by a collapsed one) was removed by decisions 79 to
83; counting cores by decision 122; what the optimisation layer should be by decisions 124 and 125; the ladder stays out
of the default unless separate peaks are found or the chains disagree (decision 82; Peter, 2026-12-17: a ladder every
time "would waste a lot of compute"); that the collapsed shape was the main cause of the 8-hour run's failure can no
longer be established and no longer matters. Three points were still live and are now in parked item 2: whether chains
should start at a peak where the posterior is far from normal; the longest trajectory; and two costs of how scans are
run. *The longest trajectory.* A NUTS trajectory doubles in length until it turns back, at most 10 times, so one draw
costs at most 1,023 gradients (7 minutes on the housing model). The 10 was the library's default, never set by us; it is
now our constant with the same value (`MAX_DOUBLINGS`). Some limit is needed, because a trajectory along a direction in
which the density does not fall never turns back. A run now counts the trajectories that reached the limit
(`trajectories_cut_off`) and says so in its status, since that was the symptom of the failure the review explained and
no run reported it: their draws stand, but each cost 1,023 gradients and moved less far than it could have. *The funnel
(benchmark target funnel_d10, 10 minutes a run, 4 chains).* The default starts its chains at the peak a climb finds. The
funnel's peak is in its neck, 13 standard deviations of the first unknown from where the probability is: the chains
stayed there (mean 13.3 standard deviations off, spread 0.07 of the truth or less), still in warm-up at the time limit
with a 12-rung ladder added because they disagreed (R-hat 2.8), and 2,715 of their 10,400 trajectories were stopped at
the longest length. Started from prior draws instead (two existing variants, with and without the ladder allowed, two
seeds each), the chains reached sampling and nearly agreed (R-hat 1.02 to 1.04) but were not right either: 4 to 10% of
trajectories broke down where the density is finite, one unknown's spread was 11 to 15% too small, and up to 8 million
draws a chain gave an effective sample size of 60 to 310. So on the funnel the start at the peak turns a posterior the
sampler handles badly into one it does not sample at all. Each run said it had not converged. What to do about it is not
decided (parked item 2). *The record of the review, as it stood in the parked list.* Everything below was measured on
the housing model (58 unknowns; one likelihood value 0.148 s, one gradient 0.431 s, on one CPU) with scratch scripts,
not kept in the repo. What was changed afterwards is in decisions 79 to 83. **The cause: warm-up replaced a good shape
by a collapsed one.** The sampler learned the posterior's shape as a full 58 x 58 matrix, separately for each chain,
from each slow warm-up window alone (25 scans, then 50, 100, 200). 25 or 50 draws cannot determine 58 x 58 numbers: fed
exact standard normal draws in 58 dimensions, the estimator collapsed 34 of 58 directions from 25 draws and 9 from 50,
and the sampler then sees a posterior about 200 times longer than wide (6 from 100 draws, 3 from 200, 2 from 400). On
the model, started at the peak with the curvature there as its shape, NUTS took about 13 gradients a draw for the first
100 scans, then 1,023 (the most a trajectory may take) on most scans, from the scan after the first 25-scan window: 100
scans in 15 minutes, the next 11 in 63. With the shape never replaced: 14 gradients a draw throughout. At 1,023
gradients a draw the 50-scan and 100-scan windows alone take about 18 hours a chain. Stan's schedule (which this copies)
was made for one scale per unknown, where 25 draws do. The sampler's tests did not show it: few unknowns, densities that
cost microseconds. **What the sampler does once past that** (4 chains, 75 minutes on 2 cores each, about 25 of them
compiling and starting): on the reproduction (the authors' posterior) 968 draws, bulk effective sample size 1,302 for
the median unknown and 216 for the worst, R-hat at most 1.025; on the mutatis version 1,028 draws, 1,438 and 260, R-hat
at most 1.021. In likelihood evaluations per effective draw (a gradient counted as 2.9): 30 for the median unknown and
181 for the worst on the reproduction, against 270 and 2,411 for the authors' own chains (Dynare: the mode, then
random-walk Metropolis from it, 2 chains of 50,000, about 2 hours in 2017; their chains by our tests: effective sample
size 371 for the median unknown, 41 for the worst, R-hat 1.054). So on the same posterior gradients are about 9 to 13
times cheaper per effective draw. Both runs were handed the peak and its curvature. The changed default, which must find
them, then estimated the mutatis version in 2 h 40 min (8 chains on 4 cores: search 27 min, warm-up 71, sampling 62):
2,400 draws, R-hat at most 1.009, smallest bulk effective sample size 2,070, no divergences, 13 to 16 gradients a draw
throughout. **Pathfinder was a poor start here.** 35 minutes on 4 workers, and chains left at log densities of -5,318 to
-7,229 where the settled level is about -5,130; its pooled variances also set the first scales. A climb to the peak from
a chain's position took 9 to 14 minutes with compiling (most of it compiling) and the Hessian there 2 to 4. NUTS chains
reached the settled level within about 10 scans all the same; three of four random-walk chains had not after 12,000
proposals. **The mutatis version of the housing model has at least two peaks, and its main peak is not the authors'
answer.** See decision 127. **The machine has 4 cores, not 8.** `lscpu`: 4 cores, 2 threads each; CPUs 0 to 3 share
cores with CPUs 4 to 7. Eight workers do about 4 cores' work (a likelihood value cost 0.275 s in a worker with its
sibling busy, against 0.148 s alone). Settled 2026-12-18 (decision 122): the sampler counts cores, so 4 replicas in 4
workers here. **Starting costs that do not suit an expensive model.** The 200 prior draws tried for starting points are
evaluated together in the main process (84 to 483 s). One scan cannot be interrupted (decision 78). Workers finish a
call together, so every chain waits for the longest trajectory among them. Not established: that the collapsed shape was
the main cause of the 8-hour run's failure (that run also paid for the search, Pathfinder and an 8-rung ladder, and
could not be looked into while it ran). Questions for the discussion: what the optimisation layer should be (the climbs,
their certificate, their budget, item 5); whether the start should be a climb at all for posteriors that are far from
normal (the funnel, the bananas of item 2); whether the ladder should come back as the default where it is cheap
(decision 82 took it out of the default); the most gradients a trajectory may take on an expensive model; counting cores
instead of CPUs.

**130. Draws are not biased where trajectories keep meeting the edge of the region with a density: checked on curved
walls, and the question is closed (2026-12-19; decided by Peter, who agreed the test; closes parked item 9).** What was open after
decision 113: a trajectory that reaches a point with no density is rejected, which should cost work and leave the draws
right, but that had been checked only on a straight wall in one dimension (a truncated normal), and the edge of the
region where a model has a solution is curved. The test
(`test_draws_are_not_biased_where_trajectories_keep_meeting_a_curved_wall`, medium tier): a normal posterior in two
dimensions cut off at a circle, three ways. The wall curves around the posterior and cuts off a tail (26% of the uncut
normal); it bulges into the posterior (11%); the posterior is piled against it, with the highest density on the wall
itself (81% cut off). The exact means and spreads are integrals in polar coordinates (checked against a formula to 12
digits). The default sampler, run to a Monte Carlo error of 1% of a standard deviation: 47%, 27% and 76% of the
trajectories met the wall, no draw was beyond it, and the means of x, y, x^2 and y^2 were all within 1.3 standard errors
of the exact values (12 comparisons; 5 is the test's limit, so a bias of a twentieth of a standard deviation would
fail). Not done, and not planned: the base model estimated again with a sampler that does not use trajectories; the toy
has a known answer and far more draws against the wall, so it is the stronger check. *The record, as it stood in the
parked list.* In every run of the base model that sampled the policy rule, about 1 draw in 9 to 1 in 5 was flagged as a
divergence (264 of 2,400 jointly; 392 of 3,600 with the foreign block fixed; 494 of 2,400 on the housing paper's data
sheet), and the run reported "converged" with no finding. Followed in scratch, on the run with the foreign block fixed:
of 200 trajectories of 16 steps from posterior draws, at the sampler's step size, 40 broke, every one at a point where
the solver reports many stable solutions, with the policy response to inflation between 0.75 and 0.98 (about 1.00 one
step earlier, where the model still solved). The posterior reaches that edge (5% of our draws are below 1.04; the
paper's own 5% bound is 0.99). The run of the foreign block alone, where that response is fixed, had none. A hard edge
costs rejected trajectories and should not bias the draws, and each run passed its convergence tests; that there is no
bias was not checked against a second sampler, and the joint run's divergences were not followed themselves. Settled
2026-12-15 (decision 113): the sampler tells a trajectory that reached a point where the density is not finite from one
that broke down where it is finite, and a run that has either says so in its status; neither counts against convergence.
Still to settle: whether to check for bias at such an edge with a sampler that does not use trajectories.

**131. The peak method stays as it is, with its limits stated; parked item 10 is closed (2026-12-20; decided by Peter,
on my proposals).** Six questions were open about the method that estimates a model by climbing to the peak of its
posterior density and drawing from the normal approximation there (decision 90). (1) *Where climbs start when the prior
is flat.* They start at standard normal draws of the unconstrained unknowns, which is arbitrary and can be far from the
answer. Left so: every part of the stage 6 demonstration is found from them. Starting values written in a specification
would be a new field, to add when a model needs it. (2) *Rescaling the unknowns before climbing.* No change: decision
132. (3) *Using that most coefficients enter as a straight line once the few that multiply others are fixed.* Not built:
it is a shortcut for one kind of model, and the general climb does the demonstration in about ten minutes. (4) *A
certificate can pass far out on a ridge that never comes down.* Recorded as a limit of flat priors, with no new rule:
any distance or spread taken as "too far" would be arbitrary, a proper prior brings every ridge down, and on the two
parts of the demonstration that have such a ridge the climb that follows it ends uncertified (decision 125). (5) *The
peak is found with the unknowns as the search moves them.* An unknown with a restricted range (a shock's size) is
transformed to an unrestricted one, and the peak of the transformed unknown's density is not the highest point of the
unknown's own density. Kept, and the method's status now says so: the normal approximation belongs to the transformed
unknowns, where the density is nearer to normal, and unknowns without a restricted range (regression coefficients) are
not affected. Alternative: climb the density in the model's own units, which is what "mode" usually means and what
maximum likelihood gives for a shock's size; then the peak and the approximation drawn around it would belong to two
different densities. (6) *Whether the normal approximation's draws should be offered as a posterior.* Kept: the status
marks them, no convergence is reported, and a report's intervals need draws. Nothing else in the code changed.

**132. The climb's walk crawls on a badly scaled target because of the scaling itself; no change for now (2026-12-20;
decided by Peter).** The question, from the benchmark's normal target with standard deviations from 0.001 to 100 in 20
dimensions: why does the walk (L-BFGS) end 17 to 19 below the peak in log density? Measured, one change at a time, 3
starts each. As built: it ends after 128 to 464 steps, all the shortfall in the eight widest unknowns, each still about
2 standard deviations from the peak, the narrow ones within a twentieth of one. With the rule that ends a walk switched
off: still 7 to 8 below after 6,000 steps, so the walk is right to end. With each unknown measured in its own standard
deviation: the exact peak in 12 steps, so the scaling is the cause. With units from the curvature along each unknown at
the start (nothing known about the answer): 12 steps; the same on the target rotated: no better than as built. Each line
search started from a step length of 1 (what Optax advises with L-BFGS; the climb keeps the last length): no better. A
memory of 25 steps, not 10: no better. A reading of why, not tested: even within a hundredth of a standard deviation of
the peak the slope along a narrow unknown is hundreds of times that along a wide one (about 12 against 0.02), so every
step is sized for the narrow ones. What it costs: nothing in correctness, since the Hessian's Newton step reaches the
peak and every climb is certified, with 2 Hessians, rotated or not; in work, 70 to 90% of a climb is the crawl before
the first Hessian. No change, because nothing fails. If the search's time comes to matter (the housing model's chains
began about 55 minutes into its 3 hours, once the first four climbs had ended), the change to measure is to walk on,
after the first Hessian, in the units that Hessian gives, which a rotation does not defeat; it changes the climb of
decision 125 and is not built. Parked item 5 keeps the point.

**133. A process that is crowded with compiled programs releases them before it compiles a model's (2026-12-20; Peter:
"whatever you recommend is fine. Do it"; the design my choice).** Found when every slow test was run in one process: six
hours in, as the housing model's climb was being compiled, the process was stopped by the compiler ("LLVM ERROR: Unable
to allocate section memory") with 20 GB of memory free. Every compiled program leaves memory mappings in its process,
Linux allows one process 65,530 by default, and nothing of ours can catch the compiler's stop. (Decision 100 met the
same limit inside one report. The earlier full runs of the slow tests had run each file in its own process. That the
count had reached the limit is inferred: the stopped process could not be measured.) Measured since: a fresh process
holds 1,200 mappings; an estimation of a small model leaves 1,500 to 3,500, of which collecting garbage frees most and
clearing JAX's caches the rest; the housing model's estimation holds 27,000 while it runs; the flagship test with every
run already stored reaches 37,000 and still holds them at its end. Built: `make_room_for_programs`
(`mutatis.numerics.parallel`) collects garbage and clears JAX's caches when the process holds more than a quarter of the
mappings it is allowed, and logs that it did; `run` calls it before an estimation and again after it (the reported
quantities compile their own programs), and a report on a stored run calls it first. It is not called while an
estimation runs. Why only when crowded: what is released has to be compiled again when it is needed again, and
estimating the same small model a second time in a process took 23 s where nothing was released and 27.5 s after a
release, as in a fresh process; changing one assumption and estimating again is what this project is for. Why a quarter:
the largest estimation measured holds four tenths of what is allowed, so it still fits when it starts just under the
mark. Checked: `tests/numerics/test_parallel.py` (forty small programs leave mappings; a process that is not crowded
keeps them; a crowded one releases them and the programs answer alike afterwards); the flagship test in one process, the
release on and off: 17,900 mappings at most against 37,003, 4,016 at the end against 37,003, both passed, 16 min 0 s
against 15 min 33 s. Not covered: one program that needs most of the allowance by itself; the inspector's own
computations (not measured; they are small beside an estimation); a system other than Linux, where the count is not
known and nothing is released. Not fixed: a scenario is still compiled again each time it is computed (decision 100),
which is where most of a report's mappings come from. Alternatives: release after every run (simple, and no mark to
choose, but it slows the second estimation of a small model by about a fifth for nothing); raise the system's limit (not
ours to set on a user's machine); a process for each run (the cost of starting JAX and of sending the results back, and
the web application would still be one long-lived process).

**134. The parked list gone through to its end: ten points recorded as known limits, the larger benchmark suites and the
written reports put in PLAN.md (2026-12-20; decided by Peter: the funnel point, the suites and the reports in his words,
the other nine on my proposal, to which he raised no objection).** None of the ten changes a result today; each is to be
reopened if it is met in use. *The sampler.* (1) Chains started at a peak where the posterior is far from normal: on the
funnel the peak is in the neck, 13 standard deviations from where the probability is, and chains started there do not
leave it in ten minutes; from prior draws they sample it badly but do sample it; both ways the run says it has not
converged (decision 129). No check that a peak is a fair place to start is built; to reopen with stage 5, where models
with such shapes arrive. (2) Where a ladder is used: a ladder started from a fitted normal was not better than one from
the prior, and the round-trip check asks for more trips than a long ladder can show in 1,000 draws, even with exact
moves (investigated 2026-11-27, not a defect); what it should compare against is not settled. (3) One scan cannot be
interrupted, so a run can pass its time limit by one scan, at most 1,023 gradients for each chain; and worker processes
finish a call together, so each chain waits for the longest trajectory among them. Neither cost is measured. (4)
Pathfinder is the start where no climb ends at a certified peak; on the housing model it was a poor one (35 minutes,
chains left 190 to 2,100 below the settled level); prior draws alone were not tried there. (5) No peak search above 200
unknowns, since the certificate needs the full Hessian (the 501-unknown item-response target ran without one and was
accurate); compiling is serial, in the main process. *The peak search.* (6) A climb pinned against the edge of the
region where the model has a solution does not slide along it (decision 126); the run names such climbs (1 of 69 on the
housing model's mutatis version, 4 of 69 on its reproduction). (7) A peak found for the first time takes three Hessians,
where the first already shows it is a peak (decision 125). (8) If the worker processes cannot all hold the climb's
program the pool shrinks for the whole run (decision 75); not seen since decision 122. *Tidy-ups.* (9) Three searches
for the ranges over a rotation, of which the barrier search may not be needed (it stopped short on 25 of 504 bounds of
Restriction (6) where the softened search stopped on none); to judge when work on ranges resumes. (10) The peak search
sits in the sampler's module, though the peak method uses it too; a move of code only. Accepted earlier and also off the
list: a peak the search does not find (decision 121); one slow climb holding back the first answer (Peter, 2026-12-19);
the walk on a badly scaled target (decision 132). Still on the list, with what was measured on 2026-12-20: the ladder
between peaks of unequal width, a density with no peak, and two unexplained benchmark results.

**135. The benchmark's Brownian-motion target: the reference is wrong, not the sampler (2026-12-20; the check asked for
by Peter).** The question: on the Inference Gym's Brownian motion with unknown scales the default sampler passed its
convergence tests and was counted confidently wrong on every run since November: the mean of the observation noise 0.29
to 0.31 standard deviations from the Gym's ground truth, spreads down to 0.81 of it, the same with smaller steps. The
check uses no sampler. Given the two scales the path of 30 locations is normal, so it is integrated out by formula, and
the two scales are integrated on a grid in their logarithms (481 by 481 over -9 to 9; the same to five digits at 241 by
241, and 2 parts in 10 million of the probability on the grid's edge). Exact: innovation scale mean 0.11553, standard
deviation 0.04031; observation scale 0.11266 and 0.03754. The Gym's ground truth, from its long runs: 0.11985 and
0.04668; 0.10105 and 0.04443. Its means are more than 3 of its own stated standard errors from the exact ones for 27 of
the 32 quantities, 18 for the observation scale, and its spreads are 0.92 to 1.18 of the exact ones. Against the exact
answer the four stored runs (two seeds, before and after decision 125) are accurate by the benchmark's limits: the
largest error in a mean 0.03 to 0.07 standard deviations (a Monte Carlo error of about 0.02), spreads 0.95 to 1.02 of
the exact ones. The two routes agree with each other quantity by quantity in how they differ from the Gym. Not
established: why the Gym's values are off. Noted: the sampler's spreads for the two scales are 4 to 5% narrow in all
four runs, within the limit of 10%. The change (Peter: "yes replace the gyms values"): the benchmark's reference for
this one target is now the exact answer, computed when the target is built (`benchmarks/samplers/inference_gym.py`: the
formula for the locations given the scales, and the benchmark's own grid integration, which now also takes quantities
that are normal given the grid's unknowns and were integrated out by formula; 401 points an axis, 13 s). The other Gym
targets keep the Gym's values. Tested: the formula against the Gym's own density (equal at prior draws to 32-bit
rounding, through the model written out directly); the integration over the locations against the top and curvature of
that direct density, at 64 bits; the grid at half the points; the grid's new part on a normal. The two benchmark runs
made again against the new reference are both accurate (largest error in a mean 0.046 and 0.034 standard deviations,
spreads 0.95 to 1.02), so of the 60 runs of 2026-12-19 10 are confidently wrong, not 12. The Gym's maintainers have not
been told. The other two unexplained results stay in the parked list.

**136. A ladder across peaks has not converged until each peak has had 20 arrivals from the reference (2026-12-21;
decided by Peter after the experiment he asked for).** The defect (parked item 2): on two_peaks_d5 (weights 0.3 wide and
0.7 narrow) the ladder passed every convergence test with the wrong weights. Measured on 8 seeds, in a scratch copy of
the sampler made to go on past its tests: 3 seeds stopped wrong (the narrow peak at 0.86, 0.81 and 0.87 after 1,012 to
5,122 draws a chain), one stopped early and inside the limit by chance (0.73), and four ran 665,000 to 1,000,000 draws a
chain and were right. The cause: the weights between peaks are learned only by states that come down the ladder from the
reference and land in a peak; between such arrivals the posterior rung passes among the states the ladder already holds.
The reference of these runs is the prior, and 1 in 170 of its arrivals lands in the narrow peak. At every pass with the
wrong weights the wide peak had had 124 to 598 arrivals and the narrow one 0, 0, 0, 1, 1 or 4: the shares were those of
where the chains were started, and the chains, started alike, agreed. The right passes came with 451 to 1,007 arrivals
in the narrow peak. Four checks were tried on the same runs. Passing at two blocks running: one seed passed at four
blocks running, wrong each time. The effective sample size of "which peak" from the posterior rung's draws: wrong on one
seed. The chains' shares against the search's shares by the normal approximations: no wrong stop at a tolerance of 0.05,
one at 0.1, and it leans on those shares, which are exact on this target and rough elsewhere. Arrivals in each peak: no
wrong stop at any threshold from 5 to 100. Built: each scan reports which replicas reach the posterior rung having been
at the reference since they were last there; the record counts them, over every scan, for the peak they land in
(`_Search.nearest`: the peak whose normal approximation gives the point the highest density); the convergence tests are
not met until each peak that matters has had `PEAK_ARRIVALS` (20), with a finding that names the peak and the counts;
the counts are in the diagnostics (`peak_arrivals`). Counted only where the run has a ladder and knows two or more peaks
that matter. The 20 is a constant, not a setting: a new setting changes the key of every stored run, as decision 125's
did, and the experiment does not pin the number down (anything from 5 to about 450 gives the same stops). Tests: the
parts (which peak a point belongs to; the test on the counts; the counts over scans that are thinned away; arrivals at
the round trips' rate, with exact moves) and, in the medium tier, the run that used to stop wrong at 1,012 draws. The
six benchmark runs with a ladder that were accurate (two_peaks_d1, two_equal_peaks_d5 and d20, two seeds each) are the
same to the draw. Limits: a peak that matters but holds little of the probability holds a run back until it has had its
20; a ladder added because the chains disagreed, with fewer than two peaks known, is not checked; and the check makes
the run honest, not fast: with the prior as reference the right answer on this target takes about a million draws a
chain, which is the reference's doing (parked item 2).

**137. A ladder across peaks the search found is fitted to them: one wider normal at each peak, with equal weights
(2026-12-21; decided by Peter after the measurements).** The question (decision 136, parked item 2): with the prior as
its reference the ladder between two peaks of unequal width was right only after 665,000 to 1,000,000 draws a chain,
because 1 state in 170 arriving from the prior landed in the narrow peak. Measured on two_peaks_d5, 8 seeds, the
benchmark's precision, in a scratch copy: one normal fitted over both peaks (the fitted reference as it was) 7 rungs, 1
arrival in 13, tests passed after 25,929 to 38,893 draws; a normal at each peak with the covariance of the normal
approximation there times 4, equal weights, 5 rungs, 6 arrivals in 10, passed after 2,277 to 3,415 draws; the same with
the search's shares as weights, 7 in 10, the same draws. No wrong stop with any of the three. Built: the fitted
reference is now made of one such normal for each peak that matters, with equal weights (the search's shares are rough
and did no better); where no peak was found it is one normal fitted to Pathfinder's draws, as before, and with one
component it draws as it did, so those runs keep their draws. `reference="auto"` is the prior, except that a ladder
across two or more peaks the search found is fitted to them, whatever the prior; `"prior"` and `"fitted"` are as asked.
And whenever later climbs find more peaks that matter than the chains were started at, the chains are run again with a
ladder across all of them: before, a ladder to the prior was not run again, and it had counted no arrivals in a peak it
did not know of. Then on harder cases, as built, two seeds each (five unknowns, peaks 10 or more apart, the narrow peak
found by 40,524 climbs): two twisted normals (bananas) of unequal width, 0.3 and 0.7; two Student-t peaks with 5 degrees
of freedom; a wide peak with 0.999 and a narrow one with 0.001; three peaks of widths 1, 0.5 and 0.25 with 0.2, 0.3 and
0.5: all accurate by the benchmark's limits after 1,518 to 17,286 draws a chain (shares within 0.017). With the prior
asked for, one seed: the bananas not converged after 259,268 draws and the three peaks after 443,008; the others
converged after 58,339 to 196,893. The six benchmark runs with a ladder that were accurate stay accurate, on 4 to 7
rungs where they had 7 to 16 and on 1,518 to 3,415 draws where they had 3,415 to 5,122. What this gives up: the prior
reaches every part of the space, and a reference fitted to the peaks found reaches only those, so a peak the search
missed is not reached through the ladder either; the run's statement of what the search could have missed stands as it
was. Not built, for decision (parked item 2): the prior as one more component of the fitted reference; the number of
arrivals asked for as a function of the precision. Found on the way: a peak with a small share that lies far from the
main one. With 0.02 and 0.98, in two of four runs by the fitted reference and in one by the prior the small share came
out 0.027 to 0.030 and the spreads 4 to 17% too wide (one of the fitted runs and the prior run beyond the limit of 10%),
every test passed, with 30 to 34 arrivals in the small peak in the fitted runs: the share's error is what that many
arrivals give, about the square root of 2 over their number in proportion, and more than the effective sample size says.

**138. How many arrivals a peak must have had follows from its share and the precision asked, and is never fewer than 20
(2026-12-21; decided by Peter).** This changes the number in decision 136. The reason: with 20 for every peak, runs on
two peaks with 0.02 and 0.98 of the probability, 10 apart, passed every test with 21 to 34 arrivals in the small peak
and its share at 0.015 to 0.030, and with spreads up to 15% off (decision 137). A share learned from N arrivals is off
by about the square root of 2 / N of itself: the count of arrivals varies as its square root, and how long each arriving
state then stays at the posterior varies about as much again. A change of dp in a peak's weight moves a mean by at most
dp over the square root of p (1 - p) posterior standard deviations, p being the peak's share, since the peaks are what
spreads the posterior. So for a mean to be right to the precision asked each peak needs 2 p (1 - p) / precision^2
arrivals: 672 for a share of 0.7 or 0.3 at the benchmark's precision of 0.025 (the right runs of decision 136 had 451 to
1,007 in the narrow peak when they passed), 168 at the default of 0.05, 63 for a share of 0.02, and the least, 20, for a
share of 0.001. The factor 2 is a rough argument, checked on two targets only. Built: the record counts the posterior
rung's draws in each peak over every scan, for the shares; `_arrivals_wanted` gives the number for each peak; the
finding names the peak that is furthest short, its share, and what every peak has had and needs; the numbers wanted are
in the diagnostics (`peak_arrivals_wanted`). Measured after it, two seeds each, in scratch: the peak with 0.02 (wide
main peak, and narrow main peak) converged after 2,277 draws a chain where it had after 675 to 1,012, with 82 to 97
arrivals in the small peak and its share at 0.020 to 0.025; means within 0.03 standard deviations; spreads 0 to 10%
wide, one run of the four at 10.2% against the benchmark's limit of 10%. That limit is on the spread, which this rule
does not aim at: on this target the spread hangs on the small share, and 1,600 independent draws would miss the limit
about one time in four. The other cases of decision 137 are as accurate as they were (one took one block more), and so
are the six benchmark runs with a ladder (the equal peaks one block more: 3,415 and 5,122 draws).

**139. A peak the search misses is accepted as missed: the ladder is for weighing the peaks that were found (2026-12-21;
decided by Peter).** The question: a reference fitted to the peaks found reaches only those, where a ladder to the prior
reaches every part of the space in time (on three peaks a ladder to the prior weighed all three though its search had
found two; decision 137). The proposal was to keep the prior as one more component of the fitted reference. Not done,
and not to be tried: a ladder from the prior is the wasteful thing decision 137 left (1 arrival in 170 in the narrow
peak), finding peaks is the search's work, and what the search may have missed is stated by every run and accepted
(decision 121). So the cost of a missed peak is known and stated, and a caller who wants the prior's reach can ask for
it (`reference="prior"`).

**140. A climb up a needle is recognised and ended: the density rising only as fast as the room around the point shrinks
(2026-12-21; proposed by Peter, who asked whether the cliff could be detected; decided by him after the measurements).**
The problem (parked item 5): on a model whose density has no highest point, a climb never ends, and on a model slow to
evaluate the first climbs took the whole time limit. Such a density rises without limit where a scale can go to zero (a
measurement error, with every hidden value fitted exactly), and holds no probability there. A rule by distance from the
prior was set aside as unsafe (real peaks of the two larger DSGE models lie as far out), and recorded with the sentence
that no sign tells such a climb from a slow climb to a far peak; that sentence was wrong. The sign is in the Hessian.
The *room* at a point is minus half the sum of the logs of its downward curvatures, the log of the volume of a normal
distribution fitted there, so height + room is the log of the probability that could sit there. Measured on our own
climb: on the benchmark's model with no peak (53 unknowns) the height rose from -96 to 550 while the sharpest curvature
grew from 2e4 to 2e15 and height + room fell from -113 to -137; on a climb of the small DSGE (15 unknowns, certified)
the sharpest curvature stayed between 1,600 and 9,000 and the room between -20 and -26 while the height rose 330; on the
housing model (58 unknowns, certified after 787 evaluations) the height rose 5,196 and the room fell 22. Then recorded
densely (a look every 10 evaluations per unknown) on three starts of each of 41 benchmark targets and two of the small
DSGE, and rules tried on the records: at 84 checks on 47 climbs that certified a peak, height + room rose by 0.76 of the
gain in height or more; on the climbs with no peak ahead (the hidden-level model with 53, 203 and 403 unknowns, and the
Inference Gym's Brownian motion and Lorenz bridge with unknown scales, which behave the same way) by -0.2 to 0.06 of it,
check after check. Built (`_climb`, point 4 of its description): each time the walk has gained 50 in log density since
the last check, and has made 5 times a check's cost in evaluations since then (so the checks add a fifth to a climb's
work at most, and nothing to a short climb), the Hessian is taken where the walk is, without disturbing the walk; the
check fails if height + room rose by less than half the gain in height; two failures in a row end the climb, not
certified. Two, because a walk into a narrow peak that stands on a wide base loses room once, where it enters the peak.
The first check only takes the measure. The search counts such climbs and its statement says how many ended up a needle
and what that means; the chains start as they do when no peak is found. The 50 is a choice inside a measured range, not
derived: on the records any gain from 1 to 100 ended none of 92 climbs to real peaks and 13 to 15 of the 15 with no peak
ahead; 200 began to miss them and 500 missed most; it has to be several times the wobble of the room between looks
(usually 1 to 4, at times 10 to 35). Measured after the build: the benchmark's model with no peak, 69 climbs all ended
up a needle, the same draws and the same accuracy as before, in 37 s where it took 84; the same model made slow (9 ms a
gradient, limit 180 s): the first four climbs ended in 18 s where they had taken all 180, and the run had 75 draws a
chain where it had 1 (not converged either way: the model is too slow for 180 s). Brownian motion with unknown scales:
the same draws, 68 s for 82. Unchanged: eight schools, two peaks, the hidden-level model with 203 unknowns (no search
above 200 unknowns), and the funnels, whose climbs end at the peak in the funnel's neck before a second check can be
made (that peak holds almost no probability either, about e^-50 of what the mouth holds in 10 unknowns; starting chains
there is the known limit of decision 134). Limits: a threshold, not a proof; a peak that holds probability and is
reached only by a long climb on which room is lost as fast as height is gained would be ended (none met); on a slow
model the first climbs still cost what about three checks' spacing costs.

**141. The two benchmark results with no known cause are explained: one is the reference's error, the other a spread the
convergence tests do not cover (2026-12-21; the investigation asked for by Peter).** *The small stochastic volatility
model* (the Inference Gym's, 103 unknowns). The default sampler passed its convergence tests and was counted confidently
wrong on every run since November, for one quantity of 103: the spread of the mean log volatility, 1.24 and 1.23 against
the Gym's 1.048. Why that quantity is hard: when the persistence is near 1 the log volatilities are close to a random
walk and say little about their mean, which then ranges as widely as its Cauchy prior lets it. In the sampler's draws
the 3.6% with a persistence above 0.99 have a spread of 3.65, and the quantity's kurtosis is 22. The check uses no
sampler for the hyperparameters. Given the 100 log volatilities the data say nothing more about the three
hyperparameters, so their distribution is their prior times the density of the log volatilities as an autoregression;
the mean is integrated out by formula (its Cauchy prior written as a mixture of normals) and the other two, with the
mixing scale, on the benchmark's own grid (the same to six decimals at 61, 101 and 161 points an axis, and the same to
six decimals, on four draws, as a second grid written separately in other coordinates). Averaged over draws of the log
volatilities, the spread of the mean log volatility is 1.270 (1,156 draws from a run at the benchmark's standard, seed
0, whose own draws give 1.240) and 1.262 with a standard error of 0.007 (1,200 draws from a longer run on a seed no
suite uses, 4 chains of 38,893, whose own draws give 1.264; a second long run's give 1.263). 96% of the quantity's
variance is within a draw of the log volatilities, so the answer rests little on the sampler that drew them. How the
Gym's value was made: by Stan, 10 chains of 50,000 draws, on the model written through standard normal shocks
(non-centred). The same posterior written that way and given to our sampler: 148 of 13,660 trajectories broke down
(1.1%, after the steps had been made smaller); the persistence was above 0.99 in 1.9% of draws (exact: 3.5%) and never
above 0.997; the spread of the mean log volatility was 0.92; and the run said "converged", with the warning about broken
trajectories. The exact computation given that run's own log volatilities says 1.267. So that way of writing the model
keeps a sampler out of the region where the spread comes from, and the Gym's 1.048 lies between that run's 0.92 and the
exact 1.26. Not established: that the Gym's Stan run went wrong in this way (its draws are not available); the Gym's
maintainers have not been told. The change (Peter: "yes"): the benchmark's reference for that one quantity is the
computed one, mean 7.852 (standard error 0.0075) and spread 1.262 (0.0070); the Gym's 7.915 and 1.048 are 8 and 30 of
those standard errors away. Proposed to Peter for all three hyperparameters; done for one, because for the persistence
and the shock scale the Gym's values are within 1.5 standard errors of the computed ones, and the computed ones would be
the less precise (62% and 7% of those two's variance is within a draw of the log volatilities, so their computed values
are mostly the sampler's own). The two benchmark runs made again against the new reference are both accurate: the
largest error in a mean 0.028 and 0.019 standard deviations, spreads 0.98 to 1.01. Of the 60 runs of 2026-12-19, 8 are
confidently wrong, not 10, and none of them is on a held-out target. *Student t in 10 dimensions* (5 degrees of freedom;
3 of the 4 stored runs outside the 10% limit on a spread, by up to 33%). Not a bias: a run of 155,572 draws has every
spread within 1.5% of the truth and every mean within 0.003 standard deviations. The sampler stops when the means are
known: its tests are on means (and on the chains agreeing), and on this target a draw is worth 1.2 to 1.7 independent
draws for a mean and 0.24 to 0.35 for a squared deviation, which is what a spread is the mean of. So a run stops after
450 to 675 draws a chain with about 430 effective draws for the spread of a heavy-tailed quantity. The long run cut into
runs of that length fails the 10% limit in 31% of runs of 450 draws a chain and 25% of 675 (6% at 2,277); independent
draws from the target fail it 5% of the time at 1,600 draws and 2% at 2,700. So the benchmark's limit on the spread asks
for more than the convergence tests promise on a heavy-tailed target. No change to the sampler is decided here: what a
test on the spread would cost is measured and is in the parked list. Code and tests
(`benchmarks/samplers/inference_gym.py`, `tests/benchmarks/test_inference_gym.py`): the hyperparameters given the log
volatilities, tested against the model's prior written out directly at 64 bits (itself equal to the Gym's to 32-bit
rounding) with the mean integrated numerically; the averaging over draws, on two paths; the grid at twice the points
(medium); and that the reference is the Gym's but for that one quantity, with the Gym's values for it many standard
errors from the computed ones and its values for the other two within 3.

**142. A run has not converged until each unknown's spread is known to the precision asked; a run whose trajectories
keep breaking down is left as it is (2026-12-22; decided by Peter; closes the last two points of parked item 2).**
Before: the convergence tests were on means and on the chains agreeing, so a run could stop with a spread known far less
well than its means (decision 141). Now, as well: the standard error of each unknown's standard deviation must be at
most `precision` of that standard deviation, as the standard error of each mean must be at most `precision` standard
deviations. The variance is the mean of the squared deviations from the mean, so its standard error is their standard
deviation over the square root of their effective sample size, and the standard deviation's, as a share of itself, is
half the variance's: sqrt(kurtosis - 1) / (2 sqrt(effective sample size of the squared deviations))
(`convergence.spread_error`; for independent normal draws 1 / sqrt(twice their number); with counted draws, of the
spread among those). No setting was added: the rule follows `precision`. A run's diagnostics carry the largest such
error (`max_spread_error`), and a run that stops short names the unknown and the error. Considered and not taken: asking
for as many effective draws for the spread as for the mean. Measured on one run each of 25 targets it would have
lengthened 19, by a median of 1.7 times over all 25, most on targets close to normal, which do not need it (a normal's
spread needs half the effective draws its mean does), and on the long Student-t run cut into runs it still left 1 of 15
outside the benchmark's limit (the rule taken: 0 of 15, at a median of 1.07 times over the 25). Measured after the
build, the short suite before and after (`short-8` and `short-9`; default method, 2 seeds, 38 runs): accurate 32, from
28; confidently wrong 4, from 8; not converged 2, as before. Made right: both Student-t runs (spreads 1.08 to 1.33 and
0.89 to 1.01 of the truth before; 1.00 to 1.03 and 0.98 to 1.03 after), the strong banana's wrong seed (up to 1.13; now
0.94 to 0.98) and one run of the normal with widely differing scales (a mean 0.107 standard deviations off, now 0.057,
from the extra draws). The four still wrong are on the narrow second peak the search misses (the limit accepted in
decision 121). The cost in gradients, after over before, for the 36 runs converged both times: median 1.28; 14 runs the
same (two peaks, the hidden-level and forward-looking models, the normal in 2 dimensions); the 14 on targets close to
normal 1.2 to 1.7; the mild banana 3.1 and 4.9; Student t 4.6 and 19; the strong banana 10 and 875. That last run went
from 13 s to 323 s: at 38,893 draws a chain the spread's error was just over the limit, at 58,339 it was 11.7% and the
effective draws for the means had fallen from 6,430 to 1,478, the chains having reached a far part of the banana they
had not been in, and it took 7.5 million draws a chain to settle. The answer it had given before, after 7,683 draws, had
spreads 3 to 8% narrow; the long one's are within 2%. So the rule caught chains that had not been everywhere; on a slow
model such a run ends at its time limit and says "not converged", naming the spread. The small stochastic volatility
model (one run): 25,929 draws a chain where it took 11,524, 356 s for 306, accurate. Limits. The cost has no ceiling on
a heavy-tailed or strongly curved posterior. The rule rests on the fourth moment, which on such a posterior is itself
poorly known: where the draws so far understate it, the run stops as early as it did before. A quantity whose spread
does not exist (tails like a Cauchy's) can never pass: such a run said "converged" before, and now uses its whole time
limit and says "not converged", naming the quantity. The demonstrations' models have not been estimated again with the
rule. *Trajectories that keep breaking down.* Met in decision 141: the stochastic volatility model written through
standard normal shocks said "converged" with one spread 27% narrow, 1.1% of its trajectories broken after the steps had
been made smaller. Is there a sign in the broken trajectories that tells such a run from accurate ones? Measured on that
run and six others, five of them accurate: none. Not their share (accurate runs up to 0.57%; decision 113 had 6.3%
before steps were made smaller). Not where they start (in every run far out along one unknown, 2 to 5 standard
deviations from the centre). Not how closed that region is (of the trajectories started in the worst 1% tail of one
unknown, 27% broke in that run, 23% in an accurate one, 12 to 15% in three other accurate ones, 2 to 3% on the strong
banana, one of whose two runs was wrong). So they stay a warning (decision 113). Tried: still smaller steps (an
acceptance of 0.99) on that run, one seed: 0.4% of trajectories broken, the spread 0.92 of the exact one, the
persistence above 0.99 in 3.7% of draws (exact 3.5%; 1.9% before), at about 2.2 times the work a draw; on a second seed
neither setting came through warm-up in 1,500 s. A second cut of the steps where trajectories go on breaking was not
built (Peter: "no dont do a second step reduction, let's just accept what we have now"), and the question is not kept
open. Noted: under the new rule that run would not have stopped where it did (the spread's error for the quantity was
3.2% against 2.5%); whether it would then have come right was not run. Tests: the reported error against how much the
standard deviation varies over 1,000 simulated sets of chains (independent, autocorrelated, heavy-tailed, skewed, and
counted draws: within 4%); the formula for normal draws; an unknown that never moves; the convergence tests on a
heavy-tailed unknown whose means are known and whose spread is not; and, medium, the sampler on the benchmark's Student
t, which goes on until the spreads are known.
