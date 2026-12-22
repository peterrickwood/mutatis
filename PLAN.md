# Plan

How mutatis gets built, and in what order. What mutatis is, and why, is in [README.md](README.md).

**The framework is the product.** The aim is a set of small building blocks that combine to express, solve, estimate and compare many kinds of economic model. The demonstrations below are **milestones that stress-test that framework**, not things to build one at a time. If each demonstration needed its own code there would be no framework, only a collection of models, which people already have.

Two things follow, and they shape every stage:

- **Modularity comes first.** The question to get right is: what are the building blocks, and how do they combine? Small parts behind narrow contracts are what make an assumption or a method swappable.
- **Every method is tested alone.** Numerical methods especially get unit tests that need no whole model. Whole-model tests are few and slow.

## What the project's success depends on

Four things do most to decide whether mutatis gets used. The plan should be built around them.

1. **Import Dynare model files.** Most published models of this kind are distributed as Dynare files. Reading them means existing models come in without being retyped, and anyone with a Dynare model can try mutatis on it.
2. **Reproduce published results exactly.** Two or three well-known published models, matched number for number against the original code. This is how the tool earns trust.
3. **One flagship demonstration that people care about.** A real question about the Australian economy, answered under many variants of the assumptions, showing the change-and-compare workflow doing something that is tedious by hand. The chosen question is below, under [The flagship demonstration](#the-flagship-demonstration).
4. **Economists as co-owners.** The library of blocks, the choice of demonstrations and the field's trust all need people from inside the field. The first users in view work with SVARs, so SVARs need to be supported early and well.

## Demonstrations, in order

The order is agreed. Which papers to use is not yet confirmed. Everything is built from published papers, their public replication files and public data only.

1. **An SVAR from published RBA research.** Candidate: Read (2022), "Estimating the Effects of Monetary Policy in Australia Using Sign-restricted Structural Vector Autoregressions", RBA Research Discussion Paper 2022-09. MATLAB code and data are public. It reports results two ways: under one conventional prior, and as the range of answers across every prior consistent with the restrictions. Reproducing the second needs restrictions with no prior behind them, reported as ranges (README, "When the data cannot decide").
2. **A simple textbook DSGE.** A small model whose answers are well known, to prove the path from specification through solving to estimation before anything large is attempted. Which textbook model is to be chosen.
3. **A larger DSGE, as close as public sources allow to what the RBA uses.** Candidates: Rees, Smith & Hall (2015), "A Multi-sector Model of the Australian Economy", RBA Research Discussion Paper 2015-07, and Gibbs, Hambur & Nodari (2018), "DSGE Reno: Adding a Housing Block to a Small Open Economy Model", RBA Research Discussion Paper 2018-04, which adds a housing block to it. The housing model's Dynare code and data are public; its read-me says "All files are available for external release". The base model's code is not public: the RBA's supplementary page for RDP 2015-07 returns "404 Page Not Found", and the University of Sydney model hub offers only the housing version (checked 2026-11-26). But the base paper prints the whole log-linearised model (Appendix A, equations A1 to A61), its calibration (Table 1), its estimation results (Tables 3 and 4) and its data definitions (Appendix B). So the base side is rebuilt from the paper and matched approximately, because the data have been revised since; the housing side can be matched exactly. The RBA now calls its DSGE model DINGO; no public paper documenting it under that name was found, but a 2026 RBA paper (RDP 2026-02) still runs its DSGE exercises on the RDP 2018-04 model.
4. **A block estimated from data on individual households or firms (set aside 2026-12-01: for later, not on the main path).** One block (for example, how household spending or firm investment responds to interest rates) is estimated from microdata and then plugged into one of the earlier models behind the same interface. Synthetic or public data is enough: the point is to show what can be done, not to build the right component. Which block, which data and which model it plugs into are to be chosen. The README's caution about learned blocks applies.
5. **MARTIN, the RBA's macroeconometric model.** Ballantyne and others (2019), "MARTIN Has Its Place: A Macroeconometric Model of the Australian Economy", RBA Research Discussion Paper 2019-07. This is a third family of model: a large system of equations, mostly looking backward, with the estimated ones fitted one at a time by least squares. Start with a handful of core equations and expand from there. What the public material allows (checked 2026-11-26):
   - The online appendix prints every equation, around 140 of them. About 50 carry estimated coefficients, each with standard errors and its sample period (the paper itself counts "over 30" behavioural equations). So the model can be written down with the published values without re-estimating anything.
   - The public files are an EViews workfile holding the model and data, and EViews programs that run five scenarios, the first being a rise of one percentage point in the cash rate held for a year. They are released "for academic and personal use only". They can be used to check against, but not copied into this repository.
   - About twenty data series are proprietary and are replaced by simulated data in the public version: housing prices, bond yields, oil prices and most of the world variables. Equations that use them cannot be re-estimated from public data.
   - The model is nonlinear, so its responses depend on where the economy starts. The read-me says the public version will not exactly match the figures in the paper. The data behind the paper's figures are public.
   - Two things mutatis would need for it: estimating one block at a time while the rest is held fixed, and solving a path with chosen variables held at given values.

   So the realistic target is to write the model from the published equations, re-estimate the equations that use only public data, and match the published responses approximately. Exact reproduction of the whole model is not possible from public sources.

## The flagship demonstration

**What does a rise in the cash rate do to output and inflation?** The question is answered by three families of model inside one framework: the SVAR (demonstration 1), the larger DSGE (demonstration 3) and MARTIN (demonstration 5). The differences between the answers are then traced to the assumptions that produce them, by changing those assumptions one at a time.

The RBA has published on this question, which gives a benchmark: Mulqueeney, Ballantyne & Hambur (2025), "Monetary Policy Transmission through the Lens of the RBA's Models", RBA Bulletin, April 2025. It compares MARTIN with the RBA's DSGE and notes that the two give noticeably different answers.

## Decided

- **Our own core on JAX, not built on gEconpy.** gEconpy already parses models, derives equations from agents' optimisation problems, and solves and estimates DSGE models. It is not the base because it is licensed GPL-3.0 (mutatis is Apache-2.0), is built on PyTensor and PyMC, centres its estimation on the Kalman filter, and has no SVAR support. It is to be used as a reference to test against, alongside Dynare. "Our own core" means a thin layer over existing JAX libraries, not everything from scratch.

## Rules

1. **A demonstration contains no Python.** It is a folder holding a specification, a list of edits, a data manifest and stored reference results, run by one generic command.
2. **Every capability has two consumers.** Anything added because a demonstration needs it must also be exercised, in a fast test, by a toy model from a *different* family before the demonstration is accepted. A sign restriction built for the SVAR is also tested on a forward-looking toy.
3. **No model-family names in the core.** A check in the test suite fails if `svar`, `var`, `dsge` or `martin` appears in an identifier outside the block library, the import code and the demonstrations. Code chooses what to do by asking what a model *can do*, never what kind it is.
4. **Lower layers do not know about higher ones.** Enforced by an automatic import check (see Layout).
5. **Stop and discuss** whenever a demonstration seems to need a special case, or a building block's contract has to change.

## The building blocks

Two contracts sit in the middle. Everything else is on one side or the other.

```
 specification ─► equation system ─► SOLVED MODEL ─► POSTERIOR PROBLEM ─► draws ─► quantities ─► compare
      ▲  (edits)     (expectation      (contract 1)     (contract 2)                  (responses,
      │               rewrites)                                                        forecasts, ...)
      └──────────────────────────────── versions and results ◄──────────────────────────────┘
```

| Building block | What it is |
|---|---|
| **Specification** | Pure data: blocks, each with ports (the variables it takes in and gives out), parameters, shocks and equations or a named JAX function; data links; restrictions; the expectations setting. The internal data structure is the real model. YAML is the first way to write one; a Python interface can follow. No JAX in this layer |
| **Equation** | A syntax tree with time shifts and explicit "expected value of" nodes |
| **Edit** | One of a fixed list of pure functions from specification to specification: set a prior, fix or free a parameter, set a shock's distribution, set the expectations setting, add a restriction, add a data link, add, remove or replace a block, replace one equation inside a block. A block may only be replaced by one with the same outputs; it may read different inputs, if the model produces them. A version is a specification; the difference between two versions is a list of edits |
| **Expectation scheme** | A rewrite of the equation system. Rule-of-thumb replaces each "expected value" node with an expression in past values; discounted scales it; rational leaves it. What is left decides whether a solve is needed |
| **Solver** | Turns an equation system and parameter values into a solved model. Kinds: none needed, resting point (steady state), linear forward-looking, whole path. Reports failure (no stable solution, or many) as a status, never by crashing |
| **Solved model** (contract 1) | Can give the starting state, step the state forward given shocks and any outside variables, and say what would be observed. May also declare optional abilities: "I am linear with bell-curve shocks, here are my matrices"; "I can recover the shocks from observed values"; "I can solve a path with some variables held at given values" |
| **Shock handling** | Joins the two contracts. Three ways, chosen from the solved model's declared abilities: *sample* the shocks as unknowns; *average them out* exactly (Kalman filter); *read them off* the data |
| **Posterior problem** (contract 2) | The log prior and the log likelihood as two separate functions, a way to draw from the prior, and a layout. The layout names every unknown, gives its shape and allowed range, and gives its role: sampled, fixed, or restricted with no prior behind it. The two functions are kept separate because bringing the data in gradually needs them separately |
| **Sampler** | Draws from a posterior problem. Kinds: gradient-based chains started at the peaks a search finds, with a tempering ladder where there are several (the general sampler; sequential Monte Carlo, the first default, was removed 2026-12-12, decision 104); an exact formula for the regression case; a quick approximation around a peak |
| **Quantity** | A named result computed from a solved model and parameter values: a response to a shock, a forecast, a structural coefficient, the response in a scenario. One definition, four users: reports, restrictions, priors on behaviour, comparison |
| **Restriction** | An inequality or equality on a quantity |
| **Bounds** | For unknowns with the role "restricted with no prior": the smallest and largest value of a quantity over everything the restrictions allow, for each posterior draw. Includes a check that the likelihood really does ignore that unknown, and refuses otherwise |
| **Isolate** | Cut one block out at its ports and feed its inputs from data, giving a small model that can be estimated alone. With "post the estimates back as priors", this is equation-by-equation estimation, and also the microdata block |
| **Scenario** | A statement of what is held at what values and which shocks adjust to make that so. Needed so that "a rise in the cash rate" means the same thing in all three model families |
| **Check** | A function from a specification (or results) to a list of findings: counting, unique stable solution, identification, interchangeable parts |
| **Versions and results** | A store keyed by specification, settings and random seed, plus comparison of quantities between versions |

How the awkward cases fit the same blocks, with no subsystem of their own:

- **A sign-restricted SVAR** is a block with three parameters: the lag coefficients, the size of the forecast errors, and the split of those errors into shocks (a rotation). Sign and zero restrictions are restrictions on quantities. Giving the rotation an even prior produces the conventional result; giving it the role "restricted with no prior" produces the range. Read's two sets of results differ by **one edit**.
- **MARTIN** is many blocks, each estimated through *isolate* by the exact regression formula, then run together as one nonlinear step-forward model. Its scenarios use *scenario*.
- **A DSGE** is blocks whose equations contain "expected value" nodes, the rational scheme, and the linear forward-looking solver. The housing expansion is a *replace block* edit.

## Layout

```
mutatis/
  numerics/     arrays in, arrays out: root finding, linear forward-looking solve, Kalman filter and smoother, rotations
  dist/         distributions and their transforms
  spec/         pure data: specification, blocks, ports, equation trees, edits, diff, YAML reader   (no JAX)
  compile/      specification -> equation system; expectation rewrites; isolate
  solve/        equation system -> solved model
  measure/      data links, transforms, missing values
  quantities/
  infer/        shock handling, posterior problem, samplers, bounds, checks
  versions/     results store, compare
  library/      ready-made blocks
  io/           Dynare import
demos/          outside the package: specifications, edit lists, data manifests, reference results
tests/
```

Import rules, checked automatically: `numerics` and `dist` import nothing else of ours. `spec` imports no JAX. `infer` sees a solved model only through contract 1. Nothing imports `library`, `io` or `demos`.

## Testing

**Three tiers.**

| Tier | What | When |
|---|---|---|
| Fast | Unit tests of single building blocks. The great majority of tests | Every change; only the area touched |
| Medium | Agreement between methods on small models; calibration of samplers | On request and before a milestone is accepted |
| Slow | Replication of a demonstration against stored reference results | At milestones only |

**Kinds of test, by building block.**

- **Numerical methods**: cases with a known formula (one-variable Kalman filter; the forward-looking toy whose answer is 1/(1 − a·ρ)); a brute-force alternative (the likelihood computed as one large bell curve, against the Kalman filter); automatic derivatives against finite differences.
- **Properties that must hold for any input**, tested on many random inputs: the likelihood does not change if the hidden variables are relabelled or reordered; rotating the split of shocks leaves the likelihood unchanged.
- **Shock handling**: the three ways, and brute force, give the same likelihood at fixed parameter values on small samples.
- **Samplers**: simulate data from known parameters many times and check the posterior covers the truth as often as it should; targets with a known answer, including two-peaked and ridge-shaped ones.
- **Bounds**: two- and three-variable cases where the allowed set has a formula, and a dense grid of rotations as a cross-check.
- **Specification**: read, write and read again gives the same thing; the difference between a specification and its edited version is the edit.
- **Reference results from Dynare and MATLAB**: solution matrices, likelihood values and responses at fixed parameter values, stored with a note of where they came from. These are deterministic and must match to numerical precision.

**Where exact agreement is and is not possible.** Deterministic pieces must match exactly. Results that come from random sampling cannot match number for number; they are compared within a tolerance derived from the sampling error itself, which is stated in the test. No other loosening of tolerances.

**Removing special structure must not break anything.** For each shortcut there is a test that removes the structure it relies on (for example, give one shock fat tails) and checks that the general route takes over and approaches the shortcut's answer as the structure is restored.

## Stages

Each stage lists the *general* capabilities it adds. A demonstration is accepted when its replication test passes and every new capability has its second, different-family test.

**Order (agreed 2026-12-01).** After stage 4 comes stage 6, then stage 7: the microdata demonstration (stage 5) is off the main path, kept for later. The general approach to sampling and estimation (parked items 2, 4, 5, 6, 9 and 10: the default sampler, the optimisation methods, the peak search, the review of 2026-11-30) is taken up after the demonstrations, not before; until then they run on the defaults of decisions 79 to 83. That work began on 2026-12-12: its status is under "After the demonstrations", below stage 7.

### Stage 0: foundations, before any demonstration

Four toy models go through **one** code path, so that the building blocks cannot shape themselves around SVARs:

- a hidden-level model (one hidden variable seen with error);
- a two-variable VAR;
- a one-equation forward-looking model with a known solution;
- one backward-looking error-correction equation.

Order of work:

1. Project skeleton: package, test tiers, automatic checks for the import rules and the family-name rule.
2. **A paper exercise, reviewed with you before any parser is written**: the specifications written out by hand for the four toys, a VAR with lags and a rotation, three MARTIN equations, and the housing expansion as a list of edits. This is the cheapest test of whether the specification can express what is needed.
3. Distributions and transforms.
4. Numerical methods, on arrays only: root finding, the linear forward-looking solve, the Kalman filter and smoother, simulation.
5. Specification data structure, equation trees, YAML reader, edits and diff. Sets, vector variables and matrix parameters are in from the start, because a VAR needs them. Block templates over sets, with the `extend_set`, `bind` and `untie` edits, are built here too, so the machinery the housing expansion needs is tested from the start. Numbers written directly in equations are allowed: they are found automatically, listed as unnamed fixed values, included in sensitivity checks, and can be made into named parameters with one edit (see docs/design/specification-sketches.md).
6. Compile and the expectation rewrites.
7. Solvers and contract 1.
8. Shock handling and contract 2.
9. Samplers: gradual introduction of data with gradient moves; the exact regression formula.
10. Quantities: responses, forecasts, estimates of hidden variables.
11. Results store, comparison and the single generic run command, all without a web app.

Accepted when: all four toys run through the same code with no branch on model family; an edit to each toy produces a comparable second version; and the two experiments under Risks have been run and reported.

**Status (2026-11-26): built.** Steps 1 to 11 are done, with a fifth fixture model written with templates. Both risk experiments have been run (see Risks): the forward-looking solve is fine; sampling the shocks needed NUTS chains instead of SMC. Acceptance: `tests/test_stage0_acceptance.py` (slow tier) estimates every toy through the one generic path and compares each with an edited version; see the decisions log for choices made along the way.

### Stage 1: Read's SVAR (demonstration 1)

What the paper needs (from its public pages and read-me; not yet checked against the data file): four variables (cash rate, real GDP, trimmed-mean inflation, the trade-weighted exchange rate), four lags, quarterly data from 1984 to 2019, three outside variables that feed in but are not modelled (terms of trade, US GDP, the US policy rate), and six sets of restrictions. The sets restrict responses to a shock, coefficients of the interest-rate rule, and the relation of the shock to an outside measure of policy surprises. The data are public and ship with the paper. The original MATLAB code may be used with attribution; its read-me says the richest set of restrictions took about 18 hours to run.

Adds: lags at realistic size; outside variables that enter a model without being modelled; parameters with special allowed ranges (a rotation); restrictions on quantities, including structural coefficients; the role "restricted with no prior" and the check that the likelihood ignores the unknown; drawing ignored unknowns from their prior; bounds and ranges; data links to public series.

Second-consumer tests: a sign restriction on the forward-looking toy's response; bounds on a toy with a parameter the data cannot inform; the exact regression formula on the error-correction toy; an outside variable feeding the hidden-level toy.

Accepted when: Read's results under the conventional prior and as ranges are both reproduced, and the paper's six sets of restrictions exist as six lists of edits to one base specification. Running time for the richest set is measured and reported; an 18-hour original means this may be a slow test even when correct.

**Status (2026-11-28): accepted. All six sets of restrictions reproduced, conventionally and as ranges.** `demos/read2022` holds only data: the model, a data manifest, the six restriction sets as edit lists, the edit that removes the rotation's prior, a report list, and Read's published figure data. `tests/test_stage1_read2022.py` (slow tier) passes, 12 tests in 4 hours 6 minutes on this 8-core machine (shared with other jobs for part of it):
- Conventional results: all 1,512 published statistics (6 sets, 4 responses, 21 horizons, mean and 68% interval) agree with Read's within sampling error, estimated by a bootstrap. For Restriction (6), Read's published figure comes from replication code that pairs the proxy with the VAR's values from 36 quarters earlier (decision 46): the test gives that pairing as data, and the demonstration's model pairs them as the paper describes.
- Ranges: our bounds are exact. On sampled draws an independent optimiser never finds an allowed value outside them (largest gap 1.8e-11 for sets 1 to 5, by the exact one-column method; 1.3e-11 for set 6, by the search over rotations, decisions 45 and 53, with 1,213 optimiser solutions checked). Against Read's published range statistics, 1,989 of 2,016 agree within sampling error; the others are where his bounds are not the exact ones (decisions 28 and 53; for set 6 his come from 5,000 random rotations, which his paper says are too narrow). The criterion (exact ranges rather than Read's numbers) is confirmed (decision 32).
- Running time of the richest set, (6) as ranges: about 3 hours for 1,000 draws, most of it the softened search's 16 starts for each of 168 bounds per draw (decision 53); before that search was added it took an estimated 25 minutes (about 1.5 s per draw), with bounds that sometimes fell short. Read's read-me gives about 18 hours for his code.

Added for Restriction (6), all general: the exact regression formula block by block, each block with its own sample (decision 44); restrictions that truncate the prior in every sampler (decision 47); ranges with any sampler (decision 48); the search over rotations for restrictions on several columns, with its softened form (decisions 45 and 53).

**To do later: a thorough written report on the replication of Read (2022).** What was reproduced and how it was checked, set by set; every difference from the published results and its cause (with the evidence and our confidence in it), including where his range bounds are not exact; what could not be reproduced and why; running times against the original's.

### Stage 2: a textbook DSGE (demonstration 2)

Adds: steady state at realistic size; linearisation by automatic derivatives; the linear forward-looking solve with failure statuses, in a sampler that crosses the boundary of the stable region; priors on parameters at scale; Dynare import for a simple model; expectation schemes beyond rational.

Second-consumer tests: an expectation rewrite on a backward-looking toy is a no-op; the imported Dynare model and the hand-written specification give identical results.

Accepted when: solution matrices, likelihood and responses match Dynare at fixed parameter values, and switching expectations from rational to rule-of-thumb is one edit.

**Status (2026-11-27): its tests pass; two parts of the acceptance condition are met indirectly (below).** The model is Herbst and Schorfheide's small New Keynesian model (decision 49), in `demos/herbst_schorfheide2016`: a specification, the same model in Dynare's language, a data manifest and reference results. `tests/test_stage2_herbst_schorfheide.py` (slow tier) passes: the log-likelihood and log prior density at two points equal the authors' own code's (to 1e-12); the first-order solution equals Dynare 6.5's (56 coefficients, to 1e-10); the Dynare file imported through Dynare's preprocessor gives the same likelihood and priors; switching to rule-of-thumb expectations is one edit; the posterior from the default sampler agrees with the authors' own random-walk Metropolis-Hastings run (200,000 draws, in Octave): every parameter's mean and standard deviation within 5 standard errors of the difference (the largest, 1.2 for a mean and 2.7 for a standard deviation). Met indirectly: the likelihood is checked against the authors' code, not against Dynare's own likelihood routine, which was not run; responses are not compared separately, since they follow from the solution matrices, which match Dynare's. Added for it: nonlinear models solved to first order around a steady state found from values the specification gives (decision 50), checked against a closed-form growth model and against Dynare on a real business cycle model; the Dynare import (decision 51); the inverse gamma prior for standard deviations, and data files without dates (decision 52). Second consumers: the steady state on a backward-looking growth model; the expectation rewrite left a backward-looking toy unchanged; the Dynare import on a real business cycle model. Still to do: the steady state at realistic size waits for stage 4's model.

### Stage 3: read-only web inspector

Draws any specification as a graph of blocks; shows equations, priors against posteriors, data against fit; compares two versions. It reads only the specification and the results store, with no view written for a particular model family. That makes it a generality test in its own right: all four toys and both demonstrations must display.

**Status (2026-11-28): built.** `python -m mutatis inspect STORE` serves a read-only inspector of a results store (decisions 56 to 62): the block graph, each block's equations as mathematics, each parameter's prior against its posterior, the data against the model's one-step-ahead predictions, the reported quantities, and two runs compared (the edits between them, the changed parts of the graph, parameters and quantities side by side). Nothing in it is written for a model family. Fast tests build every page for every toy in `tests/models`; `tests/test_stage3_inspector.py` (slow tier) estimates Read's SVAR under Restriction (1), conventionally and as ranges, Herbst and Schorfheide's model, and every toy, then checks every page of each, the comparison of Read's two versions (one edit), and that the server answers on every page. The toy whose shocks are mixed by a rotation with an even prior is stored from prior draws, since no gradient sampler moves a rotation. Checked in a simulated browser (jsdom: no script errors, every equation drawn by KaTeX) and by rendering the drawings as images; not yet in a real browser (layout, dark mode, keyboard use). Not shown yet: hidden states or shocks over history, and the predictive spread of the fit. Second consumers: the one-step-ahead predictions work for every route (kalman, read_off, sample), each tested.

### Stage 4: the larger DSGE and its housing expansion (demonstration 3)

Adds: Dynare import at full size; many blocks joined through ports, at full size; missing data; priors on behaviour; caching of compiled models. Templates, `extend_set`, `bind` and `untie` already exist from stage 0.

Run first, before building: compare the base model's printed equations (RDP 2015-07, Appendix A) one by one against the housing model's code, and count how many equations *outside* housing changed. If many did, ports alone are not enough to describe an expansion, and the block concept needs rethinking before this stage starts.

Accepted when: both published models are reproduced and the step from one to the other is a list of edits.

**Status (2026-12-03): closed. Both models are written as blocks and estimated, and the step between them is two lists of edits. The housing model is reproduced: its posterior density equals Dynare's at the authors' own draws, which is what its slow test asserts (decision 85). The base model is compared with its paper and not reproduced (decision 84). The end-of-stage report is the last item below.**
- The gate (`docs/design/stage4-gate.md`): of the base paper's 45 printed model equations, 24 are unchanged in the housing
  model's code, 2 differ only by misprints in the paper, 6 gain housing terms, 11 changed for reasons that have nothing to do
  with housing, and 3 changed only in ways that do nothing at the published values. The 11 are revisions of the base that came
  in the same paper: sticky wages, price indexation, a different foreign block, policy rule, interest parity, productivity
  process and current-account ratio, and weights in the hours aggregate. The housing paper says it compared against "a
  modified version of RSH" with the first three. Read literally the gate trips, but it counts two steps as one: the housing
  step itself reaches the rest of the model only through sums over the lists of sectors, so ports and set edits look enough
  for it (moderate to high confidence). The base paper's appendix also leaves out at least six equations of its model.
- Done: the housing model imported from the authors' own Dynare code, its log-likelihood and log prior density equal to
  Dynare's at the published posterior mode (decision 54).
- Decided 2026-11-28: the base is RSH rebuilt in full from its paper, then the housing paper's revisions as edits, then the
  housing edits (decision 63); a replacement block keeps its outputs but may read different inputs (decision 64, built);
  long-run targets go into the specification and are solved inside the model at each draw (decision 65, built: long-run
  blocks, so named by decision 69); exact reproduction uses the authors' stored steady state, and the specification's own calibration solves for the
  housing-utility weight (option (a) of the discussion).
- Done 2026-11-28: the housing model written by hand as blocks (decision 66); with the authors' stored steady state its
  log-likelihood and log prior density at the published mode equal Dynare's; with its own calibration it agrees with the imported
  model at the same long-run values.
- Done 2026-11-29: the base model (RSH) written by hand as blocks from its paper (decision 70), its long run computed from the
  shares the paper says it matched (decision 68), checked against its Table 2. Decided: each reproduced paper also has a mutatis
  version using only general mechanisms (decision 67); calibration blocks renamed long-run blocks (decision 69); the base model
  plus two edit lists (the housing paper's revisions, then housing) gives the housing model file exactly (decision 71). The three-sector
  model agrees in shape, not exactly, with the responses stored for it (decision 71). Decided 2026-11-29: long-run shares known
  from data are observed once, with an error (decision 72, built); no compilation cache for users (decision 73). Done
  2026-11-29: the base model's data reassembled from public sources, with substitutes where the paper's are not public, and its
  measurement errors (decision 74). Done 2026-11-29: memory (decisions 75 to 77): worker processes only as many as memory
  holds, counting loading and running; programs unloaded when not needed; the peak search and Pathfinder rewritten to hold far
  less at once, the same method; XLA's matrix products kept off the YNNPACK library, whose memory grows in pinned processes
  (about 30% slower gradients). The housing model's mutatis version, estimated with the general sampler on all 8 workers
  (2026-11-29, 8-hour limit; its first two runs ran out of memory), ran with flat memory but did not stop at its limit, and
  was stopped 1 h 55 min past it, probably still in its first warm-up window: the time limit is now checked between scans
  (decision 78). Reviewed 2026-11-30 (decision 129 has the review's record): warm-up was replacing the chains' shape matrix by one estimated from too
  few draws (25 or 50 for 58 unknowns), after which every draw took the most gradients allowed (1,023 against about 14).
  Changed (decisions 79 to 83): the shape is estimated from all chains together and only adjusts the old one when a window is
  short; chains start at the peaks the search certifies, with the curvature there as their first shape; the search is sized by
  what a climb costs; the ladder runs only when more than one peak matters; the default standard is a bulk effective sample
  size of 400. With that default the housing model's mutatis version converged in 2 h 40 min on this machine (8 chains on 4
  cores; 27 min of it the peak search, 71 min warm-up, 62 min sampling): 2,400 draws, R-hat at most 1.009, smallest bulk
  effective sample size 2,070, no divergences, 13 to 16 gradients a draw throughout. Its posterior is not the authors'
  (decision 127). The sampler benchmark suites were rerun later (2026-12-17 and 2026-12-19: "After the demonstrations", below).
  The base model's estimation: done 2026-12-01, below.
- Agreed 2026-12-01, what "reproduced" means for the two models. The base model (its code is not public; our data have
  substitutes and ten more years of revisions, decision 74): each posterior mean the paper prints (its Tables 3 and 4) lies
  inside our central 80% interval, and every exception is listed and explained; the criterion was fixed before the model was
  first estimated. The housing model: the comparison with the authors' posterior uses the reproduction (their long-run
  values); the mutatis version's different answer is reported beside it as a finding (decision 127).
- Done 2026-12-01 and 02: the base model estimated and compared with its paper. Jointly, on our reassembled data, the default
  sampler converged in 51 minutes (45 unknowns; 2,400 draws, R-hat at most 1.009, smallest bulk effective sample size 743): 32
  of the paper's 45 printed posterior means are inside our central 80% interval, 13 outside (8 in the foreign block, 5 in the
  domestic). The exceptions are listed in decision 128 but not explained: three more runs and two checks ruled out estimation
  in two stages against jointly (both ways), the foreign price equation's transcription, and the size of revisions to public
  demand, and the same team's later data sheet gave different estimates again; what is left is the paper's own data or code,
  which are not public. So the criterion above is not met, and by decision 84 the base model is recorded as estimated and
  compared, not reproduced: stage 4's "reproduced" rests on the housing model, whose reproduction matches the authors' stored
  chains parameter by parameter (decision 127), and the base model is the start of the edit path. Between 1 draw in 9 and 1
  in 5 of these runs was flagged as a divergence without the sampler saying so: trajectories reaching the edge where the
  policy rule responds too weakly to inflation for the model to have one stable solution (decisions 113 and 130).
- Done 2026-12-02: the reproduction estimated with the default sampler and compared with the authors' stored chains
  (`test_the_reproductions_posterior_agrees_with_the_authors_chains`, slow; the rule is stage 2's, now shared as
  `tests/helpers.assert_posterior_matches`: every mean and standard deviation within 5 standard errors of the difference; the
  authors' side is `reference/posterior.csv`). The run converged in 3 h 14 min (25 min of it the peak search): 3,600 draws,
  R-hat at most 1.005, smallest bulk effective sample size 1,799, 1 divergence. 55 of the 58 parameters pass; 3 fail, all on
  the standard deviation: `rho_a[m]` (0.100 against the authors' 0.029), `sd_a[m]` (0.225 against 0.161) and
  `housing_shocks.sd_xi_house` (0.817 against 0.561). So the test fails as written. What was checked afterwards:
  - The density is the same function. Our log prior plus log likelihood equals the log posterior Dynare stored beside each
    draw, at 620 of the authors' draws (every 200th, and the 40 most extreme in each of `rho_a[m]`, `sd_xi_house` and `b`),
    to 2e-10.
  - The difference is where the chains went. 2.5% of our draws have `rho_a[m]` below 0.7 (lowest 0.04; all 8 chains go
    there, 57 visits in all, each a few draws long; `sd_a[m]` is about twice as large there); none of the authors' 100,000
    draws does (lowest 0.78). From the median up the two sets of quantiles agree to 0.001. Those draws are ordinary ones: their
    log posterior is about 6 below the other draws' median, inside the range both sets of chains cover.
  - The authors' chains move slowly: 0.0024 a draw in `rho_a[m]` (ours 0.10), autocorrelation still 0.4 to 0.7 after 200
    draws, 113 effective draws of 50,000 kept for this parameter.
  - Not done: random-walk Metropolis with the authors' settings run on our density, which would show directly whether such
    chains stay out of that region for 50,000 draws.
  So the authors' chains probably under-sample the tails of these three parameters (moderate to high confidence), and a test
  that asks our chains to equal theirs should then fail. Its tolerance is not widened. Decided 2026-12-03 (decision 85): the
  test asserts the density comparison, which is exact
  (`test_the_reproductions_posterior_density_equals_dynares_at_the_authors_draws`), and the long run prints the chain
  comparison with no pass mark (`test_the_reproduction_estimated_beside_the_authors_chains`).
- Found while starting on the calibration (`docs/design/stage4-gate.md`, Section 6.3): the housing model's steady-state system
  has no exact solution. Its 38 equations have 37 effective unknowns, and the authors' stored values are their solver's
  least-squares compromise, which misses the housing sector's conditions by large relative amounts. Solving it exactly needs a
  modelling choice (the only one-parameter fix found moves the housing-utility weight from 0.3 to 0.108 and lowers the
  log-likelihood at the published mode by 94). Settled in discussion: option (a), above.
- **End-of-stage report (2026-12-02).**
  - Against the acceptance condition ("both published models are reproduced and the step from one to the other is a list of
    edits"): the step is two lists of edits, and applying them to the base model gives the housing model's file exactly
    (decision 71). The housing model's reproduction has Dynare's likelihood and prior at the published mode and Dynare's
    posterior density at more than 600 of the authors' draws; its sampled posterior differs from the authors' chains in the
    tails of 3 of 58 parameters, which is recorded as a finding about their chains (decision 85). The base model is not
    reproduced (decision 84). So the condition is met for the edits and for the housing model, and not met for the base model.
  - Added for the stage: Dynare files imported as published, with includes, local definitions, estimated shock sizes, values
    computed in other files, and parameter values read from a stored results file (decision 54); a replacement block that
    reads different inputs (64); long-run blocks, whose outputs are parameters solved again at every draw (65, 69), which is
    also the steady state at realistic size that stage 2 left to do; long-run observations (72), in place of the "priors on
    behaviour" this stage first listed; data manifests that assemble a dataset from several public sources (74); worker
    processes and programs sized to the machine's memory (75 to 77); the sampler's time limit, warm-up, starting points,
    search budget and convergence standard (78 to 83).
  - Listed for the stage and not added: a cache of compiled models (decided against, 73). Missing data needed nothing new: the
    Kalman filter's handling from stage 0 carried the housing data's 88 missing entries.
  - Second consumers: the import features on small Dynare files written for the test and on the real business cycle model
    (`tests/io/test_dynare.py`); a replacement reading different inputs on the sectors toy and the forward-looking toy
    (`tests/spec/test_edits_and_diff.py`); long-run blocks on the growth model with targets, against its closed form
    (`tests/solve/test_long_run.py`); long-run observations on that growth model and on the two-variable VAR
    (`tests/infer/test_long_run_observations.py`); manifests on made-up files in the layouts agencies publish
    (`tests/measure/test_data.py`: no second model, since a manifest does not see the model); the sampler and memory changes on
    targets with known answers (`tests/infer/test_mcmc.py`).
  - Special cases: one, and outside the package. The reproduction puts the authors' stored long-run values in place of the
    housing model's long-run blocks, inside its test (decision 67). The base model's data use substitutes for series that are
    not public (decision 74), which is a property of the data manifest, not code.
  - Left open by the stage: why the mutatis version's posterior is not the reproduction's (since written up as a finding, decision 127); the base model's 13 unexplained differences (closed as not reproduced, cause not established, decision 128); the sampler's silence when
    trajectories leave the solvable region (since stated by every run, decision 113, and checked for bias, decision 130); the sampler benchmark suites, not rerun since decisions 79 to 83 (rerun since: "After the demonstrations", below).

### Stage 5: a block estimated from microdata (demonstration 4): for later, not on the main path

Set aside 2026-12-01. *Isolate* and posting estimates back as priors, which this stage was to build, are needed by MARTIN and move to stage 6.

Adds, when it is taken up: data links to data on individual households or firms; the registry of named JAX blocks.

### Stage 6: MARTIN (demonstration 5)

Adds: a reader for EViews workfiles, so that a data manifest can name the RBA's public workfile (decision 86); the likelihood computed block by block, each block's inputs read from the data as given, with a block's own sample (decisions 87 and 89), and *isolate* for looking at one block; a step-forward model that is not linear, solved within each period (the whole period's equations at once by Newton's method with exact derivatives; ordering the equations is a speed-up left until it is needed); scenarios (variables held on paths relative to a baseline, and the shocks that adjust), defined once through the step every solved model has; a response that starts from a date in the data; posterior draws carried through to the response; posting estimates back as priors, as a separate optional tool.

Second consumers: the block-by-block likelihood on the two-variable VAR, the error-correction toy and decision 44's chains of blocks, where it must equal the joint likelihood (done); the nonlinear step on a linear toy, where it must equal the existing solve; scenarios on the SVAR and DSGE toys; *isolate* on a block of the textbook DSGE.

Accepted when (decision 88, fixed before anything was run, part (1) amended 2026-12-03 after the first equation): (1) at the workfile's data every identity holds; (2) for the least-squares equations that use no simulated series, our posterior peak under flat priors equals the printed coefficients to the printed digits, every exception listed; the printed regression statistics (standard error of regression, R-squared, Durbin-Watson) are reported beside ours with no pass mark; (3) the response to a rise in the cash rate, computed as the public program does, is reported beside the paper's published graph data, with no pass mark. The model is written whole, in steps: the four-block excerpt, the core, then every equation.

**Status (2026-12-03): closed. The whole model is written (159 blocks) and its test passes: every identity holds at the data or is a listed exception, 111 of the 122 printed coefficients that the public workfile can re-estimate are reproduced to the printed digits with the other 11 listed, and the paper's cash-rate experiment is reported beside its published responses. The end-of-stage report is the last item below.**
- Built: the workfile reader (`mutatis/measure/workfile.py`; all 650 series of the public file read, the cash rate 1.5 through 2017Q1 to 2018Q2), usable from a manifest alone or among several sources; a block's own sample in the specification; the block-by-block likelihood as the route `by_block` (decision 89), with its second consumers.
- First check, in scratch, not yet a demonstration or a test: the household consumption equation (appendix equation (8)) as one block on the workfile's data over its printed sample, 1989Q1 to 2018Q2, its likelihood maximised from a neutral start. With the workfile's own dummy series all 7 printed coefficients are reproduced to the printed digits, and R-squared is 0.320 against the printed 0.32. Two things do not match. The appendix prints the dummy as "t < 2008Q2"; the workfile's series is zero from 2008Q1, and with the dummy as printed 4 of the 7 coefficients differ in the printed digits. And the standard error of regression is 0.0047 against the printed 0.006 (the dependent variable's own standard deviation over the sample is 0.0056); the Durbin-Watson statistic is 2.178 against 2.17. Our coefficients differ from the full-precision ones stored in the workfile's model in the third or fourth digit, so the stored ones were estimated on slightly different data.
- Amendment to the criterion, agreed 2026-12-03: the appendix prints coefficients to two decimals, so a standard error of regression cannot be checked "at the published coefficients" (rounding the constant alone moves the residuals by as much as their spread), and for this equation it does not match at our own estimates either. Part (1) is for identities only, and the printed regression statistics are reported beside ours, not asserted.
- Built 2026-12-03: the peak method (decision 90): the sampler's own search run alone, with the normal approximation at the peaks it certifies; every run that searched now stores each parameter's value at the peak. Through the ordinary run command (`--route by_block --method peak`, flat priors) the consumption equation's peak reproduces all 7 printed coefficients to the printed digits. The sampler's climb as it was certified no peak on this equation from any of 16 starts, so the peak method's climbs carry an option to step through points that are not concave; that, and where climbs should start under flat priors, go to the optimisation discussion (parked item 10).
- Built 2026-12-03: the demonstration, `demos/ballantyne_et_al2019` (a manifest naming the public workfile, the specification so far, the appendix's printed coefficients and regression statistics, and the listed exceptions), and its test, `tests/test_stage6_ballantyne_et_al2019.py` (slow tier, about 26 seconds once the workfile is cached). The specification so far has 11 blocks: household consumption (8), household non-labour income (9), the identities (10) to (14), the real cash rate (129) and the cash-rate rule (128); what they take from the rest of the model is fed from the data. Through the generic run (`by_block`, `peak`, flat priors): all 7 printed coefficients of (8) are reproduced to the printed digits, and 2 of the 3 of (9); the third (-0.2550 against the printed -0.26) is a listed exception, on the other side of the rounding. Of the six identities, four hold exactly and two to the rounding of their published series (whole millions of dollars; one decimal place), listed with that reason. Printed beside ours, not asserted, for (8) and (9): R-squared 0.32 and 0.17 (ours 0.3196, 0.1681), standard error of regression 0.006 and 0.052 (ours 0.0047, 0.0527), Durbin-Watson 2.17 and 2.56 (ours 2.1782, 2.5594). In these few equations the appendix differs from the public workfile's model in six places, each recorded in the demonstration's read-me and each settled the workfile's way: the consumption dummy's date; in (9) the interest rate, the timing of expected inflation and the sample's first quarter; the saving ratio's units; and inflation in the rule (printed as a quarterly rate). So every equation has to be read against both, and the appendix alone would not have reproduced (9): as printed it gives -0.29, -1.06 and -0.27.
- Found while adding (9) to (14): the step's solve failed on identities among levels in the hundreds of thousands, where rounding leaves a remainder near 1e-11 that a fixed tolerance never accepts. Each equation is now measured against the size of its own terms (`mutatis.solve.step`), with a test that fails without it.
- Built 2026-12-03 (decision 91): the step for a model that is not linear, solved within each period by Newton's method; and scenarios, written in the specification and computed through the step of any solved model, available as the quantities `scenario(name, variable)` and `baseline(name, variable)`, so every posterior draw gives a path. On the excerpt, from 2010Q1 (not the paper's experiment, which needs the whole model): the cash rate held 1 point above baseline for four quarters returns as its rule says (0.7 to the power of the quarters since release, to 1e-9), and consumption is 0.16% below baseline at its lowest, in the seventh quarter after the rise (with income, wealth and unemployment fed, so only the real-rate channel acts).
- Built 2026-12-03 (decision 92): unknowns that no block and no prior ties together are estimated separately and joined into one posterior, so each equation's search is over its own handful of unknowns.
- Built 2026-12-03 (decisions 93 and 94): the whole model. `demos/ballantyne_et_al2019/model.yaml` now has 159 blocks: all 152 of the appendix's numbered equations (two of them as one block) and eight the appendix does not number that are in the workfile's model. It takes as given only dummies and time trends. Result of the test (about nine minutes): every identity holds at the data to rounding error or is one of 17 listed exceptions with its reason (rounded series, simulated series, and two whose cause is not established); of 122 printed coefficients in the 28 equations that can be re-estimated from the public workfile, 109 are reproduced to the printed digits and 13 are listed exceptions (5 by one unit in the last printed digit, 4 where the appendix prints the wrong sign, 2 from a sample with gaps, 2 others); the other 20 estimated equations take their printed coefficients (18 use simulated series, one was estimated by two-stage least squares, one with a Kalman filter). Every difference between the appendix and the workfile's model is listed in the demonstration's `reference/README.md` (about fifty).
- Criterion part (3), 2026-12-03: the paper's first experiment is a scenario in the specification, set up as the public program sets it up (from 2019Q1 the cash rate held 1 point above baseline for four quarters, then on its rule; the neutral rate and public consumption and investment held on baseline), computed at the peak and printed beside the paper's published responses. Over the first four quarters ours are within 6 per cent of the paper's wherever the paper's response is larger than 0.01 (output -0.180, -0.358, -0.547 in quarters 1 to 3 against -0.182, -0.353, -0.527), and the troughs fall in the same quarters (output -0.92 against -0.81 in quarter 6; consumption -0.60 against -0.61 in quarter 7; dwelling investment -3.66 against -3.88 in quarter 5; trimmed mean inflation -0.112 against -0.117 in quarter 9). Ours return to baseline faster after the third year. No pass mark, as decided.
- A caution on that comparison: the baseline it is measured from is not believable. With every shock at zero from 2019Q1 the cash rate falls to -20 per cent and import prices fall by three quarters, because the equations that use simulated series have residuals that do not average zero on them (the import price equation's average 15 per cent a quarter). The responses are differences from that baseline; that they match the paper's in the first year says the equations are right, not that the baseline is.
- Found while running it: the scenario's search for the adjusting shocks failed when a held variable is in the tens of thousands (public consumption), for the same reason as the step's solve earlier. The miss is now measured against the size of its target (`mutatis.quantities.scenario`), with a test that fails without it.
- Built 2026-12-03 (decision 95): a block's sample may be several spans, for an equation estimated leaving out quarters inside its sample. Equation (106) was (four quarters left out); with its three spans its two coefficients that differed are reproduced (-0.318 and -0.063 against the printed -0.32 and -0.06). The count is now 111 of 122 printed coefficients reproduced and 11 listed exceptions (5 by one unit in the last printed digit, 4 where the appendix prints the wrong sign, 2 others).
- **End-of-stage report (2026-12-03).**
  - Against the acceptance condition (decision 88): (1) every identity holds at the workfile's data to rounding error or is
    one of 17 listed exceptions, each with its reason (rounded series, simulated series) except two whose cause is not
    established (nominal final demand, 84, and nominal GDP, 87). (2) Of 122 printed coefficients in the 28 equations that can
    be re-estimated from the public workfile, 111 are reproduced to the printed digits; the 11 exceptions are listed (5 by one
    unit in the last printed digit, 4 where the appendix prints the wrong sign, 2 others). The printed regression statistics
    are reported beside ours, as amended. (3) The response to the cash-rate rise is reported beside the paper's: close in the
    first year, troughs in the same quarters, a faster return to baseline after the third year. So the condition is met as
    written; it has no pass mark for part (3).
  - Added for the stage: a reader for EViews workfiles (decision 86); the likelihood computed block by block, as the route
    `by_block` (87, 89); a block's own sample, of one or several spans (89, 95); the peak method (90); the step for a model
    that is not linear, and scenarios written in the specification, with a response that starts from a date in the data and
    a path for every posterior draw (91); parts of the posterior that nothing ties together estimated separately (92); solves
    that measure each equation, and each held variable, against its own size.
  - Listed for the stage and not added: *isolate* (cutting one block out as a small model); posting estimates back as
    priors; ordering the equations as a speed-up. None was needed: the block-by-block likelihood does what *isolate* was
    listed for here.
  - Second consumers: the workfile reader on a made-up workfile (`tests/measure/test_data.py`); the block-by-block
    likelihood on the two-variable VAR, the error-correction toy and decision 44's chains of blocks, where it equals the
    joint likelihood, and on two equations in a circle, where it differs by the known term; a block's sample and its gaps on
    an equation in logs; the peak method against least squares; separate parts on blocks that share no unknowns (all in
    `tests/infer/test_at_data.py`); the step on the straight-line toys, where it equals the linear solves, and on equations
    that are not straight lines (`tests/solve/test_step.py`); scenarios on a VAR, a forward-looking model and a model that is
    not linear (`tests/test_scenarios.py`).
  - Special cases: none in the package, and the demonstration holds no code. How the specification was written where the
    appendix left a choice is decision 94.
  - Left open by the stage: the baseline of the public version is not believable (above), a property of the simulated series
    and of coefficients fixed at two printed decimals; the two identity exceptions without a cause; the test's seven to nine
    minutes, most of it 101 searches run one after another; the peak method and where its climbs start (since closed: decision 131).
  - Not built: the joint counterpart of `by_block` for a model that is not linear (the other position of the "one switch" of
    decision 87); one-step-ahead predictions on this route, which the inspector's fit page uses; the paper's other four
    experiments.

### Stage 7: the flagship

Adds: one scenario definition that applies to all three families; shared names for the same concept across specifications; attributing a difference in results to individual edits along a path from one version to another.

How it is done (decision 96, agreed 2026-12-03 before anything was run):
- Shared names are a `concepts:` section of a specification: each gives a name (cash_rate, output, inflation, policy_shock) to an expression in that model's own variables, or to one of its shocks. Scenarios and reports are written against the names.
- Two experiments, each one scenario file applied to every model as an edit. A: the cash rate 1 percentage point above baseline for one quarter, then each model's own rule; this sits beside the published benchmark. B: the same path in every model for the whole horizon (1 point up for four quarters, then at baseline), so that differences between models are the economy's reaction alone and not the rule's.
- The benchmark is Mulqueeney, Ballantyne and Hambur (2025), whose graph data are public: the responses of GDP and year-ended inflation to a 100 basis point rise, and each model's cash-rate path, for MARTIN, the bank's DSGE, a VAR and an outside model. Its MARTIN and DSGE are later internal versions (its DSGE has changed expectations), so its numbers are a side-by-side, not a target.
- Attribution (apply a list of edits one at a time, recompute the result after each, credit each step's movement to that edit) is within a family: the base DSGE to the housing DSGE, and MARTIN with the exchange rate held at baseline. Between families no list of edits leads from one model to another, so differences are shown, and reduced one assumption at a time where an assumption can be made the same: the policy rule (experiment A against B) and expectations (the DSGE with rule-of-thumb expectations, one edit).
- In a forward-looking model each quarter of a held path is a surprise, which is what scenarios do (decision 91); the report says so, since a path known in advance would move such a model more. The SVAR's scenario paths are under its conventional prior; ranges over every prior stay available for the plain response.

Accepted when (fixed 2026-12-03 before anything was run): (1) one scenario file and one report file run unchanged on all three models through the generic command; (2) the three responses are reported beside the benchmark's published data, with no pass mark; (3) two of the benchmark's claims are computed and reported beside its own numbers: that in MARTIN holding the exchange rate at baseline removes about 60 per cent of the lowest GDP response (0.28 of 0.46 in its data), and that in the DSGE the housing block lengthens the GDP response; (4) shared names and attribution each have a fast test on toy models from two families.

**Status (2026-12-12): closed.** The four acceptance conditions are met: the one scenario file and the one report file run unchanged on the SVAR, both DSGE models and MARTIN through the generic command; the responses are reported beside the benchmark's; both of its claims are computed (the housing one is reproduced, the exchange-rate one is not on the public MARTIN); shared names and attribution have fast tests on two families. `tests/test_stage7_cash_rate_rise.py` passed on 2026-12-12 with every posterior taken from the store (3 passed in 21 minutes). Expectations are not part of the flagship's results (agreed 2026-12-12): discounted expectations were tried as a step and gave nothing to report, as recorded below, and the two step files stay as the record of how. Left open, not needed for acceptance: why the paper's revisions nearly triple the inflation response; why `phitilde` and `rho_psi` move when the world block's habit is removed; which of Read's sets of restrictions to feature.
- Built (decision 97): shared names (`concepts:`) in the specification, with their edits; scenarios and the `scenario` and `baseline` quantities accept them; the quantity `sum_last`; `mutatis report`, which computes quantities from a stored run's draws with scenarios and shared names added and nothing estimated again. The four demonstration specifications (the SVAR, the two DSGE models, MARTIN) each say what cash_rate, output, inflation and policy_shock mean in them; none of their states or estimates changes. Experiment A and the report are `demos/cash_rate_rise/one_quarter.yaml` and `report.yaml`.
- Built (decision 98): a held path that changes over time; a held path taken from another scenario; an undated scenario begins as late as the data allow in a model stepped by solving its own equations; summaries carry the median and count the draws without a value. Experiment B is `demos/cash_rate_rise/same_path.yaml`, and the exchange-rate exercise `exchange_rate_held.yaml`.
- Decision 99 (2026-12-04): three long-run coefficients in MARTIN's equations (114) and (115) have wide priors, since under flat ones most draws from the peak method came from a region where the model cannot be stepped; experiment B is not reported for MARTIN, whose output does not return with the cash rate pinned at baseline.
- Run so far, through the generic commands: experiment A on the SVAR, the two DSGE models and MARTIN (200 draws); experiment B on the SVAR and the two DSGE models. A report now computes each scenario once for each draw, whatever the number of quantities that read it (before, once for each quantity). Known limit that remains: each computation of a scenario in MARTIN is compiled anew and leaves about 15,000 memory mappings in the process, which the operating system caps at 65,530, so a single report on MARTIN can hold about four scenarios. Storing a run computed its reported quantities twice, for the summary and for the file of draws; since 2026-12-12 it computes them once.
- Built (decision 100, 2026-12-04): attribution along a path of edits (`python -m mutatis attribute`), each step a file of edits applied together, with its fast tests on a VAR and on a model that is not linear; the exchange-rate exercise is a step after experiment A. The comparison with the benchmark is `tests/test_stage7_cash_rate_rise.py` (slow tier; it reads posteriors from the results store and estimates only what is missing; 3 passed in 17 minutes with everything stored), with the article's graph data named in `demos/cash_rate_rise/benchmark.yaml`.
- Results (medians over draws; the article's in brackets). Experiment A, lowest GDP response: MARTIN -0.44 in quarter 5 (-0.46 in quarter 3); housing DSGE -0.44 in quarter 6 and base DSGE -0.38 in quarter 3 (the article's DSGE -0.51 in quarter 6); SVAR -0.88 in quarter 9 (its VAR -1.03 in quarter 3). Lowest response of inflation over the year: MARTIN -0.05 in quarter 9 (-0.11 in quarter 6); housing DSGE -0.24 and base DSGE -0.05, both in quarter 4 (-0.16 in quarter 4); SVAR -0.37 in quarter 3 (-0.49 in quarter 5). The article's two claims: holding the exchange rate at baseline removes 22 per cent of MARTIN's lowest GDP response here (0.095 of 0.435), against 61 per cent in the article (0.277 of 0.455), so that claim is not reproduced on the public model and data; under the same cash-rate path the base and the housing DSGE both reach -0.61 in quarter 4, and are back to half of that in quarter 7 and quarter 12, so the housing block lengthens the response, as the article says. Not explained: why the housing DSGE's inflation response is four times the base model's.
- The exchange-rate claim, followed up: the gap is not in how the exercise is run. Broken down by spending component, the public MARTIN's trade response to the cash-rate rise is several times smaller than the one in the article's Graph 4, so the article's later MARTIN differs from the public one where the exchange rate works.
- Built (decision 101, 2026-12-06): a block may have its own expectations setting, which overrides the model's for the expected future values in its equations; `set_expectations` takes an optional target block. Fast tests on toys of two families.
- The path from the base DSGE to the housing DSGE as an attribution (2026-12-06), every version estimated on one dataset (`demos/cash_rate_rise/housing_paper_data.yaml`: the housing paper's sheet, 1992Q2 to 2016Q4): base, then the paper's revisions (the three-sector model), then housing. All three converged. Experiment A, lowest GDP response: -0.65 in quarter 5, then -0.30 in quarter 5, then -0.44 in quarter 6; at quarter 20: -0.04, -0.11, -0.26. Lowest response of inflation over the year, all in quarter 4: -0.12, -0.33, -0.24. Experiment B, lowest GDP response, all in quarter 4: -0.96, -0.46, -0.61; back to half of it in quarters 8, 9 and 12. So the revisions more than halve the GDP response and nearly triple the inflation response; housing deepens the GDP response by about 0.14 and makes it last much longer. The path places the inflation question above: the revisions raise the inflation response and housing lowers it; why the revisions do is not explained. Caveat: the base model's response depends on its data (-0.38 on its own data to 2013Q4; -0.44 on the housing authors' sheet cut to 2013Q4 with measurement errors resized; -0.65 here); -0.62 here with measurement errors resized to 10 per cent of each series' variance on this sample, run 2026-12-07). So the three more years of data deepen the base model's response by about 0.19 and the error sizes by about 0.03: the revisions step is not an effect of mismatched error sizes, but the base model's response is weakly pinned down by the data, and the size of the revisions step is less firm than the housing step's.
- Expectations as a step (2026-12-06; `demos/cash_rate_rise/discounted_expectations.yaml` and `discounted_at_home.yaml`): discounted expectations with one factor, its prior centred on Gabaix's 0.85. Before estimating, at the stored rational estimates of the housing model: discounting every expectation at 0.9 raises the log likelihood by 381, and the whole of it comes from the world block, whose parameters are fixed (the world block alone discounted: +433; every other block alone: -60). The world block predicts foreign output growth far too tightly (a one-quarter-ahead spread of about 0.12 against 0.62 in the data), and a discount loosens that. A discount estimated model-wide would therefore measure that misfit, which is why the step that counts leaves the world block rational (decision 101). Both steps estimated (2026-12-06), each after housing on the path. Everywhere: converged; the factor is 0.906 (0.895 to 0.916), where the likelihood gain from the world block peaks, so it measures the world block's misfit as expected; lowest GDP response -0.62 in quarter 6 in experiment A (-0.44 without the discount). At home only: not converged (the six-hour limit, 146 draws a chain); the factor is 0.49 (0.37 to 0.61), far below its prior; the log likelihood at the posterior mean is 44 above the rational model's, the foreign series' fit unchanged; the model becomes much more persistent and the GDP response does not turn back within 20 quarters (-0.97 at quarter 20 in experiment A). Neither is a result to report as it stands.
- Why the world block misfits (found 2026-12-06 from the housing paper's public files, nothing re-estimated). The paper estimates the world block first, alone, and fixes its parameters at that estimation's posterior means; the 14 values compared (nine parameters, five shock sizes) equal the published world-only results to four digits. The published world-only model has no habit in demand, and the paper's table of world estimates has no habit row; the world block in the paper's main code has a habit of 0.8043, whose source was not found. Habit damps the response of output to a demand shock, so a shock size estimated without habit is too small with it, and the model predicts foreign output growth too smoothly. At the stored rational estimates, setting the world habit to 0 raises the log likelihood by 867 (878 at a habit of 0.2 or 0.4) and brings the predicted spread of foreign output growth to 0.73 to 0.77 (0.62 in the data); discounting every expectation at 0.9 then lowers the log likelihood by 55, where it raised it by 381. So the gain from discounting was this mismatch. Our model equals Dynare at the published mode, so the mismatch is in the published model and not in our transcription; the base model's world block has no habit, and the habit enters with the revisions. Not tested: the world-only model's interest-rate rule also differs slightly (two-quarter averages). The step that removes the habit is `demos/cash_rate_rise/world_without_habit.yaml` (one edit).
- The world block without habit, as a step after housing (2026-12-07; converged, 3,600 draws, 1 divergence, one peak from 16 starts): the lowest output response to the one-quarter rise goes from -0.44 in quarter 6 to -0.49 in quarter 5, and is back to half of that by quarter 20; inflation's goes from -0.24 to -0.28 in quarter 4. With the cash-rate path held the same, output's lowest is -0.705 in quarter 4 and inflation's -0.39. So the mismatch costs the fit a great deal and moves the flagship answer by about a tenth. Two parameters move by more than one posterior standard deviation, by 7.6 and 4.3 of them (`phitilde` from 0.078 to 0.302, `rho_psi` from 0.775 to 0.658); why those two is not explained.
- Discounted expectations at home as a step after the world block without habit (2026-12-08; not converged: the 16-hour limit, 1,104 draws a chain, R-hat 1.031, smallest effective sample size 294, 546 divergences, one peak from 407 starts). The factor is 0.49 (0.35 to 0.64), as it was with the world habit in place, and the response is as strange: GDP does not turn back within 20 quarters (-0.96 at quarter 20 in experiment A and -0.57 in experiment B, still falling in both), year-ended inflation is lowest at -0.22 in quarter 11 in experiment A, and the cash rate after the one-quarter rise is still 0.45 in quarter 8 (0.13 in the rational version). So the world block's habit was not behind the home-only result. Many parameters move far from the rational version's (`b` from 0.89 to 0.58, `investment_supply.phik[h]` from 4.2 to 0.4, `slope_pi_w[z]` from 0.12 to 0.58); the reading, not tested, is that the discount takes the place of the model's other sources of sluggishness. Not a result to report. The report of this run's 8,832 draws ran out of memory when every draw's scenario was computed at once (about 39 GB); quantities are now computed 500 draws at a time.

### After the demonstrations: the sampler, the peak search and the parked questions (in progress)

The general approach to sampling, optimisation and estimation, set aside on 2026-12-01 until the demonstrations were done. It adds no demonstration; what it changes is how every one of them is estimated. The reasons and the measurements are in the decisions named.

- **One sampler, with settings (2026-12-12 and 13).** Sequential Monte Carlo and the method `nuts` are gone: the general sampler is the one sampling method, and what distinguished the others are its settings (decisions 104 and 106). Restrictions are met by keeping the draws where they hold (decision 105). Settings can be given on the command line; the sampler's fixed numbers became settings, among them how strict the convergence tests are and how hard the peak search looks; a value a setting cannot take is one error, raised before anything is estimated (decisions 107 and 110 to 112). A run's parameters are summarised from its draws themselves (decision 108), and how the work is spread over the machine is not part of a run's key (decision 109).
- **What a run tells its user (2026-12-15).** Trajectories that break down are a warning the run states, told apart by whether they broke where the density is finite or at its edge (decision 113). A first answer comes as soon as possible, is shown and stored while the run goes on, and the rest of the time limit goes to what gives confidence in it; the time limit is the one cap on effort (decisions 114 and 115).
- **Rotations (2026-12-16).** A rotation with a prior is drawn apart from the sampler, as one without a prior already was; ranges by a sampler work through the run command (decisions 116 and 117).
- **The parked questions, one at a time (from 2026-12-17; [docs/design/parked.md](docs/design/parked.md)).**
  - Item 1, how the forward-looking solve reports failure: closed; the count of roots is kept (decision 118).
  - Item 2, the default sampler: rewritten after the benchmark was rerun. The sampler now makes its steps smaller, once, when too many trajectories break down where the density is finite (decision 120); the other points are closed or accepted as limits (decisions 119 and 121).
  - Item 3, computing power: closed. The automatic number of processes is the number of cores, not of CPUs (decision 122); for models the size of the housing model the computing cost is paid, with no cheaper filter and no other hardware (decision 123).
  - Item 4, the review of the optimisation methods: closed, with no single optimisation layer; two tidy-ups remain (decision 124).
  - Item 5, the peak search: the climb was rebuilt (decision 125). Its walk has no limit on its steps and is over when it stops gaining; the Hessian then decides; a walk that ends at a peak already certified needs no Hessian; 69 climbs by default, enough to find a peak reached from 1 start in 100 with probability one half. A climb pinned against the edge of the region where the model has a solution is named as that (decision 126). On the housing model's reproduction 15 of 16 climbs from prior draws now end at a certified peak (11 before), in half the time. What is still open is listed in the item.
  - Item 6, the review of 2026-11-30: closed (decision 129). A run now counts the trajectories stopped at the longest length allowed, 1,023 gradients. On the funnel, chains started at the peak do not leave its neck; what to do about a peak that is a poor place to start is open, in item 2.
  - Items 7 and 8, the housing model's and the base model's differences from their papers: written up and closed (decisions 127 and 128).
  - Item 9, whether draws are biased where trajectories keep meeting the edge of the region where the model has a solution: closed. On three targets with a curved wall and a known answer, with 27 to 76% of trajectories meeting the wall, every mean and spread was within 1.3 standard errors of the exact value (decision 130).
  - Item 10, the peak method: closed, kept as it is with its limits stated (decision 131). Why the climb's walk crawls on a badly scaled target was found, the scaling itself, and nothing was changed (decision 132).
- **Where the sampler benchmark stands (2026-12-19, default method, 2 seeds; `benchmarks/samplers`).** Short suite: 28 runs accurate, 8 confidently wrong, 2 not converged, of 38. Held-out suite (Inference Gym targets the rules were never tuned on): 14, 4 and 4, of 22. Of the 12 confidently wrong runs, 4 are on the two targets whose narrow second peak the search does not find (accepted as a limit, decision 121), 2 on the heavy-tailed target, 1 on a curved one, 1 on the normal with widely differing scales, and 2 each on Brownian motion with unknown scales and on stochastic volatility (parked item 2). Since found (2026-12-20): the two on Brownian motion were the reference's error. The benchmark now computes that target's reference exactly, and both runs, made again, are accurate (decision 135): the held-out suite stands at 16, 2 and 4, and 10 runs of the 60 are confidently wrong. Since found (2026-12-21): the two on stochastic volatility were the reference's error too, in one quantity of 103. That quantity's reference is now computed, and both runs, made again, are accurate (decision 141): the held-out suite stands at 18, 0 and 4, and 8 runs of the 60 are confidently wrong, all in the short suite. The two on the heavy-tailed target are not a bias: the sampler stops when the means are known, and the spread of a heavy-tailed quantity is then known less well than the benchmark's limit asks (decision 141). With the convergence tests covering the spread (decision 142), the short suite rerun on 2026-12-22 stands at 32 accurate, 4 confidently wrong (the narrow second peak the search misses) and 2 not converged (the funnel), of 38, at a median of 1.28 times the gradients; one run on the strong banana took 875 times as many. **To resume (2026-12-22):** the held-out suite's rerun under decision 142 was stopped at 15 of its 22 runs when the machine was shut down (`held-out-6`, kept outside the repo). How to resume: run `.venv/bin/python -m benchmarks.samplers --suite held_out --jobs 1 --threads 4 --name held-out-6` from the repo folder. If `benchmarks/samplers/results/held-out-6` still exists it carries on from run 16; otherwise it starts afresh, about 80 to 100 minutes. Then the result goes into decision 142 and PLAN.md. Not yet run: the second seed of the Lorenz bridge with unknown scales, and both seeds of small stochastic volatility, item response theory and the log-Gaussian Cox process. Of the 12 runs that converged both before (`held-out-5`) and now, 8 are the same draws for draws, 2 took 1.3 and 2.9 times the gradients, and the Gym's banana took 4.8 and 38 times; its first seed is now counted confidently wrong (one spread 0.895 of the reference against a limit of 0.9, where it was 0.915 before: the rule does not cure a tail the chains under-visit). The result is not yet in decision 142.
- **Rerun after decision 125 (2026-12-20):** every slow test but Read's (left out, as before) passed. The base model was estimated again in about 87 minutes (converged, 1,800 draws) and the mutatis version of the housing model in about 3 hours (converged, 1,800 draws, 69 climbs, 2 peaks of which one is negligible); its posterior agrees with the stored run of 1 December (58 estimated parameters: means within 1.8 standard errors, spreads within 6%), so the difference from the authors' posterior (decision 127) stands. The reproduction is 5 or more standard errors from the authors' chains in the same three parameters as before. The first attempt, with every file in one process, was stopped by the compiler when the process ran out of memory mappings; a crowded process now releases its compiled programs before a model's are compiled (decision 133).
- **The parked list was gone through to its end on 2026-12-20.** Ten points are recorded as known limits (decision 134). The ladder between peaks of unequal width, which stopped too early with the wrong weights on 3 seeds of 8, was closed on 2026-12-21: a ladder across peaks has not converged until each peak has had the arrivals from the reference that its share and the precision ask for, and is fitted to the peaks the search found, which took a three-hundredth of the draws (decisions 136 to 139). The density with no peak, on which the first climbs took the whole time limit of a slow model, was closed the same day: a climb up a needle (the density rising only as fast as the room around the point shrinks) is recognised and ended (decision 140). The two benchmark results with no known cause were explained the same day (decision 141): one was the reference's error, as a third had been (decision 135), and the other a spread that the convergence tests, which are on means, do not cover. The convergence tests now cover the spread (2026-12-22, decision 142): a run has not converged until each unknown's standard deviation is known to the precision asked. That a run whose trajectories keep breaking down can say "converged" and be wrong, with no sign found that tells such a run from accurate ones, is accepted as it is (decision 142). Nothing is open in the parked list.
- **Before the project is finished:** the larger benchmark suites, on a machine with many more cores (the full held-out check, and the long suite: the Inference Gym targets with every main method, 4 seeds, including the 2,519-unknown stochastic volatility model); and the written reports, several, when the work is done and not before (Peter, 2026-12-20), among them the one on the replication of Read (2022) noted at the end of stage 1.

### Stage 8: editing in the web app

The editor issues edits from the fixed list. It adds no modelling capability.

Not started; on pause while the parked questions are gone through.

## Risks, and the cheapest experiment for each

| Risk | Experiment | When |
|---|---|---|
| Sampling the shocks as unknowns is too slow or unstable | Time it against the Kalman filter on the hidden-level toy and a three-equation model with 200 periods | Stage 0. **Done 2026-11-26.** The density is right: integrating out the sampled shocks equals the Kalman likelihood exactly, and a NUTS chain on the 203 unknowns of the hidden-level toy matches the Kalman route's posterior (sigma_eta 0.232 against 0.233) in 10 s. But SMC fails there: sigma_eta 0.097 to 0.172 depending on the strength of its moves, and log marginal likelihoods 3 to 8 too low; on a 200-dimension normal target its log marginal likelihood is off by +19.7. So sampled shocks use NUTS chains, with no marginal likelihood reported. **Open:** making SMC reliable with many unknowns (more particles, adapting the number of moves, or bringing data in period by period) |
| The forward-looking solve cannot be differentiated or run on thousands of parameter values at once. JAX lacks the standard routine, so this is our own code and the largest single piece of numerical risk | On the toy with a known answer: derivatives against finite differences, agreement with SciPy's routine, and 10,000 prior draws that straddle the stable region | Stage 0. **Done 2026-11-26:** all 10,000 draws classified exactly as theory predicts, derivatives match the closed form, 0.25 s for the batch. Cost grows steeply with size (40 variables: 13 ms to solve, 67 ms with derivatives), because derivatives use a dense matrix of size n² by n²; larger models (stage 4) need a solver that never forms it |
| The specification cannot express what is needed | The paper exercise | Stage 0, step 2 |
| The search for bounds stops at a local best, not the true one | Many starting points against formula cases and a grid | Stage 1 |
| Ports are not enough to describe an expansion | Diff the two public Dynare files | Before stage 4 |

## Libraries

A thin core over existing permissively licensed libraries. Checked against each project's own repository on 2026-11-26; "from source" means read, not run.

| Need | Choice | Why, and what was found |
|---|---|---|
| Sampling | **BlackJAX** (Apache-2.0, active) | The gradient-based moves (NUTS and HMC), step-size tuning and Pathfinder, which the general sampler is built from. Its sequential Monte Carlo was used until 2026-12-12 (decision 104), and its L-BFGS routine for the peak search's climb until 2026-12-19 (decision 125) |
| The climb's walk | **Optax** (Apache-2.0, active) | L-BFGS with its line search, one step at a time, so that the climb's stopping rule is our own (decision 125). BlackJAX's routine is built on the same pieces |
| Root finding | **Optimistix** with **Lineax** (Apache-2.0, maintained) | Root finding and least squares, with derivatives through the solution by default |
| Linear forward-looking solve | **Our own**, in `numerics/` | JAX has no ordered matrix decomposition of the kind the standard algorithm uses, and its plain version has no derivatives. So this is written by us: solve the matrix equation by iteration, take derivatives through the equation it satisfies, and test against SciPy's standard routine as the reference |
| Kalman filter | **Our own**, in `numerics/` | It is small and central, and must handle missing observations. dynamax (MIT) does not handle them; cuthbert (Apache-2.0) does but is at version 0.1. Both, and statsmodels, serve as references to test against |
| Equations | **sympy** (BSD-3) for the trees, derivatives and display; conversion to JAX by sympy2jax (Apache-2.0) or sympy's own JAX output | Which conversion to use is settled in stage 0 by trying both on the toys |
| Typed containers | **Equinox** (Apache-2.0), **jaxtyping** (MIT) | Maintained. Array shapes stated in signatures and checked in tests |
| Dynare import | **Dynare's own preprocessor, run as a separate program** | It can write a parsed model as JSON: variables, parameters, equations as syntax trees, and the priors from the estimation section. That avoids writing a Dynare parser. It is GPL, but we run it and read its output; we do not include it. A BSD-licensed Python parser (dyno.py) exists but showed no support for priors |

Not checked by running: that sympy's JAX output is in the released version and not only in development; which Dynare releases write the JSON under which file name.

## Not in this plan

- Time estimates. None are given; stage 0 is the largest stage by far.
- Models with many household types, constraints that bind only sometimes, and simulation-only models. They stay in the README as future scope.
- Who writes the block library beyond what the demonstrations need.

## How we know it works

- Each stage has an acceptance condition above, and a slow-tier replication test for its demonstration.
- The automatic checks (import rules, no family names, no Python in `demos/`) run with the fast tests.
- At the end of each stage: a short report of which capabilities were added, which toy is the second consumer of each, and anything that needed a special case.
