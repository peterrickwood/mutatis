"""The general sampler (step rule, tempering ladder, replicas, starts, stopping rule), part by part and on targets with known
answers.

The ladder's own machinery (exchanges, respacing, round trips, the record used for the evidence) is tested with exact moves at
every rung and a fixed length, so that it is checked apart from any step rule and stopping rule: for a normal target every
rung's distribution is normal, and with exact moves the round-trip rate has a formula (Syed and others, JRSS B 2022, for the
alternating even/odd scheme). Whole-sampler tests run in this process (`processes=1`) unless they test the worker processes.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as ss

import mutatis.infer.mcmc as mcmc_module
from mutatis.infer.estimate import choose_method, estimate
from mutatis.infer.evidence import evidence
from mutatis.infer.mcmc import (CALL_SECONDS, CHUNK, MAX_WINDOW, SHAPE_DRAWS_PER_UNKNOWN, MCMCError, NotConvergedWarning, Reference,
                                _call_sizes, _Climber, _convergence, _Counted, _FixedLength, _group_peaks, _plan, _Record, _respace,
                                _Runner, _Sampler, _Search, _search_statement, _starts_at_peaks, _fit_to_draws, _fitted_reference, _arrivals_wanted, _UntilConverged, _window_shape, _windows,
                                _Tests, climbs_needed, hardware, mcmc, split_rhat, BROKE_INSIDE, BROKE_OUTSIDE, CUT_OFF, HELD, _cut_off_note, _divergence_note, _steps_too_big)
from mutatis.numerics.parallel import Local, compile_program
from mutatis.infer.problem import build_problem
from mutatis.infer.posterior import SettingError
from tests.infer.targets import PLAIN_CHAINS, NormalMean, TwoPeaks
from tests.infer.test_routes import setup


def _normal_target(d=5, seed=0):
    rng = np.random.default_rng(seed)
    return NormalMean(rng.normal(size=d) + rng.normal(size=(50, d)))


def _logp_batch(target):
    return jax.jit(jax.vmap(lambda z: target.log_prior(z) + target.log_likelihood(z)))


def _climber(target, **settings) -> _Climber:
    log_target = lambda z: target.log_prior(z) + target.log_likelihood(z)
    return _Climber(target, log_target, jax.jit(jax.vmap(log_target)), _Runner(Local()), **settings)


def _banana_log_density(z, b=0.1):
    """Haario's twisted normal: one peak, at (0, 10), curved."""
    y2 = z[1] + b * (z[0] ** 2 - 100.0)
    return -0.5 * (z[0] ** 2 / 100.0 + y2**2)


# ------------------------------------------------------------------------------------------------------- pieces alone

def test_split_rhat():
    rng = np.random.default_rng(0)
    assert np.all(split_rhat(rng.normal(size=(4, 500, 3))) < 1.02)
    stuck = rng.normal(size=(4, 500, 1)) + np.array([0.0, 0.0, 0.0, 5.0])[:, None, None]
    assert split_rhat(stuck)[0] > 1.5


def test_warmup_windows():
    windows = _windows(40)
    assert sum(n for n, _ in windows) == 40
    assert windows[0][1] == "first" and windows[-1][1] == "last"
    slow = [n for n, kind in windows if kind == "slow"]
    assert slow[:-1] == [2**i for i in range(len(slow) - 1)] and slow[-1] >= slow[-2]  # doubling; the last absorbs the rest
    assert _windows(2) == [(2, "slow")]


def test_respace_evens_out_rejection():
    betas, barrier, cumulative = _respace(np.array([0.0, 0.5, 1.0]), np.array([0.9, 0.1]), 3)
    np.testing.assert_allclose(cumulative, [0.0, 0.9, 1.0])
    assert barrier == pytest.approx(1.0)
    np.testing.assert_allclose(betas, [0.0, 0.5 * 0.5 / 0.9, 1.0])  # half the barrier lies at beta = 0.278


def test_convergence_tests():
    rng = np.random.default_rng(0)
    # independent draws: 4 x 2,000 gives a bulk effective size near 8,000, above the 1,600 that precision 0.025 needs
    good = _convergence(rng.normal(size=(4, 2000, 3)), 0, 1, 0.025)
    assert good["converged"] and not good["findings"] and good["min_ess"] > 1600
    short = _convergence(rng.normal(size=(4, 200, 3)), 0, 1, 0.025)           # about 800 effective draws: not yet
    assert not short["converged"] and "bulk effective sample size" in " ".join(short["findings"])
    assert _convergence(rng.normal(size=(4, 200, 3)), 0, 1, 0.05)["converged"]  # 400 are enough for precision 0.05
    stuck = rng.normal(size=(4, 2000, 3)) + np.array([0.0, 0.0, 0.0, 4.0])[:, None, None]
    assert "R-hat" in " ".join(_convergence(stuck, 0, 1, 0.025)["findings"])
    ladder = _convergence(rng.normal(size=(4, 2000, 3)), 3, 10, 0.025)         # a ladder needs 2 round trips per replica
    assert not ladder["converged"] and "round trips" in " ".join(ladder["findings"])
    assert _convergence(rng.normal(size=(4, 2000, 3)), 8, 10, 0.025)["converged"]
    # a heavy-tailed unknown: the means are known (8,000 independent draws) but its spread, which a few far draws carry, is not
    heavy = rng.normal(size=(4, 2000, 3))
    heavy[:, :, 1] = np.exp(heavy[:, :, 1])
    spread = _convergence(heavy, 0, 1, 0.025)
    assert not spread["converged"] and len(spread["findings"]) == 1 and "standard deviation of z[1]" in spread["findings"][0], spread["findings"]
    assert spread["max_spread_error"] > 0.025 > good["max_spread_error"] > 0.0


@pytest.mark.medium
def test_the_sampler_goes_on_until_the_spread_of_a_heavy_tailed_target_is_known():
    """Student t in 10 dimensions with 5 degrees of freedom (the benchmark's): the means are known long before the spreads
    (a draw is worth 1.2 to 1.7 independent draws for a mean and about 0.3 for a squared deviation), and before decision
    142 the sampler stopped then, with a spread up to 33% off. Now it goes on until each standard deviation's own standard
    error is within the precision asked; the spreads are then right to within 4 of those, and the means are known far
    better than was asked, because the spread decided when to stop."""
    from benchmarks.samplers.targets import build

    target = build("student_t_d10")
    posterior = mcmc(target, jax.random.key(11), precision=0.05, max_seconds=300.0)
    d = posterior.diagnostics
    assert d["converged"] and d["max_spread_error"] <= 0.05 and d["min_ess"] > 2 * 400, d["status"]
    spreads = np.asarray(posterior.particles).std(axis=0) / target.reference.sd
    assert np.all(np.abs(spreads - 1.0) < 4 * 0.05), spreads


def _two_peak_search(**settings):
    """A search that found two peaks in two unknowns: a wide low one at (0, 0) with share 0.62 and a narrow high one at
    (10, 0) with share 0.38 by height times volume, in that order of `matter`, though the narrow one is given first."""
    points, covs = np.array([[10.0, 0.0], [0.0, 0.0]]), np.array([np.diag([0.25, 1.0]), np.diag([1.0, 4.0])])
    return _Search(48, 48, 48, points, np.array([0.9, 0.0]), covs, 1.0, "stopped", **settings)


def test_a_fitted_reference_is_one_wider_normal_at_each_centre_with_equal_weights():
    """Its density is the equal-weight mixture of normals with four times the covariances (SciPy's), so it integrates to
    one; its draws follow that density, half from each; and with one centre a draw uses its key whole, as it did when a
    fitted reference was always one normal."""
    centres, covs = np.array([[0.0, 0.0], [40.0, 0.0]]), np.array([[[1.0, 0.6], [0.6, 4.0]], [[0.25, 0.0], [0.0, 1.0]]])
    reference = _fitted_reference(centres, covs)
    z = np.random.default_rng(0).normal(size=(50, 2)) * [12.0, 3.0] + [20.0, 0.0]
    wider = [4.0 * (c + 1e-9 * np.eye(2)) for c in covs]   # as the reference widens them (the 1e-9 keeps a covariance of no width usable)
    expected = np.log(0.5 * ss.multivariate_normal(centres[0], wider[0]).pdf(z) + 0.5 * ss.multivariate_normal(centres[1], wider[1]).pdf(z))
    np.testing.assert_allclose(np.asarray(jax.vmap(reference.log_density)(jnp.asarray(z))), expected, rtol=1e-12)
    draws = np.asarray(jax.vmap(reference.draw)(jax.random.split(jax.random.key(0), 20000)))
    second = draws[:, 0] > 20.0    # the two are 40 apart with sds 2 and 1 along that line: no draw is on the wrong side
    assert abs(second.mean() - 0.5) < 5 * 0.5 / np.sqrt(20000)
    for k, mine in enumerate((draws[~second], draws[second])):    # means and covariances within 5 standard errors
        variances = np.diag(wider[k])
        assert np.all(np.abs(mine.mean(axis=0) - centres[k]) < 5 * np.sqrt(variances / len(mine)))
        assert np.all(np.abs(np.cov(mine, rowvar=False) - wider[k]) < 5 * np.sqrt(2.0 * np.outer(variances, variances) / len(mine)))
    one = _fitted_reference(centres[:1], covs[:1])
    key = jax.random.key(3)
    np.testing.assert_array_equal(one.draw(key), centres[0] + np.linalg.cholesky(4.0 * (covs[0] + 1e-9 * np.eye(2))) @ np.asarray(jax.random.normal(key, (2,))))
    np.testing.assert_allclose(float(one.log_density(jnp.asarray(z[0]))), ss.multivariate_normal(centres[0], wider[0]).logpdf(z[0]), rtol=1e-12)
    mean, cov = _fit_to_draws(draws)
    assert mean.shape == (1, 2) and cov.shape == (1, 2, 2)
    np.testing.assert_array_equal(cov[0], np.cov(draws, rowvar=False))


def test_each_point_belongs_to_the_peak_whose_normal_approximation_is_highest_there():
    search = _two_peak_search()
    assert list(search.matter) == [1, 0]
    near = search.nearest(np.array([[0.3, -1.0], [9.8, 0.5], [-4.0, 3.0], [11.0, 0.0]]))
    np.testing.assert_array_equal(near, [0, 1, 0, 1])                     # an index into `matter`: the wide one is first there
    # between them, on the line y = 0: the wide one's log density is -x^2 / 2, the narrow one's 0.9 - (x - 10)^2 / 0.5, equal at
    # x = 6.86 (the root of 1.5 x^2 - 40 x + 199.1 below 10)
    crossing = (40.0 - np.sqrt(1600.0 - 4 * 1.5 * 199.1)) / 3.0
    np.testing.assert_array_equal(search.nearest(np.array([[crossing - 0.01, 0.0], [crossing + 0.01, 0.0]])), [0, 1])


def test_a_ladder_across_peaks_has_not_converged_until_each_has_had_arrivals_from_the_reference():
    """Independent draws that pass every other test, with enough round trips: converged where no arrivals are counted and
    where each peak has had as many as its share of the draws asks for at the precision; not where one has had fewer, with
    a finding that names it, its share and the counts."""
    draws = np.random.default_rng(0).normal(size=(4, 2000, 3))
    assert _convergence(draws, 8, 10, 0.025)["converged"]
    assert _convergence(draws, 8, 10, 0.025, arrivals=np.array([20, 350]))["converged"]                 # no shares given: 20 for every peak
    short = _convergence(draws, 8, 10, 0.025, arrivals=np.array([124, 4, 60]))
    assert not short["converged"] and len(short["findings"]) == 1 and short["peak_arrivals_wanted"] == [20, 20, 20]
    assert short["findings"][0].startswith("4 arrivals from the reference in peak 2 of the 3 that matter (want at least 20; every peak: 124 of 20, 4 of 20, 60 of 20)")
    assert _convergence(draws, 8, 10, 0.025, arrivals=np.array([124, 4, 60]), tests=_Tests(peak_arrivals=4))["converged"]
    # with shares: 2 p (1 - p) / precision^2, so 672 for 0.7 and for 0.3 at a precision of 0.025, 63 for 0.02, and 20 at the least
    np.testing.assert_array_equal(_arrivals_wanted(np.array([0.7, 0.3]), 2, 0.025), [672, 672])
    np.testing.assert_array_equal(_arrivals_wanted(np.array([0.98, 0.02]), 2, 0.025), [63, 63])
    np.testing.assert_array_equal(_arrivals_wanted(np.array([0.999, 0.001]), 2, 0.025), [20, 20])
    np.testing.assert_array_equal(_arrivals_wanted(np.array([0.7, 0.3]), 2, 0.05), [168, 168])
    np.testing.assert_array_equal(_arrivals_wanted(np.array([0.5, 0.3, 0.2]), 3, 0.05, fewest=250), [250, 250, 250])
    weighed = lambda arrivals: _convergence(draws, 8, 10, 0.025, arrivals=np.array(arrivals), shares=np.array([0.98, 0.02]))
    assert weighed([63, 63])["converged"] and weighed([5000, 63])["peak_arrivals_wanted"] == [63, 63]
    few = weighed([5000, 34])
    assert not few["converged"] and few["findings"][0].startswith("34 arrivals from the reference in peak 2 of the 2 that matter, which has 0.02 of the draws (want at least 63; every peak: 5000 of 63, 34 of 63)")


def test_arrivals_are_counted_by_peak_over_every_scan():
    """Scans whose draws are thinned away still count; an arrival is counted for the peak its point belongs to; nothing is
    counted without a ladder or without peaks."""
    search = _two_peak_search()
    record = _Record(ladder=True, divergences=True, limit=100, peaks=search)
    rng = np.random.default_rng(0)
    expected, visits = np.zeros(2, int), np.zeros(2, int)
    for _ in range(12):                                     # 300 scans of 4 replicas, kept every 4th
        top = np.where(rng.uniform(size=(25, 4, 1)) < 0.2, [10.0, 0.0], [0.0, 0.0]) + 0.1 * rng.normal(size=(25, 4, 2))
        arrived = rng.uniform(size=(25, 4)) < 0.3
        record.add([{"top": top, "ell": rng.normal(size=(25, 4, 3)), "accept_prob": np.full((25, 4, 2), 0.5), "divergent": np.ones((25, 4, 2), bool), "arrived": arrived}])
        expected += [int(np.sum(arrived & (top[:, :, 0] < 5.0))), int(np.sum(arrived & (top[:, :, 0] > 5.0)))]
        visits += [int(np.sum(top[:, :, 0] < 5.0)), int(np.sum(top[:, :, 0] > 5.0))]
    assert record.stride == 4 and expected.sum() > 300 and min(expected) > 20
    np.testing.assert_array_equal(record.arrivals, expected)
    np.testing.assert_allclose(record.shares(), visits / 1200.0)           # of all 300 scans of 4 replicas, kept or not
    assert _Record(ladder=True, divergences=True).arrivals is None and _Record(ladder=False, divergences=True, peaks=search).arrivals is None
    assert _Record(ladder=True, divergences=True).shares() is None


def test_kept_draws_are_thinned_past_the_limit_and_totals_count_every_scan():
    record = _Record(ladder=True, divergences=True, limit=100)
    rng = np.random.default_rng(0)
    for _ in range(12):                                     # 12 chunks of 25 scans: 300 scans, 4 replicas, 3 rungs
        record.add([{"top": rng.normal(size=(25, 4, 2)), "ell": rng.normal(size=(25, 4, 3)),
                     "accept_prob": np.full((25, 4, 2), 0.5), "divergent": np.ones((25, 4, 2), bool)}])
    assert record.scans == 300 and record.stride == 4      # 300 kept would pass 100; every 4th scan keeps 75
    assert record.draws().shape == (4, 75, 2) and record.ratios().shape == (4, 75, 3)
    assert all(np.all(i % 4 == 0) for i in record.index)
    assert record.divergences == 300 * 4                   # counted at the posterior rung over every scan, kept or not
    np.testing.assert_allclose(record.swap_acceptance(), [0.5, 0.5])


def test_trajectories_that_break_down_are_told_apart_by_where():
    """A trajectory that breaks down (a divergence) either stays where the density is finite, or reaches a point where it is
    not. A target with no density below zero gives only the second kind, a funnel (finite everywhere, too sharply curved for
    the step) only the first, and a normal target neither; for the two step rules that follow trajectories."""
    edge = lambda z: jnp.where(z[0] > 0, jax.scipy.stats.norm.logpdf(z[0], 0.2, 1.0), -jnp.inf) + jnp.sum(jax.scipy.stats.norm.logpdf(z[1:]))
    funnel = lambda z: jax.scipy.stats.norm.logpdf(z[0], 0.0, 3.0) + jnp.sum(jax.scipy.stats.norm.logpdf(z[1:], 0.0, jnp.exp(z[0] / 2)))
    normal = lambda z: jnp.sum(jax.scipy.stats.norm.logpdf(z))
    keys = jax.random.split(jax.random.key(0), 500)
    for step in ("nuts", "hmc"):
        ended = {}
        for name, log_target, start in (("edge", edge, jnp.array([0.5, 0.0, 0.0])), ("funnel", funnel, jnp.array([-3.0, 0.0, 0.0, 0.0])), ("normal", normal, jnp.zeros(3))):
            sampler = _Sampler(len(start), step, None, None, log_target, 0.8, 10, 10)
            move = jax.jit(jax.vmap(lambda k: sampler._move(k, start, 1.0, 0.5, jnp.ones(len(start)), True)[2]))
            ended[name] = np.bincount(np.asarray(move(keys)), minlength=3)
        assert ended["edge"][BROKE_OUTSIDE] > 100 and ended["edge"][BROKE_INSIDE] == 0, (step, ended)
        assert ended["funnel"][BROKE_INSIDE] > 20 and ended["funnel"][BROKE_OUTSIDE] <= 5, (step, ended)   # a few may overflow to a density that is not finite
        assert ended["normal"][HELD] == 500, (step, ended)
    record = _Record(ladder=False, divergences=True)
    record.add([{"top": np.zeros((5, 2, 1)), "divergent": np.array([[[HELD], [BROKE_INSIDE]], [[BROKE_OUTSIDE], [BROKE_OUTSIDE]], [[HELD], [HELD]], [[HELD], [HELD]], [[BROKE_INSIDE], [HELD]]])}])
    assert (record.divergences, record.outside) == (4, 2)


def test_a_trajectory_stopped_at_the_longest_length_allowed_is_counted():
    """A NUTS trajectory doubles in length until it turns back, at most 10 times: 1,023 gradients. On a standard normal with
    steps of 0.0001 it would have to go about 30,000 steps to turn back, so every trajectory is stopped at 1,023 and counted
    as cut off; with steps of 0.5 none is. The other step rule sets its own length, and none of its trajectories is. Cut-off
    trajectories are not divergences, and the run's note says what they cost."""
    normal = lambda z: jnp.sum(jax.scipy.stats.norm.logpdf(z))
    keys, start = jax.random.split(jax.random.key(0), 50), jnp.zeros(3)
    def moves(step, size):
        sampler = _Sampler(3, step, None, None, normal, 0.8, 10, 10)
        _, _, ended, grads, _ = jax.jit(jax.vmap(lambda k: sampler._move(k, start, 1.0, size, jnp.ones(3), True)))(keys)
        return np.asarray(ended), np.asarray(grads)
    ended, grads = moves("nuts", 1e-4)
    assert np.all(ended == CUT_OFF) and np.all(grads == 1024)      # the 1,023 of the trajectory and the one at its start
    ended, grads = moves("nuts", 0.5)
    assert np.all(ended == HELD) and grads.max() < 100
    assert np.all(moves("hmc", 1e-4)[0] == HELD)
    record = _Record(ladder=False, divergences=True)
    record.add([{"top": np.zeros((3, 2, 1)), "divergent": np.array([[[HELD], [CUT_OFF]], [[BROKE_OUTSIDE], [CUT_OFF]], [[BROKE_INSIDE], [HELD]]])}])
    assert (record.divergences, record.outside, record.cut_off) == (2, 1, 2)
    assert _cut_off_note(0, 2400) is None
    assert _cut_off_note(120, 2400) == ("120 of 2,400 trajectories were stopped at the longest length allowed, 1,023 gradients, before they turned back (5.0%): "
                                        "their draws stand, but each cost that much and moved less far than it could have, as when the steps are far too small "
                                        "for the posterior")


def test_a_run_says_how_many_trajectories_broke_down_and_stays_converged():
    """The note, and a run on a target with no density below zero: its chains meet the edge, so trajectories break down by
    leaving it, the run says so in its status, and it converges all the same with the right mean (divergences are a warning,
    not a convergence test; decision 113)."""
    assert _divergence_note(0, 0, 2400) is None
    assert _divergence_note(264, 0, 2400) == ("264 of 2,400 trajectories broke down (11.0%): 264 where the density is finite, so the chains may not have entered "
                                              "part of the posterior")
    assert _divergence_note(264, 260, 2400) == ("264 of 2,400 trajectories broke down (11.0%): 4 where the density is finite, so the chains may not have entered part "
                                                "of the posterior; 260 by reaching a point where the density is not finite, as where the model has no solution, which "
                                                "costs work and should not bias the draws")
    target = _Truncated()
    posterior = mcmc(target, jax.random.key(0), replicas=4, processes=1, max_seconds=300.0, **PLAIN_CHAINS)
    d = posterior.diagnostics
    assert d["converged"] and d["findings"] == [] and d["divergences"] > 0 and d["divergences_outside"] == d["divergences"]
    assert d["status"].startswith("converged after") and d["status"].endswith(d["divergence_note"]) and "178 by reaching a point where the density is not finite" in d["divergence_note"]
    _, mean, sd = target.exact()
    assert abs(posterior.mean()[0] - mean) < 5 * sd / np.sqrt(d["min_ess"])
    handed = []   # no search, so nothing follows the chains: there is no first answer apart from the answer
    clean = mcmc(_normal_target(), jax.random.key(0), replicas=4, processes=1, max_seconds=300.0, first_answer=handed.append, **PLAIN_CHAINS).diagnostics
    assert not handed and clean["first_answer"] is None
    assert clean["divergences"] == 0 and clean["divergence_note"] is None and clean["status"].startswith("converged after") and "broke down" not in clean["status"]
    assert clean["trajectories_cut_off"] == 0 and clean["cut_off_note"] is None and "longest length" not in clean["status"]


CURVED = {   # log density, where 4 chains start, and the starting shape: two targets where one step size cannot suit every part
    "banana": (lambda z: jax.scipy.stats.norm.logpdf(z[0], 0.0, 10.0) + jax.scipy.stats.norm.logpdf(z[1] - 0.1 * (z[0] ** 2 - 100.0)),
               jnp.array([[-5.0, -7.5], [0.0, -10.0], [5.0, -7.5], [10.0, 0.0]]), jnp.array([100.0, 201.0])),
    "funnel": (lambda z: jax.scipy.stats.norm.logpdf(z[0], 0.0, 3.0) + jnp.sum(jax.scipy.stats.norm.logpdf(z[1:], 0.0, jnp.exp(z[0] / 2))),
               jnp.array([[-1.0, 0.1, 0.1, 0.1], [0.0, 0.5, -0.5, 0.0], [1.0, 1.0, 0.0, -1.0], [2.0, -2.0, 1.0, 0.5]]), jnp.array([9.0, 1.0, 1.0, 1.0])),
}


@pytest.mark.parametrize("name", sorted(CURVED))
def test_steps_are_made_smaller_once_too_many_trajectories_break_down(name):
    """The rule (decision 120): more than 1 in 500 of the kept draws' trajectories, and at least 10, broken where the density
    is finite. On a banana and on a funnel, with fixed lengths so that the two runs make the same first 1,000 draws: a
    sampler allowed to raises the acceptance its steps are tuned to, tunes them again (smaller), drops those draws and makes
    1,000 more, with fewer broken trajectories; one not allowed to carries on. Both say which acceptance they ended with."""
    assert _steps_too_big(10, 4000) and _steps_too_big(100, 40_000)
    assert not _steps_too_big(9, 100) and not _steps_too_big(10, 5000) and not _steps_too_big(0, 0)   # too few; too small a share; nothing
    log_target, start, shape = CURVED[name]
    run = lambda raised: _Sampler(start.shape[1], "nuts", None, None, log_target, 0.8, 10, 10, raised_acceptance=raised).run(
        jax.random.key(0), start, shape, 1, False, 64, _FixedLength(500, 1000)).diagnostics
    plain, careful = run(None), run(0.95)
    broke = plain["divergences"] - plain["divergences_outside"]
    assert _steps_too_big(broke, 4000) and plain["smaller_steps"] is None and plain["acceptance_target"] == 0.8 and "made smaller" not in plain["status"]
    smaller = careful["smaller_steps"]
    assert (smaller["after_draws"], smaller["broke"], smaller["of"], smaller["acceptance"]) == (1000, broke, 4000, 0.95) and careful["acceptance_target"] == 0.95
    assert smaller["step_after"] < smaller["step_before"]
    assert [(w["window"], w["scans"]) for w in careful["warmup"]][len(plain["warmup"]):] == [("smaller steps", 75)]
    assert careful["draws_per_chain"] == 1000 and careful["chains"].shape[1] == 1000 and not np.array_equal(careful["chains"], plain["chains"])
    assert careful["divergences"] - careful["divergences_outside"] < broke
    assert f"the steps were made smaller (tuned to an acceptance of 0.95) after {broke:,} of the first 4,000 trajectories broke down where the density is finite" in careful["status"]
    print(f"\n   {name}: {broke} of 4,000 broke down, then {careful['divergences'] - careful['divergences_outside']} of 4,000; mean step {smaller['step_before']:.3g}, then {smaller['step_after']:.3g}")


def test_steps_stay_as_they_are_where_trajectories_hold_and_where_the_caller_set_the_acceptance(monkeypatch):
    """On a normal target no trajectory breaks down, and a sampler allowed to make its steps smaller gives the same draws as
    one that is not. Through `mcmc`: the sampler is allowed to only where the caller left `target_acceptance` unset and the
    step rule follows trajectories."""
    normal = lambda z: jnp.sum(jax.scipy.stats.norm.logpdf(z))
    start = jnp.asarray(np.random.default_rng(0).normal(size=(4, 3)))
    run = lambda raised: _Sampler(3, "nuts", None, None, normal, 0.8, 10, 10, raised_acceptance=raised).run(
        jax.random.key(0), start, jnp.ones(3), 1, False, 64, _FixedLength(200, 300)).diagnostics
    plain, careful = run(None), run(0.95)
    assert careful["smaller_steps"] is None and careful["acceptance_target"] == 0.8 and careful["divergences"] == 0
    assert np.array_equal(careful["chains"], plain["chains"])

    class Seen(Exception):
        pass

    def seen(self, *args, **kwargs):
        raise Seen(self.accept, self.raised_accept)
    monkeypatch.setattr(_Sampler, "run", seen)
    given = {}
    for label, settings in (("unset", {}), ("set", {"target_acceptance": 0.8}), ("random walk", {"step": "random_walk"})):
        with pytest.raises(Seen) as raised:
            mcmc(_normal_target(), jax.random.key(0), replicas=4, processes=1, max_seconds=300.0, **PLAIN_CHAINS, **settings)
        given[label] = raised.value.args
    assert given == {"unset": (0.8, 0.95), "set": (0.8, None), "random walk": (0.234, None)}


def test_convergence_is_judged_on_the_counted_draws():
    """8,000 independent draws pass the tests at the default precision (400 effective draws). With 240 of them counted they
    do not: there are 240 counted draws, however many were made. With all counted, the verdict is the plain one."""
    rng = np.random.default_rng(0)
    draws = rng.normal(size=(4, 2000, 2))
    plain = _convergence(draws, 0, 1, 0.05)
    assert plain["converged"] and "counted" not in plain
    every = _convergence(draws, 0, 1, 0.05, counted=np.ones((4, 2000), dtype=bool))
    assert every["converged"] and every["counted"] == 8000
    assert all(every[k] == pytest.approx(plain[k], rel=1e-9) for k in ("max_rhat", "min_ess", "min_tail_ess"))
    counted = np.zeros(8000, dtype=bool)
    counted[rng.choice(8000, 240, replace=False)] = True
    some = _convergence(draws, 0, 1, 0.05, counted=counted.reshape(4, 2000))
    assert not some["converged"] and some["counted"] == 240 and 120 < some["min_ess"] < 400, some
    assert any(f.startswith("bulk effective sample size") for f in some["findings"])
    counted[:] = False
    counted[:3] = True
    few = _convergence(draws, 0, 1, 0.05, counted=counted.reshape(4, 2000))
    assert not few["converged"] and few["findings"] == ["only 3 of the 8000 draws are counted"] and few["counted"] == 3


def test_how_strict_the_convergence_tests_are_is_a_setting():
    """Independent draws: 4 chains of 300 have R-hat about 1.00 and some 1,200 effective draws. They pass the default tests,
    and fail each test that is set stricter than they can meet, with a finding that names the limit asked for."""
    draws = np.random.default_rng(0).normal(size=(4, 300, 2))
    plain = _convergence(draws, 0, 1, 0.05)
    assert plain["converged"] and plain == _convergence(draws, 0, 1, 0.05, tests=_Tests(1.01, 400, 2))
    strict = _convergence(draws, 0, 1, 0.05, tests=_Tests(rhat=1.0001))
    assert not strict["converged"] and "want below 1.0001" in strict["findings"][0]
    tails = _convergence(draws, 0, 1, 0.05, tests=_Tests(tail_ess=5000))
    assert not tails["converged"] and "want at least 5000" in tails["findings"][0]
    assert _convergence(draws, 0, 1, 0.05, tests=_Tests(rhat=1.5, tail_ess=0))["converged"]
    laddered = lambda trips, wanted: _convergence(draws, trips, 3, 0.05, tests=_Tests(round_trips=wanted))
    assert laddered(8, 2)["converged"] and not laddered(8, 3)["converged"] and "want at least 12" in laddered(8, 3)["findings"][0]
    with pytest.raises(SettingError, match="rhat must be above 1"):
        mcmc(_normal_target(), jax.random.key(0), rhat=1.0)
    with pytest.raises(SettingError, match="miss_probability and smallest_peak are between 0 and 1"):
        mcmc(_normal_target(), jax.random.key(0), smallest_peak=0.0)


def test_each_draw_is_asked_once_whether_it_counts():
    """The kept draws grow block by block: only the new ones are put to the test. Thinned, they are all put to it again."""
    asked = []

    def test(rows):
        asked.append(len(rows))
        return rows[:, 0] > 0

    counted = _Counted(test)
    draws = np.random.default_rng(0).normal(size=(2, 15, 3))
    np.testing.assert_array_equal(counted(draws[:, :10]), draws[:, :10, 0] > 0)
    np.testing.assert_array_equal(counted(draws), draws[:, :, 0] > 0)
    np.testing.assert_array_equal(counted(draws), draws[:, :, 0] > 0)
    assert asked == [20, 10, 0]
    np.testing.assert_array_equal(counted(draws[:, ::2]), draws[:, ::2, 0] > 0)
    assert asked[-1] == 16


def test_slow_warmup_windows_stop_doubling():
    rule = _UntilConverged(0.025, 3600.0, 0.0)
    history = [{"window": "first", "planned": 75, "scans": 75}]
    while True:
        n, kind = rule.next_window(history)
        assert n <= MAX_WINDOW
        if n == MAX_WINDOW:
            break
        history.append({"window": kind, "planned": n, "scans": n, "rhat": 2.0})   # chains never agree


def _sums(draws):
    """The sampler's sums for a window: draws of shape (chains, draws, d), centred at each chain's first draw; one rung."""
    x = draws - draws[:, :1]
    return float(draws.shape[1]), x.sum(axis=1)[:, None], np.einsum("cni,cnj->cij", x, x)[:, None], (x**2).sum(axis=1)[:, None]


def _stretch(shape, truth):
    """How much longer than wide the sampler sees a posterior with covariance `truth` when its steps are stretched by `shape`:
    the largest over the smallest standard deviation in the stretched coordinates (1 is ideal)."""
    relative = np.linalg.eigvals(np.linalg.solve(shape, truth)).real
    return float(np.sqrt(relative.max() / relative.min()))


def test_shape_from_a_long_window_is_the_regularised_covariance_over_all_chains():
    rng = np.random.default_rng(0)
    cov = np.array([[1.0, 0.6, 0.0], [0.6, 2.0, -0.3], [0.0, -0.3, 0.5]])
    draws = rng.multivariate_normal([1.0, -2.0, 0.5], cov, size=(4, 100)) + 5.0 * rng.normal(size=(4, 1, 3))   # chains in different places
    count, total, second, squares = _sums(draws)
    N = 400
    within = np.mean([np.cov(chain, rowvar=False) for chain in draws], axis=0)       # around each chain's own mean
    expected = (N / (N + 5.0)) * within + 1e-3 * (5.0 / (N + 5.0)) * np.eye(3)
    old = np.diag([9.0, 0.01, 4.0])[None]                                             # 400 draws for 3 unknowns: the old shape plays no part
    np.testing.assert_allclose(_window_shape(count, total, second, old, True)[0], expected, rtol=1e-10)
    np.testing.assert_allclose(_window_shape(count, total, squares, np.ones((1, 3)), False)[0], np.diag(expected), rtol=1e-10)


def test_shape_from_a_short_window_adjusts_the_old_shape_and_does_not_collapse():
    """58 unknowns, a posterior that is exactly standard normal, 4 chains: the first slow windows have 25 and 50 scans, too few
    draws for a 58 x 58 matrix. A covariance from one chain's 25 draws has 34 directions of no width, and the sampler then sees
    a posterior about 170 times longer than wide and takes its longest trajectories (as the housing model showed, decision 79).
    The shape must stay close to a good old one, take its scales from the window, and rely on the window alone once it is long."""
    rng = np.random.default_rng(0)
    d, truth = 58, np.eye(58)
    for scans, limit in ((25, 2.2), (50, 2.6), (100, 2.5), (200, 2.0), (400, 1.7)):
        draws = rng.normal(size=(4, scans, d))
        count, total, second, _ = _sums(draws)
        shape = _window_shape(count, total, second, truth[None], True)[0]
        assert _stretch(shape, truth) < limit, (scans, _stretch(shape, truth))
        alone = (scans / (scans + 5.0)) * np.cov(draws[0], rowvar=False) + 1e-3 * (5.0 / (scans + 5.0)) * np.eye(d)   # one chain, as before
        assert scans > 50 or _stretch(alone, truth) > 100
    # scales come from the window whatever the old shape says; correlations it cannot determine stay the old ones
    scaled = 0.01 * rng.normal(size=(4, 25, d))
    count, total, second, _ = _sums(scaled)
    old = np.full((d, d), 0.5) + 0.5 * np.eye(d)
    shape = _window_shape(count, total, second, old[None], True)[0]
    np.testing.assert_allclose(np.sqrt(np.diag(shape)), 0.01, rtol=0.35)
    weight = 100 / (SHAPE_DRAWS_PER_UNKNOWN * d)
    assert abs(np.median((shape / np.sqrt(np.outer(np.diag(shape), np.diag(shape))))[np.triu_indices(d, 1)]) - (1 - weight) * 0.5) < 0.05


def test_valley_test_separates_peaks_and_joins_one():
    two = TwoPeaks()   # peaks at -3 and +3, sd 0.3: the line between them crosses a deep valley
    labels, n = _group_peaks(np.array([[-3.0], [3.0], [2.95], [-3.05]]), _logp_batch(two))
    assert n == 2 and labels[1] == labels[2] and labels[0] == labels[3] and labels[0] != labels[1]
    one = _normal_target(d=5)
    rng = np.random.default_rng(0)
    near = one.post_mean + np.sqrt(one.post_var) * rng.normal(size=(6, 5))     # points within one normal posterior
    assert _group_peaks(near, _logp_batch(one))[1] == 1


def test_valley_test_joins_end_points_on_a_curved_peak():
    """A banana (Haario's twisted normal): optimisations end at its single mode, give or take, and must count as one peak."""
    batch = jax.jit(jax.vmap(_banana_log_density))
    mode = np.array([0.0, 10.0])
    ends = mode + 1e-3 * np.random.default_rng(0).normal(size=(8, 2))
    assert _group_peaks(ends, batch)[1] == 1


def _surface(f, d=2):
    """A target whose log density is f, to climb on."""
    return type("Surface", (), {"size": d, "proper": True, "log_prior": lambda self, z: f(z), "log_likelihood": lambda self, z: 0.0,
                                "draw_prior": lambda self, k: 2.0 * jax.random.normal(k, (d,))})()


def test_a_climb_certifies_peaks_and_leaves_saddles():
    """f(x, y) = -(x^2 - 1)^2 - y^2: peaks at (-1, 0) and (1, 0), a saddle at (0, 0). A climb that starts exactly at the saddle
    has no slope to follow; the Hessian there shows that the density rises along x, the climb steps off that way and ends at
    a peak (decision 125; before it, such a climb stopped at the saddle, not certified). Every climb ends at a certified peak."""
    f = lambda z: -(z[0] ** 2 - 1.0) ** 2 - z[1] ** 2
    starts = np.array([[0.0, 0.0], [0.3, 1.0], [-0.2, -2.0], [2.0, 0.5], [-3.0, 1.0], [0.0, 0.0], [0.7, 0.0], [-0.7, 0.0]])
    made, x, value, certified, cov, again, unsettled, _, _ = _climber(_surface(f))._climb(starts, float("inf"))
    assert made == 8 and certified.all() and again == 0 and unsettled == 0
    # the certificate: the predicted further rise is below 1e-8, so the value is within 1e-8 of the peak's (0), and with
    # curvature 8 along x the position within sqrt(2 x 1e-8 / 8) = 5e-5 of it
    assert np.all(value > -1e-8) and np.all(value <= 0.0)
    np.testing.assert_allclose(np.abs(x[:, 0]), 1.0, atol=5e-5)
    np.testing.assert_array_equal(np.sign(x[[1, 2, 3, 4, 6, 7], 0]), [1, -1, 1, -1, 1, -1])
    # the covariance of the normal approximation: the inverse of minus the Hessian at the end point, diag(12 x^2 - 4, 2)
    np.testing.assert_allclose(cov[1], np.diag([1 / (12 * x[1, 0] ** 2 - 4), 1 / 2.0]), rtol=1e-10, atol=1e-15)


def test_a_climb_goes_on_where_the_density_does_not_fall_in_every_direction():
    """f(g, b) = -(g b - 1)^2 - (g - 2)^2, the shape of an equation in which two coefficients multiply: one peak, at (2, 0.5); a
    saddle at (0, -2); and near g = 0 the density hardly depends on b. From (0.001, 50), and from the saddle itself, the
    climb reaches the peak."""
    f = lambda z: -(z[0] * z[1] - 1.0) ** 2 - (z[0] - 2.0) ** 2
    made, x, _, certified, _, _, _, _, _ = _climber(_surface(f))._climb(np.array([[0.0, -2.0], [1e-3, 50.0], [3.0, 3.0], [-2.0, 1.0]]), float("inf"))
    assert made == 4 and certified.all()
    np.testing.assert_allclose(x, [[2.0, 0.5]] * 4, atol=1e-4)


def test_a_climb_from_a_start_without_a_density_goes_nowhere():
    """Where the density is not finite (a model without a solution there), nothing is tried: the start comes back, not
    certified, with minus infinity, so the search can tell it from a climb that failed."""
    f = lambda z: jnp.where(z[0] > 0, -jnp.sum((z - 1.0) ** 2), -jnp.inf)
    made, x, value, certified, _, _, _, _, _ = _climber(_surface(f))._climb(np.array([[-1.0, 0.0], [0.5, 3.0]]), float("inf"))
    assert made == 2 and not certified[0] and value[0] == -np.inf and np.array_equal(x[0], [-1.0, 0.0])
    assert certified[1] and np.allclose(x[1], 1.0, atol=1e-4)


def test_a_climb_walks_until_it_stops_gaining_whatever_the_size_of_the_log_density():
    """A curved valley (Rosenbrock's) with a log density of about minus ten million, as a model with much data has. The walk
    needs hundreds of small steps along the valley. It is over when its steps stop gaining, by an absolute amount: the
    earlier walk stopped when one step gained less than 1 part in 100,000 of the log density (here, 100), far from the peak,
    and after 200 steps at most (decision 125)."""
    f = lambda z: -1e7 - 100.0 * (z[1] - z[0] ** 2) ** 2 - (1.0 - z[0]) ** 2
    climber = _climber(_surface(f))
    made, x, value, certified, _, _, _, _, _ = climber._climb(np.array([[-1.2, 1.0], [3.0, -4.0], [-3.0, 9.5]]), float("inf"))
    assert made == 3 and certified.all()
    np.testing.assert_allclose(x, 1.0, atol=1e-3)
    np.testing.assert_allclose(value, -1e7, atol=1e-6)


def test_newton_steps_that_stop_gaining_end_the_climb_without_a_certificate():
    """f(x, y) = -exp(x) - y^2 rises for ever as x falls, ever more slowly: a ridge that never comes down. With the Hessian,
    each Newton step moves x by -1 and gains exp(x) (1 - 1/e), and the certificate (half the decrement, exp(x) / 2, below
    1e-8) would be met only near x = -18. From (-2, 0) the steps gain 0.086, 0.031, 0.012, 0.0043, 0.0016, 0.0006, 0.0002,
    0.00008: the last five together are the first five to gain less than 0.01, so the climb ends after 8 Newton steps, not
    certified. (Found on two of MARTIN's equations, where such steps went on for as long as they were allowed.)"""
    f = lambda z: -jnp.exp(z[0]) - z[1] ** 2
    climber = _climber(_surface(f))
    at, state = climber._at, climber._state(np.array([-2.0, 0.0]))
    state[at["next"]], state[at["f"]], state[at["best_f"]] = np.int64(mcmc_module.TESTING), np.float64(-np.exp(-2.0)), np.float64(-np.exp(-2.0))
    known, _ = climber._known(None)
    end = [np.asarray(leaf) for leaf in jax.jit(climber._advance)(*state, np.int64(10**6), *known)]
    assert int(end[at["next"]]) == mcmc_module.ENDED and int(end[at["ended"]]) == mcmc_module.NO_GAIN and int(end[at["hessians"]]) == 8
    np.testing.assert_allclose(end[at["x"]], [-10.0, 0.0], atol=1e-6)
    assert not end[at["cov"]].any()


def _needle(z):
    """Rises without limit as z[0] falls, and holds no probability there: along x = 0 the height is -5 z[0] - exp(z[0]),
    and each of the other unknowns has the downward curvature exp(-2 z[0]), so the room for them shrinks by 1 a unit each."""
    return -5.0 * z[0] - jnp.exp(z[0]) - 0.5 * jnp.exp(-2.0 * z[0]) * jnp.sum(z[1:] ** 2)


def test_a_climb_up_a_needle_is_ended_and_the_search_says_so():
    """Seven unknowns: for each unit z[0] falls the height rises by 5 and the room falls by 5.5 (6 for the six narrowing
    unknowns, less a half for z[0] itself, whose curvature exp(z[0]) flattens), so height + room does not rise at all. The
    walk would go on until the numbers overflow; each climb is ended at the third check (the first only takes the measure;
    the next two fail), not certified, and counted."""
    climber = _climber(_surface(_needle, 7))
    rng = np.random.default_rng(0)
    starts = np.concatenate([rng.normal(size=(6, 1)), 0.5 * rng.normal(size=(6, 6))], axis=1)
    made, x, value, certified, _, again, unsettled, edge, needle = climber._climb(starts, float("inf"))
    assert made == 6 and needle == 6 and not certified.any() and again == 0 and unsettled == 0 and edge == 0
    assert np.all(value > 150.0) and np.all(x[:, 0] < -30.0) and np.all(x[:, 0] > -80.0)       # well up it, and long before exp(-2 z[0]) overflows (near -354)
    search = mcmc_module._Search(8, 8, 0, np.zeros((0, 7)), np.zeros(0), np.zeros((0, 7, 7)), 1.0, "stopped", n_needle=6)
    assert search.summary()["up_a_needle"] == 6
    assert "6 climbs ended up a needle, not at a peak: the density went on rising, but the room around the point shrank as fast" in _search_statement(search, "search", True)


def test_the_check_for_a_needle_compares_the_gain_in_height_and_room_with_the_gain_in_height():
    """One check at a time, on f = -|z|^2 / 2 at (1, 0, 0): height -0.5, every downward curvature 1, so room 0 and
    height + room -0.5. The check before it is set by hand, 100 lower in height. The first check only takes the measure.
    A check passes when height + room rose by half the gain in height or more, and a pass forgets earlier failures; it
    fails otherwise, and the second failure in a row ends the climb. The walk is left as it was."""
    climber = _climber(_surface(lambda z: -0.5 * jnp.sum(z**2), 3))
    at, known, advance = climber._at, climber._known(None)[0], jax.jit(climber._advance)

    def check(sum_before, fails_before, checked=True):
        state = climber._state(np.array([1.0, 0.0, 0.0]))
        state[at["next"]], state[at["f"]], state[at["best_f"]] = np.int64(mcmc_module.CHECKING), np.float64(-0.5), np.float64(-0.5)
        state[at["check_f"]], state[at["check_sum"]], state[at["check_fails"]], state[at["checked"]] = np.float64(-100.5), np.float64(sum_before), np.int64(fails_before), np.bool_(checked)
        end = [np.asarray(leaf) for leaf in advance(*state, np.int64(1), *known)]
        np.testing.assert_array_equal(end[at["x"]], [1.0, 0.0, 0.0])
        assert int(end[at["hessians"]]) == 1 and float(end[at["check_f"]]) == -0.5 and float(end[at["check_sum"]]) == -0.5 and bool(end[at["checked"]])
        assert int(end[at["check_work"]]) == int(end[at["work"]]) == 2 * 3 + mcmc_module.STEP_FRACTIONS + 2 * mcmc_module.OFF_SADDLE + 1
        return int(end[at["next"]]), int(end[at["ended"]]), int(end[at["check_fails"]])

    walking, ended = mcmc_module.WALKING, mcmc_module.ENDED
    assert check(-100.5, 1) == (walking, 0, 0)                        # room unchanged: height + room rose by all of the gain; the failure before is forgotten
    assert check(-50.5, 1) == (walking, 0, 0)                         # rose by exactly half the gain: passes
    assert check(-50.4, 0) == (walking, 0, 1)                         # by less than half: the first failure
    assert check(-50.4, 1) == (ended, mcmc_module.NEEDLE, 2)          # the second in a row ends the climb
    assert check(-0.5, 1) == (ended, mcmc_module.NEEDLE, 2)           # the room fell by all the height gained
    assert check(-0.5, 1, checked=False) == (walking, 0, 0)           # the first check has nothing to compare with


@pytest.mark.medium
def test_climbs_on_a_model_whose_density_has_no_peak_end_up_a_needle():
    """The hidden-level model with every shock sampled and a prior on the measurement error's scale that does not keep it
    from zero: with every hidden level fitted exactly the density rises without limit as that scale falls (113 in log
    density for each tenfold cut), and holds no probability there. Before decision 140 these climbs took from 9,384 to
    531,995 evaluations to end, not certified, and on a slow model took all the time there was."""
    from benchmarks.samplers.targets import build

    problem = build("hidden_level_shocks_T50").problem
    climber = _climber(problem)
    starts = np.asarray(jax.vmap(problem.draw_prior)(jax.random.split(jax.random.key(3), 4)))
    made, _, value, certified, _, _, unsettled, edge, needle = climber._climb(starts, float("inf"))
    assert made == 4 and needle == 4 and not certified.any() and unsettled == 0 and edge == 0
    assert max(climber._typical) < 6000, climber._typical         # the work of each climb, in evaluations


def test_a_climb_pinned_against_an_edge_of_the_region_where_the_density_is_finite_says_so():
    """f(x, y) = x - y^2 where x < 1, and no density beyond: the density rises all the way to the edge x = 1, so there is
    no peak, and every point a climb tries uphill of the edge has no density. The climb ends against the edge (x just
    under 1), not certified, and is counted as ended at an edge; the search's statement says so. It ends where it met the
    edge, with y not yet at 0: the highest point along the edge is not found, because the climb does not slide along it.
    (Found on the housing model's reproduction: 1 climb in 16 ended against the edge of the region where the model has
    one stable solution, with 450 of log density still to gain along that edge.)"""
    f = lambda z: jnp.where(z[0] < 1.0, z[0] - z[1] ** 2, -jnp.inf)
    climber = _climber(_surface(f))
    made, x, value, certified, _, again, unsettled, edge, _ = climber._climb(np.array([[-3.0, 2.0], [0.0, -1.0]]), float("inf"))
    assert made == 2 and edge == 2 and not certified.any() and again == 0 and unsettled == 0
    assert np.all(x[:, 0] < 1.0) and np.all(x[:, 0] > 1.0 - 1e-6)
    np.testing.assert_allclose(value, x[:, 0] - x[:, 1] ** 2)
    search = mcmc_module._Search(8, 8, 7, np.zeros((1, 2)), np.zeros(1), np.eye(2)[None], 1.0, "stopped", n_edge=1)
    assert search.summary()["at_edge"] == 1
    assert "1 climb ended at an edge of the region where the density is finite (for instance where the model stops having a solution), not at a peak" in _search_statement(search, "search", True)


def test_a_climb_is_the_same_however_it_is_cut_into_calls(monkeypatch):
    """The time limit is checked between compiled calls, each sized to take about CALL_SECONDS. With calls of one step each,
    the climbs end where they do in calls of any length, to the last bit."""
    f = lambda z: -(z[0] * z[1] - 1.0) ** 2 - (z[0] - 2.0) ** 2
    starts = np.array([[0.0, -2.0], [1e-3, 50.0], [3.0, 3.0], [-2.0, 1.0]])
    whole = _climber(_surface(f))._climb(starts, float("inf"))
    monkeypatch.setattr(mcmc_module, "CALL_SECONDS", 0.0)       # then every call is of one evaluation's work
    in_steps = _climber(_surface(f))._climb(starts, float("inf"))
    for a, b in zip(whole, in_steps):
        np.testing.assert_array_equal(a, b)


def test_a_walk_that_ends_at_a_peak_already_certified_needs_no_hessian():
    """Two peaks, at (-1, 0) and (1, 0), with a dip of 4 in log density between them. Climbs made with both already certified end at one or the other without a Hessian of their own: they come
    back as that peak exactly, certified, and the search counts them as found again. A start from which the peaks given
    are not reached is climbed in full."""
    f = lambda z: -4.0 * (z[0] ** 2 - 1.0) ** 2 - z[1] ** 2
    climber = _climber(_surface(f))
    starts = np.array([[0.3, 1.0], [-0.2, -2.0], [2.0, 0.5], [-3.0, 1.0]])
    _, x, value, certified, cov, _, _, _, _ = climber._climb(starts[:2], float("inf"))
    both = mcmc_module._Peaks(climber.logp_batch)
    assert both.add(x, value, cov)[1] == 2
    made, x_again, value_again, certified_again, cov_again, again, _, _, _ = climber._climb(starts, float("inf"), both)
    assert made == 4 and again == 4 and certified_again.all()
    np.testing.assert_array_equal(x_again, x[[0, 1, 0, 1]])
    np.testing.assert_array_equal(cov_again, cov[[0, 1, 0, 1]])
    right = mcmc_module._Peaks(climber.logp_batch)
    right.add(x[:1], value[:1], cov[:1])
    _, x_some, _, certified_some, _, again, _, _, _ = climber._climb(starts, float("inf"), right)
    assert again == 2 and certified_some.all() and np.allclose(x_some[[1, 3], 0], -1.0, atol=5e-5)
    search = _climber(_surface(f)).search(jax.random.key(0), float("inf"), 29)
    assert search.n_peaks == 2 and search.n_certified == 29 and search.n_again >= 20 and search.summary()["found_again"] == search.n_again


def test_a_climb_that_does_not_settle_is_set_aside(monkeypatch):
    """A climb is set aside once it has taken 5 times the work of the typical climb that a Hessian ended, so that one that
    never settles cannot take all the time: it counts as made, not certified, and the search says so. Here the typical
    climb is said to have taken 3 evaluations, and calls are of one step, so the limit is met within a few steps."""
    f = lambda z: -1e7 - 100.0 * (z[1] - z[0] ** 2) ** 2 - (1.0 - z[0]) ** 2
    monkeypatch.setattr(mcmc_module, "CALL_SECONDS", 0.0)
    climber = _climber(_surface(f))
    climber._typical = [3]
    made, x, value, certified, _, _, unsettled, _, _ = climber._climb(np.array([[-1.2, 1.0]]), float("inf"))
    assert made == 1 and unsettled == 1 and not certified[0] and -1e7 - 30.0 < value[0] < -1e7 - 1.0      # the highest point it had reached
    search = mcmc_module._Search(8, 8, 7, x, value, np.zeros((1, 2, 2)), 1.0, "stopped", n_unsettled=1)
    assert search.summary()["unsettled"] == 1


def test_ridge_points_of_a_curved_peak_are_not_peaks():
    """On a banana, L-BFGS can stop partway along the curved ridge. Those end points used to count as separate peaks (the
    straight line between two of them dips across the curve). Climbs from points far along the ridge must all end at the one
    peak, though the valley test alone puts the starting points in separate peaks."""
    target = type("Banana", (), {"size": 2, "proper": True, "log_prior": lambda self, z: _banana_log_density(z),
                                 "log_likelihood": lambda self, z: 0.0, "draw_prior": lambda self, k: jnp.array([10.0, 3.0]) * jax.random.normal(k, (2,))})()
    ridge = np.array([[x1, 10.0 - 0.1 * (x1**2 - 100.0) + 10.0 * 0.0] for x1 in (-25.0, -15.0, 15.0, 25.0)])
    ridge[:, 1] = -0.1 * (ridge[:, 0] ** 2 - 100.0)                     # on the ridge: the twisted coordinate is zero
    assert _group_peaks(ridge, jax.jit(jax.vmap(_banana_log_density)))[1] >= 2
    assert _climber(target).count_peaks(ridge, float("inf")) == 1


def test_search_stops_once_enough_starts_find_nothing_new_and_states_its_detection_limit():
    one = _normal_target(d=5)
    search = _climber(one).search(jax.random.key(0), float("inf"), 64)
    assert search.n_peaks == 1 and search.n_certified == search.n_starts == 64      # exactly the climbs asked for: the last round is cut to fit
    # the limit's meaning: a peak reached from that share of starting draws is missed by every start with probability (1 - p)^N = 1/2
    p, N = search.detection_limit, search.n_starts
    assert (1 - p) ** N == pytest.approx(0.5) and p == pytest.approx(1 - 0.5 ** (1 / 64))
    assert _search_statement(search, "search", True) == ("searched 64 starts (1 peak found): a peak reached from fewer than 1 in 93 prior draws could have been "
                                                         "missed (one reached from that share is missed with probability 0.5)")
    unsettled = _Search(64, 64, 62, search.points, search.values, search.covs, 1.0, "stopped", n_unsettled=2)
    assert "(1 peak found; 2 climbs set aside after 5 times a typical climb's work without ending)" in _search_statement(unsettled, "search", True)
    assert _search_statement(None, "prior", True).startswith("no peak search (starts='prior')")
    stricter = _climber(one).search(jax.random.key(0), float("inf"), 64, miss_probability=0.01)   # the same climbs vouch for less at a smaller chance of missing
    assert stricter.n_starts == 64 and stricter.detection_limit == pytest.approx(1 - 0.01 ** (1 / 64)) and stricter.detection_limit > p
    assert _climber(one).search(jax.random.key(0), float("inf"), 64, limit=4).skipped.startswith("5 unknowns, more than 4")
    two = TwoPeaks()
    assert _climber(two).search(jax.random.key(0), float("inf"), 64).n_peaks == 2


def test_the_climbs_needed_follow_from_what_may_be_missed():
    """The smallest N with (1 - share)^N <= chance: 69 for an even chance of missing a peak reached from 1 in 100 draws (the
    defaults), 299 for a 1 in 20 chance."""
    assert climbs_needed(mcmc_module.MISS_PROBABILITY, mcmc_module.SMALLEST_PEAK) == 69
    assert [climbs_needed(0.05, share) for share in (0.5, 0.1, 0.05, 0.01, 0.001, 1e-4)] == [5, 29, 59, 299, 2995, 29956]
    assert climbs_needed(0.01, 0.01) == 459 and climbs_needed(0.5, 0.01) == 69
    for chance, share in ((0.05, 0.01), (0.01, 0.2), (0.3, 0.003)):
        n = climbs_needed(chance, share)
        assert (1 - share) ** n <= chance < (1 - share) ** (n - 1)


def test_what_counts_as_separate_peaks_is_a_setting():
    """Two narrow peaks with a deep valley between them: two peaks at the default depth (a dip of 2 in log density), one
    when a dip only counts from a depth the valley does not reach; and a search carries the share below which a peak does
    not matter."""
    two = TwoPeaks()
    assert _climber(two).search(jax.random.key(0), float("inf"), 64).n_peaks == 2
    joined = _climber(two, valley=1e6, minor_peak=0.25).search(jax.random.key(0), float("inf"), 64)
    assert joined.n_peaks == 1 and joined.n_certified == 64 and joined.minor_peak == 0.25
    points = np.array([[-3.0], [3.0]])
    assert _climber(two).count_peaks(points, float("inf")) == 2 and _climber(two, valley=1e6).count_peaks(points, float("inf")) == 1
    with pytest.raises(SettingError, match="valley is positive"):
        mcmc(_normal_target(), jax.random.key(0), valley=0.0)


def test_when_warm_up_ends_and_when_a_ladder_is_added_are_settings():
    """After two slow windows in which the chains' R-hat was 1.03: warm-up ends at the default (agreement within 1.05), and
    goes on to a window twice as long when agreement within 1.02 is asked for. Chains at R-hat 1.2 after 200 slow warm-up
    scans get a ladder when it is to be added after 100 such scans, and not at the default (1,000)."""
    history = [{"window": "first", "planned": 75, "scans": 75, "rhat": 1.5}, {"window": "slow", "planned": 25, "scans": 25, "rhat": 1.2},
               {"window": "slow", "planned": 50, "scans": 50, "rhat": 1.03}]
    assert _UntilConverged(0.05, 60.0, 0.0).next_window(history) == (50, "last")
    assert _UntilConverged(0.05, 60.0, 0.0, tests=_Tests(warmup_rhat=1.02)).next_window(history) == (100, "slow")
    disagreeing = [{"window": "slow", "scans": 200, "rhat": 1.2}]
    sampler = lambda **settings: _Sampler(1, "nuts", None, None, lambda z: -0.5 * jnp.sum(z**2), 0.8, 10, 10, **settings)
    assert sampler()._needs_ladder(disagreeing) is None
    assert sampler(ladder_after=100)._needs_ladder(disagreeing) == "the chains still disagreed after 200 warm-up scans (R-hat 1.20)"
    assert sampler(ladder_after=100, warmup_rhat=1.3)._needs_ladder(disagreeing) is None      # at 1.2 they agree closely enough
    with pytest.raises(SettingError, match="warmup_rhat is above 1"):
        mcmc(_normal_target(), jax.random.key(0), warmup_rhat=1.0)


def test_the_most_draws_kept_for_each_chain_is_a_setting():
    """Random-walk chains of one step a draw, whose draws are strongly correlated, need more than 100 draws each to pass the
    tests: with at most 100 kept for each chain the kept draws are thinned, and with the default (50,000), or with no limit
    ("all"), the same run keeps every draw."""
    run = lambda **settings: mcmc(_normal_target(), jax.random.key(0), step="random_walk", random_walk_steps=1, replicas=4, processes=1, precision=0.1,
                                  tail_ess=100, rhat=1.05, max_seconds=300.0, **PLAIN_CHAINS, **settings).diagnostics
    few, every = run(max_kept=100), run()
    assert few["converged"] and few["thinned_by"] > 1 and few["draws_kept_per_chain"] <= 100 < few["draws_per_chain"]
    assert every["converged"] and every["thinned_by"] == 1 and every["draws_kept_per_chain"] == every["draws_per_chain"] > 100
    unlimited = run(max_kept="all")
    assert {k: unlimited[k] for k in ("thinned_by", "draws_per_chain", "max_rhat", "min_ess")} == {k: every[k] for k in ("thinned_by", "draws_per_chain", "max_rhat", "min_ess")}
    for refused in (10, "none"):
        with pytest.raises(SettingError, match="max_kept is 'all' or a whole number of at least 100"):
            mcmc(_normal_target(), jax.random.key(0), max_kept=refused)


def test_search_stops_at_its_time_limit(caplog):
    caplog.set_level("INFO", logger="mutatis")
    search = _climber(_normal_target(d=5)).search(jax.random.key(0), 0.0, 64)   # deadline already passed: one call, of one step, and the climb is dropped
    assert search.n_starts == 0 and search.n_peaks == 0 and "time limit" in search.stopped
    assert [r.getMessage().split(",")[0] for r in caplog.records] == ["peak search: 0 starts made (peaks found: 0)"]   # each round of climbs is reported as it ends
    assert _search_statement(search, "search", True).startswith("no climb of the peak search ended in the time it had")


def test_a_search_can_be_made_in_parts():
    """The sampler makes the first round of climbs (one for each process) before its chains and the rest after them
    (decision 114). Made in parts, a search makes the same climbs and finds the same peaks as made at once."""
    two = TwoPeaks()
    searching = _climber(two).begin(jax.random.key(0), 29)
    first = searching.go_on(float("inf"), stop=lambda so_far: True)
    assert first.n_starts == 1 and first.n_peaks == 1 and not searching.done and first.stopped == "paused after 1 of the 29 starts asked for"
    paused = searching.go_on(float("inf"), stop=lambda so_far: so_far.n_peaks == 2)   # pauses once it has what the caller is waiting for
    assert paused.n_peaks == 2 and paused.n_starts < 29 and not searching.done
    whole, at_once = searching.go_on(float("inf")), _climber(two).search(jax.random.key(0), float("inf"), 29)
    assert searching.done and whole.n_starts == at_once.n_starts == 29 and "29 asked for" in whole.stopped
    np.testing.assert_array_equal(whole.points, at_once.points)
    np.testing.assert_array_equal(whole.values, at_once.values)
    assert searching.go_on(float("inf")).n_starts == 29        # done: no more climbs
    skipped = _climber(_normal_target(d=5)).begin(jax.random.key(0), 29, limit=4)
    assert skipped.done and skipped.go_on(float("inf")).skipped.startswith("5 unknowns, more than 4")


def test_a_search_makes_the_climbs_asked_for_whatever_they_find():
    """The climbs asked for are starting draws, wherever they land: half of this target's prior draws have no finite density,
    and count all the same (the statement the search makes is about starting draws)."""
    plain = _climber(_normal_target(d=5)).search(jax.random.key(0), float("inf"), 29)
    assert plain.n_starts == plain.n_finite == 29 and plain.n_peaks == 1 and "29 asked for" in plain.stopped
    half = _climber(_Truncated()).search(jax.random.key(0), float("inf"), 29)
    assert half.n_starts == 29 and 0 < half.n_finite < 29 and half.n_certified == half.n_finite and half.n_peaks == 1
    assert half.summary()["finite"] == half.n_finite


def test_peaks_that_matter_get_the_chains_and_the_main_peak_gives_the_shape():
    """Three certified peaks in two unknowns: by height times volume (the normal approximation at each), shares of about 0.62,
    0.38 and 4e-10. Chains start at the first two in turn, from draws of their normal approximations; the starting shape is
    the first one's covariance; and a fitted reference is made from the two, each with its own centre and covariance."""
    points = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    covs = np.array([np.diag([1.0, 4.0]), np.diag([0.25, 1.0]), np.eye(2)])
    values = np.array([0.0, 0.9, -20.0])                        # the second is higher but 4 times smaller in volume
    search = _Search(48, 48, 48, points, values, covs, 1.0, "stopped")
    mass = np.exp(values) * np.sqrt(np.linalg.det(covs))
    np.testing.assert_allclose(search.shares, mass / mass.sum(), rtol=1e-12)
    assert list(search.matter) == [0, 1] and search.shares[2] < 1e-9
    assert "3 peaks found, 1 of them with less than 1 in 10,000 of the probability" in _search_statement(search, "search", True)
    # which peaks matter is the setting `minor_peak`: every peak at 0, only the largest at one half
    assert list(_Search(48, 48, 48, points, values, covs, 1.0, "stopped", minor_peak=0.0).matter) == [0, 1, 2]
    half = _Search(48, 48, 48, points, values, covs, 1.0, "stopped", minor_peak=0.5)
    assert list(half.matter) == [0] and "3 peaks found, 2 of them with less than 1 in 2 of the probability" in _search_statement(half, "search", True)
    start, shape, (centres, fitted_covs) = _starts_at_peaks(search, jax.random.key(0), 400, lambda z: jnp.zeros(len(z)))
    start = np.asarray(start)
    np.testing.assert_array_equal(shape, covs[0])
    for k in (0, 1):
        mine = start[k::2]
        assert np.all(np.abs(mine.mean(axis=0) - points[k]) < 5 * np.sqrt(np.diag(covs[k]) / 200))
        np.testing.assert_allclose(mine.var(axis=0), np.diag(covs[k]), rtol=0.5)
    np.testing.assert_array_equal(centres, points[:2])
    np.testing.assert_array_equal(fitted_covs, covs[:2])
    # a draw without a density is drawn again; with none in 10 tries the chain starts at the peak itself
    never = _starts_at_peaks(search, jax.random.key(0), 4, lambda z: jnp.full(len(z), -jnp.inf))[0]
    np.testing.assert_array_equal(never, points[[0, 1, 0, 1]])


@pytest.mark.medium
@pytest.mark.parametrize("name, peaks", [("banana_d2_strong", 1), ("banana_d10_mild", 1), ("funnel_d10", 1), ("conjugate_regression_n2_p4", 1),
                                         ("two_peaks_d1", 2)])
def test_search_counts_the_peaks_of_benchmark_targets(name, peaks):
    """Targets on which the earlier search (optimisation end points, uncertified) reported false peaks: 2 or 3 on the strong
    banana, 6 on the 21-unknown regression. Each has one peak, except two_peaks_d1."""
    from benchmarks.samplers.targets import build

    target = build(name)
    search = _climber(target).search(jax.random.key(1), float("inf"), 512)
    print(f"{name}: {search.summary()}")
    assert search.n_peaks == peaks


@pytest.mark.medium
def test_the_sampler_at_its_defaults_makes_its_steps_smaller_on_a_banana_and_says_so():
    """The benchmark's strong banana through the public sampler, where chains at the usual acceptance pass every convergence
    test with too narrow a spread (decision 120): the steps are made smaller, the draws before that are not in the result, the
    status says so, and fewer trajectories break down afterwards than before."""
    from benchmarks.samplers.targets import build

    posterior = mcmc(build("banana_d2_strong"), jax.random.key(3), replicas=4, processes=1, max_seconds=900.0)
    d = posterior.diagnostics
    smaller = d["smaller_steps"]
    print(f"\n   {d['status']}\n   {smaller}")
    assert d["converged"] and smaller is not None and d["acceptance_target"] == 0.95 and smaller["step_after"] < smaller["step_before"]
    assert "the steps were made smaller (tuned to an acceptance of 0.95)" in d["status"] and d["warmup"][-1]["window"] == "smaller steps"
    assert (d["divergences"] - d["divergences_outside"]) / (d["draws_per_chain"] * 4) < smaller["broke"] / smaller["of"]
    assert posterior.particles.shape[0] == d["draws_kept_per_chain"] * 4


def test_replicas_and_processes_from_the_hardware(monkeypatch):
    cpu = lambda cores, threads=1: {"platform": "cpu", "devices": 1, "usable_cpus": cores * threads, "usable_cores": cores, "accelerator": False}
    assert _plan(cpu(1), "auto", "auto") == (4, 1)        # one core: 4 replicas in this process
    assert _plan(cpu(8), "auto", "auto") == (8, 8)        # one replica per core, each in its own process
    assert _plan(cpu(4, threads=2), "auto", "auto") == (4, 4)   # cores are counted, not their threads (decision 122)
    assert _plan(cpu(1, threads=2), "auto", "auto") == (4, 1)
    assert _plan(cpu(4, threads=2), "auto", 8) == (8, 8)  # the caller's own number of processes is taken as given
    assert _plan(cpu(3), "auto", "auto") == (4, 2)        # at least 4 replicas, shared equally over the processes
    assert _plan(cpu(192), "auto", "auto") == (64, 64)    # at most 64 processes
    assert _plan(cpu(8), 4, "auto") == (4, 4)
    assert _plan(cpu(8), "auto", 1) == (4, 1)
    assert _plan({"platform": "gpu", "devices": 1, "usable_cpus": 8, "usable_cores": 8, "accelerator": True}, "auto", "auto") == (64, 1)
    here = hardware()
    assert 1 <= here["usable_cores"] <= here["usable_cpus"]

    class FakeDevice:
        platform = "gpu"

    monkeypatch.setattr(jax, "devices", lambda *a: [FakeDevice()])
    assert hardware()["accelerator"] is True


def test_refusals():
    target = _normal_target()
    with pytest.raises(SettingError, match="step rule"):
        mcmc(target, jax.random.key(0), step="gibbs")
    with pytest.raises(SettingError, match="rungs"):
        mcmc(target, jax.random.key(0), rungs=0)
    with pytest.raises(SettingError, match="replicas"):
        mcmc(target, jax.random.key(0), replicas=1)
    with pytest.raises(SettingError, match="positive"):
        mcmc(target, jax.random.key(0), precision=0.0)
    with pytest.raises(SettingError, match="hmc_max_steps and random_walk_steps are at least 1"):
        mcmc(target, jax.random.key(0), hmc_max_steps=0)
    with pytest.raises(SettingError, match="target_acceptance is between 0 and 1"):
        mcmc(target, jax.random.key(0), target_acceptance=1.5)


def test_time_limit_returns_the_draws_and_says_loudly_they_are_suspect():
    target = _normal_target()
    with pytest.warns(NotConvergedWarning, match="NOT CONVERGED — RESULTS ARE SUSPECT"):
        posterior = mcmc(target, jax.random.key(0), starts="prior", processes=1, max_seconds=1e-3)
    d = posterior.diagnostics
    assert not d["converged"] and d["stopped_by"] == "time limit" and d["status"].startswith("NOT CONVERGED")
    assert d["phase"] == "warm-up" and len(posterior.particles) > 0


# --------------------------------------------------------------------------------- the ladder with exact moves at each rung

class _ExactRungs(_Sampler):
    """The ladder with each rung's move replaced by an exact draw from that rung's distribution (normal for NormalMean)."""

    def __init__(self, target):
        log_target = lambda z: target.log_prior(z) + target.log_likelihood(z)
        super().__init__(target.size, "nuts", Reference("prior", target.log_prior, target.draw_prior), target.log_likelihood, log_target, 0.8, 10, 10)
        self.prior_precision, self.n, self.total = 1.0 / target.prior_sd**2, target.n, jnp.sum(target.y, axis=0)

    def _move(self, key, z, beta, step_size, inv_mass, single):
        precision = self.prior_precision + beta * self.n
        draw = beta * self.total / precision + jax.random.normal(key, z.shape) / jnp.sqrt(precision)
        return draw, jnp.array(1.0), jnp.array(False), jnp.array(0), jnp.array(0)


def _exact_ladder(target, n_rungs, auto, n_draws, seed=0, replicas=4):
    sampler = _ExactRungs(target)
    start = jax.vmap(target.draw_prior)(jax.random.split(jax.random.key(seed + 100), replicas))
    return sampler.run(jax.random.key(seed), start, jnp.ones(target.size), n_rungs, auto, 64, _FixedLength(500, n_draws))


def test_exact_ladder_keeps_every_rung_distribution_and_finds_the_evidence():
    target = _normal_target(d=5)
    posterior = _exact_ladder(target, 12, True, 2000)
    draws = posterior.particles
    n = len(draws)
    # exchanges must leave the posterior rung exactly the posterior: means and variances within sampling error (draws are
    # correlated through exchanges, so allow 6 standard errors at the raw count)
    z = (draws.mean(axis=0) - target.post_mean) / np.sqrt(target.post_var / n)
    assert np.all(np.abs(z) < 6), z
    np.testing.assert_allclose(draws.var(axis=0) / target.post_var, 1.0, atol=6 * np.sqrt(2 / n))
    result = evidence(target, posterior, jax.random.key(1), "stepping_stones")
    assert abs(result.log_value - target.log_evidence) < max(4 * result.standard_error, 0.05), (result, target.log_evidence)


def test_exact_ladder_round_trips_match_the_formula():
    target = _normal_target(d=5)
    posterior = _exact_ladder(target, 10, False, 4000)
    accept = np.array(posterior.diagnostics["swap_acceptance"])
    expected = 4 * 4000 / (2 + 2 * np.sum((1 - accept) / accept))  # 4 replicas
    trips = posterior.diagnostics["round_trips"]
    assert abs(trips - expected) < 5 * np.sqrt(expected), (trips, expected)


def test_exact_ladder_arrivals_at_the_posterior_come_as_often_as_round_trips():
    """A state arrives at the posterior rung from the reference once in every round trip, so arrivals come at the round
    trips' rate, which has a formula with exact moves. Counted here for two halves of the space as the two peaks."""
    target = _normal_target(d=5)
    sampler = _ExactRungs(target)
    halves = np.stack([target.post_mean, target.post_mean])
    halves[0, 0], halves[1, 0] = halves[0, 0] - 1.0, halves[1, 0] + 1.0
    sampler.peaks = _Search(2, 2, 2, halves, np.zeros(2), np.stack([np.eye(5), np.eye(5)]), 1.0, "stopped")
    start = jax.vmap(target.draw_prior)(jax.random.split(jax.random.key(100), 4))
    posterior = sampler.run(jax.random.key(0), start, jnp.ones(target.size), 10, False, 64, _FixedLength(500, 4000))
    d = posterior.diagnostics
    accept = np.array(d["swap_acceptance"])
    expected = 4 * 4000 / (2 + 2 * np.sum((1 - accept) / accept))
    arrivals = d["peak_arrivals"]
    assert len(arrivals) == 2 and min(arrivals) > 0 and abs(sum(arrivals) - expected) < 5 * np.sqrt(expected), (arrivals, expected)
    assert _exact_ladder(target, 10, False, 400).diagnostics["peak_arrivals"] is None   # no peaks known: not counted


def test_calls_are_sized_from_the_time_a_scan_takes():
    assert _call_sizes(5, None) == [1] and _call_sizes(0, None) == []   # unknown: one scan, to measure it
    assert _call_sizes(60, 0.001) == [CHUNK, CHUNK, 10]                 # fast scans: full calls, the last cut to what is left
    assert _call_sizes(10, CALL_SECONDS / 4) == [4, 4, 2]               # about CALL_SECONDS per call
    assert _call_sizes(3, 3 * CALL_SECONDS) == [1, 1, 1]                # a scan longer than CALL_SECONDS: the limit is checked after each


def test_how_scans_are_split_into_calls_does_not_change_the_draws(monkeypatch, caplog):
    """Calls of one scan each and calls of CHUNK scans give the same draws, to the last bit: so a run's draws follow from its
    seed, whatever the machine's speed did to the calls' sizes. Progress within a window or block is reported between calls."""
    import mutatis.infer.mcmc as mcmc_module

    caplog.set_level("INFO", logger="mutatis")
    monkeypatch.setattr(mcmc_module, "PROGRESS_SECONDS", 0.0)   # so that every call reports
    target = _normal_target(d=3)
    log_target = lambda z: target.log_prior(z) + target.log_likelihood(z)
    start = jax.vmap(target.draw_prior)(jax.random.split(jax.random.key(100), 4))
    runs, sizes = [], []
    monkeypatch.setattr(mcmc_module, "_call_sizes", lambda *a: sizes[-1].extend(s := _call_sizes(*a)) or s)
    for seconds in (0.0, 1e9):      # 0: every call one scan; 1e9: calls of CHUNK scans after the first
        monkeypatch.setattr(mcmc_module, "CALL_SECONDS", seconds)
        sizes.append([])
        sampler = _Sampler(target.size, "nuts", Reference("prior", target.log_prior, target.draw_prior), target.log_likelihood, log_target, 0.8, 10, 10)
        runs.append(sampler.run(jax.random.key(0), start, jnp.ones(target.size), 3, False, 64, _FixedLength(100, 60)))
    assert set(sizes[0]) == {1} and max(sizes[1]) == CHUNK and sum(sizes[0]) == sum(sizes[1])
    np.testing.assert_array_equal(runs[0].particles, runs[1].particles)
    assert runs[0].diagnostics["round_trips"] == runs[1].diagnostics["round_trips"]
    messages = [r.getMessage() for r in caplog.records]
    assert "block of draws: 60 of 60 scans done" in messages and any(m.startswith("warm-up window: ") for m in messages)


def test_exact_ladder_respacing_evens_out_the_exchanges():
    posterior = _exact_ladder(_normal_target(d=20), 8, True, 1000)
    accept = np.array(posterior.diagnostics["swap_acceptance"])
    assert accept.max() - accept.min() < 0.15, accept
    assert posterior.diagnostics["rungs"] >= 2 * posterior.diagnostics["barrier"]


def test_warm_up_keeps_trajectories_short_on_60_correlated_unknowns():
    """60 unknowns, a normal posterior about 30 times longer than wide, 4 chains started in it with its covariance as the
    shape (what a start at the peak with the curvature there gives). NUTS then needs about 10 gradients a draw, and warm-up
    must keep it so: its slow windows of 25 and 50 scans have too few draws for a 60 x 60 matrix, and a shape estimated from
    them alone made every later draw take the longest trajectory allowed, 1,023 gradients (decision 79). Counted here: the
    gradients per chain per scan in every warm-up window and in sampling."""
    rng = np.random.default_rng(0)
    d = 60
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    cov = Q @ np.diag(np.geomspace(1.0, 900.0, d)) @ Q.T
    precision = jnp.asarray(np.linalg.inv(cov))
    log_target = lambda z: -0.5 * z @ precision @ z
    start = jnp.asarray(rng.multivariate_normal(np.zeros(d), cov, size=4))
    sampler = _Sampler(d, "nuts", None, None, log_target, 0.8, 10, 10, dense=True)
    posterior = sampler.run(jax.random.key(0), start, cov, 1, False, 64, _FixedLength(500, 200))
    diagnostics = posterior.diagnostics
    windows = [(w["window"], w["scans"], w["gradients"] / (4 * w["scans"])) for w in diagnostics["warmup"]]
    assert [(kind, scans) for kind, scans, _ in windows] == [("first", 50), ("slow", 25), ("slow", 50), ("slow", 100), ("slow", 250), ("last", 25)]
    sampling = (diagnostics["gradient_evaluations"] - sum(w["gradients"] for w in diagnostics["warmup"])) / (4 * 200)
    rates = [rate for _, _, rate in windows] + [sampling]
    assert rates[0] < 20 and max(rates) < 2 * rates[0], rates
    np.testing.assert_allclose(posterior.sd() / np.sqrt(np.diag(cov)), 1.0, atol=0.25)   # 800 draws: sd within sampling error


# ------------------------------------------------------------------------------------------------------- whole sampler

def _assert_matches_normal(posterior, target):
    """Means within 5 Monte Carlo errors (from the bulk effective sample size) and standard deviations within 5 of theirs."""
    ess = posterior.diagnostics["min_ess"]
    z = (posterior.mean() - target.post_mean) / np.sqrt(target.post_var)
    assert np.all(np.abs(z) < 5 / np.sqrt(ess)), (z, ess)
    np.testing.assert_allclose(posterior.sd() / np.sqrt(target.post_var), 1.0, atol=5 / np.sqrt(2 * ess))


def test_single_rung_nuts_on_a_normal_target(caplog):
    caplog.set_level("INFO", logger="mutatis")
    target = NormalMean(np.array([1.0, -2.0]) + np.random.default_rng(0).normal(size=(30, 2)))
    posterior = mcmc(target, jax.random.key(0), **PLAIN_CHAINS, replicas=2, processes=1)
    d = posterior.diagnostics
    assert d["rungs"] == 1 and d["ladder"] is None and d["converged"], d["status"]
    messages = [r.getMessage() for r in caplog.records]   # progress as it happens: each warm-up window, then each check of the draws
    assert sum(m.startswith("warm-up: window ") for m in messages) == len(d["warmup"])
    assert messages[-1].startswith(f"sampling: {d['draws_per_chain']} draws per chain") and messages[-1].endswith("; converged")
    assert d["max_rhat"] < 1.01 and d["min_ess"] >= 400      # the default standard (decision 83)
    _assert_matches_normal(posterior, target)


def test_chains_sample_until_the_counted_draws_pass_the_tests():
    """Draws are counted where the first mean is more than one posterior standard deviation above its posterior mean (16% of
    them). The run goes on until the counted draws pass the tests, and their means are those of the posterior cut there:
    for the first unknown a normal's mean above one standard deviation, mean + sd x pdf(1) / (1 - cdf(1)); for the second,
    which is independent of the first, its posterior mean. Both within 5 Monte Carlo errors, from the effective sample size
    of the counted draws."""
    target = NormalMean(np.array([1.0, -2.0]) + np.random.default_rng(0).normal(size=(30, 2)))
    sd = np.sqrt(target.post_var)
    cut = target.post_mean[0] + sd
    posterior = mcmc(target, jax.random.key(0), **PLAIN_CHAINS, replicas=2, processes=1, counted=lambda rows: np.asarray(rows)[:, 0] > cut)
    d = posterior.diagnostics
    counted = posterior.particles[:, 0] > cut
    assert d["converged"] and d["counted"] == counted.sum() and d["min_ess"] >= 400 and d["max_rhat"] < 1.01, d["status"]
    assert f"({counted.sum()} draws counted, which the tests are on)" in d["status"]
    assert 0.10 < counted.mean() < 0.22 and len(counted) > 400 / 0.22
    upper_mean, upper_var = ss.truncnorm.stats(1.0, np.inf, loc=target.post_mean[0], scale=sd, moments="mv")
    means = posterior.particles[counted].mean(axis=0)
    assert abs(means[0] - upper_mean) < 5 * np.sqrt(upper_var / d["min_ess"]), (means, upper_mean)
    assert abs(means[1] - target.post_mean[1]) < 5 * sd / np.sqrt(d["min_ess"]), (means, target.post_mean)


@pytest.mark.medium
def test_the_default_on_one_peak_starts_there_and_runs_plain_chains_with_a_full_mass_matrix():
    target, handed = _normal_target(d=10), []
    posterior = mcmc(target, jax.random.key(0), processes=1, first_answer=handed.append)
    d = posterior.diagnostics
    assert d["converged"] and d["rungs"] == 1 and d["peaks_found"] == 1 and d["peaks_that_matter"] == 1 and d["ladder_reason"] is None, d["status"]
    # the first answer is handed over once, when it is in: the draws returned in the end, with the one climb then made behind them
    assert len(handed) == 1 and np.array_equal(handed[0].particles, posterior.particles) and handed[0].diagnostics["starts_used"] == 1
    assert handed[0].diagnostics["status"] == "converged after 300 draws per chain; a first answer: the peak search goes on (1 of the 69 climbs asked for are made)"
    assert handed[0].diagnostics["peak_search"].startswith("searched 1 starts (1 peak found)") and handed[0].diagnostics["converged"]
    assert d["mass_matrix"] == "full" and d["starts_used"] == 69 and d["peak_search"].startswith("searched")
    # one climb before the chains (one process), the other 68 after the first answer, which stands
    first = d["first_answer"]
    assert first["starts"] == 1 and first["converged"] and not first["superseded"] and first["seconds"] < d["seconds"] and d["timings"]["later search"] > 0
    assert d["status"] == first["status"] and "68" not in d["search"]["stopped"] and "69 asked for" in d["search"]["stopped"]
    # started in the posterior with its covariance as the shape: short trajectories from the first scan, and warm-up over
    # after the first window, two slow ones and the last
    rates = [w["gradients"] / (d["replicas"] * w["scans"]) for w in d["warmup"]]
    assert [w["window"] for w in d["warmup"]] == ["first", "slow", "slow", "last"] and max(rates) < 12, (d["warmup"], rates)
    _assert_matches_normal(posterior, target)


@pytest.mark.medium
@pytest.mark.parametrize("step", ["nuts", "hmc", "random_walk"])
def test_ladder_on_a_normal_target(step):
    target = _normal_target(d=10)
    posterior = mcmc(target, jax.random.key(0), step=step, rungs="auto", starts="pathfinder", processes=1)
    assert posterior.diagnostics["converged"], posterior.diagnostics["status"]
    _assert_matches_normal(posterior, target)
    result = evidence(target, posterior, jax.random.key(1))
    assert abs(result.log_value - target.log_evidence) < max(4 * result.standard_error, 0.1), (result, target.log_evidence)


@pytest.mark.medium
@pytest.mark.parametrize("rungs", ["auto", "decide"])   # always a ladder, and the default: one only where the search finds peaks
def test_finds_two_separated_peaks_and_weighs_them(rungs):
    target, handed = TwoPeaks(), []
    posterior = mcmc(target, jax.random.key(0), rungs=rungs, processes=1, first_answer=handed.append)
    d = posterior.diagnostics
    assert d["converged"] and d["peaks_found"] == 2 and d["rungs"] > 1, d["status"]
    sides = lambda p: {bool(s) for s in np.unique(p.particles[:, 0] > 0)}
    assert len(handed) == 1 and sides(posterior) == {False, True} and len(sides(handed[0])) == (1 if rungs == "decide" else 2)   # the default's first answer is in one peak
    # One process, so one climb before the chains: it finds one peak. The first answer (the default's chains without a ladder,
    # in that peak; or a ladder to the prior, which knew of one peak and so counted no arrivals) is superseded once the later
    # climbs find the other: the chains are run again with a ladder across both, fitted to them (decision 137).
    first = d["first_answer"]
    assert first["starts"] == 1 and first["converged"] and first["superseded"]
    assert d["ladder_reason"].startswith("climbs made after the chains were run found 2 separate peaks that matter") and d["timings"]["chains run before"] > 0
    assert d["reference"] == "fitted" and len(d["peak_arrivals"]) == 2 and min(d["peak_arrivals"]) >= 20, d["peak_arrivals"]
    upper = np.mean(posterior.particles[:, 0] > 0)
    # the weight's Monte Carlo error: sd of the indicator (0.46) over the square root of the effective sample size
    assert abs(upper - 0.7) < 5 * 0.46 / np.sqrt(d["min_ess"]), (upper, d["min_ess"])
    exact = float(ss.norm.logpdf(3.0, 0.0, np.sqrt(25.0 + 0.09)))
    result = evidence(target, posterior, jax.random.key(1))
    assert abs(result.log_value - exact) < max(4 * result.standard_error, 0.05), (result, exact)


@pytest.mark.medium
@pytest.mark.parametrize("reference", ["auto", "prior"])
def test_a_ladder_between_peaks_of_unequal_width_weighs_them(reference):
    """Two peaks in five unknowns, a wide one with 0.3 of the probability and a narrow one with 0.7. From the prior, 1 state
    in 170 that arrives at the posterior lands in the narrow peak, and before arrivals were counted (decision 136) this run
    passed every test after 1,012 draws a chain with the narrow peak at 0.86, not one state having arrived in it. With the
    prior asked for, it now has either not converged in its time or has the weights within the benchmark's limit, and goes
    on past the point where it used to stop. By default the ladder is fitted to the two peaks (decision 137): it converges,
    with the weights right, on a few thousand draws."""
    from benchmarks.samplers.targets import build

    target = build("two_peaks_d5")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotConvergedWarning)
        posterior = mcmc(target, jax.random.split(jax.random.key(0))[0], precision=0.025, smallest_peak=1 / 8800, miss_probability=0.01, reference=reference,
                         max_seconds=120.0 if reference == "prior" else 600.0)
    d = posterior.diagnostics
    assert d["rungs"] > 1 and d["peaks_that_matter"] == 2 and len(d["peak_arrivals"]) == 2, d["status"]
    narrow = float(np.mean(target.peak_of(posterior.particles) == 1))
    if reference == "prior":
        assert d["reference"] == "prior" and (not d["converged"] or abs(narrow - 0.7) < 0.05), (narrow, d["peak_arrivals"], d["status"])
        assert d["draws_per_chain"] > 1012, d["status"]
    else:
        assert d["reference"] == "fitted" and d["converged"] and min(d["peak_arrivals"]) >= 20, (d["peak_arrivals"], d["status"])
        # the weight's Monte Carlo error: sd of the indicator (0.46) over the square root of the effective sample size
        assert abs(narrow - 0.7) < 5 * 0.46 / np.sqrt(d["min_ess"]), (narrow, d["min_ess"])
        assert d["draws_per_chain"] < 20000, d["status"]


class _FlatTwoPeaks(TwoPeaks):
    """TwoPeaks with a flat prior: improper, so a ladder ends at a reference fitted to the peaks found. The weights stay 0.3 and 0.7."""

    proper = False

    def log_prior(self, z):
        return jnp.zeros(())


@pytest.mark.medium
def test_a_peak_found_after_the_first_answer_gets_a_ladder_fitted_to_both():
    posterior = mcmc(_FlatTwoPeaks(), jax.random.key(0), processes=1)
    d = posterior.diagnostics
    assert d["converged"] and d["reference"] == "fitted" and d["rungs"] > 1 and d["first_answer"]["superseded"] and d["peaks_that_matter"] == 2, d["status"]
    upper = np.mean(posterior.particles[:, 0] > 0)
    assert abs(upper - 0.7) < 5 * 0.46 / np.sqrt(d["min_ess"]), (upper, d["min_ess"])


@pytest.mark.medium
def test_several_processes_find_both_peaks_before_the_chains_and_the_ladder_is_there_from_the_start():
    posterior = mcmc(TwoPeaks(), jax.random.key(0), processes=4)
    d = posterior.diagnostics
    assert d["converged"] and d["first_answer"]["starts"] == 4 and not d["first_answer"]["superseded"], d["status"]
    assert d["ladder_reason"] == "the search found 2 separate peaks that matter" and d["starts_used"] == 69
    upper = np.mean(posterior.particles[:, 0] > 0)
    assert abs(upper - 0.7) < 5 * 0.46 / np.sqrt(d["min_ess"]), (upper, d["min_ess"])


@pytest.mark.medium
def test_chains_without_a_ladder_are_not_converged_once_later_climbs_find_a_second_peak():
    """With the ladder ruled out by the caller, chains started at the one peak the first climb found pass their tests there;
    the later climbs find the other peak, and the run must then say it is not converged."""
    with pytest.warns(NotConvergedWarning, match="climbs made after the chains were run found 2 separate peaks that matter"):
        posterior = mcmc(TwoPeaks(), jax.random.key(0), rungs=1, processes=1)
    d = posterior.diagnostics
    assert not d["converged"] and d["first_answer"]["converged"] and d["stopped_by"] == "separate peaks seen" and d["rungs"] == 1
    assert "chains without a ladder cannot weigh separate peaks" in d["findings"][-1] and d["status"].startswith("NOT CONVERGED: climbs made after")


@pytest.mark.medium
def test_time_running_out_during_the_later_climbs_leaves_the_converged_answer_and_says_so():
    """Three million climbs are asked for (a peak reached from 1 in a million starting draws) and a minute allowed: the chains
    converge in the first seconds, the climbs take the rest of the minute, and the result is the converged draws with a
    weaker statement about peaks."""
    target = _normal_target(d=10)
    posterior = mcmc(target, jax.random.key(0), processes=1, smallest_peak=1e-6, miss_probability=0.05, max_seconds=60.0)
    d = posterior.diagnostics
    made = d["starts_used"]
    assert d["converged"] and d["stopped_by"] == "converged" and d["first_answer"]["converged"] and 1 < made < climbs_needed(0.05, 1e-6), d["status"]
    assert d["status"].endswith(f"the peak search stopped at the time limit with {made:,} of the 2,995,731 climbs asked for made")
    assert "time limit reached" in d["search"]["stopped"] and f"searched {made:,} starts" in d["peak_search"]
    assert 55 < d["seconds"] < 75
    _assert_matches_normal(posterior, target)


@pytest.mark.medium
def test_chains_in_separate_peaks_switch_the_ladder_on_during_warm_up():
    """Without the peak search (starts from prior draws), chains settle on both sides; warm-up must see that and change to a
    ladder, which then gets the weights right."""
    target = TwoPeaks()
    posterior = mcmc(target, jax.random.key(0), rungs="decide", starts="prior", processes=1)
    d = posterior.diagnostics
    assert d["escalated"] and "separate peaks" in d["ladder_reason"] and d["rungs"] > 1 and d["converged"], (d["ladder_reason"], d["status"])
    upper = np.mean(posterior.particles[:, 0] > 0)
    assert abs(upper - 0.7) < 5 * 0.46 / np.sqrt(d["min_ess"]), (upper, d["min_ess"])


@pytest.mark.medium
def test_chains_without_a_ladder_seen_in_separate_peaks_never_count_as_converged():
    """Plain chains (no ladder possible) that warm-up saw in separate peaks must be reported as not converged, even if they
    later all fall into one peak and agree."""
    target = TwoPeaks()
    with pytest.warns(NotConvergedWarning, match="separate peaks"):
        posterior = mcmc(target, jax.random.key(0), **PLAIN_CHAINS, replicas=4, processes=1, max_seconds=300.0)
    d = posterior.diagnostics
    assert not d["converged"] and any(w.get("peaks", 0) >= 2 for w in d["warmup"]), d["status"]


class _Truncated:
    """One unknown: prior N(0, 1); likelihood N(1, 0.5^2) for x > 0, and no likelihood at all (minus infinity) for x <= 0, as
    where a model has no solution. The posterior is a truncated normal, and the evidence has a closed form."""

    size, proper, gradient_ready = 1, True, True

    def log_prior(self, z):
        return jnp.sum(jax.scipy.stats.norm.logpdf(z))

    def log_likelihood(self, z):
        return jnp.where(z[0] > 0, jax.scipy.stats.norm.logpdf(z[0], 1.0, 0.5), -jnp.inf)

    def draw_prior(self, key):
        return jax.random.normal(key, (1,))

    @staticmethod
    def exact():
        # prior x likelihood = N(0; 1, 1.25) x N(x; 0.8, 0.2) on x > 0
        mean, var = 0.8, 0.2
        log_evidence = ss.norm.logpdf(0.0, 1.0, np.sqrt(1.25)) + ss.norm.logsf(0.0, mean, np.sqrt(var))
        truncated = ss.truncnorm((0 - mean) / np.sqrt(var), np.inf, mean, np.sqrt(var))
        return log_evidence, truncated.mean(), truncated.std()


class _Walled:
    """Two unknowns: prior N(0, I); likelihood N(centre, 0.75^2 I) on one side of a curved wall, the circle of radius `radius`
    about the origin, and no likelihood at all beyond it, as where a model has no solution. Without the wall the posterior
    is N(0.64 centre, 0.6^2 I); with it, that normal cut off at the circle, whose moments are integrals in polar
    coordinates, where the wall is a line of the grid."""

    size, proper, gradient_ready = 2, True, True

    def __init__(self, centre: float, radius: float, inside: bool):
        self.centre, self.radius, self.inside = centre, radius, inside

    def log_prior(self, z):
        return jnp.sum(jax.scipy.stats.norm.logpdf(z))

    def allowed(self, z):
        return (z[0] ** 2 + z[1] ** 2 < self.radius ** 2) == self.inside

    def log_likelihood(self, z):
        return jnp.where(self.allowed(z), jnp.sum(jax.scipy.stats.norm.logpdf(z, jnp.array([self.centre, 0.0]), 0.75)), -jnp.inf)

    def draw_prior(self, key):
        return jax.random.normal(key, (2,))

    def exact(self) -> dict:
        """The mean and standard deviation of x, y, x^2 and y^2 under the posterior, and the share of the uncut normal that
        the wall cuts off."""
        from scipy.integrate import simpson

        r = np.linspace(0.0, self.radius, 4001) if self.inside else np.linspace(self.radius, self.radius + 12.0, 12001)
        angle = np.linspace(0.0, 2 * np.pi, 1440, endpoint=False)
        x, y = r[:, None] * np.cos(angle), r[:, None] * np.sin(angle)
        density = np.exp(-0.5 * ((x - 0.64 * self.centre) ** 2 + y ** 2) / 0.36) / (2 * np.pi * 0.36) * r[:, None]
        integral = lambda f: simpson((f * density).sum(axis=1) * (2 * np.pi / len(angle)), x=r)
        kept = integral(1.0)
        out = {"cut off": 1.0 - kept}
        for name, f in (("x", x), ("y", y), ("x^2", x ** 2), ("y^2", y ** 2)):
            mean = integral(f) / kept
            out[name] = (mean, np.sqrt(integral(f ** 2) / kept - mean ** 2))
        return out


@pytest.mark.medium
@pytest.mark.parametrize("name, centre, radius, inside", [("a tail cut off by a wall that curves around the posterior", 1.5, 1.5, True),
                                                           ("a wall that bulges into the posterior", 2.5, 1.0, False),
                                                           ("a posterior piled against the wall, its highest point on it", 3.0, 1.5, True)])
def test_draws_are_not_biased_where_trajectories_keep_meeting_a_curved_wall(name, centre, radius, inside):
    """Trajectories that reach a point with no density are rejected, which costs work and should leave the draws right
    (decision 113). Checked before on a straight wall in one dimension; here on a curved one in two, since the edge of the
    region where a model has a solution is curved, and three ways: the wall cuts a tail off the posterior (26% of the
    uncut normal); it bulges into the posterior (11%); the posterior is piled against it, with the highest density on the
    wall itself (81% cut off). The default sampler, run to a Monte Carlo error of 1% of a standard deviation. Asserted:
    it converges; many trajectories do meet the wall; no draw is beyond it; and the means of x, y, x^2 and y^2 (so the
    spreads too) are within 5 standard errors of the exact values, each standard error from that quantity's own effective
    sample size. A bias of a twentieth of a standard deviation would fail."""
    from mutatis.infer.convergence import effective_sample_size

    target = _Walled(centre, radius, inside)
    exact = target.exact()
    posterior = mcmc(target, jax.random.key(0), replicas=4, processes=1, precision=0.01, max_seconds=900.0)
    d = posterior.diagnostics
    chains = np.asarray(d["chains"])                                          # (chains, draws, 2)
    trajectories = chains.shape[0] * d["draws_per_chain"]
    print(f"\n   {name}: the wall cuts off {exact['cut off']:.1%} of the uncut normal; {d['draws_per_chain']:,} draws a chain; "
          f"{d['divergences_outside']:,} of {trajectories:,} trajectories met the wall ({d['divergences_outside'] / trajectories:.1%}); {d['status'][:60]}")
    assert d["converged"], d["status"]
    assert d["divergences_outside"] > 0.02 * trajectories
    assert np.all(np.asarray(jax.vmap(target.allowed)(jnp.asarray(posterior.particles))))
    for label, f in (("x", chains[..., 0]), ("y", chains[..., 1]), ("x^2", chains[..., 0] ** 2), ("y^2", chains[..., 1] ** 2)):
        mean, sd = exact[label]
        standard_error = sd / np.sqrt(effective_sample_size(f[..., None])[0])
        print(f"      {label}: {f.mean():.4f} against the exact {mean:.4f} ({(f.mean() - mean) / standard_error:+.1f} standard errors of {standard_error:.4f}; "
              f"spread {f.std():.4f} against {sd:.4f})")
        assert abs(f.mean() - mean) < 5 * standard_error, (name, label, f.mean(), mean, standard_error)


@pytest.mark.medium
def test_ladder_where_the_likelihood_is_zero_in_places():
    target = _Truncated()
    log_evidence, mean, sd = target.exact()
    posterior = mcmc(target, jax.random.key(0), rungs="auto", processes=1)
    assert np.all(posterior.particles > 0)
    assert abs(posterior.mean()[0] - mean) < 5 * sd / np.sqrt(posterior.diagnostics["min_ess"])
    result = evidence(target, posterior, jax.random.key(1))
    assert abs(result.log_value - log_evidence) < max(4 * result.standard_error, 0.05), (result, log_evidence)


class _FlatMean(NormalMean):
    """NormalMean with a flat prior: improper, so the ladder must end at a fitted reference. Posterior N(mean of y, 1/n)."""

    proper = False

    def log_prior(self, z):
        return jnp.zeros(())

    def draw_prior(self, key):
        raise AssertionError("an improper prior cannot be drawn from")


@pytest.mark.medium
def test_ladder_with_an_improper_prior_uses_a_fitted_reference():
    rng = np.random.default_rng(0)
    target = _FlatMean(rng.normal(size=4) + rng.normal(size=(50, 4)))
    with pytest.raises(SettingError, match="improper"):
        mcmc(target, jax.random.key(0), starts="prior")
    posterior = mcmc(target, jax.random.key(0), rungs="auto", processes=1)
    assert posterior.diagnostics["reference"] == "fitted"
    ess = posterior.diagnostics["min_ess"]
    z = (posterior.mean() - np.asarray(target.y).mean(axis=0)) * np.sqrt(target.n)
    assert np.all(np.abs(z) < 5 / np.sqrt(ess)), z


@pytest.mark.medium
def test_worker_processes_give_the_same_posterior():
    """Replicas split over 2 worker processes (each running the chunk program exported from here) must sample the same
    posterior, with and without a ladder."""
    target = _normal_target(d=5)
    for rungs in (1, "auto"):
        posterior = mcmc(target, jax.random.key(0), rungs=rungs, starts="pathfinder", replicas=4, processes=2)
        d = posterior.diagnostics
        assert d["processes"] == 2 and d["replicas"] == 4 and d["converged"], d["status"]
        _assert_matches_normal(posterior, target)


@pytest.mark.medium
def test_a_pool_that_shrinks_for_lack_of_memory_gives_the_same_posterior(monkeypatch):
    """When memory affords one process only (forced here), the pool shrinks to one as it loads the first program, here the
    sampling chunk (starts from the prior: no search), which changes each process's share of the replicas; the chunk is then
    compiled again for the new share."""
    from mutatis.numerics import parallel

    monkeypatch.setattr(parallel, "workers_affordable", lambda *args: 1)
    target = _normal_target(d=5)
    with pytest.warns(RuntimeWarning, match="going on with 1 of 2 worker processes"):
        posterior = mcmc(target, jax.random.key(0), rungs=1, starts="prior", replicas=4, processes=2)
    d = posterior.diagnostics
    assert d["processes"] == 1 and len(d["process_notes"]) == 1 and d["replicas"] == 4 and d["converged"], d["status"]
    assert d["process_notes"][0].startswith("the program 'chunk'")
    _assert_matches_normal(posterior, target)


@pytest.mark.medium
def test_sampled_shocks_agree_with_the_kalman_route():
    """Every shock sampled as an unknown (203 unknowns) against the same model with the shocks averaged out: by plain chains,
    and by the automatic choice, which is the general sampler at its defaults (decision 106)."""
    _, system, params, solve, data = setup("hidden_level", n_periods=200)
    kalman = build_problem(system, solve, data, route="kalman", start="model")
    sampled = build_problem(system, solve, data, route="sample", start="model")
    reference = mcmc(kalman, jax.random.key(1), **PLAIN_CHAINS, replicas=4, processes=1)
    ref = jax.vmap(kalman.parameters)(reference.resample(jax.random.key(3), 4000))
    assert choose_method(sampled) == "mcmc"
    for label, run in (("plain chains", lambda: mcmc(sampled, jax.random.key(2), **PLAIN_CHAINS, replicas=4, processes=1)),
                       ("the automatic choice", lambda: estimate(sampled, jax.random.key(4), processes=1))):
        with warnings.catch_warnings():
            warnings.simplefilter("error", NotConvergedWarning)
            posterior = run()
        assert posterior.diagnostics["max_rhat"] < 1.01, label
        got = jax.vmap(sampled.parameters)(posterior.particles)
        for name in ref:
            a, b = np.asarray(ref[name]), np.asarray(got[name])
            # Both are Monte Carlo estimates; allow 5 standard errors of the difference, with effective sizes taken conservatively.
            standard_error = np.sqrt(a.var() / 500 + b.var() / 500)
            assert abs(a.mean() - b.mean()) < 5 * standard_error, f"{label}, {name}: {a.mean():.3f} against {b.mean():.3f}"


def test_the_peak_method_is_the_search_alone_with_the_normal_approximation():
    """On a normal target the peak is the posterior mean and the normal approximation is the posterior itself; on two peaks the
    draws are shared between them as the approximation at each says."""
    from mutatis.infer.mcmc import peak

    target = NormalMean(np.array([1.0, -2.0]) + np.random.default_rng(0).normal(size=(30, 2)))
    posterior = peak(target, jax.random.key(0), n_draws=4000)
    d = posterior.diagnostics
    assert posterior.method == "peak (normal approximation)" and d["peaks_found"] == 1 and "converged" not in d
    np.testing.assert_allclose(d["peak"], target.post_mean, atol=1e-8)
    sd = np.sqrt(target.post_var)                                # the draws are independent: 5 standard errors of 4,000
    assert np.all(np.abs(posterior.particles.mean(axis=0) - target.post_mean) < 5 * sd / np.sqrt(4000))
    assert np.all(np.abs(posterior.particles.std(axis=0) - sd) < 5 * sd / np.sqrt(2 * 4000))

    two = peak(TwoPeaks(), jax.random.key(1), n_draws=4000)
    assert two.diagnostics["peaks_found"] == 2 and abs(float(np.mean(two.particles > 0)) - 0.7) < 0.05
    # the higher peak: the likelihood's at 3 (width 0.3), pulled towards zero by the N(0, 5^2) prior
    np.testing.assert_allclose(two.diagnostics["peak"], [3.0 / (1.0 + 0.3**2 / 5.0**2)], atol=1e-6)
