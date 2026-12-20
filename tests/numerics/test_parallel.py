"""Programs compiled here and run in worker processes, or in this process: the same results either way, a deadline that stops
them, errors reported, linear algebra working in a fresh worker, and a pool that shrinks when memory cannot hold a program in
every worker, refuses a program that could not run even once, and unloads and reloads programs."""

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mutatis.numerics import parallel
from mutatis.numerics.parallel import (Local, NotEnoughMemory, ParallelError, Workers, by_core, compile_program, make_room_for_programs,
                                      memory_mappings, usable_cores, usable_cpus, workers_affordable, working_memory)


def _step(x, total, k):
    """state (x, total) -> (x + k, total + x), and one extra output x * 2."""
    return x + k, total + jnp.sum(x), x * 2.0


def _program():
    # Programs sent to worker processes are compiled afresh, as compile_program requires (and the samplers do): the tests' own
    # compilation cache (tests/conftest.py) would otherwise hand back a cached program that a worker cannot run.
    return compile_program(_step, np.zeros(3), np.float64(0), np.float64(0), use_cache=False)


def test_cpus_on_different_cores_come_first_and_cores_are_counted(monkeypatch):
    """Two CPUs that are threads of one core do about one core's work between them (decision 122). However the machine numbers
    its CPUs, the first k usable ones are on k different cores, and the cores are counted once each; where the operating
    system does not say which CPUs share a core, each counts as a core."""
    apart = lambda cpu: f"{cpu % 4},{cpu % 4 + 4}"            # CPUs 0 and 4 share a core, 1 and 5, ... (this numbering is common)
    adjacent = lambda cpu: f"{cpu // 2 * 2}-{cpu // 2 * 2 + 1}"  # CPUs 0 and 1 share a core, 2 and 3, ...
    unknown = lambda cpu: None
    assert by_core([0, 1, 2, 3, 4, 5, 6, 7], apart) == [[0, 4], [1, 5], [2, 6], [3, 7]]
    for allowed, core_of, ordered, cores in (([0, 1, 2, 3, 4, 5, 6, 7], apart, [0, 1, 2, 3, 4, 5, 6, 7], 4),
                                             ([0, 1, 2, 3, 4, 5, 6, 7], adjacent, [0, 2, 4, 6, 1, 3, 5, 7], 4),
                                             ([0, 1, 2, 3, 4, 5, 6, 7], unknown, [0, 1, 2, 3, 4, 5, 6, 7], 8),
                                             ([0, 1, 4], apart, [0, 1, 4], 2),              # allowed only some: two cores, one with both threads
                                             ([4, 5, 6, 7], apart, [4, 5, 6, 7], 4),
                                             ([2, 3], adjacent, [2, 3], 1)):
        monkeypatch.setattr(parallel, "_allowed_cpus", lambda allowed=allowed: allowed)
        assert (usable_cpus(core_of), usable_cores(core_of)) == (ordered, cores), (allowed, core_of(0))
    monkeypatch.undo()
    here = usable_cpus()
    assert sorted(here) == parallel._allowed_cpus() and 1 <= usable_cores() <= len(here)
    assert len(by_core(here[:usable_cores()])) == usable_cores()      # on this machine: the first ones are on different cores


def test_workers_and_this_process_run_a_compiled_program_alike():
    states = [[np.arange(3.0), np.float64(0)], [np.ones(3), np.float64(1)]]
    steps = [[[np.float64(k)] for k in range(4)], [[np.float64(-k)] for k in range(4)]]
    with Workers(usable_cpus()[:2]) as workers:
        workers.load("step", _program())
        remote = workers.iterate("step", states, steps, deadline=float("inf"))
    local = Local()
    local.load("step", _program())
    for (state, outputs), start, todo in zip(remote, states, steps):
        [(here_state, here_outputs)] = local.iterate("step", [start], [todo], deadline=float("inf"))
        x, total = jnp.asarray(start[0]), jnp.asarray(start[1])
        for (k,) in todo:
            x, total, extra = _step(x, total, k)
        np.testing.assert_array_equal(state[0], x)
        np.testing.assert_array_equal(state[1], total)
        np.testing.assert_array_equal(here_state[0], x)
        assert len(outputs) == len(here_outputs) == 4
        np.testing.assert_array_equal(outputs[-1][0], extra)
        np.testing.assert_array_equal(here_outputs[-1][0], extra)


def test_a_passed_deadline_stops_after_one_step():
    with Workers(usable_cpus()[:1]) as workers:
        workers.load("step", _program())
        [(state, outputs)] = workers.iterate("step", [[np.zeros(3), np.float64(0)]], [[[np.float64(1)]] * 10], deadline=time.time() - 1)
    assert len(outputs) == 1 and np.allclose(state[0], 1.0)


def test_errors_in_a_worker_are_reported():
    with Workers(usable_cpus()[:1]) as workers:
        workers.load("step", _program())
        with pytest.raises(ParallelError, match="failed"):       # arguments of the wrong shape
            workers.iterate("step", [[np.zeros(4), np.float64(0)]], [[[np.float64(1)]]], deadline=float("inf"))


def test_linear_algebra_runs_in_a_fresh_worker():
    """A compiled program that calls LAPACK (Cholesky, LU solve, eigenvalues) crashed a fresh worker before the worker loaded
    LAPACK itself, which JAX otherwise does only when it compiles such a call."""
    def solve(a, b):
        return jnp.linalg.cholesky(a @ a.T + jnp.eye(3)), jnp.linalg.solve(a + 3 * jnp.eye(3), b), jnp.linalg.eigvals(a)

    a, b = np.arange(9.0).reshape(3, 3) / 10, np.ones(3)
    with Workers(usable_cpus()[:1]) as workers:
        workers.load("solve", compile_program(solve, a, b, use_cache=False))
        [(_, [outputs])] = workers.iterate("solve", [[]], [[[a, b]]], deadline=float("inf"))
    for got, expected in zip(outputs, jax.jit(solve)(a, b)):
        np.testing.assert_array_equal(got, np.asarray(expected))


def test_programs_for_workers_are_compiled_afresh_even_when_the_compilation_cache_has_them(tmp_path):
    """A program loaded from JAX's persistent compilation cache, then sent to a worker, failed there ("Function ... not
    found"). Programs for workers are compiled with the cache bypassed, so this must run although the cache holds it."""
    from jax.experimental.compilation_cache import compilation_cache

    before = (jax.config.jax_compilation_cache_dir, jax.config.jax_persistent_cache_min_compile_time_secs)
    def program(x):
        return (jnp.cumsum(jnp.outer(x, x) * 2.0, axis=0),)   # programs return a tuple of arrays

    x = np.arange(4.0)
    try:
        jax.config.update("jax_compilation_cache_dir", str(tmp_path))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        compilation_cache.reset_cache()
        compile_program(program, x)                       # fills the cache
        assert any(tmp_path.iterdir())
        jax.clear_caches()
        compiled = compile_program(program, x, use_cache=False)
        assert jax.config.jax_enable_compilation_cache     # left on
        with Workers(usable_cpus()[:1]) as workers:
            workers.load("p", compiled)
            [(_, [[out]])] = workers.iterate("p", [[]], [[[x]]], deadline=float("inf"))
        np.testing.assert_array_equal(out, np.asarray(program(x)[0]))
    finally:
        jax.config.update("jax_compilation_cache_dir", before[0])
        jax.config.update("jax_persistent_cache_min_compile_time_secs", before[1])
        compilation_cache.reset_cache()


def test_compiled_programs_are_released_only_when_the_process_is_crowded_with_them(monkeypatch):
    """Every compiled program leaves memory mappings in the process, the system allows a process only so many, and running out
    stops the process (seen 2026-12-20, six hours into the slow tests run in one process). Forty small programs leave
    mappings; a process that is not crowded keeps them; one that is releases them, the count falls, and the programs give
    the same answers when asked again."""
    if memory_mappings() is None:
        pytest.skip("this system does not say how many memory mappings a process holds")
    before, allowed = memory_mappings()
    assert 0 < before < allowed
    x = np.arange(4.0)
    programs = [jax.jit(lambda x, k=k: jnp.cumsum(jnp.outer(x, x) * k, axis=0)) for k in range(1, 41)]
    answers = [np.asarray(program(x)) for program in programs]
    held = memory_mappings()[0]
    assert held > before
    monkeypatch.setattr(parallel, "CROWDED", 1.0)     # never crowded
    assert not make_room_for_programs() and memory_mappings()[0] == held and all(program._cache_size() == 1 for program in programs)
    monkeypatch.setattr(parallel, "CROWDED", 0.0)     # always crowded
    assert make_room_for_programs() and memory_mappings()[0] < held and all(program._cache_size() == 0 for program in programs)
    for program, answer in zip(programs, answers):
        np.testing.assert_array_equal(np.asarray(program(x)), answer)


def test_how_many_workers_memory_affords():
    GB = 2**30
    # One worker has loaded the program. A copy holds 2 GB once loaded and 1 GB more while loading (one loads at a time), and
    # needs 1 GB to run, in the first as in the others; 6 GB must stay free.
    assert workers_affordable(8, 2 * GB, 1 * GB, 1 * GB, 17 * GB, 6 * GB, range(1, 9)) == 4    # 9 GB to spare: three more
    assert workers_affordable(8, 2 * GB, 1 * GB, 1 * GB, 16 * GB, 6 * GB, range(1, 9)) == 3
    assert workers_affordable(8, 2 * GB, 1 * GB, 1 * GB, 16 * GB, 6 * GB, [1, 2, 4, 8]) == 2   # only counts the caller can use
    assert workers_affordable(8, 2 * GB, 1 * GB, 1 * GB, 8 * GB, 6 * GB, [1, 2, 4, 8]) == 1    # room only for the first to run it
    assert workers_affordable(8, 2 * GB, 0, 0, 14 * GB, 6 * GB, range(1, 9)) == 5              # loading alone, no peak: four more
    assert workers_affordable(8, 2 * GB, 6 * GB, 0, 14 * GB, 6 * GB, range(1, 9)) == 2         # a high loading peak leaves room for one
    assert workers_affordable(8, 0, 0, 2 * GB, 16 * GB, 6 * GB, range(1, 9)) == 5              # running alone: 8 GB for four more
    assert workers_affordable(8, 2 * GB, 1 * GB, 1 * GB, 100 * GB, 6 * GB, [1, 2, 4, 8]) == 8  # never more than there are
    assert workers_affordable(8, 0, 0, 0, 0, 6 * GB, [1, 2, 4, 8]) == 8                        # costs nothing measurable
    assert workers_affordable(3, 2 * GB, 1 * GB, 1 * GB, 0, 0, [2, 3]) == 1                    # at least one, though 1 is not listed


def _lookup():
    """A program that holds a 40 MB table as a constant, so that loading it costs a measurable amount."""
    table = np.arange(5_000_000.0)
    return compile_program(lambda i: (jnp.take(jnp.asarray(table), i),), np.zeros(3, dtype=np.int64), use_cache=False)


@pytest.mark.skipif(len(usable_cpus()) < 2, reason="needs two CPUs")
def test_the_pool_shrinks_when_memory_cannot_hold_a_program_in_every_worker():
    states, steps = [[np.arange(3.0), np.float64(0)]], [[[np.float64(k)] for k in range(3)]]
    lookup = _lookup()
    with Workers(usable_cpus()[:2], reserve=0, available=lambda: 2**50) as roomy:
        roomy.load("step", _program())
        roomy.load("lookup", lookup)
        assert len(roomy) == 2 and roomy.notes == []
        assert roomy.costs["lookup"]["load"] >= 5_000_000 * 8  # the worker measured what the loaded copy holds: the table at least
        assert roomy.costs["lookup"]["peak"] >= 0
        assert roomy.costs["lookup"]["working"] == working_memory(lookup)
        [(_, [[out]]), _] = roomy.iterate("lookup", [[], []], [[[np.array([0, 7, 4_999_999])]], []], deadline=float("inf"))
        np.testing.assert_array_equal(out, [0.0, 7.0, 4_999_999.0])
    # Exactly the memory the first worker needs to run it: none for a second.
    with Workers(usable_cpus()[:2], reserve=0, available=lambda: working_memory(lookup)) as tight:
        with pytest.warns(RuntimeWarning, match="going on with 1 of 2 worker processes"):
            tight.load("lookup", lookup)
        assert len(tight) == 1 and len(tight.cpus) == 1 and len(tight.notes) == 1
        [(_, [[out]])] = tight.iterate("lookup", [[]], [[[np.array([3, 1, 2])]]], deadline=float("inf"))   # the one left runs it
        tight.load("lookup", lookup)                         # loaded already: nothing more happens
        assert len(tight.notes) == 1
    np.testing.assert_array_equal(out, [3.0, 1.0, 2.0])


def test_a_program_that_could_not_run_even_once_is_refused():
    def program(x):
        return (jnp.cumsum(jnp.outer(x, x), axis=0)[-1],)   # needs 2,000 x 2,000 matrices while running: 61 MB

    compiled = compile_program(program, np.ones(2000), use_cache=False)
    assert working_memory(compiled) >= 2000 * 2000 * 8
    for executor in (Local(reserve=0, available=lambda: 2**20), Workers(usable_cpus()[:1], reserve=0, available=lambda: 2**20)):
        with pytest.raises(NotEnoughMemory, match="needs 0.1 GB of working memory to run"):
            executor.load("big", compiled)
        executor.close()
    local = Local(reserve=2**20, available=lambda: 2**30)    # room for it beyond the reserve: loaded
    local.load("big", compiled)
    assert local.loaded("big")


@pytest.mark.skipif(len(usable_cpus()) < 2, reason="needs two CPUs")
def test_an_unloaded_program_is_reloaded_without_compiling_and_runs_alike():
    lookup = _lookup()
    with Workers(usable_cpus()[:2], reserve=0, available=lambda: 2**50) as workers:
        workers.load("lookup", lookup)
        before = workers.iterate("lookup", [[], []], [[[np.array([1, 2, 3])]], [[np.array([4, 5, 6])]]], deadline=float("inf"))
        workers.unload("lookup")
        assert workers.loaded("lookup")                      # still known: reloading needs no compiling
        with pytest.raises(ParallelError, match="not loaded"):
            workers.iterate("lookup", [[], []], [[[np.array([1, 2, 3])]], []], deadline=float("inf"))
        workers.reload("lookup")
        after = workers.iterate("lookup", [[], []], [[[np.array([1, 2, 3])]], [[np.array([4, 5, 6])]]], deadline=float("inf"))
        workers.unload("never loaded")                       # nothing to do
    for (_, [[a]]), (_, [[b]]) in zip(before, after):
        np.testing.assert_array_equal(a, b)
