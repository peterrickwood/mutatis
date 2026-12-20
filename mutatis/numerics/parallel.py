"""Independent work on several CPUs at once: one process per CPU, each pinned to that CPU, running programs compiled once in
this process and sent to it ready to run, so a worker process neither compiles anything nor needs the Python code that made
the program.

Why separate processes (measured 2026-11-27; decision 42): in one process, independent chains do not spread over the cores
(time per chain-step stayed flat from 1 to 64 chains), and splitting them across several XLA host devices in one process was
slower than one device for a Kalman-filter likelihood, whose many small linear-algebra calls contend between threads (4 chains
on 4 devices: 1.0 s, against 0.17 s for one chain alone). The same program in separate processes pinned to their own CPUs ran
at full speed: 0.17 s alone, 0.17 to 0.33 s with 4 at once, 0.23 to 0.42 s with 8 at once (8 CPUs, 4 physical cores).

Why cores are counted, not CPUs (decision 122): many machines list two CPUs for each core (its two threads), and two
processes on one core each run at about half speed (a likelihood value 0.275 s in a worker whose core's other thread was
busy, against 0.148 s alone). `usable_cpus` puts CPUs on different cores first, and `usable_cores` says how many cores
there are.

Why compile here and send the compiled program: compiling the sampler's program for a forward-looking model took 12 s here,
17 s in a process pinned to one CPU, and 29 s in each of 6 pinned processes compiling at once. Loading the compiled program
(`jax.experimental.serialize_executable`) took 0.5 to 0.8 s, and it ran bit for bit like the original.

Why the pool can shrink (measured 2026-11-29, JAX 0.12.1, CPU): a loaded program takes 30 to 40 times its serialized size
in every process that holds it, all of it data structures, not machine code. For the housing model of stage 4, its gradient
is 6.9 MB serialized and 261 MB loaded; its Hessian 18 MB and 528 MB (1.0 GB at the peak while loading). Loading takes 1 to 4
s, against 20 to 43 s to compile, so the program is not compiled again. The general sampler's peak-search program for that
model (89 MB serialized) took more than 4 GB in each of 2 processes before they were stopped, and with 8 processes it ran
this 32 GB machine out of memory. Running a program needs more again: XLA's own figure for its working memory (temporary
buffers), known when it is compiled, was 910 MB for that Hessian, and one run in a fresh process took 970 MB; for the peak
search, 7.3 GB (the Hessian, for 8 climbs at once). So `Workers.load` sends a program to one process first, which reports what
loading it cost, and goes on with only as many processes as the free memory then allows for loading and running it; the others
stop. The others then load it one at a time, so that only one is at its loading peak (for the peak search's program: 2.9 GB
while loading, 0.8 GB once loaded). A program that could not run even once in the free memory is refused before it is sent. A program can be unloaded when
it is not needed for a while, and reloaded without compiling it again; freed memory then goes back to the machine only when
the C library is asked to return it (measured: the Hessian program, after one run, 2,160 MB; dropped, 1,668 MB; returned,
405 MB).

`Local` runs the same programs in this process, with the same interface, for when there is one CPU: one code path either way.

A program returns a tuple of arrays and is run as a loop on the host: for each step, outputs = program(*state, *step_inputs);
the first outputs become the new state, the rest are kept. The deadline is checked between steps.
"""

import ctypes
import gc
import logging
import os
import pickle
import subprocess
import sys
import time
import traceback
import warnings

import numpy as np

RESERVE_SHARE = 0.2   # of the machine's memory, kept free: for compiling in this process and for everything else (a rule of thumb)


def _allowed_cpus() -> list[int]:
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


def _core_of(cpu: int) -> str | None:
    """What identifies the core that CPU `cpu` is a thread of: Linux's list of the CPUs sharing it, the same text for each of
    them. None where the operating system does not say."""
    try:
        with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
            return f.read().strip() or None
    except OSError:
        return None


def by_core(cpus: list[int], core_of=_core_of) -> list[list[int]]:
    """`cpus` grouped by the core each is a thread of, in the order given. A CPU whose core is not known is a core of its own."""
    groups = {}
    for cpu in cpus:
        groups.setdefault(core_of(cpu) or ("alone", cpu), []).append(cpu)
    return list(groups.values())


def usable_cpus(core_of=_core_of) -> list[int]:
    """The CPUs this process may run on, CPUs on different cores first: one from each core, then a second from each, and so
    on. So the first k are on k different cores wherever there are that many."""
    groups = by_core(_allowed_cpus(), core_of)
    return [group[i] for i in range(max(len(g) for g in groups)) for group in groups if i < len(group)]


def usable_cores(core_of=_core_of) -> int:
    """How many different cores the CPUs this process may run on are threads of."""
    return len(by_core(_allowed_cpus(), core_of))


def _meminfo(key: str) -> int | None:
    """A line of Linux's /proc/meminfo, in bytes; None where there is none."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def available_memory() -> int | None:
    """Bytes the machine can still hand out without swapping (Linux's MemAvailable); None where unknown."""
    return _meminfo("MemAvailable")


def default_reserve() -> int:
    """Bytes to keep free: `RESERVE_SHARE` of the machine's memory (0 where unknown)."""
    total = _meminfo("MemTotal")
    return int(RESERVE_SHARE * total) if total else 0


def working_memory(compiled) -> int:
    """Bytes a compiled program needs while it runs, beyond its arguments and outputs: XLA's figure for its temporary buffers
    (0 where XLA gives none)."""
    try:
        return int(getattr(compiled.memory_analysis(), "temp_size_in_bytes", 0) or 0)
    except (AttributeError, NotImplementedError):
        return 0


def workers_affordable(n: int, load: int, peak: int, working: int, available: int, reserve: int, counts) -> int:
    """How many of `n` worker processes to keep, when one of them has loaded a program already (so `available`, the bytes
    free now, is net of that); a loaded copy holds `load` bytes once loading is over and `peak` more while it loads (the
    others load it one at a time, so only one is ever at its peak); running it needs `working` bytes in each; and `reserve`
    bytes must stay free: the largest of `counts` (the numbers of processes the caller can use) that fits; at least one."""
    spare = available - reserve - working - peak   # the first must still run it, and one more may be at its loading peak
    each = load + working
    extra = n - 1 if each <= 0 else int(max(0, spare) // each)
    fits = min(n, 1 + extra)
    return max([c for c in counts if c <= fits], default=1)


def _label(name) -> str:
    return str(name[0] if isinstance(name, tuple) else name)


def _check_room(name, working: int, available: int | None, reserve: int):
    """Refuse a program whose working memory is more than the free memory less the reserve: it could not run even once."""
    if available is not None and working > available - reserve:
        raise NotEnoughMemory(f"the program {_label(name)!r} needs {working / 2**30:.1f} GB of working memory to run, and "
                              f"{available / 2**30:.1f} GB is free, of which {reserve / 2**30:.1f} GB is kept in reserve")


def compile_program(fn, *example_args, use_cache: bool = True):
    """`fn` compiled for arguments shaped like the examples (a `jax.stages.Compiled`). With `use_cache`, JAX's persistent
    compilation cache is used when one is configured, so a program compiled by an earlier run is not compiled again. A program
    to be sent to worker processes must be compiled afresh: one loaded from the cache sends incompletely, and a worker running
    it fails ("Function broadcast_multiply_fusion.8 not found"; seen 2026-11-27 with JAX 0.12.1, CPU)."""
    import jax

    if use_cache:
        return jax.jit(fn).lower(*example_args).compile()
    from jax.experimental.compilation_cache import compilation_cache

    enabled = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    compilation_cache.reset_cache()          # the cache's on/off state is otherwise read once per process
    try:
        return jax.jit(fn).lower(*example_args).compile()
    finally:
        jax.config.update("jax_enable_compilation_cache", enabled)
        compilation_cache.reset_cache()


CROWDED = 0.25   # compiled programs are released once this process holds more than this share of the memory mappings it is allowed


def memory_mappings() -> tuple[int, int] | None:
    """How many memory mappings this process holds, and how many the system allows one process; None where the system does
    not say (anything but Linux)."""
    try:
        with open("/proc/self/maps") as held, open("/proc/sys/vm/max_map_count") as allowed:
            return sum(1 for _ in held), int(allowed.read())
    except (OSError, ValueError):
        return None


def make_room_for_programs() -> bool:
    """Release the programs this process has compiled so far, if it is crowded with them; True if they were released.

    Why: every compiled program leaves memory mappings in the process, Linux allows one process 65,530 of them by default,
    and when they run out the compiler stops the whole process ("LLVM ERROR: Unable to allocate section memory"), which no
    code of ours can catch. Seen 2026-12-20: every slow test in one process ended that way six hours in, with 20 GB of
    memory free. Measured: an estimation of the housing model of stage 4 holds 27,000 mappings while it runs; a model of 101
    separately estimated parts and its scenarios left 17,000; a small model 1,500 to 3,500; a fresh process holds 1,200.

    What is released: the garbage that still holds programs, and JAX's own caches of them (`jax.clear_caches`); the count
    goes back to about that of a fresh process. Whatever is needed again is compiled again, which is why this is done only
    when crowded: an estimation of a small model that took 23 s when the same model had been estimated before in the
    process took 27.5 s after a release, as in a fresh process. `CROWDED` is a quarter of what is allowed, so that the
    largest estimation measured (four tenths of it) still fits after a release was last skipped. Call it before work that
    compiles a model's programs, not during it. One program that needs more than the rest by itself still fails."""
    import jax

    mappings = memory_mappings()
    if mappings is None or mappings[0] <= CROWDED * mappings[1]:
        return False
    gc.collect()
    jax.clear_caches()
    gc.collect()
    left = memory_mappings()
    logging.getLogger(__name__).info("this process held %d of the %d memory mappings it is allowed: the programs compiled so far were released, which leaves %d",
                                     mappings[0], mappings[1], left[0] if left else -1)
    return True


class ParallelError(RuntimeError):
    pass


class NotEnoughMemory(ParallelError):
    pass


def _iterate(run, state: list, steps: list, deadline: float):
    """Steps of one program from one state, stopping early once `time.time()` passes `deadline`: (final state, the extra
    outputs of each step taken)."""
    n, outputs = len(state), []
    for step in steps:
        result = run(*state, *step)
        state, extra = list(result[:n]), result[n:]
        outputs.append([np.asarray(x) for x in extra])
        if time.time() > deadline:
            break
    return [np.asarray(s) for s in state], outputs


class Local:
    """Runs programs in this process, with the interface of `Workers` (one worker). Programs stay loaded: here, unloading one
    would mean compiling it again. A program whose working memory the free memory less the reserve cannot hold is refused."""

    sends_programs = False

    def __init__(self, reserve: int | None = None, available=None):
        self._programs = {}
        self.notes = []
        self.reserve = default_reserve() if reserve is None else reserve
        self._available = available or (lambda: available_memory())

    def __len__(self) -> int:
        return 1

    def load(self, name, compiled):
        if name not in self._programs:
            _check_room(name, working_memory(compiled), self._available(), self.reserve)
            self._programs[name] = compiled

    def loaded(self, name) -> bool:
        return name in self._programs

    def reload(self, name):
        pass

    def unload(self, name):
        pass

    def iterate(self, name, states: list, steps: list, deadline: float) -> list:
        return [_iterate(self._programs[name], states[0], steps[0], deadline)]

    def close(self):
        self._programs = {}


class Workers:
    """One process per CPU given, fewer if memory runs short (`load`). Use as a context manager, or call `close`.

    `counts`: the numbers of processes the caller can use (default: any). `reserve`: bytes of memory to keep free (default
    `RESERVE_SHARE` of the machine's). `available`: a function giving the bytes free now (default: Linux's figure); where it
    gives None, memory is unknown and the pool never shrinks."""

    sends_programs = True   # programs for them must be compiled afresh (see `compile_program`)

    def __init__(self, cpus: list[int], counts=None, reserve: int | None = None, available=None):
        env = dict(os.environ, JAX_PLATFORMS="cpu")
        launch = ("import os, sys; os.sched_setaffinity(0, {%d}); "
                  "from mutatis.numerics.parallel import _serve; _serve()")
        self.cpus = list(cpus)
        self._processes = [subprocess.Popen([sys.executable, "-c", launch % c], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
                           for c in self.cpus]
        self.counts = sorted(set(counts)) if counts else list(range(1, len(self.cpus) + 1))
        self.reserve = default_reserve() if reserve is None else reserve
        self._available = available or (lambda: available_memory())
        self._blobs = {}       # name -> the serialized program, kept so that an unloaded program reloads without compiling
        self._working = {}     # name -> bytes it needs while running (XLA's figure)
        self._resident = set() # names loaded in the processes now
        self.costs = {}        # name -> bytes it costs one process: {"load": once loaded, "peak": more while loading, "working"}
        self.notes = []        # why the pool shrank, if it did

    def __len__(self) -> int:
        return len(self._processes)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _send(self, process, message):
        pickle.dump(message, process.stdin, protocol=pickle.HIGHEST_PROTOCOL)
        process.stdin.flush()

    def _receive(self, process):
        try:
            reply = pickle.load(process.stdout)
        except EOFError:
            raise ParallelError(f"a worker process stopped unexpectedly (exit code {process.poll()})") from None
        if isinstance(reply, tuple) and reply and reply[0] == "error":
            raise ParallelError("a worker process failed:\n" + reply[1])
        return reply

    def load(self, name, compiled):
        """Send a compiled program (from `compile_program`) to the processes, to be run under `name` (see `_distribute`). A
        program known already is only reloaded, if it was unloaded."""
        if name in self._blobs:
            return self.reload(name)
        from jax.experimental.serialize_executable import serialize

        self._working[name] = working_memory(compiled)
        self._blobs[name] = pickle.dumps(serialize(compiled), protocol=pickle.HIGHEST_PROTOCOL)
        self._distribute(name)

    def loaded(self, name) -> bool:
        """True for a program sent before, whether loaded in the processes now or unloaded (then `reload` brings it back)."""
        return name in self._blobs

    def reload(self, name):
        """Load again, without compiling, a program that was unloaded; nothing if it is loaded."""
        if name not in self._resident:
            self._distribute(name)

    def unload(self, name):
        """Drop a program from the processes, handing its memory back to the machine; `reload` brings it back."""
        if name in self._resident:
            for p in self._processes:
                self._send(p, ("unload", name))
            for p in self._processes:
                self._receive(p)
            self._resident.discard(name)

    def _distribute(self, name):
        """Load a program into the processes. A program that could not run even once in the free memory less the reserve is
        refused (`NotEnoughMemory`). Otherwise it goes to one process first, which reports what loading it cost; then, if the
        free memory less the reserve cannot hold its loading and running in every other process, the pool shrinks to the
        largest of `counts` that fits (see the module's notes), with a warning and a note."""
        blob, working = self._blobs[name], self._working[name]
        _check_room(name, working, self._available(), self.reserve)
        peak, load = self._load_into(self._processes[0], name, blob)
        self.costs[name] = {"load": load, "peak": peak, "working": working}
        free = self._available() if len(self._processes) > 1 and load is not None else None
        if free is not None:
            keep = workers_affordable(len(self._processes), load, peak, working, free, self.reserve, self.counts)
            if keep < len(self._processes):
                self.notes.append(f"the program {_label(name)!r} takes {load / 2**30:.2f} GB in a worker process once loaded "
                                  f"({peak / 2**30:.2f} GB more while loading) and {working / 2**30:.2f} GB more to run; with "
                                  f"{free / 2**30:.1f} GB free and {self.reserve / 2**30:.1f} GB kept in reserve, going on with "
                                  f"{keep} of {len(self._processes)} worker processes")
                warnings.warn(self.notes[-1], RuntimeWarning, stacklevel=3)
                self._stop(self._processes[keep:])
                self._processes, self.cpus = self._processes[:keep], self.cpus[:keep]
        for p in self._processes[1:]:           # one at a time, so that only one process is at its loading peak
            self._load_into(p, name, blob)
        self._resident.add(name)

    def _load_into(self, process, name, blob):
        """Load a program into one process: (bytes more it held at the peak while loading, bytes more it holds once loaded),
        each None where unknown."""
        self._send(process, ("load", name, blob))
        peak, load = self._receive(process)
        return (None if peak is None or load is None else max(0, peak - load)), load

    def iterate(self, name, states: list, steps: list, deadline: float) -> list:
        """Run program `name` in every process at once: process k starts from `states[k]` (a list of arrays) and takes the
        steps `steps[k]` (a list of lists of arrays), stopping early once `time.time()` passes `deadline`. Returns, per
        process, (final state, the extra outputs of each step taken). The program must be loaded (`reload` after `unload`)."""
        if name not in self._resident:
            raise ParallelError(f"the program {_label(name)!r} is not loaded in the worker processes")
        for p, state, todo in zip(self._processes, states, steps):
            self._send(p, ("iterate", name, [np.asarray(s) for s in state], todo, deadline))
        return [self._receive(p) for p in self._processes]

    def close(self):
        self._stop(self._processes)
        self._processes = []

    def _stop(self, processes):
        for p in processes:
            if p.poll() is None:
                try:
                    self._send(p, ("stop",))
                    p.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
        for p in processes:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()

    def __del__(self):
        if getattr(self, "_processes", None):
            self.close()


def _own_memory(key: str) -> int | None:
    """A line of this process's /proc/self/status, in bytes; None where there is none."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _load_cost(load):
    """Run `load()`, and return (its result, what it cost this process: the peak of its memory during the load less its memory
    before, in bytes, or None where unknown). The recorded peak is reset first where Linux allows it, so that an earlier,
    higher peak does not count; where it does not, the cost is overstated, never understated."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass
    before = _own_memory("VmRSS")
    result = load()
    peak = _own_memory("VmHWM")
    return result, (None if before is None or peak is None else max(0, peak - before))


def _trim():
    """Hand memory this process has freed back to the machine (the C library otherwise keeps it for reuse here)."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _serve():
    """A worker process's loop. Messages arrive on stdin and replies leave on a private copy of stdout; anything else printed
    goes to stderr, so it cannot corrupt the replies."""
    channel = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    inbox = sys.stdin.buffer
    import jax
    import jax.numpy as jnp
    from jax.experimental.serialize_executable import deserialize_and_load

    jax.config.update("jax_enable_x64", True)
    # JAX loads its LAPACK routines the first time it compiles a linear-algebra operation. A program loaded already compiled
    # skips that, and calling LAPACK before it is loaded crashes the process (seen 2026-11-27), so load it now.
    jnp.linalg.cholesky(jnp.eye(2)).block_until_ready()
    programs = {}
    while True:
        baseline = _own_memory("VmRSS")          # before the message, which may carry a serialized program
        try:
            message = pickle.load(inbox)
        except EOFError:
            return
        if message[0] == "stop":
            return
        try:
            if message[0] == "load":
                _, name, blob = message
                programs[name], _ = _load_cost(lambda: deserialize_and_load(*pickle.loads(blob)))
                peak = _own_memory("VmHWM")
                del message, blob
                gc.collect()
                _trim()                          # what loading needed only for a while
                after = _own_memory("VmRSS")
                known = baseline is not None and peak is not None and after is not None
                reply = (max(0, peak - baseline), max(0, after - baseline)) if known else (None, None)
            elif message[0] == "unload":
                programs.pop(message[1], None)
                gc.collect()
                _trim()
                reply = "ok"
            else:
                _, name, state, steps, deadline = message
                reply = _iterate(programs[name], state, steps, deadline)
        except Exception:
            reply = ("error", traceback.format_exc())
        pickle.dump(reply, channel, protocol=pickle.HIGHEST_PROTOCOL)
        channel.flush()
