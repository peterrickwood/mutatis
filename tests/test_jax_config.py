"""The package's JAX settings: matrix products are kept off the YNNPACK library, whose products with a transposed left operand
hold memory until a long call ends in a process pinned to one CPU, as worker processes are (decision 77); and SciPy's OpenBLAS
library, which does JAX's factorisations on CPU, is told to use one thread (decision 103)."""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import pytest

import mutatis.numerics  # noqa: F401  (the package's JAX settings)
from mutatis.numerics.parallel import usable_cpus

N = 122   # the housing model's number of states; the memory held showed from about 90 x 90 up

# 150 runs of 99 products A' P (the left operand transposed, as in every gradient of A P), all in one call, in a process pinned
# to one CPU; prints the most memory in use beyond what it was before the call (the C library's own accounts).
CHILD = """
import ctypes, os, sys, threading
os.sched_setaffinity(0, {%d})
sys.path.insert(0, %r)
import mutatis.numerics
import jax, jax.numpy as jnp
N = %d
def scan(x):
    A = jnp.eye(N) * 0.9 + 0.001 * jnp.tile(x, (7, 7))[:N, :N]
    step = lambda P, k: (0.99 * jax.lax.dot_general(A, P, (((0,), (0,)), ((), ()))) + jnp.eye(N) * k, jnp.trace(P))
    return jnp.sum(jax.lax.scan(step, jnp.eye(N), jnp.arange(99.0) / 99)[1])
program = jax.jit(lambda x: jax.lax.fori_loop(0, 150, lambda i, x: x - 1e-9 * scan(x), x)).lower(jnp.ones((20, 20))).compile()
class MallInfo2(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks",
                                                 "fordblks", "keepcost")]
libc = ctypes.CDLL("libc.so.6")
libc.mallinfo2.restype = MallInfo2
in_use = lambda: libc.mallinfo2().uordblks + libc.mallinfo2().hblkhd
jax.block_until_ready(program(jnp.ones((20, 20))))
highest, done = [in_use()], threading.Event()
def watch():
    while not done.wait(0.05):
        highest.append(in_use())
before = in_use()
watcher = threading.Thread(target=watch)
watcher.start()
jax.block_until_ready(program(jnp.ones((20, 20))))
done.set()
watcher.join()
print(max(highest) - before)
"""


# Imports the package's settings, with SciPy's linear algebra loaded first or not, then loads it and prints how many threads
# its OpenBLAS library has (asked of the library itself) and the setting.
THREADS = """
import ctypes, os, sys, warnings
sys.path.insert(0, %r)
warnings.simplefilter("error")
if %r:
    import scipy.linalg
try:
    import mutatis.numerics
    warned = ""
except RuntimeWarning as warning:
    warned = str(warning)
import scipy.linalg
library = [line.split()[-1] for line in open("/proc/self/maps") if "scipy_openblas" in line][0]
count = [getattr(ctypes.CDLL(library), name) for name in ("scipy_openblas_get_num_threads", "openblas_get_num_threads") if hasattr(ctypes.CDLL(library), name)][0]()
print(count, os.environ.get("OPENBLAS_NUM_THREADS"), "warned" if "one thread" in warned else "quiet")
"""


@pytest.mark.skipif(not sys.platform.startswith("linux") or len(usable_cpus()) < 3, reason="reads the process's loaded libraries, and needs more than two CPUs to tell")
@pytest.mark.parametrize("given, loaded_first, expected", [(None, False, "1 1 quiet"), ("2", False, "2 2 quiet"), (None, True, "several None warned")])
def test_the_linear_algebra_library_is_told_to_use_one_thread(given, loaded_first, expected):
    """One thread unless the setting is there already; and a warning, with nothing changed, when the library was loaded first."""
    env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_NUM_THREADS"} | {"JAX_PLATFORMS": "cpu"} | ({"OPENBLAS_NUM_THREADS": given} if given else {})
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-c", THREADS % (root, loaded_first)], env=env, capture_output=True, text=True, check=True).stdout.split()
    if int(out[0]) > 2:
        out[0] = "several"      # the library's own choice: a thread for every CPU, up to a limit of its own
    assert " ".join(out) == expected


def test_matrix_products_are_not_given_to_ynnpack():
    assert "--xla_cpu_experimental_ynn_fusion_type" in os.environ.get("XLA_FLAGS", "")
    text = jax.jit(lambda A, P: A.T @ P).lower(jnp.ones((N, N)), jnp.ones((N, N))).compile().as_text()
    assert " dot(" in text and "ynn_fusion" not in text


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="pins a process and reads the GNU C library's accounts")
@pytest.mark.parametrize("ynnpack", [False, True])
def test_a_long_call_of_transposed_products_holds_no_memory_in_a_pinned_process(ynnpack):
    """With YNNPACK given the products again (the control), the same call holds tens of MB: the test can see the problem. If
    the control stops holding memory, a later JAX has fixed it, and the setting may no longer be needed."""
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    if ynnpack:
        env["XLA_FLAGS"] = "--xla_cpu_experimental_ynn_fusion_type=dot"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-c", CHILD % (usable_cpus()[-1], root, N)], env=env, capture_output=True, text=True, check=True)
    held = int(out.stdout.split()[-1])
    print(f"\n   14,850 products in one call, pinned, YNNPACK {'on' if ynnpack else 'off'}: {held / 2**20:.1f} MB more in use at the most")
    assert held > 20 * 2**20 if ynnpack else held < 5 * 2**20
