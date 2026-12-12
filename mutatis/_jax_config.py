"""JAX settings shared by every layer that uses JAX. Imported first by each such layer."""

import os
import sys
import warnings

# On CPU, JAX's factorisations, eigenvalues and solves run in SciPy's OpenBLAS library, which starts one thread for every CPU
# when it is loaded, and its idle threads spin. The matrices of these models are small, so the threads do no useful work: a
# report on 500 draws of the housing model took 32 s either way and 150 s of processor time with them against 66 s without
# (measured 2026-12-12), and two such jobs side by side slowed each other more than tenfold (16 draws in 153 s against 12 s,
# 2026-12-04; decision 103). So the library is told to use one thread, unless the setting is there already. It reads the
# setting when it is loaded, which is at the first use of SciPy's linear algebra; worker processes, pinned to one CPU
# before they load it, have one thread anyway.
_ONE_THREAD = "OPENBLAS_NUM_THREADS"
if _ONE_THREAD not in os.environ:
    if "scipy.linalg" in sys.modules:
        warnings.warn("SciPy's linear algebra was loaded before mutatis was imported, so its OpenBLAS library could not be told to "
                      "use one thread, and its idle threads will spin (decision 103): import mutatis first, or set "
                      f"{_ONE_THREAD}=1", RuntimeWarning, stacklevel=2)
    else:
        os.environ[_ONE_THREAD] = "1"

import jax  # noqa: E402

# Solving these models means deciding which side of a stability boundary an eigenvalue falls on; 32-bit floats can get that wrong.
jax.config.update("jax_enable_x64", True)

# On CPU, XLA hands matrix products to the YNNPACK library unless told not to. Inside one long call of a compiled program (a
# loop of likelihood gradients, as in a peak search or a chunk of sampling), YNNPACK's products whose left operand is
# transposed, which every gradient of a matrix product contains, keep memory until the call ends, and memory they free during
# the call is not reused: a worker running the housing model's peak search grew by about 170 MB a second until stopped
# (measured 2026-11-29, JAX 0.12.1; decision 77). XLA's own products have neither problem, at about 30% more time per gradient
# for that model (0.43 s against 0.33 s), with the same results to rounding. A value set in XLA_FLAGS already is kept.
_NO_YNNPACK = "--xla_cpu_experimental_ynn_fusion_type"
if _NO_YNNPACK not in os.environ.get("XLA_FLAGS", ""):
    try:
        from jax._src.xla_bridge import backends_are_initialized
    except ImportError:                     # a JAX without it: assume not started yet
        backends_are_initialized = lambda: False
    if backends_are_initialized():
        warnings.warn("JAX was started before mutatis was imported, so XLA's matrix products could not be kept off the YNNPACK "
                      "library, whose memory use grows inside long calls (decision 77): import mutatis before using JAX, or set "
                      f"XLA_FLAGS={_NO_YNNPACK}=", RuntimeWarning, stacklevel=2)
    else:
        os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} {_NO_YNNPACK}=".strip()
