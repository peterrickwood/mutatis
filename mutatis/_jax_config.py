"""JAX settings shared by every layer that uses JAX. Imported first by each such layer."""

import os
import warnings

import jax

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
