"""Solving the calibration blocks: the parameters they compute, for given values of all the others (decision 65).

All calibration blocks are solved together by Newton's method (`mutatis.numerics.rootfind`), from their `steady_state` values,
every time the model is solved. Derivatives with respect to the other parameters pass through the solution by the implicit
function theorem, so a sampler's gradient sees how a target or an estimated parameter moves the computed ones. A failed search is
a status, which makes the solved model unusable, as a failed steady state does.
"""

import jax
import jax.numpy as jnp

from mutatis import _jax_config  # noqa: F401
from mutatis.compile.system import System
from mutatis.numerics.rootfind import find_root
from mutatis.numerics.status import Status


def complete_parameters(system: System, params: dict) -> tuple[dict, jax.Array]:
    """The parameter values plus those the calibration blocks compute, and the status of that search."""
    if system.calibration is None:
        return params, jnp.asarray(int(Status.OK))
    x, status = find_root(system.calibration_residual, system.calibration_guess(params), params)
    return system.with_calibration(params, x), status
