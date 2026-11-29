"""Long-run observations (decision 72): a data link whose expression has no variable observes one number, such as a long-run
share, with an error. It adds exactly one term to the likelihood, the error's log density at the observed value minus the
model's, whatever the route and whatever else is observed. Two model families: the growth toy with long-run targets, whose
observed quantity is computed by a long-run block, and the two-variable VAR, whose observed quantity is a parameter."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm

from mutatis.compile.system import compile_model
from mutatis.measure.data import Dataset, quarters
from mutatis.solve.long_run import complete_parameters
from mutatis.spec import edits as e
from mutatis.spec.checks import check
from mutatis.spec.model import DataLink, Parameter
from mutatis.versions.pipeline import prepare
from tests.spec.fixtures import toy


def _difference(model, link_name, link, dataset, value, seed):
    """Log likelihood with the long-run observation minus without it, at a prior draw, and the values used."""
    with_link = e.AddData(link_name, link).apply(model)
    assert check(with_link) == []
    without = prepare(model, dataset)
    observed = prepare(with_link, dataset.with_values({link_name: value}))
    z = observed.draw_prior(jax.random.key(seed))
    assert observed.layout == without.layout
    return float(observed.log_likelihood(z) - without.log_likelihood(z)), observed.layout.constrain(z)[0], observed


@pytest.mark.parametrize("seed", [0, 1])
def test_a_computed_long_run_value_observed_once(seed):
    model = toy("rbc_targets")
    rng = np.random.default_rng(seed)
    dataset = Dataset(quarters("2000Q1", 40), {"Y": 0.01 * rng.standard_normal(40)})
    difference, values, problem = _difference(model, "capital_level", DataLink(observes="capital", error="normal(0, 0.5)"), dataset, 3.0, seed)
    system = compile_model(model)
    capital = complete_parameters(system, {**system.fixed_parameters(), **{k: v for k, v in values.items() if k in system.parameters}})[0]["capital"]
    np.testing.assert_allclose(difference, norm.logpdf(3.0 - float(capital), 0, 0.5), rtol=1e-10)


@pytest.mark.parametrize("seed", [0, 1])
def test_a_parameter_observed_once_in_a_var(seed):
    """The VAR's series are observed exactly, so its shocks were read off the data; a long-run observation has an error, so the
    Kalman filter takes over, and still the long-run observation adds exactly its own term."""
    model = e.apply_edits(toy("two_variable"), [e.AddParameter("drift", Parameter(prior="normal(0, 1)")),
                                                e.ReplaceEquation("dynamics", 0, "y = c + drift + B @ y(-1) + u")])
    rng = np.random.default_rng(seed)
    dataset = Dataset(quarters("2000Q1", 30), {"a": rng.standard_normal(30), "b": rng.standard_normal(30)})
    assert prepare(model, dataset).route == "read_off"
    difference, values, problem = _difference(model, "drift_estimate", DataLink(observes="drift", error="normal(0, 0.2)"), dataset, 0.3, seed)
    assert problem.route == "kalman"
    np.testing.assert_allclose(difference, norm.logpdf(0.3 - float(values["drift"]), 0, 0.2), rtol=1e-10)


def test_a_long_run_observation_needs_an_error():
    model = e.AddData("capital_level", DataLink(observes="capital")).apply(toy("rbc_targets"))
    assert any("long-run observation" in str(f) for f in check(model))
