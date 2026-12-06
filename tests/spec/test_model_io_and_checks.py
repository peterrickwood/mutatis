"""Reading and writing specifications, and the checks that need no numbers."""

import pytest
import yaml

from mutatis.spec.checks import check
from mutatis.spec.model import Parameter
from mutatis.spec.numbers import find_numbers
from mutatis.spec.yaml_io import SpecError, dump_model, load_model
from tests.spec.fixtures import MODEL_FILES, MODELS, toy


@pytest.mark.parametrize("path", MODEL_FILES, ids=lambda p: p.stem)
def test_round_trip_and_clean_checks(path):
    model = load_model(path.read_text())
    assert load_model(dump_model(model)) == model
    assert check(model) == []


def test_a_comma_in_an_unquoted_inline_value_is_caught():
    text = """
model: m
blocks:
  b:
    outputs: [x]
    parameters:
      c: {prior: normal(0, 10)}
    equations: ["x = c"]
"""
    with pytest.raises(SpecError, match="quote the value"):
        load_model(text)


def test_unknown_keys_and_bad_parameters_are_errors():
    with pytest.raises(SpecError, match="unknown key"):
        load_model("model: m\nblocks:\n  b: {outputs: [x], equation: ['x = 1']}\n")
    with pytest.raises(SpecError, match="exactly one of"):
        load_model("model: m\nblocks:\n  b:\n    outputs: [x]\n    parameters: {c: {fixed: 1, prior: flat}}\n    equations: ['x = c']\n")


def test_templates_sets_and_shock_shapes_are_read():
    model = toy("sectors")
    assert model.blocks["capital"].over == ("j", "sectors")
    assert model.blocks["investment"].shocks["u"].shape == ("sectors",)
    ranged = load_model("model: m\nsets: {lags: 1..4}\nblocks: {}\n")
    assert ranged.sets["lags"] == (1, 2, 3, 4)


def _messages(model):
    return [str(f) for f in check(model)]


def test_checks_find_unknown_names_duplicate_outputs_and_missing_inputs():
    model = toy("forward_looking")
    price = model.blocks["price"]
    broken = model.__class__(**{**model.__dict__, "blocks": {**model.blocks, "price": price.__class__(**{**price.__dict__, "equations": ("p = x + b * E(p(+1))",)})}})
    assert any("'b' is not an input" in m for m in _messages(broken))
    twice = model.__class__(**{**model.__dict__, "blocks": {**model.blocks, "copy": price}})
    assert any("p is already an output of price" in m for m in _messages(twice))
    orphan = model.__class__(**{**model.__dict__, "blocks": {"price": price}})
    assert any("x is not an output of any block" in m for m in _messages(orphan))


def test_checks_find_bad_distributions_and_domains():
    model = toy("hidden_level")
    bad = model.with_parameter("level.sigma_eta", Parameter(prior="lognormal(0, 1)"))
    assert any("unknown distribution" in m for m in _messages(bad))
    bad = model.with_parameter("level.sigma_eta", Parameter(prior="half_normal(scale=1)", domain="negative"))
    assert any("unknown domain" in m for m in _messages(bad))


def test_numbers_written_in_equations_are_found():
    sites = find_numbers(toy("sectors"))
    assert [(s.block, s.text) for s in sites] == [("capital", "1")]  # the 1 in (1 - delta); the shift in k[j](-1) is structure, not a size
    sites = find_numbers(toy("error_correction"))
    assert sites == []


def test_a_blocks_own_sample_is_read_written_and_compared():
    """Decision 89: `sample` on a block, the quarters its part of the likelihood uses when the likelihood is computed block by
    block."""
    from mutatis.spec.diff import diff
    from mutatis.spec.edits import apply_edits

    text = (MODELS / "error_correction.yaml").read_text().replace("    outputs: [spend]\n", "    outputs: [spend]\n    sample: {first: 1993Q1, last: 2018Q2}\n")
    model = load_model(text)
    assert model.blocks["spending"].sample == (("1993Q1", "2018Q2"),) and load_model(dump_model(model)) == model
    assert yaml.safe_load(dump_model(model))["blocks"]["spending"]["sample"] == {"first": "1993Q1", "last": "2018Q2"}   # one span is written as it was read
    assert load_model(text.replace("{first: 1993Q1, last: 2018Q2}", "{last: 2018Q2}")).blocks["spending"].sample == ((None, "2018Q2"),)
    plain = load_model((MODELS / "error_correction.yaml").read_text())
    assert apply_edits(plain, diff(plain, model)) == model
    for wrong in ("{first: 1993}", "{from: 1993Q1}", "1993Q1", "{}"):
        with pytest.raises(SpecError):
            load_model(text.replace("{first: 1993Q1, last: 2018Q2}", wrong))


def test_a_blocks_own_expectations_setting_is_read_written_and_checked():
    """Decision 101: `expectations` on a block."""
    text = (MODELS / "forward_looking.yaml").read_text().replace("    inputs: [x]\n", "    inputs: [x]\n    expectations: naive\n")
    model = load_model(text)
    assert model.expectations == "rational" and model.blocks["price"].expectations == "naive" and model.blocks["demand"].expectations is None
    assert load_model(dump_model(model)) == model and check(model) == []
    assert yaml.safe_load(dump_model(model))["blocks"]["price"]["expectations"] == "naive"
    findings = check(load_model(text.replace("expectations: naive", "expectations: hopeful")))
    assert [f.where for f in findings] == ["price.expectations"] and "unknown scheme" in findings[0].message
    with pytest.raises(SpecError, match="long-run block"):
        load_model(text.replace("expectations: naive", "expectations: naive\n    long_run: true"))


def test_a_blocks_sample_with_gaps_is_several_spans():
    """Decision 95: an equation estimated leaving out quarters inside its sample gives the spans it was estimated on."""
    from mutatis.spec.diff import diff
    from mutatis.spec.edits import apply_edits

    def with_sample(sample):
        return load_model((MODELS / "error_correction.yaml").read_text().replace("    outputs: [spend]\n", f"    outputs: [spend]\n    sample: {sample}\n"))

    gapped = with_sample("[{first: 1986Q1, last: 1997Q4}, {first: 1998Q3, last: 1999Q3}, {first: 2000Q2}]")
    assert gapped.blocks["spending"].sample == (("1986Q1", "1997Q4"), ("1998Q3", "1999Q3"), ("2000Q2", None))
    assert load_model(dump_model(gapped)) == gapped
    one_span = with_sample("{first: 1986Q1, last: 2018Q2}")
    assert with_sample("[{first: 1986Q1, last: 2018Q2}]") == one_span                          # a list of one span is that span
    assert apply_edits(one_span, diff(one_span, gapped)) == gapped                             # the gaps are an edit
    for wrong in ("[]", "[{}]", "[1986Q1, 1997Q4]",
                  "[{first: 1998Q3, last: 1999Q3}, {first: 1986Q1, last: 1997Q4}]",           # out of order
                  "[{first: 1986Q1, last: 1998Q3}, {first: 1998Q3, last: 1999Q3}]",           # overlapping
                  "[{first: 1986Q1}, {first: 1998Q3, last: 1999Q3}]",                         # an open end in the middle
                  "[{first: 1986Q1, last: 1997Q4}, {last: 1999Q3}]",
                  "{first: 1999Q3, last: 1986Q1}"):                                           # ends before it starts
        with pytest.raises(SpecError):
            with_sample(wrong)
