"""The one generic command: python -m mutatis {simulate, run, report, attribute, compare, inspect}.

    python -m mutatis simulate MODEL.yaml --params PARAMS.yaml --periods 200 --out data.csv
    python -m mutatis run MODEL.yaml --data data.csv [--edits EDITS.yaml] [--store results] [--seed 0] [--method mcmc] [--max-seconds 3600]
    python -m mutatis report results/KEY --report REPORT.yaml [--edits SCENARIO.yaml] [--model MODEL.yaml] [--out report.json]
                                                         quantities from a stored run's draws, with scenarios and shared names added
    python -m mutatis attribute MODEL.yaml --data data.csv [--edits START.yaml] --step STEP.yaml [--step ...] --report REPORT.yaml
                                                         what each step along a path of edits does to the reported quantities
    python -m mutatis compare results/KEY_A results/KEY_B
    python -m mutatis inspect results [--port 8765]      a read-only web page over a results store

`run` and `attribute` take the settings of the method that estimates (`mutatis.infer.estimate.settings`): the common ones of
the general sampler have options of their own (where its chains start and how many, the ladder, how strict the convergence
tests are, how hard the peak search looks, the time limit), and any setting of any method can be given as --set NAME=VALUE. A setting the method does not have is an error.

Every model goes through the same commands; nothing here knows what kind of model it is.
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

METHODS = ["auto", "mcmc", "exact_regression", "peak"]   # 'auto' and every sampler of mutatis.infer.estimate (a test keeps them in step)
OWN_OPTIONS = {"draws": "n_draws", "max_seconds": "max_seconds", "starts": "starts", "rungs": "rungs", "replicas": "replicas", "precision": "precision",
               "processes": "processes", "rhat": "rhat", "tail_ess": "tail_ess", "round_trips": "round_trips", "miss_probability": "miss_probability",
               "smallest_peak": "smallest_peak", "search_share": "search_share", "search_limit": "search_limit", "valley": "valley", "minor_peak": "minor_peak",
               "warmup_rhat": "warmup_rhat", "ladder_after": "ladder_after", "max_kept": "max_kept"}   # the command line's own options for settings, and the setting each one gives


def _value(text: str):
    """A setting's value as written on the command line: a number where it reads as one, otherwise the word (auto, prior, ...)."""
    return yaml.safe_load(text)


def _settings(args) -> dict:
    """The settings given on the command line, from the options of their own and from --set NAME=VALUE."""
    given = {setting: getattr(args, option) for option, setting in OWN_OPTIONS.items() if getattr(args, option) is not None}
    for item in args.set:
        name, equals, value = item.partition("=")
        if not equals or not name or not value:
            raise SystemExit(f"--set takes NAME=VALUE, not {item!r}")
        if name in given:
            raise SystemExit(f"the setting {name} is given more than once")
        given[name] = _value(value)
    return given


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="mutatis", description="Estimate a model, change it, compare the versions.")
    commands = parser.add_subparsers(dest="command", required=True)
    sim = commands.add_parser("simulate", help="simulate data from a model at given parameter values")
    sim.add_argument("model")
    sim.add_argument("--params", required=True, help="YAML mapping from parameter targets to values")
    sim.add_argument("--periods", type=int, default=200)
    sim.add_argument("--first-date", default="2000Q1")
    sim.add_argument("--outside", help="CSV of outside variables (date column, then one column per data series that feeds one)")
    sim.add_argument("--seed", type=int, default=0)
    sim.add_argument("--out", required=True)
    est = commands.add_parser("run", help="estimate a model on data and store the result")
    att = commands.add_parser("attribute", help="what each step along a path of edits does to reported quantities: every version estimated (or taken from the "
                                                "store), each step's movement the change from the version before")
    for estimating in (est, att):
        estimating.add_argument("model")
        estimating.add_argument("--data", required=True, help="a CSV file, or a YAML data manifest")
        estimating.add_argument("--edits", action="append", default=[], help="YAML list of edits to apply first; may be given more than once")
        estimating.add_argument("--report", required=estimating is att, help="YAML list of quantities to summarise")
        estimating.add_argument("--store", default="results")
        estimating.add_argument("--seed", type=int, default=0)
        estimating.add_argument("--draws", type=int, help="the number of draws, where the method makes a fixed number (the exact formula, peak)")
        estimating.add_argument("--route", default="auto", choices=["auto", "read_off", "kalman", "sample", "by_block"])
        estimating.add_argument("--method", default="auto", choices=METHODS)
        estimating.add_argument("--max-seconds", type=float, help="the general sampler's (mcmc) time limit for the whole run")
        estimating.add_argument("--starts", choices=["search", "pathfinder", "prior"],
                                help="mcmc: where the chains start. search (the default): at the peaks a search finds; pathfinder: from a quick approximation; prior: at prior draws")
        estimating.add_argument("--rungs", type=_value, help="mcmc: the tempering ladder. decide (the default): only if several peaks are found or the chains disagree; "
                                                             "auto: always, its size tuned; 1: never; a larger number: that many rungs")
        estimating.add_argument("--replicas", type=_value, help="mcmc: the number of chains. auto (the default): one for each CPU, at least 4")
        estimating.add_argument("--precision", type=float, help="mcmc: the error allowed in a posterior mean, in posterior standard deviations (default 0.05, "
                                                                "which asks for 400 effective draws; 0.025 asks for 1,600)")
        estimating.add_argument("--rhat", type=float, help="mcmc: the chains must agree this closely on every unknown (R-hat below it; default 1.01)")
        estimating.add_argument("--tail-ess", type=int, help="mcmc: effective draws wanted in the tails, the 5%% and 95%% points (default 400)")
        estimating.add_argument("--round-trips", type=int, help="mcmc, with a ladder: trips from the ladder's easy end to the posterior and back wanted of each chain (default 2)")
        estimating.add_argument("--smallest-peak", type=float, help="mcmc and peak: the peak search is to find a peak that this share of starting draws leads to "
                                                                    "(default 0.01, 1 in 100) ...")
        estimating.add_argument("--miss-probability", type=float, help="... with at most this chance of missing it (default 0.05, 1 in 20). The two give the number of "
                                                                       "climbs: 299 at the defaults, 59 for --smallest-peak 0.05, 2995 for 0.001")
        estimating.add_argument("--search-share", type=float, help="mcmc: the most of the time limit the peak search may use (default 0.1)")
        estimating.add_argument("--search-limit", type=int, help="mcmc and peak: no peak search for a model with more unknowns than this (default 200)")
        estimating.add_argument("--valley", type=float, help="mcmc and peak: two peaks found are separate when the log density dips by more than this on the "
                                                             "straight line between them (default 2)")
        estimating.add_argument("--minor-peak", type=float, help="mcmc and peak: a peak with less than this share of the probability gets no chains and does not "
                                                                 "count towards a ladder (default 0.0001)")
        estimating.add_argument("--warmup-rhat", type=float, help="mcmc: warm-up ends once the chains agree this closely over a window (R-hat below it; default 1.05)")
        estimating.add_argument("--ladder-after", type=int, help="mcmc: chains that still disagree after this many warm-up rounds get a ladder (default 1000)")
        estimating.add_argument("--max-kept", type=_value, help="mcmc: the most draws kept for each chain; past it every second kept draw is dropped "
                                                                "(default 50000; all for no limit)")
        estimating.add_argument("--processes", type=_value, help="mcmc and peak: worker processes. auto (mcmc's default): as many as there are CPUs")
        estimating.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                                help="any other setting of the method, for example --set step=hmc; may be given more than once. A setting the method does not have is an error")
    att.add_argument("--step", action="append", required=True, help="YAML list of edits applied together as one step, named after the file; give one for each step, in order")
    att.add_argument("--out", help="write every version's summaries and every step's movements to this JSON file")
    rep = commands.add_parser("report", help="compute quantities from a stored run's draws, with scenarios and shared names added; nothing is estimated again")
    rep.add_argument("result", help="one run's folder in a results store")
    rep.add_argument("--report", required=True, help="YAML list of quantities to summarise")
    rep.add_argument("--edits", action="append", default=[], help="YAML list of edits that add scenarios or shared names; may be given more than once")
    rep.add_argument("--model", help="the specification as it is now, if shared names or scenarios were added to it since the run")
    rep.add_argument("--out", help="write the summaries to this JSON file")
    rep.add_argument("--seed", type=int, default=0)
    cmp_ = commands.add_parser("compare", help="compare two stored results")
    cmp_.add_argument("first")
    cmp_.add_argument("second")
    ins = commands.add_parser("inspect", help="serve a read-only web page over a results store: graphs, equations, priors against posteriors, fit, comparisons")
    ins.add_argument("store", help="a results store folder (or one run's folder)")
    ins.add_argument("--port", type=int, default=8765)
    ins.add_argument("--host", default="127.0.0.1", help="the address to listen on; the default answers this computer only")
    args = parser.parse_args(argv)
    logging.basicConfig(stream=sys.stderr, format="%(asctime)s  %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    logging.getLogger("mutatis").setLevel(logging.INFO)   # progress as it happens: what is estimated or taken from the store, and how far a sampler has got

    if args.command == "inspect":
        from mutatis.web.server import serve

        if not Path(args.store).is_dir():
            print(f"no results store at {args.store}: give the folder that `run --store` wrote to", file=sys.stderr)
            return 2
        serve(args.store, port=args.port, host=args.host)
        return 0

    from mutatis.spec.yaml_io import load_model
    from mutatis.versions import run as runs

    if args.command == "compare":
        print(runs.compare(runs.load_result(args.first), runs.load_result(args.second)))
        return 0
    if args.command == "report":
        import json

        from mutatis.spec.edits import load_edit_file

        edits = [e for path in args.edits for e in load_edit_file(path)]
        summaries = runs.report_on(runs.load_result(args.result), tuple(yaml.safe_load(Path(args.report).read_text())), edits,
                                   load_model(Path(args.model).read_text()) if args.model else None, args.seed)
        for quantity, stats in summaries.items():
            print(f"  {quantity}: median {', '.join(f'{v:.3f}' for v in stats['median'][:8])} ..."
                  + (f"  ({stats['draws_without_a_value']} of {stats['draws'] + stats['draws_without_a_value']} draws have no value)" if stats["draws_without_a_value"] else ""))
        if args.out:
            Path(args.out).write_text(json.dumps(summaries, indent=2))
        return 0
    model = load_model(Path(args.model).read_text())
    if args.command == "simulate":
        import jax
        import jax.numpy as jnp
        import numpy as np

        from mutatis.compile.system import compile_model
        from mutatis.measure.data import Dataset
        from mutatis.quantities.simulate import simulate_data
        from mutatis.versions.pipeline import solver

        system = compile_model(model)
        params = {k: jnp.asarray(v, dtype=float) for k, v in yaml.safe_load(Path(args.params).read_text()).items()}
        missing = [k for k, p in system.parameters.items() if p.kind != "fixed" and k not in params]
        if missing:
            print(f"give values for: {', '.join(missing)}", file=sys.stderr)
            return 2
        solved = solver(system)({**system.fixed_parameters(), **params})
        outside = None
        if args.outside:
            given = Dataset.read_csv(args.outside)
            outside = np.stack([given.series[system.outside[key].series[label]] for key in system.outside for label in
                                [system.outside_labels[i] for i in system.layout.outside[key].positions.reshape(-1)]], axis=1)[:args.periods]
        start = None if solved.initial_gaussian() is not None else np.zeros(system.n_variables)
        simulate_data(system, solved, jax.random.key(args.seed), args.periods, args.first_date, outside, start).write_csv(args.out)
        print(f"wrote {args.periods} periods to {args.out}")
        return 0
    from mutatis.measure.data import Dataset
    from mutatis.measure.manifest import load_manifest
    from mutatis.spec.edits import load_edit_file

    edits = [e for path in args.edits for e in load_edit_file(path)]
    report = tuple(yaml.safe_load(Path(args.report).read_text())) if args.report else ()
    dataset = load_manifest(args.data) if args.data.endswith((".yaml", ".yml")) else Dataset.read_csv(args.data)
    options = _settings(args)
    from mutatis.infer.estimate import SettingError

    try:
        return _estimate(args, runs, model, dataset, edits, report, options)
    except SettingError as error:
        print(error, file=sys.stderr)
        return 2


def _estimate(args, runs, model, dataset, edits, report, options) -> int:
    from mutatis.spec.edits import load_edit_file

    if args.command == "attribute":
        import json

        steps = [(Path(path).stem, load_edit_file(path)) for path in args.step]
        found = runs.attribute(model, dataset, steps, report, store=args.store, start=edits, seed=args.seed, route=args.route, method=args.method, **options)
        row = lambda values: ", ".join(f"{v:7.3f}" for v in values[:8]) + (" ..." if len(values) > 8 else "")
        for quantity in report:
            print(f"{quantity}  (medians; then what each step moves them by)")
            for version, step in zip(found["versions"], [None] + found["steps"]):
                print(f"  {version['name']:<24} {row(version['quantities'][quantity]['median'])}   [{version['result']}{'' if version['estimated'] else ', the same draws'}]")
                if step is not None:
                    print(f"  {'  moved by':<24} {row(step['movement'][quantity]['median'])}")
        if args.out:
            Path(args.out).write_text(json.dumps(found, indent=2))
        return 0
    result = runs.run(model, dataset, store=args.store, edits=edits, seed=args.seed, route=args.route, method=args.method, report=report, **options)
    print(f"stored in {result.folder}  ({result.run['method']}, {result.run['route']})")
    if result.summary.get("converged") is False:
        banner = "!" * 100
        print(f"{banner}\nNOT CONVERGED — RESULTS ARE SUSPECT: {result.summary.get('status', '')}\n{banner}", file=sys.stderr)
    if result.summary.get("peak_search"):
        print(f"  peak search: {result.summary['peak_search']}")
    shown = [(n, e) for n, e in result.summary["parameters"].items() if "mean" in e]
    for name, entry in shown[:30]:
        print(f"  {name:<28} {entry['mean']:.4f}  ({entry['q05']:.4f} to {entry['q95']:.4f})")
    if len(shown) > 30:
        print(f"  ... and {len(shown) - 30} more parameters in {result.folder / 'summary.json'}")
    for quantity, stats in result.summary.get("quantities", {}).items():
        if "mean" in stats:
            print(f"  {quantity}: mean {', '.join(f'{v:.3f}' for v in stats['mean'][:6])} ...")
        else:
            print(f"  {quantity}: set of means [{', '.join(f'{a:.3f}' for a in stats['set_mean_lower'][:4])} ...] to [{', '.join(f'{b:.3f}' for b in stats['set_mean_upper'][:4])} ...]")
    if "plausibility" in result.summary:
        print(f"  share of draws where the restrictions can hold: {result.summary['plausibility']:.3f}")
    if result.summary["log_marginal_likelihood"] is not None:
        print(f"  log marginal likelihood: {result.summary['log_marginal_likelihood']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
