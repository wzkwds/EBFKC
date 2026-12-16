#!/usr/bin/env python3
"""Run 300 K umbrella diffusion and reconstruct a one-dimensional free-energy profile."""

from __future__ import annotations

from datetime import datetime

import torch

from configs.free_energy import DEFAULT_METHOD, build_config, build_parser, validate_overrides, with_released_assets
from evaluation.free_energy import analyze_run
from evaluation.windows import WindowStore
from methods.potentials import METHODS
from methods.umbrella_sampling import sample_window
from systems.free_energy_inputs import checked_asset, load_reference, preset, sampling_inputs


def sample_missing(store: WindowStore, args):
    """Run missing jobs only. Each window keeps its weighted SMC endpoint for MBAR."""
    windows, pending = store.available(args.window_index)
    config = store.config
    inputs = with_released_assets(config, preset(config["system"]))
    if not pending:
        checked_asset(inputs["assets"]["checkpoint"], args.checkpoint)
        return windows
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    with sampling_inputs(inputs, device, args.checkpoint) as (model, target):
        for seed, index in pending:
            if store.path(seed, index).exists():
                windows[seed].append(store.read(seed, index))
                continue
            try:
                row = sample_window(config, model, target, seed, index, device, args.log_every)
            except FloatingPointError as exc:
                raise FloatingPointError(
                    f"{config['system']} {config['method']}, seed {seed}, window {index}: {exc}. "
                    "Check the diffusion grid resolution. The molecular presets use 1000 steps."
                ) from exc
            windows[seed].append(store.save(seed, index, row))
    return windows


def analysis_directory(directory, mass):
    return directory if mass == "ess" else directory / "analysis_ancestry"


def evaluate(store: WindowStore, args, reference, windows):
    output = analysis_directory(store.directory, args.mbar_mass)
    config = store.config
    summary = analyze_run(output, config, windows, reference, mass=args.mbar_mass, plots=not args.no_plots)
    for row in summary["per_seed"]:
        for warning in row["warnings"]:
            print(f"Warning (seed {row['seed']}): {warning}")
    metrics = summary["mean_metrics"]
    comparison = f"RMSE={metrics['rmse_kj_mol']} kJ/mol" if reference is not None else "no MD reference"
    print(f"{output}: {comparison}, delta F={metrics['delta_f_kj_mol']} kJ/mol", flush=True)
    return summary


def select_runs(directory, args):
    """Each method has its own resumable directory, even in a paired comparison."""
    if args.system:
        methods = list(METHODS) if args.method == "all" else [args.method or DEFAULT_METHOD]
        config = build_config(args.system, methods[0], args)
        return [
            WindowStore(directory / name if len(methods) > 1 else directory, {**config, "method": name})
            for name in methods
        ]

    if (directory / "config.json").is_file():
        runs = [WindowStore.open(directory)]
    else:
        runs = [WindowStore.open(directory / name) for name in METHODS]
    first = runs[0].config
    validate_overrides(args, first, comparison=len(runs) > 1)
    if len(runs) > 1:
        for run in runs:
            if run.config != {**first, "method": run.directory.name}:
                raise ValueError("method comparison requires the same system, seeds and sampling settings")
    return runs


def experiment(directory, args):
    runs = select_runs(directory, args)
    config = runs[0].config
    reference = None
    if args.window_index is not None:
        if not 0 <= args.window_index < config["windows"]:
            raise ValueError("window index is outside the configured grid")
    elif not args.no_reference:
        reference = load_reference(config, args.reference)
    if args.system:
        for run in runs:
            run.prepare()

    summaries = []
    for run in runs:
        if args.evaluate_only:
            windows = run.complete()
        else:
            print(f"Run directory: {run.directory}", flush=True)
            windows = sample_missing(run, args)
        if args.window_index is None:
            summaries.append(evaluate(run, args, reference, windows))

    if len(summaries) > 1 and not args.no_plots:
        from evaluation.free_energy_plots import plot_comparison

        output = analysis_directory(directory, args.mbar_mass)
        plot_comparison(output / "figures", summaries, reference)
    return summaries


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.window_index is not None and args.reference is not None:
        parser.error("--reference is only used when evaluating complete runs")
    if args.threads < 1 or args.log_every < 0:
        parser.error("threads must be positive and log-every nonnegative")
    if not args.system:
        if args.run_dir:
            parser.error("--run-dir requires --system")
        if args.evaluate_only and (args.window_index is not None or args.checkpoint):
            parser.error("--evaluate-only requires a full saved run and takes no checkpoint")
    torch.set_num_threads(args.threads)
    if args.system:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        name = f"{args.system}_free_energy_{args.method or DEFAULT_METHOD}_{stamp}"
        directories = [args.run_dir or args.output_dir / name]
    else:
        directories = args.evaluate_only or [args.resume]
    try:
        for directory in directories:
            experiment(directory, args)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
