"""Command-line options shared by DW4 and LJ13. Each entry point supplies its path defaults."""

import argparse
import math
from pathlib import Path

from evaluation.metrics import MetricConfig
from methods.derivatives import DerivativeConfig
from methods.paths import Schedule
from methods.potentials import METHODS
from methods.smc import SMCConfig


def particle_parser(description, *, tau_min, correction_power, laplacian, probe_distribution):
    parser = argparse.ArgumentParser(description=description)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path, help="Pretrained EBM for a new sampling run")
    mode.add_argument("--evaluate-only", type=Path, nargs="+", metavar="RUN_DIR",
                      help="Evaluate saved particles and weights without a checkpoint")
    parser.add_argument("--task", choices=("annealing", "reward", "both"), default="both")
    parser.add_argument("--method", choices=(*METHODS, "all"), default="ebfkc-eat",
                        help="Use all for a paired comparison (default %(default)s)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])

    path = parser.add_argument_group("target and noise schedules")
    path.add_argument("--gamma", type=float, default=2.0, help="Annealing exponent")
    path.add_argument("--reward-lambda-prime", type=float, default=0.5, help="Harmonic reward strength")
    path.add_argument("--tau-min", type=float, default=tau_min, help="Final noise level (default %(default)s)")
    path.add_argument("--tau-max", type=float, default=Schedule.tau_max)
    path.add_argument("--correction-start", type=float, default=0.999)
    path.add_argument("--correction-power", type=float, default=correction_power,
                      help="Power of the delayed EAT schedule (default %(default)s)")

    model = parser.add_argument_group("energy model and derivatives")
    model.add_argument("--no-ema", action="store_true", help="Use online checkpoint weights instead of EMA")
    model.add_argument("--laplacian", choices=("exact", "hutchinson"), default=laplacian,
                       help="Trace estimator (default %(default)s)")
    model.add_argument("--laplacian-probes", type=int, default=DerivativeConfig.probes)
    model.add_argument("--probe-distribution", choices=("normal", "rademacher"), default=probe_distribution,
                       help="Hutchinson probe distribution (default %(default)s)")
    model.add_argument("--derivative-batch-size", type=int, default=DerivativeConfig.batch_size)

    smc = parser.add_argument_group("SMC and variance-controlling guidance")
    smc.add_argument("--particles", type=int, default=8192)
    smc.add_argument("--steps", type=int, default=1000)
    smc.add_argument("--grid-rho", type=float, default=SMCConfig.grid_rho)
    smc.add_argument("--ess-threshold", type=float, default=SMCConfig.ess_threshold)
    smc.add_argument("--vcg-ridge", type=float, default=SMCConfig.vcg_ridge)
    smc.add_argument("--no-vcg", action="store_true", help="Disable VCG for all selected methods")

    metrics = parser.add_argument_group("reference and evaluation")
    metrics.add_argument("--reference", type=Path, help="BAOAB reference for a single task")
    metrics.add_argument("--annealing-reference", type=Path)
    metrics.add_argument("--reward-reference", type=Path)
    metrics.add_argument("--mmd-bandwidth", type=float, default=5.0)
    metrics.add_argument("--mmd-features", type=int, default=MetricConfig.features)
    metrics.add_argument("--swd-projections", type=int, default=MetricConfig.projections)
    metrics.add_argument("--metric-seed", type=int, default=MetricConfig.seed)
    metrics.add_argument("--plot-bins", type=int, default=80)
    metrics.add_argument("--no-plots", action="store_true", help="Compute metrics without rendering figures")
    metrics.add_argument("--no-evaluation", action="store_true", help="Sample without references or metrics")

    runtime = parser.add_argument_group("runtime and output")
    runtime.add_argument("--device", default="auto")
    runtime.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    runtime.add_argument("--threads", type=int, default=1)
    runtime.add_argument("--log-every", type=int, default=100)
    runtime.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.particles < 2 or args.threads < 1 or args.log_every < 0:
        raise ValueError("require particles >= 2, threads >= 1, log-every >= 0")
    if not 0 < args.gamma < math.inf or not 0 <= args.reward_lambda_prime < math.inf:
        raise ValueError("gamma must be finite and positive; reward strength must be finite and nonnegative")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**63 - 10000 for seed in args.seeds):
        raise ValueError("seeds must be distinct and in [0, 2**63 - 10000)")
    if args.evaluate_only and args.no_evaluation:
        raise ValueError("--evaluate-only cannot be combined with --no-evaluation")
    if not args.no_evaluation and args.plot_bins < 2:
        raise ValueError("plot-bins must be >= 2")


def sampler_config(args, *, variance_correction=False) -> SMCConfig:
    return SMCConfig(
        steps=args.steps, grid_rho=args.grid_rho, ess_threshold=args.ess_threshold,
        vcg_ridge=args.vcg_ridge, use_vcg=not args.no_vcg,
        hutchinson_variance_correction=variance_correction,
    )
