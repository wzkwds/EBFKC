"""GMM experiment settings. Run `python gmm.py --help` for the available overrides."""

import argparse
import math
from pathlib import Path

import torch

from evaluation.metrics import MetricConfig
from methods.paths import Schedule
from methods.potentials import METHODS
from methods.smc import SMCConfig
from systems.gmm import GMMConfig


CORRECTION_START = {"annealing": 0.6, "reward": 0.5}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run GMM annealing and reward tilting with EBFKC or FKC on EAT or MIT.",
    )
    parser.add_argument("--task", choices=("annealing", "reward", "both"), default="both",
                        help="Target distribution (default %(default)s)")
    parser.add_argument("--method", choices=(*METHODS, "all"), default="ebfkc-eat",
                        help="Use all for a paired comparison (default %(default)s)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Sampling seeds (default %(default)s)")

    system = parser.add_argument_group("GMM and imperfect model")
    system.add_argument("--dimension", type=int, default=GMMConfig.dimension)
    system.add_argument("--components", type=int, default=GMMConfig.components)
    system.add_argument("--base-variance", type=float, default=GMMConfig.variance)
    system.add_argument("--mean-low", type=float, default=GMMConfig.mean_low)
    system.add_argument("--mean-high", type=float, default=GMMConfig.mean_high)
    system.add_argument("--mean-perturbation", type=float, default=GMMConfig.mean_perturbation,
                        help="Standard deviation of the error in each model mean")
    system.add_argument("--noise-bias", type=float, default=GMMConfig.noise_bias,
                        help="The model adds (1 + bias) * tau^2 to each component variance")
    system.add_argument("--system-seed", type=int, default=GMMConfig.seed)

    path = parser.add_argument_group("target and noise schedules")
    path.add_argument("--gamma", type=float, default=2.0, help="Annealing exponent (default %(default)s)")
    path.add_argument("--reward-mean", type=float, default=20.0)
    path.add_argument("--reward-variance", type=float, default=100.0)
    path.add_argument("--tau-min", type=float, default=Schedule.tau_min)
    path.add_argument("--tau-max", type=float, default=Schedule.tau_max)
    path.add_argument("--correction-schedule", choices=("delayed", "log", "linear"), default="delayed")
    path.add_argument("--correction-start", type=float,
                      help=f"Delayed EAT correction starts at {CORRECTION_START['annealing']} for annealing "
                           f"and {CORRECTION_START['reward']} for reward tilting by default")
    path.add_argument("--correction-power", type=float, default=Schedule.power)
    path.add_argument("--reward-schedule", choices=("log", "linear"), default="log")

    smc = parser.add_argument_group("SMC and variance-controlling guidance")
    smc.add_argument("--particles", type=int, default=8192, help="SMC population size (default %(default)s)")
    smc.add_argument("--steps", type=int, default=SMCConfig.steps, help="Noise steps (default %(default)s)")
    smc.add_argument("--grid-rho", type=float, default=SMCConfig.grid_rho)
    smc.add_argument("--ess-threshold", type=float, default=SMCConfig.ess_threshold)
    smc.add_argument("--vcg-ridge", type=float, default=SMCConfig.vcg_ridge)
    smc.add_argument("--no-vcg", action="store_true", help="Disable VCG for all selected methods")

    metrics = parser.add_argument_group("reference and evaluation")
    metrics.add_argument("--reference-samples", type=int, default=16384,
                         help="Independent target samples per task (default %(default)s)")
    metrics.add_argument("--reference-seed", type=int, default=1042)
    metrics.add_argument("--mmd-bandwidth", type=float, default=MetricConfig.bandwidth)
    metrics.add_argument("--mmd-features", type=int, default=MetricConfig.features)
    metrics.add_argument("--swd-projections", type=int, default=MetricConfig.projections)
    metrics.add_argument("--metric-seed", type=int, default=MetricConfig.seed)

    runtime = parser.add_argument_group("runtime and output")
    runtime.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    runtime.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    runtime.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    runtime.add_argument("--plot-axes", type=int, nargs=2, default=(0, 1))
    runtime.add_argument("--no-plots", action="store_true")
    runtime.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if min(args.particles, args.reference_samples) < 2 or args.threads < 1:
        raise ValueError("particles/reference-samples must be >= 2 and threads >= 1")
    seeds = [*args.seeds, args.reference_seed, args.metric_seed]
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("seeds must be distinct non-negative 32-bit integers")
    if (not 0 < args.gamma < math.inf or not math.isfinite(args.reward_mean)
            or not 0 < args.reward_variance < math.inf):
        raise ValueError("gamma/reward variance must be positive and reward parameters finite")
    if not args.no_plots and (
        len(set(args.plot_axes)) != 2 or min(args.plot_axes) < 0 or max(args.plot_axes) >= args.dimension
    ):
        raise ValueError("plot-axes must select two different valid coordinates; use --no-plots for 1-D")


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("supported devices are cpu and cuda")
    return device


def system_config(args: argparse.Namespace) -> GMMConfig:
    return GMMConfig(
        dimension=args.dimension, components=args.components, variance=args.base_variance,
        mean_low=args.mean_low, mean_high=args.mean_high, mean_perturbation=args.mean_perturbation,
        noise_bias=args.noise_bias, seed=args.system_seed,
    )


def sampler_config(args: argparse.Namespace) -> SMCConfig:
    return SMCConfig(
        steps=args.steps, grid_rho=args.grid_rho, ess_threshold=args.ess_threshold,
        vcg_ridge=args.vcg_ridge, use_vcg=not args.no_vcg,
    )
