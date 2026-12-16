"""Command-line settings for alanine dipeptide annealing."""

import argparse
from pathlib import Path

from evaluation.aldp import ALDPMetricConfig
from methods.aldp import MolecularMoveConfig
from methods.lookahead import LookAheadConfig
from methods.potentials import METHODS
from methods.smc import SMCConfig
from systems.torch_energy import add_energy_backend_arguments


ROOT = Path(__file__).resolve().parents[1]


def build_parser():
    parser = argparse.ArgumentParser(description="Run ALDP 800 K -> 300 K annealing with four VCG-SMC methods.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/aldp/aldp.json",
                        help="Portable input package produced by prepare_aldp.py")
    parser.add_argument("--evaluate-only", type=Path, nargs="+", metavar="RUN_DIR",
                        help="Reevaluate saved terminal samples without loading the EBM")
    parser.add_argument("--target-reference", type=Path, help="Relocated reference for evaluation-only")
    parser.add_argument("--method", choices=(*METHODS, "all"), default="ebfkc-eat")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])

    path = parser.add_argument_group("annealing path and derivatives")
    path.add_argument("--correction-start", type=float, default=0.999)
    path.add_argument("--correction-power", type=float, default=3.0)
    path.add_argument("--blend-sigma", type=float, default=0.008)
    path.add_argument("--spatial-fd-eps", type=float, default=LookAheadConfig.spatial_fd_eps)
    path.add_argument("--laplacian-probes", type=int, default=LookAheadConfig.laplacian_probes)
    path.add_argument("--probe-distribution", choices=("normal", "rademacher"), default="rademacher",
                      help="Hutchinson probe distribution (default %(default)s)")
    path.add_argument("--derivative-batch-size", type=int, default=512)

    smc = parser.add_argument_group("SMC and variance-controlling guidance")
    smc.add_argument("--particles", type=int, default=1000)
    smc.add_argument("--steps", type=int, default=1000)
    smc.add_argument("--grid-rho", type=float, default=SMCConfig.grid_rho)
    smc.add_argument("--ess-threshold", type=float, default=SMCConfig.ess_threshold)
    smc.add_argument("--vcg-ridge", type=float, default=SMCConfig.vcg_ridge)
    smc.add_argument("--no-vcg", action="store_true", help="Disable VCG for all selected methods")
    smc.add_argument("--hutchinson-variance-correction", action="store_true",
                     help="Enable the additional stochastic weight correction")

    moves = parser.add_argument_group("molecular moves")
    moves.add_argument("--no-alive-filter", action="store_true")
    moves.add_argument("--alive-cutoff-beta-u", type=float, default=MolecularMoveConfig.alive_cutoff_beta_u)
    moves.add_argument("--mala-interval", type=int, default=MolecularMoveConfig.mala_interval)
    moves.add_argument("--mala-steps", type=int, default=MolecularMoveConfig.mala_steps)
    moves.add_argument("--resampling-mala-steps", type=int, default=MolecularMoveConfig.resampling_mala_steps)
    moves.add_argument("--mala-step-size", type=float, default=MolecularMoveConfig.mala_step_size)
    moves.add_argument("--mala-beta-step-scale", type=float, default=MolecularMoveConfig.mala_beta_step_scale)
    moves.add_argument("--torsion-sweeps", type=int, default=MolecularMoveConfig.torsion_sweeps)
    moves.add_argument("--torsion-max-angle", type=float, default=MolecularMoveConfig.torsion_max_angle)

    metrics = parser.add_argument_group("evaluation")
    metrics.add_argument("--metric-samples", type=int, default=ALDPMetricConfig.samples)
    metrics.add_argument("--metric-seed", type=int, default=ALDPMetricConfig.seed)
    metrics.add_argument("--plot-bins", type=int, default=ALDPMetricConfig.bins)
    metrics.add_argument("--no-plots", action="store_true")

    runtime = parser.add_argument_group("energy backend, runtime and output")
    add_energy_backend_arguments(runtime)
    parser.set_defaults(energy_backend="torch")
    runtime.add_argument("--device", default="auto")
    runtime.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    runtime.add_argument("--threads", type=int, default=1)
    runtime.add_argument("--log-every", type=int, default=25)
    runtime.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser


def validate_args(parser, args):
    if args.particles < 2 or args.steps < 1 or args.threads < 1 or args.log_every < 0:
        parser.error("particles >= 2, steps/threads >= 1, and log-every >= 0 are required")
    if args.hutchinson_variance_correction and args.laplacian_probes < 2:
        parser.error("Hutchinson variance correction requires at least two probes")
    if args.target_reference and not args.evaluate_only:
        parser.error("--target-reference is only for --evaluate-only")
    ALDPMetricConfig(samples=args.metric_samples, seed=args.metric_seed, bins=args.plot_bins)


def sampler_config(args):
    return SMCConfig(
        steps=args.steps, grid_rho=args.grid_rho, ess_threshold=args.ess_threshold,
        vcg_ridge=args.vcg_ridge, use_vcg=not args.no_vcg,
        hutchinson_variance_correction=args.hutchinson_variance_correction,
        vcg_solve_float64=True, vcg_relative_ridge=False,
    )


def move_config(args):
    return MolecularMoveConfig(
        alive_filter=not args.no_alive_filter, alive_cutoff_beta_u=args.alive_cutoff_beta_u,
        mala_interval=args.mala_interval, mala_steps=args.mala_steps,
        resampling_mala_steps=args.resampling_mala_steps, mala_step_size=args.mala_step_size,
        mala_beta_step_scale=args.mala_beta_step_scale, torsion_sweeps=args.torsion_sweeps,
        torsion_max_angle=args.torsion_max_angle,
    )
