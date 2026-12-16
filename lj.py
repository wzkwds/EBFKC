#!/usr/bin/env python3
"""Sample LJ13 with denoised look-ahead and independent correction and reward schedules."""

import argparse
from dataclasses import asdict

from configs.particle import particle_parser, sampler_config, validate_args
from methods.lookahead import DenoisedLookAheadParticlePath, LookAheadConfig
from methods.paths import Schedule
from particle_experiment import evaluate_existing, run_experiment
from systems.lj import DISTANCE_REGULARIZATION, LennardJones


def run(args: argparse.Namespace) -> list[dict]:
    validate_args(args)
    if args.evaluate_only:
        return evaluate_existing(LennardJones, args)

    system = LennardJones()
    correction = Schedule(args.tau_min, args.tau_max, kind="delayed",
                          start=args.correction_start, power=args.correction_power)
    reward_schedule = Schedule(args.tau_min, args.tau_max, kind="delayed",
                               start=args.reward_start, power=args.reward_power)
    lookahead = LookAheadConfig(
        blend_sigma=args.blend_sigma, spatial_fd_eps=args.spatial_fd_eps,
        laplacian_probes=args.lookahead_laplacian_probes,
    )
    if not args.tau_min < lookahead.blend_sigma <= args.tau_max:
        raise ValueError("look-ahead blend sigma must lie in (tau_min, tau_max]")

    # The variance estimate needs multiple shared probes at every noise level.
    correct_variance = args.laplacian == "hutchinson" and not args.no_hutchinson_variance_correction
    if correct_variance and min(args.laplacian_probes, lookahead.laplacian_probes) < 2:
        raise ValueError("Hutchinson variance correction requires at least two base and look-ahead probes")
    sampler = sampler_config(args, variance_correction=correct_variance)

    def build_path(model, method, *, gamma, reward):
        """Map the LJ residual and reward through the denoiser before taking derivatives."""
        return DenoisedLookAheadParticlePath(
            model=model, target=system, geometry=model.geometry, lookahead=lookahead,
            gamma=gamma, correction=correction, reward=reward, reward_schedule=reward_schedule,
            aligned=method.aligned, potential=method.potential, use_vcg=sampler.use_vcg,
        )

    return run_experiment(args, system, sampler, build_path, path_metadata={
        "distance_regularization": DISTANCE_REGULARIZATION,
        "path_variant": DenoisedLookAheadParticlePath.path_variant,
        "lookahead": asdict(lookahead),
    })


def build_parser() -> argparse.ArgumentParser:
    parser = particle_parser(
        __doc__, tau_min=0.01, correction_power=4.0,
        laplacian="hutchinson", probe_distribution="rademacher",
    )
    group = parser.add_argument_group("LJ denoised look-ahead")
    group.add_argument("--reward-start", type=float, default=0.999)
    group.add_argument("--reward-power", type=float, default=2.0)
    group.add_argument("--blend-sigma", type=float, default=LookAheadConfig.blend_sigma,
                       help="Start blending the denoiser into the identity down to tau_min")
    group.add_argument("--spatial-fd-eps", type=float, default=LookAheadConfig.spatial_fd_eps,
                       help="Centered-difference step for mapped Hessian-vector products")
    group.add_argument("--lookahead-laplacian-probes", type=int, default=LookAheadConfig.laplacian_probes,
                       help="Shared probes when a mapped residual or reward is active")
    group.add_argument("--no-hutchinson-variance-correction", action="store_true",
                       help="Disable the Gaussian weight correction for stochastic traces")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
