#!/usr/bin/env python3
"""Sample DW4 with a checkpoint-backed EBM and an ordinary zero-COM energy path."""

import argparse

from configs.particle import particle_parser, sampler_config, validate_args
from methods.particle_paths import ParticleEnergyPath
from methods.paths import Schedule
from particle_experiment import evaluate_existing, run_experiment
from systems.dw import DoubleWell


def run(args: argparse.Namespace) -> list[dict]:
    validate_args(args)
    if args.evaluate_only:
        return evaluate_existing(DoubleWell, args)

    system = DoubleWell()
    sampler = sampler_config(args)
    correction = Schedule(args.tau_min, args.tau_max, kind="delayed",
                          start=args.correction_start, power=args.correction_power)
    reward_schedule = Schedule(args.tau_min, args.tau_max, kind="linear")

    def build_path(model, method, *, gamma, reward):
        """Evaluate the DW potential and confinement reward at the current coordinates."""
        return ParticleEnergyPath(
            model=model, target=system, geometry=model.geometry,
            gamma=gamma, correction=correction, reward=reward, reward_schedule=reward_schedule,
            aligned=method.aligned, potential=method.potential, use_vcg=sampler.use_vcg,
        )

    return run_experiment(args, system, sampler, build_path)


def build_parser() -> argparse.ArgumentParser:
    return particle_parser(
        __doc__, tau_min=0.005, correction_power=3.0,
        laplacian="exact", probe_distribution="normal",
    )


if __name__ == "__main__":
    run(build_parser().parse_args())
