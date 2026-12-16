#!/usr/bin/env python3
"""Compare EBFKC and FKC on analytic GMM annealing and reward tilting.

    python gmm.py --task both --method all
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
from torch import Tensor

from configs.gmm import (
    CORRECTION_START, build_parser, resolve_device, sampler_config, system_config, validate_args,
)
from evaluation.gmm import GMMResults
from evaluation.metrics import MetricConfig, evaluate
from methods.paths import EnergyPath, Schedule
from methods.potentials import METHODS, Method
from methods.smc import SMCConfig, sample_smc
from systems.gmm import GaussianMixture, QuadraticReward, make_gmms, reward_mixture, sample_power


@torch.no_grad()
def run_one(
    task: GMMTask, method: Method, initial: Tensor, reference: Tensor,
    *, sampler: SMCConfig, dynamics_rng: torch.Generator,
):
    """Choose the EAT/MIT path and EBFKC/FKC weights, then score the weighted particles."""
    path = EnergyPath(
        model=task.model,
        target=task.target,
        gamma=task.gamma,
        aligned=method.aligned,
        correction=task.correction,
        reward_schedule=task.reward_schedule,
        reward=task.reward,
    )

    if initial.is_cuda:
        torch.cuda.synchronize(initial.device)
    start = time.perf_counter()
    result = sample_smc(path, method.potential, initial, sampler, dynamics_rng)
    if initial.is_cuda:
        torch.cuda.synchronize(initial.device)
    seconds = time.perf_counter() - start

    metrics = evaluate(
        result.particles, result.log_weights, reference, task.target_energy, task.metric,
    )
    return result, metrics, seconds


@dataclass
class GMMTask:
    """The true target and the imperfect model shared by all four methods."""

    name: str
    target: GaussianMixture
    model: GaussianMixture
    gamma: float
    reward: QuadraticReward | None
    correction: Schedule
    reward_schedule: Schedule
    metric: MetricConfig

    def target_energy(self, x: Tensor) -> Tensor:
        """Return -gamma log p(x) for annealing or -log p(x) - reward(x) for tilting."""
        energy = self.gamma * self.target.energy(x)
        return energy if self.reward is None else energy - self.reward.value(x)

    def sample_reference(self, count: int, rng: torch.Generator) -> Tensor:
        """Draw from the powered mixture or the analytic Gaussian product for a quadratic reward."""
        if self.reward is None:
            return sample_power(self.target, self.gamma, count, rng)
        return reward_mixture(self.target, self.reward).sample(count, rng)


def prepare_task(name, target, model, args, metric_seed) -> GMMTask:
    gamma = args.gamma if name == "annealing" else 1.0
    reward = None
    if name == "reward":
        mean = target.means.new_full((target.dimension,), args.reward_mean)
        reward = QuadraticReward(mean, args.reward_variance)

    start = CORRECTION_START[name] if args.correction_start is None else args.correction_start
    return GMMTask(
        name=name, target=target, model=model, gamma=gamma, reward=reward,
        correction=Schedule(args.tau_min, args.tau_max, kind=args.correction_schedule,
                            start=start, power=args.correction_power),
        reward_schedule=Schedule(args.tau_min, args.tau_max, kind=args.reward_schedule),
        metric=MetricConfig(bandwidth=args.mmd_bandwidth, features=args.mmd_features,
                            projections=args.swd_projections, seed=metric_seed),
    )


@torch.no_grad()
def run(args) -> dict:
    validate_args(args)
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    system = system_config(args)
    sampler = sampler_config(args)
    target, model = make_gmms(system, device, getattr(torch, args.dtype))

    tasks = ("annealing", "reward") if args.task == "both" else (args.task,)
    methods = tuple(METHODS) if args.method == "all" else (args.method,)
    results = GMMResults(args, system, sampler, device)

    def rng(seed):
        return torch.Generator(device=device).manual_seed(seed)

    for name in tasks:
        offset = 0 if name == "annealing" else 10_000
        task = prepare_task(name, target, model, args, metric_seed=args.metric_seed + offset)
        reference_seed = args.reference_seed + offset
        reference = task.sample_reference(args.reference_samples, rng(reference_seed))

        for seed in args.seeds:
            base = seed + offset
            seeds = {
                "run": seed, "system": system.seed, "reference": reference_seed,
                "metrics": task.metric.seed, "initial": base, "dynamics": base + 100_000,
                "reference_baseline": base + 200_000, "final_resampling": base + 300_000,
            }
            # Start from the imperfect model at the largest noise level, raised to gamma.
            initial = sample_power(
                model.at_noise(args.tau_max), task.gamma, args.particles, rng(seeds["initial"]),
            )

            # Compare two independent reference sets to estimate finite-sample error.
            baseline = task.sample_reference(args.particles, rng(seeds["reference_baseline"]))
            uniform = baseline.new_full((len(baseline),), -math.log(len(baseline)))
            baseline_metrics = evaluate(baseline, uniform, reference, task.target_energy, task.metric)

            for method_name in methods:
                # Restart the same dynamics stream for a paired comparison.
                result, metrics, seconds = run_one(
                    task, METHODS[method_name], initial, reference,
                    sampler=sampler, dynamics_rng=rng(seeds["dynamics"]),
                )
                results.save(
                    task, method_name, result, seeds=seeds, reference=reference,
                    metrics=metrics, baseline_metrics=baseline_metrics, seconds=seconds,
                )
            results.plot_comparison(name, seed, reference)

    return results.finish()


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        run(args)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
