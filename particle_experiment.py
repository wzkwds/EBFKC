"""Shared checkpoint loading, paired sampling and offline evaluation for DW4 and LJ13."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from datetime import datetime
from zoneinfo import ZoneInfo

import torch

from evaluation.particle import (
    ParticleResults, evaluate_output, load_run_config, prepare_evaluation, reference_paths, save_samples,
)
from methods.derivatives import DerivativeConfig, NeuralEnergy
from methods.geometry import ZeroCOM
from methods.potentials import METHODS
from methods.smc import SMCConfig, sample_smc
from models.checkpoint import load_energy_model
from systems.assets import verify_release_asset
from systems.particles import ConfinementReward
from systems.reference import ParticleSystem


def run_one(path, initial, sampler, dynamics_rng, *, task, method, seed, log_every):
    """Time only the SMC trajectory. Evaluation uses the resulting weighted particles."""
    def progress(step, ess):
        if log_every and (step % log_every == 0 or step == sampler.steps):
            print(json.dumps({
                "event": "progress", "task": task, "method": method, "seed": seed,
                "step": step, "ess": float(ess),
            }), flush=True)

    if initial.is_cuda:
        torch.cuda.synchronize(initial.device)
    start = time.perf_counter()
    result = sample_smc(path, path.potential, initial, sampler, dynamics_rng, progress)
    if initial.is_cuda:
        torch.cuda.synchronize(initial.device)
    return result, time.perf_counter() - start


def run_experiment(
    args: argparse.Namespace, system: ParticleSystem, sampler: SMCConfig, build_path, *, path_metadata=None,
) -> list[dict]:
    """Share the model and initial population across the requested methods."""
    torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    dtype = getattr(torch, args.dtype)
    geometry = ZeroCOM(system.particles, system.dimensions)
    derivatives = DerivativeConfig(
        laplacian=args.laplacian, probes=args.laplacian_probes,
        probe_distribution=args.probe_distribution, batch_size=args.derivative_batch_size,
    )
    tasks, evaluations = prepare_tasks(args, system)
    methods = tuple(METHODS) if args.method == "all" else (args.method,)
    model, checkpoint = load_model(args, system, device, dtype)
    settings = {
        **(path_metadata or {}), "checkpoint": checkpoint, "sampler": asdict(sampler),
        "derivatives": asdict(derivatives), "device": str(device), "dtype": args.dtype, "threads": args.threads,
        "geometry": {"dimension": geometry.dimension, "effective_dimension": geometry.effective_dimension,
                     "constraint": "zero_com"},
    }

    def rng(seed):
        return torch.Generator(device=device).manual_seed(seed)

    with ParticleResults(args.output_dir, system.name, _stamp()) as results:
        for task, task_config in tasks.items():
            gamma = task_config["gamma"]
            reward = ConfinementReward(system, args.reward_lambda_prime) if task == "reward" else None
            evaluation = evaluations.get(task)

            for seed in args.seeds:
                seeds = sampling_seeds(task, seed)
                noise = torch.randn((args.particles, system.dimension), device=device, dtype=dtype,
                                    generator=rng(seeds["initial"]))
                initial = geometry.project(noise) * (args.tau_max / math.sqrt(gamma))

                for name in methods:
                    # Restart both streams for each method to keep comparisons paired.
                    energy = NeuralEnergy(model, geometry, derivatives, rng(seeds["probes"]))
                    path = build_path(energy, METHODS[name], gamma=gamma, reward=reward)
                    config = run_config(settings, task_config, name, path, seeds, evaluation)
                    output = results.start(config, seed)

                    result, seconds = run_one(
                        path, initial, sampler, rng(seeds["dynamics"]),
                        task=task, method=name, seed=seed, log_every=args.log_every,
                    )
                    data = save_samples(output, system, result, rng(seeds["terminal_resampling"]))
                    results.sampled(result, seconds)
                    metrics = None
                    if evaluation is not None:
                        metrics = evaluate_output(output, output, config, evaluation, args, data=data)
                    results.complete(metrics)

    return results.runs


def prepare_tasks(args, system):
    """Validate all requested reference distributions before loading the EBM or creating outputs."""
    names = ("annealing", "reward") if args.task == "both" else (args.task,)
    tasks = {
        name: {
            "system_name": system.name, "system": asdict(system), "task": name, "particles": args.particles,
            "gamma": args.gamma if name == "annealing" else 1.0,
            "reward_lambda_prime": args.reward_lambda_prime if name == "reward" else None,
        }
        for name in names
    }
    evaluations = {}
    if not args.no_evaluation:
        paths = reference_paths(system.name, args, names)
        for name in names:
            evaluations[name] = prepare_evaluation(type(system), args, paths[name], tasks[name])
    return tasks, evaluations


def load_model(args, system, device, dtype):
    checkpoint = args.checkpoint.expanduser().resolve()
    verify_release_asset(checkpoint)
    model, payload = load_energy_model(
        checkpoint, device=device, dtype=dtype, use_ema=not args.no_ema,
        expected_system=system.name, expected_shape=(system.particles, system.dimensions),
    )
    levels = payload["noise_levels"]
    return model, {
        "path": str(checkpoint), "ema": not args.no_ema, "step": payload.get("step"),
        "model": payload["config"]["model"], "sigma_floor": model.sigma_floor,
        "training_noise_range": [float(levels.min()), float(levels.max())],
    }


def sampling_seeds(task: str, seed: int) -> dict[str, int]:
    base = seed + (1000 if task == "reward" else 0)
    return {"initial": base, "dynamics": base + 2000, "probes": base + 4000, "terminal_resampling": base + 6000}


def run_config(settings, task, name, path, seeds, evaluation):
    return {
        **settings, **task, "method": name, "seeds": seeds,
        "correction_schedule": asdict(path.correction), "reward_schedule": asdict(path.reward_schedule),
        "weight_potential": path.potential, "vcg_potential": path.potential if path.use_vcg else None,
        "model_fp_residual_in_weights": path.potential == "ebfkc", "target_correction": path.aligned,
        "evaluation": evaluation["metadata"] if evaluation is not None else {"enabled": False},
    }


def _stamp() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")


def evaluate_existing(system_type: type[ParticleSystem], args: argparse.Namespace) -> list[dict]:
    """Replay saved weights and coordinates without constructing the model or sampler."""
    torch.set_num_threads(args.threads)
    sources = [path.expanduser().resolve() for path in args.evaluate_only]
    configs = [load_run_config(source) for source in sources]
    paths = reference_paths(system_type.name, args, tuple(config["task"] for config in configs))
    # Validate all reference/task combinations before producing any new artifacts.
    contexts = [prepare_evaluation(system_type, args, paths[config["task"]], config) for config in configs]
    stamp = _stamp()
    rows = []
    for source, config, context in zip(sources, configs, contexts):
        output = source / f"evaluation_{stamp}"
        metrics = evaluate_output(source, output, config, context, args)
        row = {"task": config["task"], "method": config["method"], "directory": str(output), "metrics": metrics}
        rows.append(row)
        print(json.dumps({"event": "evaluated", **row}), flush=True)
    return rows
