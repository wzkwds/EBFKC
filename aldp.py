#!/usr/bin/env python3
"""Run ALDP 800 K -> 300 K annealing with four VCG-SMC methods."""

import math
import time

import torch

from configs.aldp import build_parser, move_config, sampler_config, validate_args
from evaluation.aldp_results import ALDPResults, evaluate_saved, save_summary
from methods.aldp import ALDPMoves, ALDPPath
from methods.derivatives import DerivativeConfig, NeuralEnergy
from methods.geometry import ZeroCOM
from methods.lookahead import LookAheadConfig
from methods.paths import Schedule
from methods.potentials import METHODS
from methods.smc import sample_smc, systematic_resample
from systems.aldp_inputs import load_aldp_inputs


def sample_one(inputs, method_name, seed, args, device, dtype):
    """Run one paired trajectory with separate random streams for dynamics and traces."""
    method = METHODS[method_name]
    experiment = inputs.specification["experiment"]
    geometry = ZeroCOM(22, 3)
    sampler = sampler_config(args)
    schedule = Schedule(
        tau_min=experiment["sigma_min"], tau_max=experiment["sigma_max"], kind="delayed",
        start=args.correction_start, power=args.correction_power,
    )
    derivatives = DerivativeConfig(
        laplacian="hutchinson", probes=args.laplacian_probes,
        probe_distribution=args.probe_distribution, batch_size=args.derivative_batch_size,
    )
    lookahead = LookAheadConfig(
        blend_sigma=args.blend_sigma, spatial_fd_eps=args.spatial_fd_eps, laplacian_probes=args.laplacian_probes,
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    probes = torch.Generator(device=device).manual_seed(seed + 1)
    path = ALDPPath(
        model=NeuralEnergy(inputs.model, geometry, derivatives, probes),
        target=inputs.target, gamma=inputs.gamma, geometry=geometry,
        aligned=method.aligned, potential=method.potential, use_vcg=sampler.use_vcg,
        correction=schedule, reward_schedule=schedule, lookahead=lookahead,
    )
    moves = ALDPMoves(path, move_config(args))
    run = ALDPResults(inputs, args, method=method_name, seed=seed, device=device, sampler=sampler, moves=moves)

    def progress(step, ess):
        if step == 1 or step == sampler.steps or (args.log_every and step % args.log_every == 0):
            print(f"{method_name} step {step}/{sampler.steps}: ESS={float(ess):.1f}, "
                  f"elapsed={time.perf_counter() - started:.1f}s", flush=True)

    started = time.perf_counter()
    try:
        noise = torch.randn((args.particles, geometry.dimension), device=device, dtype=dtype, generator=generator)
        initial = geometry.project(noise) * (schedule.tau_max / math.sqrt(inputs.gamma))
        result = sample_smc(path, method.potential, initial, sampler, generator, progress, hooks=moves)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - started

        # Annealing metrics use equally weighted draws. Keep the weighted endpoint alongside them.
        indices = systematic_resample(result.log_weights, generator)
        samples = run.save_samples(result, indices, seconds)
        run.evaluate(samples)
    except Exception as error:
        run.record_failure(error)
    return run.finish()


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    torch.set_num_threads(args.threads)
    name = args.device
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    if args.evaluate_only:
        for source in args.evaluate_only:
            print(f"Saved evaluation: {evaluate_saved(source, args, device)}", flush=True)
        return

    dtype = getattr(torch, args.dtype)
    inputs = load_aldp_inputs(
        args.manifest, device=device, dtype=dtype, energy_backend=args.energy_backend,
        torch_energy_compile=args.torch_energy_compile, torch_energy_chunk_size=args.torch_energy_chunk_size,
    )
    methods = tuple(METHODS) if args.method == "all" else (args.method,)
    runs = []
    try:
        for method in methods:
            for seed in args.seeds:
                _, manifest = sample_one(inputs, method, seed, args, device, dtype)
                runs.append(manifest)
    finally:
        inputs.target.close()
    save_summary(args.output_dir, runs)
    if any(run["status"] != "complete" for run in runs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
