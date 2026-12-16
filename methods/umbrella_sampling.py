"""Independent, checkpoint-backed molecular umbrella diffusion jobs."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import time

import torch

from .aldp import ALDPMoves, ALDPPath, MolecularMoveConfig
from .derivatives import DerivativeConfig, NeuralEnergy
from .geometry import ZeroCOM
from .lookahead import LookAheadConfig
from .paths import Schedule
from .potentials import METHODS
from .smc import SMCConfig, sample_smc
from .umbrella import UmbrellaReward, window_centers


def window_seed(system: str, seed: int, index: int) -> int:
    """Use matched initial streams across methods, independent of execution order."""
    key = f"{system}/{seed}/{index}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**63 - 1)


def schedules(config: dict, center: float) -> tuple[Schedule, Schedule]:
    """Ala-4 delays the umbrella restraint further for positive window centers."""
    tau_min, tau_max = config["sigma_min"], config["sigma_max"]
    correction = Schedule(
        tau_min, tau_max, kind="delayed", start=config["correction_start"], power=config["correction_power"],
    )
    reward_start = config["positive_reward_start"] if center > 0 else config["reward_start"]
    reward = Schedule(tau_min, tau_max, kind="delayed", start=reward_start, power=config["reward_power"])
    return correction, reward


def sampler_settings(config: dict):
    smc = SMCConfig(
        steps=config["steps"], grid_rho=config["grid_rho"], ess_threshold=config["ess_threshold"],
        vcg_ridge=config["vcg_ridge"], use_vcg=config["use_vcg"],
        hutchinson_variance_correction=config["hutchinson_variance_correction"],
        vcg_solve_float64=True, vcg_relative_ridge=False,
    )
    derivatives = DerivativeConfig(
        laplacian="hutchinson", probes=config["laplacian_probes"],
        probe_distribution=config["probe_distribution"], batch_size=config["derivative_batch_size"],
    )
    lookahead = LookAheadConfig(
        blend_sigma=config["blend_sigma"], spatial_fd_eps=config["spatial_fd_eps"],
        laplacian_probes=derivatives.probes,
    )
    return smc, derivatives, lookahead, MolecularMoveConfig(**config["moves"])


def sample_window(config, model, target, seed, index, device, log_every=100):
    """Return the weighted endpoint, including the full backbone and ancestry."""
    started = time.perf_counter()
    system, method_name = config["system"], config["method"]
    method = METHODS[method_name]
    center = float(window_centers(config["windows"])[index])
    correction, reward_schedule = schedules(config, center)
    reward = UmbrellaReward(
        atoms=tuple(config["cv_atoms"]), center=center, spring=config["spring"], temperature=config["temperature"],
    )
    geometry = ZeroCOM(config["atoms"], 3)
    smc, derivatives, lookahead, move_config = sampler_settings(config)
    stream = window_seed(system, seed, index)
    generator = torch.Generator(device=device).manual_seed(stream)
    probes = torch.Generator(device=device).manual_seed(stream + 1)
    neural = NeuralEnergy(model, geometry, derivatives, probes)
    path = ALDPPath(
        model=neural, target=target, gamma=1.0, geometry=geometry, lookahead=lookahead,
        aligned=method.aligned, potential=method.potential, use_vcg=smc.use_vcg,
        correction=correction, reward_schedule=reward_schedule, reward=reward,
    )
    hooks = ALDPMoves(path, move_config)
    initial = geometry.project(torch.randn(
        (config["particles"], geometry.dimension), dtype=getattr(torch, config["dtype"]),
        generator=generator, device=device)) * correction.tau_max
    label = f"{system} {method_name} seed {seed} window {index:02d}"

    def progress(step, ess):
        if log_every and (step == 1 or step == smc.steps or step % log_every == 0):
            elapsed = time.perf_counter() - started
            print(f"{label} step {step}/{smc.steps}, ESS={float(ess):.2f}, {elapsed:.1f}s", flush=True)

    result = sample_smc(path, method.potential, initial, smc, generator, progress, hooks=hooks)
    # A final resampling would discard the relative particle masses that MBAR needs.
    samples = target.coordinates(result.particles).cpu()
    backbone = target.phi_psi(samples.double()).reshape(len(samples), -1, 2)
    log_weights = result.log_weights.cpu().double().log_softmax(0)
    return {
        "system": system, "method": method_name, "seed": seed, "window_index": index,
        "window_seed": stream, "probe_seed": stream + 1, "center": center,
        "spring": reward.spring, "temperature": reward.temperature,
        "correction": asdict(correction), "reward_schedule": asdict(reward_schedule),
        "samples_nm": samples, "phi": backbone[..., 0], "psi": backbone[..., 1],
        "angles": backbone[:, -1, 0], "log_weights": log_weights,
        "ess": float(log_weights.exp().square().sum().reciprocal()),
        "root_ids": hooks.roots.cpu(), "root_ess": hooks.diagnostics["terminal_root_ess"],
        "parent_indices": hooks.parent_indices, "resampling_count": int(result.diagnostics["resampled"].sum()),
        "smc": result.diagnostics, "molecular": hooks.diagnostics, "physical_target": target.manifest,
        "device": str(device), "torch_version": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "seconds": time.perf_counter() - started,
    }
