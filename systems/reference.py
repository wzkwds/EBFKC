"""DW4/LJ13 BAOAB reference generation and validated, legacy-compatible data I/O.

References are finite-step Langevin samples, not exact independent draws.
Chain IDs and collection steps allow downstream splits to keep chains intact.
"""

from __future__ import annotations

import json
import math
import os
import platform
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor

from .assets import file_sha256
from .dw import DoubleWell
from .lj import DISTANCE_REGULARIZATION, LennardJones
from .particles import task_system


ParticleSystem = DoubleWell | LennardJones


def _system_name(system: ParticleSystem) -> str:
    if not isinstance(system, (DoubleWell, LennardJones)):
        raise TypeError("reference system must be DoubleWell or LennardJones")
    return system.name


@dataclass(frozen=True)
class ReferenceConfig:
    num_samples: int = 8192
    num_chains: int = 8192
    burn_in: int = 100_000
    sample_interval: int = 50_000
    dt: float = 5e-4
    friction: float = 0.5
    seed: int = 42
    lj_init_noise: float = 0.03

    def __post_init__(self) -> None:
        for name in ("num_samples", "num_chains", "burn_in", "sample_interval", "seed"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if not 1 <= self.num_chains <= self.num_samples or self.sample_interval < 1 or self.burn_in < 0:
            raise ValueError("require 1 <= num_chains <= num_samples, sample_interval >= 1, burn_in >= 0")
        if not 0 < self.dt < math.inf or not 0 < self.friction < math.inf:
            raise ValueError("dt and friction must be finite and positive")
        if not 0 <= self.seed < 2**63:
            raise ValueError("seed must be in [0, 2**63)")
        if not 0 <= self.lj_init_noise < math.inf:
            raise ValueError("LJ initialization noise must be finite and nonnegative")


def reference_spec(
    base: ParticleSystem, task: str, config: ReferenceConfig, dtype: torch.dtype,
    *, gamma: float = 2.0, reward_lambda_prime: float = 0.5,
) -> dict:
    target = task_system(base, task, gamma=gamma, reward_lambda_prime=reward_lambda_prime)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("reference dtype must be float32 or float64")
    name = _system_name(base)
    physics = {"n_particles": target.particles, "spatial_dim": target.dimensions,
               "temperature": target.temperature, "lmbda": target.confinement,
               "dt": config.dt, "friction": config.friction}
    if isinstance(target, DoubleWell):
        physics.update({
            "a": target.a, "b": target.b, "c": target.c, "d_0": target.well_distance,
        })
    else:
        physics.update({
            "epsilon": target.epsilon, "sigma": target.sigma, "distance_floor": target.minimum_distance,
            "distance_regularization": DISTANCE_REGULARIZATION,
            "softened": False, "soft_lj_lambda": 1.0, "soft_lj_alpha_lj": 0.0,
            "soft_lj_beta": 1.0 / target.temperature, "soft_lj_cutoff": None,
        })
    prefix = "dw4" if name == "dw" else "lj13"
    spec = {
        "task": task,
        "distribution": f"{prefix}_reward_tilt_zero_com" if task == "reward" else f"{prefix}_canonical_zero_com",
        "base_system": asdict(base), f"{name}_config": physics,
        "sampling_config": {
            "num_samples": config.num_samples, "num_chains": config.num_chains,
            "burn_in": config.burn_in, "sample_interval": config.sample_interval, "seed_value": config.seed,
        },
        "data_shape": [target.particles, target.dimensions], "dtype": str(dtype),
        "integrator": "BAOAB", "collection_order": "round_major",
        "constraint": "zero_com_positions_velocities_and_noise",
    }
    if name == "lj":
        spec["system"] = name
        spec["initialization"] = {"name": "icosahedron", "noise_std": config.lj_init_noise}
    if task != "base":
        spec["base_true_temperature"] = base.temperature
    if task == "annealing":
        spec["gamma"] = gamma
    if task == "reward":
        spec["reward_lambda_prime"] = reward_lambda_prime
        spec["effective_harmonic_lambda"] = target.confinement
    return spec


def initial_positions(
    system: ParticleSystem, config: ReferenceConfig, generator: torch.Generator,
    device: torch.device, dtype: torch.dtype,
) -> Tensor:
    """Separated DW wells or the original LJ13 icosahedron with perturbations."""
    if isinstance(system, DoubleWell):
        square = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]], device=device, dtype=dtype)
        return system.project(1.5 * system.well_distance * (square + 0.1 * (
            torch.rand((config.num_chains, 4, 2), device=device, dtype=dtype, generator=generator) - 0.5
        )))
    _system_name(system)
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    vertices = torch.tensor([
        [0., 1., phi], [0., -1., phi], [0., 1., -phi], [0., -1., -phi],
        [1., phi, 0.], [-1., phi, 0.], [1., -phi, 0.], [-1., -phi, 0.],
        [phi, 0., 1.], [-phi, 0., 1.], [phi, 0., -1.], [-phi, 0., -1.],
    ], device=device, dtype=dtype) * (system.sigma / 2.0)
    cluster = torch.cat((vertices.new_zeros(1, 3), vertices))
    x = cluster[None].expand(config.num_chains, -1, -1).clone()
    if config.lj_init_noise:
        x += config.lj_init_noise * system.project(torch.randn(
            x.shape, device=device, dtype=dtype, generator=generator))
    return system.project(x)


@torch.no_grad()
def generate_reference(
    base: ParticleSystem, task: str, config: ReferenceConfig,
    *, gamma: float = 2.0, reward_lambda_prime: float = 0.5,
    device: torch.device = torch.device("cpu"), dtype: torch.dtype = torch.float64,
    progress: Callable[[dict], None] | None = None, log_every: int = 10_000,
) -> dict:
    """Integrate constrained underdamped Langevin dynamics and collect samples.

    Collection begins after burn_in + sample_interval steps. Each full round
    contains one sample from every chain; the last round may be truncated.
    """
    if log_every < 0:
        raise ValueError("log_every must be nonnegative")
    spec = reference_spec(base, task, config, dtype, gamma=gamma, reward_lambda_prime=reward_lambda_prime)
    target = task_system(base, task, gamma=gamma, reward_lambda_prime=reward_lambda_prime)
    generator = torch.Generator(device=device).manual_seed(config.seed)
    x = initial_positions(target, config, generator, device, dtype)
    velocity = target.project(torch.randn(x.shape, device=device, dtype=dtype, generator=generator))
    velocity *= math.sqrt(target.temperature)
    decay = math.exp(-config.friction * config.dt)
    noise_scale = math.sqrt(target.temperature * -math.expm1(-2.0 * config.friction * config.dt))
    rounds = math.ceil(config.num_samples / config.num_chains)
    total_steps = config.burn_in + rounds * config.sample_interval
    samples = torch.empty((config.num_samples, target.particles, target.dimensions), dtype=dtype)
    chain_ids = torch.empty(config.num_samples, dtype=torch.int64)
    collection_steps = torch.empty_like(chain_ids)
    force = target.physical_force(x)
    if not torch.isfinite(force).all() or not torch.isfinite(target.energy(x)).all():
        raise FloatingPointError("non-finite initial BAOAB energy or force; check initialization and dtype")
    started = time.perf_counter()
    collected = 0
    if progress is not None:
        progress({"event": "start", "task": task, "total_steps": total_steps, "device": str(device)})
    for step in range(1, total_steps + 1):
        velocity += 0.5 * config.dt * force
        x += 0.5 * config.dt * velocity
        noise = target.project(torch.randn(x.shape, device=device, dtype=dtype, generator=generator))
        velocity = decay * velocity + noise_scale * noise
        x += 0.5 * config.dt * velocity
        x = target.project(x)
        force = target.physical_force(x)
        velocity = target.project(velocity + 0.5 * config.dt * force)
        collecting = step > config.burn_in and (step - config.burn_in) % config.sample_interval == 0
        logging = log_every > 0 and step % log_every == 0
        if collecting or logging or step == total_steps:
            if not all(torch.isfinite(value).all() for value in (x, velocity, force)):
                raise FloatingPointError(f"non-finite BAOAB state at step {step}; reduce dt")
        if collecting:
            count = min(config.num_chains, config.num_samples - collected)
            samples[collected:collected + count] = x[:count].cpu()
            chain_ids[collected:collected + count] = torch.arange(count)
            collection_steps[collected:collected + count] = step
            collected += count
        if progress is not None and (logging or step == total_steps):
            progress({"event": "progress", "task": task, "step": step, "total_steps": total_steps,
                      "collected": collected, "elapsed_seconds": time.perf_counter() - started})
    energy = target.energy(samples)
    if not torch.isfinite(energy).all():
        raise FloatingPointError("non-finite reference energies; reduce dt or use float64")
    extra_stats = {}
    if isinstance(target, LennardJones):
        minimum = target.pair_distances(samples).min(1).values
        extra_stats = {"minimum_pair_distance": float(minimum.min()),
                       "mean_minimum_pair_distance": float(minimum.mean())}
    return {
        "format_version": 1, "samples": samples, "chain_ids": chain_ids,
        "collection_steps": collection_steps, "reference_spec": spec,
        "sampling_stats": {
            "device": str(device), "threads": torch.get_num_threads(),
            "total_steps": total_steps, "elapsed_seconds": time.perf_counter() - started,
            "energy_mean": float(energy.mean()), "energy_std": float(energy.std(unbiased=False)),
            "max_abs_center_of_mass": float(samples.mean(dim=1).abs().max()),
            "finite_samples": True,
            **extra_stats,
        },
    }


def save_reference(path: Path, payload: dict, *, overwrite: bool = False) -> dict:
    """Save a portable CPU payload and a human-readable provenance sidecar."""
    path = Path(path).expanduser()
    if path.exists() and not overwrite:
        raise FileExistsError(f"reference already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    manifest = {
        "sha256": file_sha256(path), "reference_spec": payload["reference_spec"],
        "sampling_stats": payload["sampling_stats"],
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "cuda": torch.version.cuda},
    }
    sidecar = path.with_suffix(path.suffix + ".json")
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write("\n")
    try:
        os.replace(temporary, sidecar)
    finally:
        temporary.unlink(missing_ok=True)
    return manifest


def load_reference(
    path: Path, base: ParticleSystem, task: str,
    *, gamma: float = 2.0, reward_lambda_prime: float = 0.5, include_sha256: bool = False,
) -> dict:
    """Load new or original-repository references, checking the requested physics.

    Training requests file_sha256 to reuse the sidecar check for exact resume.
    Legacy files lack chain labels; these are left absent, never guessed.
    A metadata-free tensor cannot establish which distribution was sampled.
    Old LJ files did not distinguish clamped distances from squared-distance
    offsets. Their compatibility is approximate, checked on stored samples and
    recorded separately; the original reference_spec is never rewritten.
    """
    path = Path(path).expanduser()
    sidecar = path.with_suffix(path.suffix + ".json")
    has_sidecar = sidecar.exists()
    digest = file_sha256(path) if has_sidecar or include_sha256 else None
    if has_sidecar and json.loads(sidecar.read_text())["sha256"] != digest:
        raise ValueError("reference file hash does not match its sidecar")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("reference_spec"), dict):
        raise ValueError("reference must contain samples and physical reference_spec metadata")
    if payload.get("format_version", 1) != 1:
        raise ValueError("unsupported reference format version")
    spec = payload["reference_spec"]
    name = _system_name(base)
    prefix = "dw4" if name == "dw" else "lj13"
    inferred_task = ("reward" if spec.get("distribution") == f"{prefix}_reward_tilt_zero_com"
                     else "annealing" if "gamma" in spec else "base")
    if spec.get("task", inferred_task) != task or inferred_task != task:
        raise ValueError(f"reference task does not match {task}")
    target = task_system(base, task, gamma=gamma, reward_lambda_prime=reward_lambda_prime)
    expected = reference_spec(base, task, ReferenceConfig(), torch.float64,
                              gamma=gamma, reward_lambda_prime=reward_lambda_prime)
    if spec.get("distribution") != expected["distribution"]:
        raise ValueError(f"reference distribution does not match {prefix.upper()}")
    if "system" in spec and spec["system"] != name:
        raise ValueError("reference system does not match")
    physics = spec.get(f"{name}_config", {})
    if not isinstance(physics, dict):
        raise ValueError("reference physics must be a dictionary")
    legacy_lj = name == "lj" and "format_version" not in payload and "base_system" not in spec
    for field, value in expected[f"{name}_config"].items():
        if field in {"dt", "friction"}:
            continue
        if legacy_lj and field not in physics and field in {
            "n_particles", "spatial_dim", "distance_regularization", "soft_lj_cutoff",
        }:
            continue
        actual = physics.get(field)
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            matches = (type(actual) in (int, float)
                       and math.isclose(actual, value, rel_tol=1e-12, abs_tol=1e-12))
        else:
            matches = field in physics and actual == value and type(actual) is type(value)
        if not matches:
            raise ValueError(f"reference physics mismatch: {field}")
    if name == "lj":
        if "beta" in physics and physics["beta"] != 1.0 / target.temperature:
            raise ValueError("reference physics mismatch: beta")
        if "r_star_sq" in physics and physics["r_star_sq"] != "r^2":
            raise ValueError("unsupported legacy LJ distance formula")
        if "pair_energy_form" in physics and physics["pair_energy_form"] != "4*epsilon*((sigma/r)^12 - (sigma/r)^6)":
            raise ValueError("unsupported legacy LJ pair energy")
    for field in ("gamma", "reward_lambda_prime", "base_true_temperature", "effective_harmonic_lambda"):
        # The old LJ reward spec records the unchanged target temperature only.
        if legacy_lj and task == "reward" and field == "base_true_temperature" and field not in spec:
            continue
        if field in expected and spec.get(field) != expected[field]:
            raise ValueError(f"reference task parameter mismatch: {field}")
    if "base_system" in spec and spec["base_system"] != asdict(base):
        raise ValueError("reference base system does not match")
    samples = payload.get("samples")
    if not isinstance(samples, Tensor) or samples.dtype not in (torch.float32, torch.float64):
        raise ValueError("reference samples must be float32 or float64 tensors")
    samples = target.coordinates(samples).contiguous()
    if not len(samples) or not torch.isfinite(samples).all():
        raise ValueError("reference samples must be nonempty and finite")
    if list(spec.get("data_shape", [])) != [base.particles, base.dimensions] or spec.get("dtype") != str(samples.dtype):
        raise ValueError("reference shape or dtype metadata is inconsistent")
    if spec.get("sampling_config", {}).get("num_samples") != len(samples):
        raise ValueError("reference sample count does not match metadata")
    tolerance = 64 * torch.finfo(samples.dtype).eps * max(1.0, float(samples.abs().max()))
    if float(samples.mean(dim=1).abs().max()) > tolerance:
        raise ValueError("reference coordinates must have zero center of mass")
    energies = target.energy(samples)
    if not torch.isfinite(energies).all():
        raise ValueError("reference target energies must be finite")
    validation = {}
    if name == "lj":
        validation = {"distance_regularization": DISTANCE_REGULARIZATION,
                      "compatibility": "explicit_matching_convention"}
        if legacy_lj and "distance_regularization" not in physics:
            # The two historical formulas differ negligibly on ordinary LJ13
            # samples, but not at collisions or for a larger distance floor.
            x = samples.double()
            squared = target.pair_distances(x).square().clamp_min(target.minimum_distance**2)
            ratio = (target.sigma**2 / squared).pow(3)
            clamped = (4.0 * target.epsilon * (ratio.square() - ratio)).sum(1)
            clamped += 0.5 * target.confinement * target.project(x).flatten(1).square().sum(1)
            clamped /= target.temperature
            offset = target.energy(x)
            difference = (clamped - offset).abs()
            relative = difference / (1.0 + offset.abs())
            if not torch.isfinite(relative).all() or (relative > 1e-8).any():
                raise ValueError("legacy LJ distance convention differs materially; regenerate the reference")
            validation.update(
                compatibility="legacy_approximate_on_stored_samples",
                source_distance_regularization="unrecorded_clamp_or_squared_distance_offset",
                max_energy_difference=float(difference.max()),
                max_scaled_energy_difference=float(relative.max()), scaled_energy_tolerance=1e-8,
            )
    if "log_weights" in payload:
        weights = payload["log_weights"]
        if weights.shape != (len(samples),) or not torch.isfinite(weights).all() or not torch.allclose(weights, weights[:1].expand_as(weights)):
            raise ValueError("BAOAB references must have uniform weights")
    labels = ("chain_ids", "collection_steps")
    if any(name in payload for name in labels):
        if not all(name in payload for name in labels):
            raise ValueError("chain IDs and collection steps must be provided together")
        sampling = spec["sampling_config"]
        for name in labels:
            values = payload[name]
            if not isinstance(values, Tensor) or values.shape != (len(samples),) or values.dtype != torch.int64:
                raise ValueError(f"invalid {name}")
        if (payload["chain_ids"] < 0).any() or (payload["chain_ids"] >= sampling["num_chains"]).any():
            raise ValueError("invalid chain IDs")
        elapsed = payload["collection_steps"] - sampling["burn_in"]
        if (elapsed <= 0).any() or (elapsed % sampling["sample_interval"] != 0).any():
            raise ValueError("invalid collection steps")
    payload["samples"] = samples
    if validation:
        payload["reference_validation"] = validation
    if include_sha256:
        payload["file_sha256"] = digest
    return payload
