"""300 K molecular assets for sampling and independent PMF evaluation."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import pickle

import torch

from methods.free_energy_profile import free_energy_profile
from models.checkpoint import load_energy_model
from .aldp import AlanineDipeptide
from .aldp_spec import RNE_PHYSICAL_SYSTEM, validate_rne_physics
from .ala4 import ALA4_PDB, AlanineTetrapeptide
from .ala4_spec import ALA4_PHYSICAL_SYSTEM, PDB_SHA256
from .openmm_energy import K_BOLTZMANN_KJ_PER_MOL_K
from .assets import file_sha256, release_manifest
from .torch_energy import with_energy_backend


ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = {"aldp": AlanineDipeptide, "ala4": AlanineTetrapeptide}
CUSTOM_CHECKPOINT_SOURCES = {"aldp": "custom", "ala4": "train_ebm.py"}
REFERENCES = {
    "aldp": ("umbrella_md", Path("data/aldp_umbrella_300K.pt"), RNE_PHYSICAL_SYSTEM),
    "ala4": ("opes", Path("data/ala4_opes_300K.pt"), ALA4_PHYSICAL_SYSTEM),
}


def preset(system: str) -> dict:
    if system not in SYSTEMS:
        raise ValueError("expected aldp or ala4")
    data = json.loads((ROOT / "configs" / f"{system}_free_energy.json").read_text(encoding="utf-8"))
    if (data["system"] != system or data["atoms"] != SYSTEMS[system].num_atoms
            or data["temperature"] != 300. or data["constraints"] != "none"):
        raise ValueError(f"incompatible molecular preset for {system}")
    # Expand the same asset records that earlier runs included in their window identities.
    release = release_manifest()
    data["source_revision"] = release["source_revision"]
    data["assets"] = {
        role: {"path": name, **release["files"][name]} for role, name in data["assets"].items()
    }
    return data


def checked_asset(asset: dict, override: Path | None = None) -> Path:
    path = override.expanduser() if override is not None else ROOT / asset["path"]
    if file_sha256(path) != asset["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def _validate_custom_checkpoint(payload: dict, spec: dict) -> None:
    if spec["system"] == "aldp":
        config = payload["config"]
        temperature = config.get("train_temperature")
        if temperature is None:
            # Older RNE models store the temperature in the trajectory metadata.
            stats = payload.get("data_statistics", {}).get("legacy_data_stats", {})
            metadata = stats.get("metadata", {}).get("metadata_json", "{}")
            temperature = json.loads(metadata).get("target_temperature_k")
        if temperature != spec["temperature"]:
            raise ValueError("Ala-2 free energy requires a 300 K checkpoint")
        if "physical_system" in config:
            validate_rne_physics(config["physical_system"])
        if config.get("coordinate_unit", "nanometer") != spec["coordinate_unit"]:
            raise ValueError("Ala-2 checkpoint coordinates must be in nanometers")
        if config.get("reference_chirality_sign", spec["chirality"][0]) != spec["chirality"][0]:
            raise ValueError("Ala-2 checkpoint chirality does not match the sampling preset")
    else:
        from .ala4_spec import validate_training_checkpoint

        if payload.get("training_state", {}).get("version") != 1:
            raise ValueError("custom Ala-4 checkpoints must come from train_ebm.py")
        validate_training_checkpoint(payload)
    sampling = spec.get("sampling", spec)
    levels = payload["noise_levels"]
    if (float(levels[0]) > sampling["sigma_min"] * (1 + 1e-6)
            or float(levels[-1]) < sampling["sigma_max"] * (1 - 1e-6)):
        raise ValueError("training noise levels must cover the free-energy sampling grid")


def checkpoint_asset(spec: dict, path: Path | None) -> dict:
    """Record the selected weights so resumed windows use the same model."""
    released = spec["assets"]["checkpoint"]
    system = spec["system"]
    if path is None:
        if system == "ala4":
            return released
        path = ROOT / released["path"]
    path = path.expanduser().resolve()
    digest = file_sha256(path)
    if digest == released["sha256"]:
        return released
    # Reject incompatible inputs before publishing an immutable run directory.
    try:
        _, payload = load_energy_model(path, dtype=torch.float32, expected_system=system,
                                       expected_shape=(spec["atoms"], 3))
    except (EOFError, pickle.UnpicklingError, RuntimeError) as error:
        raise ValueError(f"invalid {system} checkpoint at {path}") from error
    _validate_custom_checkpoint(payload, spec)
    return {"source": CUSTOM_CHECKPOINT_SOURCES[system], "path": str(path), "sha256": digest}


def load_reference(config: dict, override: Path | None = None) -> dict | None:
    """Reconstruct the MD reference independently of the diffusion windows."""
    system = config["system"]
    method, default, physics = REFERENCES[system]
    path = default if override is None else override.expanduser()
    if override is None and not path.exists():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, pickle.UnpicklingError, RuntimeError) as error:
        raise ValueError(f"invalid MD reference: {path}") from error
    metadata = payload.get("metadata") if isinstance(payload, dict) else None
    expected = {"system": system, "method": method, "temperature_k": config["temperature"],
                "constraints": config["constraints"], "cv": config["cv"], "physical_system": physics}
    if not isinstance(metadata, dict) or any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{path} does not match the {system} {method} reference settings")
    angles, log_weights = payload.get("angles"), payload.get("log_weights")
    if (not all(isinstance(x, torch.Tensor) and x.is_floating_point() and x.ndim == 1
                and x.numel() and torch.isfinite(x).all() for x in (angles, log_weights))
            or angles.shape != log_weights.shape):
        raise ValueError(f"{path} requires one finite angle and log weight per frame")
    profile, delta = free_energy_profile(
        angles.double().numpy(), log_weights.double().numpy(), system,
        K_BOLTZMANN_KJ_PER_MOL_K * config["temperature"])
    return {"grid": profile["grid"], "free_energy_kj_mol": profile["free_energy_kj_mol"],
            "delta_f_kj_mol": delta,
            "source": {"method": method, "path": str(path.resolve()), "sha256": file_sha256(path),
                       "frames": angles.numel()}}


@contextmanager
def sampling_inputs(config: dict, device: torch.device, checkpoint: Path | None = None):
    """Initialize the model and physical backend once across all windows."""
    system = config["system"]
    assets = config["assets"]
    if system == "ala4":
        # The target checks the exact bytes it parses. Bind the manifest to that file.
        structure = assets["structure"]
        if ROOT / structure["path"] != ALA4_PDB or structure["sha256"] != PDB_SHA256:
            raise ValueError("Ala-4 structure does not match the pinned PDB")
    model, payload = load_energy_model(
        checked_asset(assets["checkpoint"], checkpoint), device=device,
        dtype=getattr(torch, config["dtype"]), use_ema=True,
        expected_system=system, expected_shape=(config["atoms"], 3))
    if assets["checkpoint"]["source"] == CUSTOM_CHECKPOINT_SOURCES[system]:
        _validate_custom_checkpoint(payload, config)
    target = SYSTEMS[system](payload["config"]["model"], temperature=config["temperature"])
    try:
        if system == "aldp":
            # Positive oriented N, C, CB volume in the RNE 300 K conformations.
            target.reference_chirality_sign = config["chirality"][0]
        elif list(target.reference_chirality_sign) != config["chirality"]:
            raise ValueError("Ala-4 reference chirality mismatch")
        phi = target.phi if system == "aldp" else target.phi[-1]
        if tuple(config["cv_atoms"]) != phi.atoms:
            raise ValueError("umbrella angle does not match the molecular topology")
        target = with_energy_backend(target, config["energy_backend"],
                                     compile=config["torch_energy_compile"],
                                     chunk_size=config["torch_energy_chunk_size"])
        yield model, target
    finally:
        target.close()
