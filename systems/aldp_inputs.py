"""Pinned ALDP annealing inputs, independent of the original repository layout."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch

from models.checkpoint import atom_topology, load_energy_model
from models.edm import EDMEnergyModel
from .aldp import AlanineDipeptide, reference_chirality
from .aldp_spec import RNE_PHYSICAL_SYSTEM, RNE_TOPOLOGY, validate_rne_physics
from .assets import file_sha256, release_manifest
from .torch_energy import BatchedTorchEnergy, with_energy_backend


DEFAULT_PRESET = Path(__file__).resolve().parents[1] / "configs/aldp_annealing.json"
ROLES = ("checkpoint", "base_reference", "target_reference")


def annealing_preset() -> dict:
    """Expand the bundled preset. Prepared packages already carry their own identities."""
    spec = json.loads(DEFAULT_PRESET.read_text(encoding="utf-8"))
    files = release_manifest()["files"]
    for asset in [*spec["assets"].values(), *spec.get("initialization_checkpoints", [])]:
        name = asset["path"].removeprefix("../")
        if "sha256" not in asset:
            asset.update(files[name])
    return spec


def load_aldp_reference(
    path: Path, model_config: dict | None = None, *, temperature: float,
    physical_system: dict | None = None, expected_sha256: str | None = None,
) -> dict:
    """Validate molecular data and center it without changing frame order.

    With physical_system supplied, require pinned RNE data or explicit molecular
    provenance. Legacy inference also validates the enclosing manifest's hashes.
    Topology and temperature alone cannot identify a force field.
    No thinning, shuffling, chirality folding, or fabricated chain IDs are applied.
    """
    digest = file_sha256(path) if expected_sha256 is not None or physical_system is not None else None
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"reference SHA-256 does not match the pinned ALDP input: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not {"samples", "atom_types", "adjacency", "metadata"} <= payload.keys():
        raise ValueError("ALDP reference requires samples, atom_types, adjacency, and metadata")
    x, metadata = payload["samples"], payload["metadata"]
    if (not isinstance(x, torch.Tensor) or x.dtype not in (torch.float32, torch.float64)
            or x.ndim != 3 or tuple(x.shape[1:]) != (22, 3) or len(x) == 0 or not torch.isfinite(x).all()):
        raise ValueError("ALDP reference samples must be nonempty finite [N, 22, 3] coordinates")
    if not isinstance(metadata, dict) or metadata.get("system") != "aldp":
        raise ValueError("reference system must be aldp")
    stored_temperature = metadata.get("temperature_k")
    if not isinstance(stored_temperature, (int, float)) or not math.isclose(stored_temperature, temperature, rel_tol=1e-8):
        raise ValueError("reference temperature does not match its annealing role")
    units = [metadata[key] for key in ("coordinate_unit", "coordinate_units") if key in metadata]
    if not units or any(unit not in {"nanometer", "nanometers", "nm"} for unit in units):
        raise ValueError("ALDP reference coordinates must be in nanometers")
    if metadata.get("num_frames", len(x)) != len(x):
        raise ValueError("reference frame count disagrees with metadata")
    labels, adjacency = atom_topology(RNE_TOPOLOGY if model_config is None else model_config)
    reference_labels, reference_adjacency = atom_topology({
        "num_nodes": 22, "atom_types": payload["atom_types"], "adjacency": payload["adjacency"],
    })
    if not torch.equal(reference_labels, labels):
        raise ValueError("reference atom order does not match checkpoint")
    if not torch.equal(reference_adjacency, adjacency):
        raise ValueError("reference bond graph does not match checkpoint")
    if "bonds" in metadata:
        _, declared = atom_topology({"num_nodes": 22, "atom_types": labels, "bonds": metadata["bonds"]})
        if not torch.equal(declared, adjacency):
            raise ValueError("reference metadata bonds do not match checkpoint")
    payload["samples"] = x - x.mean(dim=1, keepdim=True)
    if physical_system is not None:
        validate_rne_physics(physical_system)
        canonical_labels, canonical_adjacency = atom_topology(RNE_TOPOLOGY)
        if not torch.equal(labels, canonical_labels) or not torch.equal(adjacency, canonical_adjacency):
            raise ValueError("reference topology does not match the RNE ALDP atom order")
        if {"weights", "log_weights"} & payload.keys():
            raise ValueError("RNE ALDP training requires unweighted canonical references")
        preset = annealing_preset()
        pinned = any(digest == preset["assets"][role]["sha256"] for role in ("base_reference", "target_reference"))
        declared = metadata.get("physical_system")
        if declared is not None:
            validate_rne_physics(declared)
        elif not pinned:
            raise ValueError("unrecognized ALDP reference requires explicit physical_system metadata")
        for field in ("constraints", "constraint_mode"):
            if field in metadata and metadata[field] not in ("none", "unconstrained"):
                raise ValueError("RNE ALDP reference must have no bond constraints")
        payload["reference_validation"] = {
            "physical_system": RNE_PHYSICAL_SYSTEM.copy(),
            "physics_source": "pinned_rne_reference" if pinned else "explicit_reference_metadata",
            "sha256": digest, "reference_chirality_sign": reference_chirality(payload["samples"]),
            "coordinate_unit": "nanometer", "translation_constraint": "unweighted_zero_com",
        }
    return payload


def validate_training_checkpoint(path: Path, payload: dict, temperature: float) -> None:
    """Check new training provenance, or recognize an exact legacy RNE initializer."""
    config = payload["config"]
    if config.get("system") != "aldp":
        raise ValueError("checkpoint system must be aldp")
    if config.get("physical_system") is None:
        preset = annealing_preset()
        checkpoint = preset["assets"]["checkpoint"]
        known = {item["sha256"] for item in preset.get("initialization_checkpoints", [])}
        known.update((checkpoint["sha256"], checkpoint.get("source_sha256")))
        if (file_sha256(path) not in known
                or temperature != preset["experiment"]["train_temperature"]):
            raise ValueError("legacy ALDP checkpoint lacks verified physics/training temperature; use a pinned RNE initializer")
        return
    validate_rne_physics(config["physical_system"])
    if config.get("train_temperature") != temperature:
        raise ValueError("checkpoint training temperature does not match the base reference")
    if config.get("coordinate_unit") != "nanometer":
        raise ValueError("checkpoint coordinates must be in nanometers")


def _read_references(paths, specification, config):
    experiment, assets = specification["experiment"], specification["assets"]
    physics = config.get("physical_system") if "train_temperature" in config else None

    def read(role, temperature):
        asset = assets[role]
        data = load_aldp_reference(paths[role], config["model"], temperature=temperature,
                                   physical_system=physics, expected_sha256=asset.get("sha256"))
        if asset.get("frames", len(data["samples"])) != len(data["samples"]):
            raise ValueError(f"{role} frame count disagrees with manifest")
        sign = (data["reference_validation"]["reference_chirality_sign"] if physics is not None
                else reference_chirality(data["samples"]))
        return data, sign

    base, sign = read("base_reference", experiment["train_temperature"])
    target, target_sign = read("target_reference", experiment["target_temperature"])
    if target_sign != sign or config.get("reference_chirality_sign", sign) != sign:
        raise ValueError("checkpoint, base, and target references must have the same chirality")
    return base, target, sign


def _training_assets(checkpoint, base_reference, target_reference, **model_options):
    checkpoint = Path(checkpoint).expanduser().resolve()
    model, payload = load_energy_model(checkpoint, expected_system="aldp", expected_shape=(22, 3), **model_options)
    if payload.get("training_state", {}).get("version") != 1:
        raise ValueError("--from-training requires a train_ebm.py checkpoint")
    config = payload["config"]
    temperature = config.get("train_temperature")
    if not isinstance(temperature, (int, float)) or not 0 < temperature < math.inf:
        raise ValueError("training checkpoint must declare its temperature")
    validate_training_checkpoint(checkpoint, payload, temperature)
    original = config["data"]["training_reference"]
    if "reference_chirality_sign" not in config or original.get("sha256") is None:
        raise ValueError("training checkpoint must declare its reference chirality and SHA-256")
    paths = {
        "checkpoint": checkpoint,
        "base_reference": Path(base_reference or original["path"]).expanduser().resolve(),
        "target_reference": Path(target_reference).expanduser().resolve(),
    }
    spec = {
        "format_version": 1,
        "experiment": {"system": "aldp", "task": "annealing", "train_temperature": temperature,
                       "target_temperature": 300., "coordinate_unit": "nanometer", "data_shape": [22, 3],
                       "physical_system": config["physical_system"], "use_ema": True,
                       "sigma_min": float(payload["noise_levels"][0]), "sigma_max": float(payload["noise_levels"][-1])},
        "assets": {
            "checkpoint": {"path": str(checkpoint), "sha256": file_sha256(checkpoint)},
            "base_reference": {"path": str(paths["base_reference"]), "sha256": original["sha256"]},
            "target_reference": {"path": str(paths["target_reference"])},
        },
        "training": {"step": payload["step"], "completed_epochs": payload["training_state"]["completed_epochs"],
                     "split_mode": config["data"]["split_mode"]},
        "acquisition": {"kind": "training_checkpoint", "entrypoint": "prepare_aldp.py --from-training"},
    }
    base, target, sign = _read_references(paths, spec, config)
    for role, data in (("base_reference", base), ("target_reference", target)):
        spec["assets"][role].update(sha256=data["reference_validation"]["sha256"], frames=len(data["samples"]))
    return spec, paths, model, payload, (base, target, sign)


def training_manifest(checkpoint: Path, base_reference: Path | None, target_reference: Path) -> dict:
    """Describe validated training inputs without constructing an OpenMM system."""
    return _training_assets(checkpoint, base_reference, target_reference)[0]


@dataclass
class ALDPInputs:
    model: EDMEnergyModel
    checkpoint: dict
    target: AlanineDipeptide | BatchedTorchEnergy
    base_reference: dict
    target_reference: dict
    specification: dict
    paths: dict[str, Path]

    @property
    def gamma(self) -> float:
        experiment = self.specification["experiment"]
        return experiment["train_temperature"] / experiment["target_temperature"]


def _validate_experiment(specification):
    if specification.get("format_version") != 1:
        raise ValueError("unsupported ALDP input manifest version")
    experiment = specification["experiment"]
    if (experiment.get("system"), experiment.get("task"), experiment.get("coordinate_unit"),
            experiment.get("data_shape")) != ("aldp", "annealing", "nanometer", [22, 3]):
        raise ValueError("manifest must describe ALDP annealing in nanometers")
    for key in ("train_temperature", "target_temperature", "sigma_min", "sigma_max"):
        if not 0 < experiment[key] < math.inf:
            raise ValueError(f"{key} must be finite and positive")
    if experiment["sigma_min"] >= experiment["sigma_max"]:
        raise ValueError("sigma_min must be below sigma_max")
    if type(experiment.get("use_ema")) is not bool:
        raise ValueError("use_ema must be a boolean")


def _validate_noise_levels(experiment, model, payload):
    training = payload["config"].get("training", {})
    for key, level in (("sigma_min", payload["noise_levels"].min()), ("sigma_max", payload["noise_levels"].max())):
        if not math.isclose(float(level), experiment[key], rel_tol=1e-6):
            raise ValueError(f"manifest {key} disagrees with checkpoint noise levels")
        if key in training and not math.isclose(float(training[key]), experiment[key], rel_tol=1e-6):
            raise ValueError(f"checkpoint training {key} disagrees with manifest")
    if experiment["sigma_min"] < model.sigma_floor * (1 - 1e-6):
        raise ValueError("manifest sigma_min is below the model sigma floor")


def load_aldp_inputs(
    manifest: str | Path = DEFAULT_PRESET, *, checkpoint: str | Path | None = None,
    base_reference: str | Path | None = None, target_reference: str | Path | None = None,
    device: torch.device = torch.device("cpu"), dtype: torch.dtype = torch.float64,
    energy_backend: str = "openmm", torch_energy_compile: bool = True,
    torch_energy_chunk_size: int = 1024, from_training: bool = False,
) -> ALDPInputs:
    """Load a portable manifest or build it directly from a training checkpoint.

    Manifest paths are relative to the manifest. Explicit overrides allow
    importing relocated inputs.
    """
    if from_training:
        if checkpoint is None or target_reference is None or Path(manifest) != DEFAULT_PRESET:
            raise ValueError("--from-training requires a checkpoint, a target reference and no custom preset")
        specification, paths, model, payload, references = _training_assets(
            checkpoint, base_reference, target_reference, device=device, dtype=dtype)
    else:
        manifest = Path(manifest).expanduser().resolve()
        specification = annealing_preset() if manifest == DEFAULT_PRESET else json.loads(manifest.read_text(encoding="utf-8"))
        _validate_experiment(specification)
        experiment, assets = specification["experiment"], specification["assets"]
        paths = {}
        for role, override in zip(ROLES, (checkpoint, base_reference, target_reference)):
            path = Path(override).expanduser() if override is not None else manifest.parent / assets[role]["path"]
            paths[role] = path.resolve()
        expected = assets["checkpoint"].get("sha256")
        if expected is not None and file_sha256(paths["checkpoint"]) != expected:
            raise ValueError("checkpoint SHA-256 does not match the pinned ALDP input")
        model, payload = load_energy_model(paths["checkpoint"], device=device, dtype=dtype,
                                           use_ema=experiment["use_ema"], expected_system="aldp", expected_shape=(22, 3))
        if "train_temperature" in payload["config"]:
            validate_training_checkpoint(paths["checkpoint"], payload, experiment["train_temperature"])
        references = _read_references(paths, specification, payload["config"])
    base, reference, base_sign = references
    experiment = specification["experiment"]
    _validate_noise_levels(experiment, model, payload)
    target = AlanineDipeptide(payload["config"]["model"], temperature=experiment["target_temperature"],
                              physical_system=payload["config"].get("physical_system"))
    try:
        for key, value in experiment["physical_system"].items():
            if target.physical_system.get(key) != value:
                raise ValueError(f"checkpoint physical system disagrees with manifest: {key}")
        target.reference_chirality_sign = base_sign
        target = with_energy_backend(target, energy_backend, compile=torch_energy_compile,
                                     chunk_size=torch_energy_chunk_size)
    except Exception:
        target.close()
        raise
    return ALDPInputs(model, payload, target, base, reference, specification, paths)
