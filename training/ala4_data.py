"""Read weighted Ala-4 OPES trajectories and unbiased 300 K references."""

from pathlib import Path

import torch

from systems.ala4 import chirality_signs
from systems.ala4_spec import ALA4_PHYSICAL_SYSTEM, validate_topology
from systems.molecular import remove_center_of_mass
from systems.assets import file_sha256


def _metadata(metadata: dict, *, weighted: bool) -> dict:
    """Normalize the original OPES manifest without copying its FES analysis."""
    system = metadata.get("system")
    simulation = metadata.get("simulation", {})
    if not isinstance(simulation, dict):
        raise ValueError("invalid Ala-4 simulation metadata")
    config = simulation.get("config", {})
    legacy = isinstance(system, dict)
    if legacy:
        if system.get("name") != "AlanineTetrapeptideImplicit" or system.get("atoms") != 42:
            raise ValueError("expected the 42-atom Ala-4 OPES system")
        if not weighted:
            raise ValueError("Ala-4 OPES trajectories require per-frame log_weights")
        physical = system
    elif system == "ala4":
        physical = metadata.get("physical_system", {})
    else:
        raise ValueError("reference system must be ala4")

    # The OPES writer stores OpenMM positions in nm and preserves time order.
    entries = (metadata, physical, config, simulation.get("system", {}))
    if not all(isinstance(entry, dict) for entry in entries):
        raise ValueError("invalid Ala-4 physical system or simulation configuration")
    temperatures = [entry[k] for entry in entries for k in ("temperature_k", "temperature_kelvin") if k in entry]
    if not temperatures or any(t != 300. for t in temperatures):
        raise ValueError("Ala-4 reference temperature must be 300 K")
    units = [entry[k] for entry in entries for k in ("coordinate_unit", "coordinate_units") if k in entry]
    if (not legacy and not units) or any(unit not in ("nm", "nanometer", "nanometers") for unit in units):
        raise ValueError("Ala-4 coordinates must be in nanometers")
    constraints = [entry[k] for entry in entries for k in ("constraints", "constraint_mode") if k in entry]
    if not constraints or any(value != "none" for value in constraints):
        raise ValueError("Ala-4 requires explicitly unconstrained trajectories")
    if not ("forcefield_files" in physical or {"force_field", "implicit_solvent"} <= physical.keys()):
        raise ValueError("missing Ala-4 force field and implicit solvent metadata")
    for entry in entries:
        for key in ("forcefield_files", "force_field", "pdb_sha256", "nonbonded_method", "num_constraints"):
            if key in entry and entry[key] != ALA4_PHYSICAL_SYSTEM[key]:
                raise ValueError(f"Ala-4 physical system mismatch: {key}")
        if "implicit_solvent" in entry and entry["implicit_solvent"] not in (
                "amber99_obc.xml", "amber99_obc.xml (OBC GBSA)"):
            raise ValueError("Ala-4 implicit solvent mismatch")
    identity = metadata.get("trajectory_id") or metadata.get("source_file") or simulation.get("created_at")
    if not identity and "seed" in config:
        identity = f"opes-seed-{config['seed']}"
    return {"system": "ala4", "temperature_k": 300., "coordinate_unit": "nanometer",
            "frame_order": metadata.get("frame_order", "time" if legacy else None),
            "trajectory_id": identity, "simulation_seed": config.get("seed"),
            "discard_frames": metadata.get("discard_frames", 0)}


def load_ala4_reference(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not {"samples", "atom_types", "adjacency", "metadata"} <= payload.keys():
        raise ValueError("Ala-4 reference requires samples, atom_types, adjacency, and metadata")
    samples = payload["samples"]
    if (not isinstance(samples, torch.Tensor) or samples.dtype not in (torch.float32, torch.float64)
            or samples.shape[1:] != (42, 3) or not len(samples) or not torch.isfinite(samples).all()):
        raise ValueError("Ala-4 samples must be finite nonempty [N, 42, 3] coordinates")
    if not isinstance(payload["metadata"], dict) or payload["metadata"].get("num_frames", len(samples)) != len(samples):
        raise ValueError("invalid Ala-4 reference metadata or frame count")
    validate_topology({"num_nodes": 42, "dimensions": 3, "atom_types": payload["atom_types"],
                       "adjacency": payload["adjacency"]})
    if not (chirality_signs(samples) == 1).all():
        raise ValueError("Ala-4 reference chirality must agree with AAA.pdb at all three residues")
    weight_keys = {"weights", "log_weights"} & payload.keys()
    if len(weight_keys) > 1:
        raise ValueError("supply only one of weights and log_weights")
    log_weights = None
    if weight_keys:
        key = weight_keys.pop()
        if not isinstance(payload[key], torch.Tensor) or not payload[key].is_floating_point():
            raise ValueError(f"{key} must be a floating point tensor")
        values = payload[key].double()
        if values.shape != (len(samples),) or not torch.isfinite(values).all():
            raise ValueError(f"{key} must contain one finite value per frame")
        if key == "weights" and ((values < 0).any() or not (values > 0).any()):
            raise ValueError("weights must be nonnegative with positive total mass")
        log_weights = values if key == "log_weights" else values.log()
    return {
        "samples": remove_center_of_mass(samples), "log_weights": log_weights,
        "metadata": _metadata(payload["metadata"], weighted=log_weights is not None),
        "reference_validation": {"sha256": file_sha256(path), "physical_system": ALA4_PHYSICAL_SYSTEM.copy(),
                                 "reference_chirality_sign": [1, 1, 1], "coordinate_unit": "nanometer",
                                 "translation_constraint": "unweighted_zero_com"},
    }
