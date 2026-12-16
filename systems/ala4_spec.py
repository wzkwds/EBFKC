"""Topology and training provenance for unconstrained 300 K Ace-AAA-Nme."""

import math
from pathlib import Path

import torch

from models.checkpoint import atom_topology
from .assets import file_sha256, release_manifest


PDB_SHA256 = release_manifest()["files"]["systems/ala4/AAA.pdb"]["sha256"]
ALA4_PHYSICAL_SYSTEM = {
    "name": "AlanineTetrapeptideImplicit", "pdb_sha256": PDB_SHA256,
    "force_field": "AMBER99SB-ILDN", "forcefield_files": ["amber99sbildn.xml", "amber99_obc.xml"],
    "implicit_solvent": "amber99_obc.xml", "nonbonded_method": "NoCutoff",
    "constraint_mode": "none", "constraints": "none", "num_constraints": 0,
}

# Compact H, C, N, O labels and bonds in the order of systems/ala4/AAA.pdb.
ALA4_TOPOLOGY = {
    "num_nodes": 42, "dimensions": 3, "constraint_mode": "none",
    "atom_type_labels": [1, 0, 0, 0, 1, 3] + [2, 0, 1, 0, 1, 0, 0, 0, 1, 3] * 3 + [2, 0, 1, 0, 0, 0],
    "bonds": [[0, 1], [0, 2], [0, 3], [0, 4], [4, 5], [4, 6],
              [6, 7], [6, 8], [8, 9], [8, 10], [8, 14], [10, 11], [10, 12], [10, 13], [14, 15], [14, 16],
              [16, 17], [16, 18], [18, 19], [18, 20], [18, 24], [20, 21], [20, 22], [20, 23], [24, 25], [24, 26],
              [26, 27], [26, 28], [28, 29], [28, 30], [28, 34], [30, 31], [30, 32], [30, 33], [34, 35], [34, 36],
              [36, 37], [36, 38], [38, 39], [38, 40], [38, 41]],
}


def validate_topology(model: dict) -> None:
    if (model.get("num_nodes"), model.get("dimensions")) != (42, 3):
        raise ValueError("Ala-4 requires 42 atoms in three dimensions")
    labels, adjacency = atom_topology(model)
    expected_labels, expected_adjacency = atom_topology(ALA4_TOPOLOGY)
    if not torch.equal(labels, expected_labels) or not torch.equal(adjacency, expected_adjacency):
        raise ValueError("Ala-4 atom order or bond graph does not match AAA.pdb")


def validate_training_checkpoint(payload: dict, path: Path | None = None) -> None:
    """A legacy initializer lacks physics metadata, so identify it by digest."""
    config = payload["config"]
    model = config["model"]
    if config.get("system") != "ala4" or model.get("network_type") != "egnn_atom":
        raise ValueError("expected an Ala-4 EGNNAtom checkpoint")
    validate_topology(model)
    if model.get("constraint_mode") != "none" or model.get("constraints", "none") != "none":
        raise ValueError("Ala-4 training requires an unconstrained model")
    if not math.isclose(model.get("sigma_floor", 0.), float(payload["noise_levels"][0]), rel_tol=1e-6):
        raise ValueError("Ala-4 sigma floor does not match the noise grid")
    if path is not None and "physical_system" not in config:
        released = release_manifest()["files"]["checkpoint/ala4_300K_ebm.pt"]
        if file_sha256(path) == released["sha256"]:
            return
    if config.get("train_temperature") != 300. or config.get("coordinate_unit") != "nanometer":
        raise ValueError("Ala-4 training requires a 300 K checkpoint in nanometers")
    if config.get("physical_system") != ALA4_PHYSICAL_SYSTEM:
        raise ValueError("checkpoint physical system does not match unconstrained Ala-4")
    if config.get("reference_chirality_sign") != [1, 1, 1]:
        raise ValueError("Ala-4 checkpoint chirality does not match AAA.pdb")
