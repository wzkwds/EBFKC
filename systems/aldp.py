"""Checkpoint-matched ALDP geometry and serial OpenMM reference energy.

Coordinates are in nanometers; energies are U / (R * temperature). This target
already uses the requested physical temperature: do not multiply its energy by
an annealing gamma again. OpenMM is imported only when constructing a target.
"""

from __future__ import annotations

import hashlib
import io
from importlib.util import find_spec
from pathlib import Path

import torch
from torch import Tensor

from .aldp_spec import RNE_PHYSICAL_SYSTEM, validate_rne_physics
from .molecular import backbone_angles, find_backbone_torsions, remove_center_of_mass
from .openmm_energy import OpenMMEnergy

CHIRALITY_CENTER = 8
CHIRALITY_NEIGHBORS = (6, 14, 10, 9)
CHIRALITY_REFLECT_AXIS = 0


def build_aldp_openmm_system(
    physical_system: dict | None = None,
) -> tuple[object, object, dict]:
    """Build the checkpoint's physical target; legacy checkpoints use ff96/OBC1."""

    if physical_system is None or physical_system.get("name") == RNE_PHYSICAL_SYSTEM["name"]:
        if physical_system is not None:
            validate_rne_physics(physical_system)
        from openmm import app

        # Only the topology data from openmmtools is needed. Use the same
        # createSystem arguments as AlanineDipeptideImplicit(constraints=None).
        package = find_spec("openmmtools")
        if package is None or package.origin is None:
            raise ImportError("RNE ALDP requires the openmmtools topology package")
        resource = Path(package.origin).parent / "data/alanine-dipeptide-gbsa/alanine-dipeptide.prmtop"
        prmtop = app.AmberPrmtopFile(str(resource))
        system = prmtop.createSystem(implicitSolvent=app.OBC1, constraints=None,
                                     nonbondedCutoff=None, hydrogenMass=None)
        return system, prmtop.topology, {
            **RNE_PHYSICAL_SYSTEM,
            "source": "openmmtools.testsystems.AlanineDipeptideImplicit(constraints=None)",
        }

    from openmm import app

    if physical_system.get("name") != "Ace-A-Nme_300K":
        raise ValueError("unsupported ALDP physical system")
    files = ["amber99sbildn.xml", "tip3p.xml", "amber99_obc.xml"]
    if (
        physical_system.get("forcefield_files") != files
        or physical_system.get("constraints") != "none"
        or physical_system.get("nonbonded_method") != "NoCutoff"
        or physical_system.get("coordinate_unit") != "nanometer"
    ):
        raise ValueError("invalid Ace-A-Nme physical-system settings")
    # Embed the PDB so moving a checkpoint cannot change its atom ordering.
    pdb_text = physical_system["pdb_text"]
    if hashlib.sha256(pdb_text.encode()).hexdigest() != physical_system["pdb_sha256"]:
        raise ValueError("checkpoint PDB does not match its SHA-256")
    pdb = app.PDBFile(io.StringIO(pdb_text))
    system = app.ForceField(*files).createSystem(
        pdb.topology, nonbondedMethod=app.NoCutoff, constraints=None,
    )
    if system.getNumParticles() != 22 or system.getNumConstraints() != 0:
        raise ValueError("Ace-A-Nme must contain 22 unconstrained atoms")
    return system, pdb.topology, {
        key: value for key, value in physical_system.items() if key != "pdb_text"
    }


def chirality_triple(coordinates: Tensor) -> Tensor:
    atom_a, atom_b, atom_c, _ = CHIRALITY_NEIGHBORS
    center = coordinates[:, CHIRALITY_CENTER]
    v1 = coordinates[:, atom_a] - center
    v2 = coordinates[:, atom_b] - center
    v3 = coordinates[:, atom_c] - center
    return (v1 * torch.cross(v2, v3, dim=-1)).sum(dim=-1)


def chirality_sign(coordinates: Tensor, epsilon: float = 1e-10) -> Tensor:
    triple = chirality_triple(coordinates)
    return torch.where(triple.abs() < epsilon, 0, triple.sign()).to(torch.int8)


def reference_chirality(coordinates: Tensor) -> int:
    signs = chirality_sign(coordinates)
    if not len(signs) or (signs == 0).any() or not (signs == signs[0]).all():
        raise ValueError("reference must have one nondegenerate alanine chirality")
    return int(signs[0])


def fold_chirality(coordinates: Tensor, target_sign: int) -> Tensor:
    if target_sign not in (-1, 1):
        raise ValueError("reference chirality sign must be -1 or 1")
    flip = chirality_triple(coordinates).detach() * float(target_sign) < 0
    result = coordinates.clone()
    axis = CHIRALITY_REFLECT_AXIS
    result[..., axis] = torch.where(flip[:, None], -coordinates[..., axis], coordinates[..., axis])
    return remove_center_of_mass(result)


class AlanineDipeptide(OpenMMEnergy):
    """Unconstrained 22-atom target with checkpoint-validated atom ordering.

    The serial context is an accuracy oracle for the later batched backend.
    Only first derivatives are exposed; OpenMM is not part of an autograd graph.
    Translation removal is unweighted, matching the diffusion model.
    """

    num_atoms = particles = 22
    dimensions = 3
    dimension = 66
    effective_dimension = 63

    def __init__(
        self, model_config: dict, *, temperature: float = 300.0,
        physical_system: dict | None = None, platform: str = "Reference",
        precision: str = "double", error_policy: str = "infinite",
        device_index: str | None = None,
    ):
        super().__init__(model_config, temperature=temperature, platform=platform, precision=precision,
                         error_policy=error_policy, device_index=device_index)
        self._set_system(*build_aldp_openmm_system(physical_system))
        self.phi, self.psi = find_backbone_torsions(self.topology)
        self.reference_chirality_sign: int | None = None

    @property
    def torsion_definitions(self):
        return self.phi, self.psi

    def phi_psi(self, x: Tensor) -> Tensor:
        """Return [phi, psi] in radians, using the checkpoint's atom order."""
        return backbone_angles(self.coordinates(x), self.phi, self.psi)

    def condition_on_reference_chirality(self, x: Tensor) -> int:
        coordinates = self.coordinates(x)
        if not len(x) or not torch.isfinite(coordinates).all():
            raise ValueError("chirality reference must be nonempty and finite")
        self.reference_chirality_sign = reference_chirality(coordinates)
        return self.reference_chirality_sign

    def support_mask(self, x: Tensor) -> Tensor:
        if self.reference_chirality_sign is None:
            raise RuntimeError("initialize target chirality from reference data first")
        return chirality_sign(self.coordinates(x)) == self.reference_chirality_sign

    def fold_coordinates(self, x: Tensor) -> Tensor:
        if self.reference_chirality_sign is None:
            raise RuntimeError("initialize target chirality from reference data first")
        return fold_chirality(self.coordinates(x), self.reference_chirality_sign).reshape_as(x)

    @property
    def manifest(self) -> dict:
        return {**super().manifest, "phi_atoms": list(self.phi.atoms), "psi_atoms": list(self.psi.atoms)}
