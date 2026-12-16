"""Unconstrained Ace-AAA-Nme in implicit solvent, with the original Ala-4 atom order."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import torch
from torch import Tensor

from .ala4_spec import ALA4_PHYSICAL_SYSTEM, PDB_SHA256
from .molecular import find_all_backbone_torsions, remove_center_of_mass, torsion_matrix
from .openmm_energy import OpenMMEnergy


ALA4_PDB = Path(__file__).resolve().parent / "ala4" / "AAA.pdb"
PHI_ATOMS = ((4, 6, 8, 14), (14, 16, 18, 24), (24, 26, 28, 34))
PSI_ATOMS = ((6, 8, 14, 16), (16, 18, 24, 26), (26, 28, 34, 36))


def chirality_signs(coordinates: Tensor, epsilon: float = 1e-10) -> Tensor:
    """Oriented volume signs of N, C, CB around the three C-alpha atoms."""
    if coordinates.ndim != 3 or coordinates.shape[1:] != (42, 3):
        raise ValueError("Ala-4 coordinates must have shape [N, 42, 3]")
    center = coordinates[:, 8:29:10]
    nitrogen = coordinates[:, 6:27:10] - center
    carbon = coordinates[:, 14:35:10] - center
    sidechain = coordinates[:, 10:31:10] - center
    triple = (nitrogen * torch.cross(carbon, sidechain, dim=-1)).sum(dim=-1)
    return torch.where(triple.abs() < epsilon, 0, triple.sign()).to(torch.int8)


class AlanineTetrapeptide(OpenMMEnergy):
    """42-atom Amber99SB-ILDN/OBC target for the unconstrained Ala-4 EBM.

    The PDB fixes the global mirror convention. As in the original sampling
    code, mixed local chirality is retained in the Cartesian energy domain.
    """

    num_atoms = particles = 42
    dimension = 126
    effective_dimension = 123

    def __init__(
        self, model_config: dict, *, temperature: float = 300.0, platform: str = "Reference",
        precision: str = "double", error_policy: str = "infinite", device_index: str | None = None,
    ):
        # Legacy checkpoints without explicit constraint metadata used HBonds.
        if (model_config.get("constraint_mode", model_config.get("constraints")) != "none"
                or model_config.get("constraints", "none") != "none"):
            raise ValueError("Ala-4 requires an explicitly unconstrained checkpoint (constraint_mode=none)")
        super().__init__(model_config, temperature=temperature, platform=platform, precision=precision,
                         error_policy=error_policy, device_index=device_index)

        from openmm import app, unit

        structure = ALA4_PDB.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(structure).hexdigest() != PDB_SHA256:
            raise ValueError("Ala-4 PDB does not match its expected SHA-256")
        pdb = app.PDBFile(io.StringIO(structure.decode("ascii")))
        files = ALA4_PHYSICAL_SYSTEM["forcefield_files"]
        system = app.ForceField(*files).createSystem(
            pdb.topology, removeCMMotion=True, nonbondedMethod=app.NoCutoff,
            constraints=None, rigidWater=False,
        )
        self._set_system(system, pdb.topology, ALA4_PHYSICAL_SYSTEM.copy())
        self.phi, self.psi = find_all_backbone_torsions(self.topology)
        if tuple(d.atoms for d in self.torsion_definitions) != PHI_ATOMS + PSI_ATOMS:
            raise ValueError("Ala-4 backbone torsions do not match the expected atom order")
        positions = pdb.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        self.positions = torch.as_tensor(positions, dtype=torch.float64)
        signs = chirality_signs(self.positions[None])[0]
        if (signs == 0).any():
            raise ValueError("Ala-4 PDB has degenerate chirality")
        self.reference_chirality_sign = tuple(signs.tolist())

    @property
    def torsion_definitions(self):
        return self.phi + self.psi

    def phi_psi(self, x: Tensor) -> Tensor:
        """Return angles in radians with shape [batch, residue, (phi, psi)]."""
        coordinates = self.coordinates(x)
        return torch.stack((torsion_matrix(coordinates, self.phi), torsion_matrix(coordinates, self.psi)), -1)

    def fold_coordinates(self, x: Tensor) -> Tensor:
        """Reflect the whole molecule when most C-alpha signs oppose the PDB."""
        coordinates = self.coordinates(x)
        signs = chirality_signs(coordinates.detach())
        reference = signs.new_tensor(self.reference_chirality_sign)
        flip = (signs == -reference).sum(1) > (signs == reference).sum(1)
        folded = coordinates.clone()
        folded[..., 0] = torch.where(flip[:, None], -coordinates[..., 0], coordinates[..., 0])
        return remove_center_of_mass(folded).reshape_as(x)

    @property
    def manifest(self) -> dict:
        return {
            **super().manifest, "phi_atoms": [list(d.atoms) for d in self.phi],
            "psi_atoms": [list(d.atoms) for d in self.psi], "chirality_folding": "pdb_majority",
        }
