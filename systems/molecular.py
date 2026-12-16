"""Shared full-atom molecular topology and torsion helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor


def remove_center_of_mass(x: Tensor) -> Tensor:
    """Remove the unweighted translational center from batched coordinates."""

    return x - x.mean(dim=-2, keepdim=True)


@dataclass(frozen=True)
class TorsionDefinition:
    """A four-atom torsion and the atoms moved when rotating its central bond."""

    atoms: tuple[int, int, int, int]
    moving_atoms: tuple[int, ...]


def topology_features(topology: object) -> tuple[Tensor, Tensor]:
    """Return compact element labels and the undirected bond adjacency matrix."""

    atoms = list(topology.atoms())  # type: ignore[attr-defined]
    atomic_numbers = [
        atom.element.atomic_number if atom.element is not None else 0 for atom in atoms
    ]
    unique = {number: index for index, number in enumerate(sorted(set(atomic_numbers)))}
    atom_types = torch.tensor(
        [unique[number] for number in atomic_numbers], dtype=torch.long
    )
    adjacency = torch.zeros(len(atoms), len(atoms), dtype=torch.bool)
    for left, right in topology.bonds():  # type: ignore[attr-defined]
        adjacency[left.index, right.index] = True
        adjacency[right.index, left.index] = True
    return atom_types, adjacency


def _moving_component(
    adjacency: list[set[int]], left: int, right: int
) -> tuple[int, ...]:
    visited = {left}
    pending = [right]
    moving: set[int] = set()
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        moving.add(current)
        pending.extend(adjacency[current] - visited)
    return tuple(sorted(moving))


def find_all_backbone_torsions(
    topology: object,
) -> tuple[tuple[TorsionDefinition, ...], tuple[TorsionDefinition, ...]]:
    """Identify all internal-residue backbone phi/psi torsions in topology order."""

    residues = list(topology.residues())  # type: ignore[attr-defined]
    atoms = list(topology.atoms())  # type: ignore[attr-defined]
    adjacency = [set() for _ in atoms]
    for left, right in topology.bonds():  # type: ignore[attr-defined]
        adjacency[left.index].add(right.index)
        adjacency[right.index].add(left.index)

    phi: list[TorsionDefinition] = []
    psi: list[TorsionDefinition] = []
    for index, residue in enumerate(residues):
        names = {atom.name: atom.index for atom in residue.atoms()}
        if (
            not {"N", "CA", "C"}.issubset(names)
            or index == 0
            or index == len(residues) - 1
        ):
            continue
        previous = {atom.name: atom.index for atom in residues[index - 1].atoms()}
        following = {atom.name: atom.index for atom in residues[index + 1].atoms()}
        if "C" not in previous or "N" not in following:
            continue
        phi_atoms = (previous["C"], names["N"], names["CA"], names["C"])
        psi_atoms = (names["N"], names["CA"], names["C"], following["N"])
        phi.append(
            TorsionDefinition(
                phi_atoms,
                _moving_component(adjacency, names["N"], names["CA"]),
            )
        )
        psi.append(
            TorsionDefinition(
                psi_atoms,
                _moving_component(adjacency, names["CA"], names["C"]),
            )
        )
    if not phi:
        raise ValueError("could not identify backbone phi/psi atoms from the topology")
    return tuple(phi), tuple(psi)


def find_backbone_torsions(
    topology: object,
) -> tuple[TorsionDefinition, TorsionDefinition]:
    """Return the first internal-residue phi/psi pair for ALDP compatibility."""

    phi, psi = find_all_backbone_torsions(topology)
    return phi[0], psi[0]


def dihedral_angle(coordinates: Tensor, atoms: tuple[int, int, int, int]) -> Tensor:
    """Evaluate a periodic torsion for coordinates shaped ``[batch, atoms, 3]``."""

    if coordinates.ndim != 3 or coordinates.shape[-1] != 3:
        raise ValueError("coordinates must have shape [batch, atoms, 3]")
    p0, p1, p2, p3 = (coordinates[:, index] for index in atoms)
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    unit_b1 = b1 / b1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    v = b0 - (b0 * unit_b1).sum(dim=-1, keepdim=True) * unit_b1
    w = b2 - (b2 * unit_b1).sum(dim=-1, keepdim=True) * unit_b1
    x = (v * w).sum(dim=-1)
    y = (torch.cross(unit_b1, v, dim=-1) * w).sum(dim=-1)
    return torch.atan2(y, x)


def torsion_matrix(
    coordinates: Tensor, definitions: Iterable[TorsionDefinition]
) -> Tensor:
    """Evaluate multiple torsions and return a ``[batch, torsions]`` tensor."""

    values = [
        dihedral_angle(coordinates, definition.atoms) for definition in definitions
    ]
    if not values:
        raise ValueError("at least one torsion definition is required")
    return torch.stack(values, dim=1)


def backbone_angles(
    coordinates: Tensor, phi: TorsionDefinition, psi: TorsionDefinition
) -> Tensor:
    return torsion_matrix(coordinates, (phi, psi))


def circular_difference(value: Tensor, center: Tensor) -> Tensor:
    return torch.atan2(torch.sin(value - center), torch.cos(value - center))


def rotate_torsion(coordinates: Tensor, definition: TorsionDefinition, angles: Tensor) -> Tensor:
    """Rotate the downstream bond component by Rodrigues' formula."""
    result = coordinates.clone()
    _, left, right, _ = definition.atoms
    moving = torch.as_tensor(definition.moving_atoms, device=coordinates.device)
    origin = coordinates[:, left:left + 1]
    axis = coordinates[:, right:right + 1] - origin
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    relative = coordinates[:, moving] - origin
    cosine, sine = angles.cos()[:, None, None], angles.sin()[:, None, None]
    rotated = (relative * cosine + torch.cross(axis.expand_as(relative), relative, dim=-1) * sine
               + axis * (relative * axis).sum(dim=-1, keepdim=True) * (1 - cosine))
    result[:, moving] = origin + rotated
    return result
