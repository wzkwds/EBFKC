"""Shared serial OpenMM energy for unconstrained, checkpoint-matched peptides."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

from models.checkpoint import atom_topology
from .molecular import remove_center_of_mass, topology_features


K_BOLTZMANN_KJ_PER_MOL_K = 0.00831446261815324


def validate_openmm_topology(
    topology: object,
    expected_atom_types: Sequence[int],
    expected_bonds: Sequence[Sequence[int]],
) -> tuple[Tensor, list[list[int]]]:
    atom_types, adjacency = topology_features(topology)
    actual_bonds = [
        [left, right]
        for left in range(len(atom_types))
        for right in range(left + 1, len(atom_types))
        if bool(adjacency[left, right])
    ]
    wanted_bonds = sorted(sorted(map(int, pair)) for pair in expected_bonds)
    if atom_types.tolist() != [int(value) for value in expected_atom_types]:
        raise ValueError("OpenMM atom order does not match the checkpoint")
    if actual_bonds != wanted_bonds:
        raise ValueError("OpenMM bond graph does not match the checkpoint")
    return atom_types, actual_bonds


class MolecularEnergy:
    """Shared precision and lifetime conventions for both energy backends."""

    def energy_float64(self, x: Tensor) -> Tensor:
        return self._evaluate(x, energy=True, forces=False)[0]

    def energy(self, x: Tensor) -> Tensor:
        return self.energy_float64(x).to(x.dtype)

    def grad_energy_float64(self, x: Tensor) -> Tensor:
        return self._evaluate(x, energy=False, forces=True)[1]

    def grad_energy(self, x: Tensor) -> Tensor:
        return self.grad_energy_float64(x).to(x.dtype)

    def energy_and_grad(self, x: Tensor) -> tuple[Tensor, Tensor]:
        energy, gradient = self._evaluate(x, energy=True, forces=True)
        return energy.to(x.dtype), gradient.to(x.dtype)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class OpenMMEnergy(MolecularEnergy):
    """Zero-COM reduced energy with detached first derivatives in nanometers.

    Subclasses supply the atom count, OpenMM system, and chirality convention.
    The expensive OpenMM context is created only for serial evaluations.
    """

    num_atoms: int
    dimensions = 3

    def __init__(
        self, model_config: dict, *, temperature: float, platform: str,
        precision: str, error_policy: str, device_index: str | None,
    ):
        if not 0 < temperature < math.inf:
            raise ValueError("temperature must be finite and positive")
        if (model_config.get("num_nodes"), model_config.get("dimensions")) != (self.num_atoms, 3):
            raise ValueError(f"{type(self).__name__} requires {self.num_atoms} atoms in three dimensions")
        if precision not in {"single", "mixed", "double"} or error_policy not in {"raise", "infinite"}:
            raise ValueError("invalid OpenMM precision or error policy")
        self.atom_types, adjacency = atom_topology(model_config)
        self.bonds = adjacency.triu(1).nonzero().tolist()
        self.temperature = float(temperature)
        self.beta = 1.0 / (K_BOLTZMANN_KJ_PER_MOL_K * self.temperature)
        self.platform, self.precision, self.error_policy = platform, precision, error_policy
        self.device_index = device_index
        self.context = self.integrator = None
        self._closed = False

    def _set_system(self, system, topology, physical_system: dict) -> None:
        if system.getNumParticles() != self.num_atoms or system.getNumConstraints() != 0:
            raise ValueError(f"expected {self.num_atoms} unconstrained atoms")
        validate_openmm_topology(topology, self.atom_types.tolist(), self.bonds)
        self.system, self.topology, self.physical_system = system, topology, physical_system

    @classmethod
    def coordinates(cls, x: Tensor) -> Tensor:
        if not x.is_floating_point() or x.shape[1:] not in ((cls.num_atoms * 3,), (cls.num_atoms, 3)):
            raise ValueError(f"expected floating point [N, {cls.num_atoms}, 3] or [N, {cls.num_atoms * 3}]")
        return x.reshape(len(x), cls.num_atoms, 3)

    def project(self, x: Tensor) -> Tensor:
        return remove_center_of_mass(self.coordinates(x)).reshape_as(x)

    def support_mask(self, x: Tensor) -> Tensor:
        """The unconstrained potential has full Cartesian support by default."""
        return torch.ones(len(x), dtype=torch.bool, device=x.device)

    def _ensure_context(self) -> None:
        if self._closed:
            raise RuntimeError("OpenMM energy evaluator is closed")
        if self.context is None:
            import openmm
            platform = openmm.Platform.getPlatformByName(self.platform)
            properties = {"Precision": self.precision} if "Precision" in platform.getPropertyNames() else {}
            if self.device_index is not None:
                if "DeviceIndex" not in platform.getPropertyNames():
                    raise ValueError("device_index requires an accelerator OpenMM platform")
                properties["DeviceIndex"] = str(self.device_index)
            self.integrator = openmm.VerletIntegrator(0.001)
            self.context = openmm.Context(self.system, self.integrator, platform, properties)

    def _evaluate(self, x: Tensor, *, energy: bool, forces: bool):
        from openmm import unit
        self._ensure_context()
        coordinates = remove_center_of_mass(self.coordinates(x).detach().cpu().double())
        support = self.support_mask(coordinates)
        energies = torch.full((len(x),), torch.inf, dtype=torch.float64) if energy else None
        gradients = torch.zeros_like(coordinates) if forces else None
        for index, value in enumerate(coordinates):
            if not torch.isfinite(value).all():
                if self.error_policy == "raise":
                    raise FloatingPointError(f"non-finite OpenMM coordinates at particle {index}")
                continue
            if not support[index]:
                continue
            try:
                self.context.setPositions(value.numpy() * unit.nanometer)
                state = self.context.getState(getEnergy=energy, getForces=forces)
                e = self.beta * state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) if energy else 0.0
                g = (torch.from_numpy(np.asarray(state.getForces(asNumpy=True).value_in_unit(
                    unit.kilojoule_per_mole / unit.nanometer))) * -self.beta) if forces else None
                if not math.isfinite(e) or (g is not None and not torch.isfinite(g).all()):
                    raise FloatingPointError("OpenMM returned non-finite energy or forces")
                if energy:
                    energies[index] = e
                if forces:
                    gradients[index] = remove_center_of_mass(g)
            except Exception as error:
                if self.error_policy == "raise":
                    raise RuntimeError(f"OpenMM evaluation failed at particle {index}") from error
        return (energies.to(x.device) if energy else None,
                gradients.to(x.device).reshape_as(x) if forces else None)

    @property
    def manifest(self) -> dict:
        import openmm
        return {
            **self.physical_system, "temperature_k": self.temperature,
            "coordinate_unit": "nanometer", "energy_unit": "U/(R*T)",
            "translation_constraint": "unweighted_zero_com", "data_shape": [self.num_atoms, 3],
            "reference_chirality_sign": self.reference_chirality_sign,
            "energy_backend": "openmm", "platform": self.platform, "precision": self.precision,
            "device_index": self.device_index,
            "openmm_version": openmm.__version__, "context_execution": "serial",
        }

    def close(self) -> None:
        self.context = self.integrator = None
        self._closed = True
