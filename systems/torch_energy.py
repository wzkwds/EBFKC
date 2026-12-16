"""GPU-batched molecular energy and gradients from an OpenMM System.

OpenMM defines the force-field parameters and topology. The vendored PyTorch
implementation evaluates the same unsoftened potential in float64, including
when the learned model uses float32. CUDA calls optionally compile the potential;
CPU reference checks stay eager. The adapter returns detached first derivatives,
matching the serial OpenMM interface used by look-ahead finite differences.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from .molecular import remove_center_of_mass
from .openmm_energy import MolecularEnergy, OpenMMEnergy


UPSTREAM_REVISION = "c0145cdac89d99233eba9b70761ad4977e02bd0c"


class BatchedTorchEnergy(MolecularEnergy):
    """Own a molecular target, retaining its geometry and replacing its evaluator.

    Construction transfers ownership: the source target's OpenMM context is
    released and must not be used for further physical evaluation. Geometry,
    chirality initialization, and torsion methods remain available on this wrapper.
    """

    def __init__(self, target: OpenMMEnergy, *, compile: bool = True, chunk_size: int = 1024):
        from ._vendor.samplingdb_forcefield import KNOWN_FORCES, TorchForceField

        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("torch energy chunk size must be a positive integer")
        if type(compile) is not bool:
            raise ValueError("torch energy compile must be a boolean")
        if target.system.getNumConstraints() != 0:
            raise ValueError("the torch energy backend requires an unconstrained system")
        for force in target.system.getForces():
            if force.__class__.__name__ not in KNOWN_FORCES:
                raise ValueError(f"unsupported torch force term: {force.__class__.__name__}")
        self._target = target
        self.field = TorchForceField(target.system, target.temperature, energy_cut=None,
                                     chunk_size=chunk_size, compile=False, dtype=torch.float64)
        self._compiled_potential = torch.compile(self.field.potential) if compile else None
        self._compile_enabled, self._chunk_size = compile, chunk_size
        self._device = "cpu"
        self._closed = False
        target.close()

    def __getattr__(self, name: str):
        return getattr(self._target, name)

    @torch.no_grad()
    def _evaluate(self, x: Tensor, *, energy: bool, forces: bool):
        if self._closed:
            raise RuntimeError("torch energy evaluator is closed")
        if not energy and not forces:
            raise ValueError("evaluation must request energy or forces")
        # Convert before centering, exactly as in the serial OpenMM evaluator.
        values = remove_center_of_mass(self.coordinates(x).detach().double())
        energies = values.new_full((len(values),), torch.inf) if energy else None
        gradients = torch.zeros_like(values) if forces else None
        if self.field.charge.device != x.device:
            self.field.to(device=x.device)
        self._device = str(x.device)
        self.field.compiled = self._compiled_potential if x.is_cuda else None
        for start in range(0, len(values), self._chunk_size):
            chunk = values[start:start + self._chunk_size]
            support = self.support_mask(chunk)
            finite_input = torch.isfinite(chunk).flatten(1).all(1)
            # The vendored norm regularizes exact overlaps; OpenMM rejects them.
            delta = chunk[:, self.field.gb_rows] - chunk[:, self.field.gb_cols]
            coincident = (delta.square().sum(-1) == 0).any(1)
            invalid = ~finite_input | (support & coincident)
            if self.error_policy == "raise" and bool(invalid.any()):
                index = start + int(invalid.nonzero()[0, 0])
                raise FloatingPointError(f"invalid torch force-field coordinates at particle {index}")
            selected = (support & finite_input & ~coincident).nonzero().flatten()
            if len(selected) == 0:
                continue
            coordinates = chunk[selected].reshape(len(selected), -1)
            if forces:
                reduced_energy, score = self.field.evaluate(coordinates)
                gradient = remove_center_of_mass(-score.reshape(-1, self.num_atoms, 3))
                finite = torch.isfinite(gradient).flatten(1).all(1)
            else:
                reduced_energy = self.field.energy(coordinates)
                finite = torch.ones(len(selected), device=x.device, dtype=torch.bool)
            if energy:
                finite &= torch.isfinite(reduced_energy)
            if self.error_policy == "raise" and not bool(finite.all()):
                index = start + int(selected[(~finite).nonzero()[0, 0]])
                raise FloatingPointError(f"torch force field returned non-finite values at particle {index}")
            indices = start + selected
            if energy:
                energies[indices] = torch.where(finite, reduced_energy, torch.inf)
            if forces:
                gradients[indices] = torch.where(finite[:, None, None], gradient, 0.0)
        return energies, gradients.reshape_as(x) if forces else None

    @property
    def manifest(self) -> dict:
        return {
            **self._target.manifest, "energy_backend": "torch", "platform": "PyTorch",
            "precision": "float64", "context_execution": "batched_torch", "device": self._device,
            "torch_version": str(torch.__version__), "torch_compile": self._compile_enabled,
            "torch_compile_scope": "cuda", "torch_energy_chunk_size": self._chunk_size,
            "energy_softening": None, "forcefield_source": "h2o64/samplingdb",
            "forcefield_revision": UPSTREAM_REVISION,
        }

    def close(self) -> None:
        self.field = self._compiled_potential = None
        self._closed = True


def with_energy_backend(
    target: OpenMMEnergy, backend: str = "openmm", *, compile: bool = True, chunk_size: int = 1024,
) -> OpenMMEnergy | BatchedTorchEnergy:
    if backend not in {"openmm", "torch"}:
        raise ValueError("energy backend must be openmm or torch")
    return target if backend == "openmm" else BatchedTorchEnergy(target, compile=compile, chunk_size=chunk_size)


def add_energy_backend_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--energy-backend", choices=("openmm", "torch"), default="openmm")
    parser.add_argument("--torch-energy-compile", action=argparse.BooleanOptionalAction, default=True,
                        help="Compile repeated CUDA force-field calls; CPU evaluation stays eager")
    parser.add_argument("--torch-energy-chunk-size", type=int, default=1024)
