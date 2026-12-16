"""The original DW4 potential on the six-dimensional zero-COM subspace."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from methods.paths import EnergyTerms

from .particles import ConfinedParticles, ConfinementReward, task_system

__all__ = ["DoubleWell", "ConfinementReward", "task_system"]


@dataclass(frozen=True)
class DoubleWell(ConfinedParticles):
    name = "dw"
    particles: int = 4
    dimensions: int = 2
    temperature: float = 1.5
    a: float = 0.0
    b: float = -4.0
    c: float = 0.9
    well_distance: float = 4.0
    confinement: float = 0.05

    def __post_init__(self) -> None:
        if (self.particles, self.dimensions) != (4, 2):
            raise ValueError("DW4 requires four particles in two dimensions")
        values = (self.temperature, self.a, self.b, self.c, self.well_distance, self.confinement)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("DW parameters must be finite")
        if min(self.temperature, self.c, self.well_distance) <= 0 or self.confinement < 0:
            raise ValueError("temperature, c and well_distance must be positive; confinement must be nonnegative")

    def pair_distances(self, x: Tensor) -> Tensor:
        coordinates = self.coordinates(x)
        left, right = torch.triu_indices(self.particles, self.particles, offset=1, device=x.device)
        return (coordinates[:, left] - coordinates[:, right]).norm(dim=-1)

    def physical_energy(self, x: Tensor) -> Tensor:
        coordinates = self.coordinates(self.project(x))
        # Match the source distance floor, also used in physical_force.
        displacement = self.pair_distances(coordinates).clamp_min(1e-6) - self.well_distance
        pair_energy = self.a * displacement + self.b * displacement.square() + self.c * displacement.pow(4)
        confinement = 0.5 * self.confinement * coordinates.square().sum(dim=(1, 2))
        return pair_energy.sum(dim=1) + confinement

    def physical_force(self, x: Tensor) -> Tensor:
        """Analytic -grad(U), including the zero-COM confinement."""
        coordinates = self.coordinates(self.project(x))
        relative = coordinates[:, :, None] - coordinates[:, None, :]
        squared = relative.square().sum(dim=-1)
        distance = squared.clamp_min(1e-12).sqrt()
        displacement = distance - self.well_distance
        slope = self.a + 2.0 * self.b * displacement + 4.0 * self.c * displacement.pow(3)
        # Below the distance floor the pair energy is constant, so its force is zero.
        scale = torch.where(squared >= 1e-12, -slope / distance, 0.0)
        force = (scale[..., None] * relative).sum(dim=2) - self.confinement * coordinates
        return self.project(force).reshape(x.shape)

    def terms(self, x: Tensor, tau: Tensor | float = 0.0) -> EnergyTerms:
        """Static energy derivatives, with the Hessian trace restricted to zero COM."""
        distances = self.pair_distances(x)
        safe = distances.clamp_min(1e-6)
        delta = safe - self.well_distance
        slope = self.a + 2.0 * self.b * delta + 4.0 * self.c * delta.pow(3)
        curvature = 2.0 * self.b + 12.0 * self.c * delta.square()
        radial = torch.where(distances >= 1e-6, curvature + (self.dimensions - 1) * slope / safe, 0.0)
        laplacian = (2.0 * radial.sum(1) + self.confinement * self.effective_dimension) / self.temperature
        return EnergyTerms(self.energy(x), -self.physical_force(x) / self.temperature,
                           laplacian, torch.zeros_like(laplacian))
