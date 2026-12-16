"""LJ13 with harmonic confinement on the 36-dimensional zero-COM subspace.

Every energy derivative uses q = r**2 + minimum_distance**2, matching the
original inference-reference generator. This smooth numerical regularization
is distinct from clamping r; pair_distances always returns geometric distances.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from methods.paths import EnergyTerms

from .particles import ConfinedParticles, ConfinementReward, task_system

__all__ = ["LennardJones", "ConfinementReward", "task_system", "DISTANCE_REGULARIZATION"]


DISTANCE_REGULARIZATION = "r2_plus_minimum_distance_squared"


@dataclass(frozen=True)
class LennardJones(ConfinedParticles):
    name = "lj"
    particles: int = 13
    dimensions: int = 3
    temperature: float = 1.0
    epsilon: float = 1.0
    sigma: float = 1.0
    confinement: float = 1.0
    minimum_distance: float = 1e-6

    def __post_init__(self) -> None:
        if (self.particles, self.dimensions) != (13, 3):
            raise ValueError("LJ13 requires thirteen particles in three dimensions")
        values = (self.temperature, self.epsilon, self.sigma, self.confinement, self.minimum_distance)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("LJ parameters must be finite")
        if min(self.temperature, self.epsilon, self.sigma, self.minimum_distance) <= 0 or self.confinement < 0:
            raise ValueError("temperature, epsilon, sigma and minimum_distance must be positive; "
                             "confinement must be nonnegative")

    def _pair_squared_distances(self, x: Tensor) -> Tensor:
        coordinates = self.coordinates(x)
        left, right = torch.triu_indices(self.particles, self.particles, offset=1, device=x.device)
        return (coordinates[:, left] - coordinates[:, right]).square().sum(-1)

    def pair_distances(self, x: Tensor) -> Tensor:
        return self._pair_squared_distances(x).sqrt()

    def physical_energy(self, x: Tensor) -> Tensor:
        coordinates = self.coordinates(self.project(x))
        squared = self._pair_squared_distances(coordinates) + self.minimum_distance**2
        ratio_six = (self.sigma**2 / squared).pow(3)
        pair = 4.0 * self.epsilon * (ratio_six.square() - ratio_six)
        harmonic = 0.5 * self.confinement * coordinates.square().sum((1, 2))
        return pair.sum(1) + harmonic

    def physical_force(self, x: Tensor) -> Tensor:
        """Analytic -grad(U), including the regularization and confinement."""
        coordinates = self.coordinates(self.project(x))
        relative = coordinates[:, :, None] - coordinates[:, None, :]
        squared = relative.square().sum(-1) + self.minimum_distance**2
        # Self pairs must not evaluate the singular repulsion, even in float32.
        diagonal = torch.eye(self.particles, device=x.device, dtype=torch.bool)
        squared = squared.masked_fill(diagonal, 1.0)
        ratio_six = (self.sigma**2 / squared).pow(3)
        scale = 24.0 * self.epsilon * (2.0 * ratio_six.square() - ratio_six) / squared
        force = (scale[..., None] * relative).sum(2) - self.confinement * coordinates
        return self.project(force).reshape(x.shape)

    def terms(self, x: Tensor, tau: Tensor | float = 0.0) -> EnergyTerms:
        """Static derivatives; the Hessian trace is restricted to zero COM."""
        actual_squared = self._pair_squared_distances(x)
        squared = actual_squared + self.minimum_distance**2
        ratio_six = (self.sigma**2 / squared).pow(3)
        # Derivatives of the pair energy with respect to q = r**2 + floor**2.
        first = 12.0 * self.epsilon * (ratio_six - 2.0 * ratio_six.square()) / squared
        second = 12.0 * self.epsilon * (-4.0 * ratio_six + 14.0 * ratio_six.square()) / squared.square()
        # Each pair contributes through both particles. The second term uses
        # the geometric r**2, not regularized q, including for overlapping pairs.
        pair_trace = (4.0 * self.dimensions * first + 8.0 * actual_squared * second).sum(1)
        laplacian = (pair_trace + self.confinement * self.effective_dimension) / self.temperature
        return EnergyTerms(self.energy(x), -self.physical_force(x) / self.temperature,
                           laplacian, torch.zeros_like(laplacian))
