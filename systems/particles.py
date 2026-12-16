"""Zero-COM coordinates, temperature scaling and harmonic rewards for DW4 and LJ13."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import ClassVar, TypeVar

from torch import Tensor


class ConfinedParticles(ABC):
    name: ClassVar[str]
    particles: int
    dimensions: int
    temperature: float
    confinement: float

    @property
    def dimension(self) -> int:
        return self.particles * self.dimensions

    @property
    def effective_dimension(self) -> int:
        return (self.particles - 1) * self.dimensions

    def coordinates(self, x: Tensor) -> Tensor:
        if x.ndim == 3 and x.shape[1:] == (self.particles, self.dimensions):
            return x
        if x.ndim == 2 and x.shape[1] == self.dimension:
            return x.reshape(-1, self.particles, self.dimensions)
        raise ValueError(
            f"{self.name.upper()} coordinates must have shape [N, {self.particles}, {self.dimensions}] "
            f"or [N, {self.dimension}]"
        )

    def project(self, x: Tensor) -> Tensor:
        coordinates = self.coordinates(x)
        return (coordinates - coordinates.mean(dim=1, keepdim=True)).reshape(x.shape)

    @abstractmethod
    def physical_energy(self, x: Tensor) -> Tensor:
        """Energy in physical units, including harmonic confinement."""

    def energy(self, x: Tensor) -> Tensor:
        """Dimensionless energy U/T; Boltzmann's constant is one."""
        return self.physical_energy(x) / self.temperature

    def reward(self, x: Tensor, lambda_prime: float = 0.5) -> Tensor:
        if not math.isfinite(lambda_prime) or lambda_prime < 0:
            raise ValueError("reward strength must be finite and nonnegative")
        return -0.5 * lambda_prime * self.project(x).flatten(1).square().sum(dim=1)


System = TypeVar("System", bound=ConfinedParticles)


def task_system(
    base: System, task: str, *, gamma: float = 2.0, reward_lambda_prime: float = 0.5,
) -> System:
    """Return the physical system whose U/T equals the task's terminal energy."""
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be finite and positive")
    if not math.isfinite(reward_lambda_prime) or reward_lambda_prime < 0:
        raise ValueError("reward strength must be finite and nonnegative")
    if task == "base":
        return base
    if task == "annealing":
        return replace(base, temperature=base.temperature / gamma)
    if task == "reward":
        return replace(base, confinement=base.confinement + base.temperature * reward_lambda_prime)
    raise ValueError("task must be base, annealing, or reward")


@dataclass(frozen=True)
class ConfinementReward:
    system: ConfinedParticles
    strength: float = 0.5

    def __post_init__(self) -> None:
        if not math.isfinite(self.strength) or self.strength < 0:
            raise ValueError("reward strength must be finite and nonnegative")

    def value(self, x: Tensor) -> Tensor:
        return self.system.reward(x, self.strength)

    def gradient(self, x: Tensor) -> Tensor:
        return -self.strength * self.system.project(x)

    def laplacian(self, x: Tensor) -> Tensor:
        return x.new_full((len(x),), -self.strength * self.system.effective_dimension)
