"""Periodic torsion restraints shared by diffusion sampling and weighted MBAR."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from systems.molecular import circular_difference, dihedral_angle, remove_center_of_mass
from systems.openmm_energy import K_BOLTZMANN_KJ_PER_MOL_K


def window_centers(count: int) -> Tensor:
    """Equally spaced centers on [-pi, pi), without a duplicate seam window."""
    if type(count) is not int or count < 1:
        raise ValueError("window count must be a positive integer")
    return torch.arange(count, dtype=torch.float64) * (2 * math.pi / count) - math.pi


def _coefficient(spring: float, temperature: float) -> float:
    if not 0 < spring < math.inf or not 0 < temperature < math.inf:
        raise ValueError("umbrella spring and temperature must be finite and positive")
    return 0.5 * spring / (K_BOLTZMANN_KJ_PER_MOL_K * temperature)


def reduced_bias(
    angles: Tensor, centers: Tensor | float, spring: float = 100., temperature: float = 300.,
) -> Tensor:
    """Return V/(RT) with broadcastable radians and a spring in kJ/mol/rad²."""
    return _coefficient(spring, temperature) * circular_difference(angles, centers).square()


@dataclass(frozen=True)
class UmbrellaReward:
    """Negative reduced bias for the path convention Phi = ... - alpha * reward."""

    atoms: tuple[int, int, int, int]
    center: float
    spring: float = 100.
    temperature: float = 300.

    def __post_init__(self):
        if (len(self.atoms) != 4 or len(set(self.atoms)) != 4
                or any(type(i) is not int or i < 0 for i in self.atoms)):
            raise ValueError("a torsion requires four distinct nonnegative atom indices")
        if not math.isfinite(self.center):
            raise ValueError("umbrella center must be finite")
        _coefficient(self.spring, self.temperature)

    def angle(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] % 3 or x.shape[1] // 3 <= max(self.atoms) or not x.is_floating_point():
            raise ValueError("expected floating point [N, 3 * atoms] coordinates containing the torsion")
        return dihedral_angle(x.reshape(len(x), -1, 3), self.atoms)

    def value(self, x: Tensor) -> Tensor:
        return -reduced_bias(self.angle(x), self.center, self.spring, self.temperature)

    def value_and_grad(self, x: Tensor) -> tuple[Tensor, Tensor]:
        # SMC runs under no_grad. The look-ahead VJP only needs a detached seed.
        with torch.enable_grad():
            source = x.detach().requires_grad_()
            value = self.value(source)
            gradient, = torch.autograd.grad(value.sum(), source)
        return value.detach(), remove_center_of_mass(gradient.reshape(len(x), -1, 3)).reshape_as(x)

    def gradient(self, x: Tensor) -> Tensor:
        return self.value_and_grad(x)[1]
