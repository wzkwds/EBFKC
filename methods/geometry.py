"""Zero-center-of-mass geometry in flattened particle coordinates."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class ZeroCOM:
    particles: int
    dimensions: int

    def __post_init__(self) -> None:
        if self.particles < 2 or self.dimensions < 1:
            raise ValueError("zero-COM geometry requires >= 2 particles and >= 1 dimension")

    @property
    def dimension(self) -> int:
        return self.particles * self.dimensions

    @property
    def effective_dimension(self) -> int:
        return (self.particles - 1) * self.dimensions

    def project(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.dimension:
            raise ValueError("coordinate dimension does not match zero-COM geometry")
        coordinates = x.reshape(*x.shape[:-1], self.particles, self.dimensions)
        return (coordinates - coordinates.mean(dim=-2, keepdim=True)).reshape_as(x)

    def basis(self, like: Tensor) -> Tensor:
        """Orthonormal rows spanning the constrained subspace (Helmert basis)."""
        nodes = like.new_zeros(self.particles - 1, self.particles)
        for i in range(self.particles - 1):
            scale = math.sqrt((i + 1) * (i + 2))
            nodes[i, :i + 1] = 1.0 / scale
            nodes[i, i + 1] = -(i + 1) / scale
        return torch.kron(nodes, torch.eye(self.dimensions, device=like.device, dtype=like.dtype))
