"""Batched neural energy derivatives and constrained Hessian traces."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .geometry import ZeroCOM
from .paths import EnergyTerms


@dataclass(frozen=True)
class DerivativeConfig:
    laplacian: str = "exact"
    probes: int = 2
    probe_distribution: str = "normal"
    batch_size: int = 2048

    def __post_init__(self) -> None:
        if self.laplacian not in ("exact", "hutchinson"):
            raise ValueError("laplacian must be exact or hutchinson")
        if self.probes < 1 or self.batch_size < 1 or self.probe_distribution not in ("normal", "rademacher"):
            raise ValueError("invalid derivative batch size or probe configuration")


class NeuralEnergy:
    def __init__(self, model: nn.Module, geometry: ZeroCOM, config: DerivativeConfig, generator: torch.Generator):
        self.model, self.geometry, self.config, self.generator = model, geometry, config, generator

    def energy(self, x: Tensor, tau: Tensor | float) -> Tensor:
        coordinates = self.geometry.project(x).reshape(len(x), self.geometry.particles, self.geometry.dimensions)
        return self.model.energy(coordinates, tau)

    def denoise(self, x: Tensor, tau: Tensor | float, *, preserve_graph: bool = False) -> Tensor:
        """Batched EDM denoising, retaining input/time derivatives when requested."""
        times = torch.as_tensor(tau, device=x.device, dtype=x.dtype)
        if times.ndim != 0 and times.shape != (len(x),):
            raise ValueError("denoising noise must be scalar or [N]")
        if not torch.isfinite(times).all() or not (times > 0).all():
            raise ValueError("denoising noise must be finite and positive")
        chunks = []
        with torch.enable_grad() if preserve_graph else torch.no_grad():
            for start in range(0, len(x), self.config.batch_size):
                stop = start + self.config.batch_size
                coordinates = self.geometry.project(x[start:stop]).reshape(
                    -1, self.geometry.particles, self.geometry.dimensions)
                sigma = times if times.ndim == 0 else times[start:stop]
                chunks.append(self.model.denoiser(coordinates, sigma, create_graph=preserve_graph).flatten(1))
            result = self.geometry.project(torch.cat(chunks))
        return result if preserve_graph else result.detach()

    def sample_probes(self, x: Tensor, *, count: int | None = None) -> Tensor | None:
        if self.config.laplacian == "exact":
            return None
        count = self.config.probes if count is None else count
        if type(count) is not int or count < 1:
            raise ValueError("probe count must be a positive integer")
        shape = (count, *x.shape)
        if self.config.probe_distribution == "normal":
            values = torch.randn(shape, device=x.device, dtype=x.dtype, generator=self.generator)
        else:
            values = torch.randint(2, shape, device=x.device, generator=self.generator).to(x.dtype) * 2 - 1
        return self.geometry.project(values)

    def terms(
        self, x: Tensor, tau: Tensor | float, *, probes: Tensor | None = None,
        time_derivative: bool = True, laplacian: bool = True,
    ) -> EnergyTerms:
        return self._terms(x, tau, probes=probes, time_derivative=time_derivative,
                           laplacian=laplacian, retain_samples=False)[0]

    def terms_with_probes(
        self, x: Tensor, tau: Tensor | float, *, probes: Tensor | None = None,
        time_derivative: bool = True, laplacian: bool = True,
    ) -> tuple[EnergyTerms, Tensor | None]:
        """Also return individual Hutchinson traces [K, N] for coupled weights/VCG."""
        return self._terms(x, tau, probes=probes, time_derivative=time_derivative,
                           laplacian=laplacian, retain_samples=True)

    def _terms(
        self, x: Tensor, tau: Tensor | float, *, probes: Tensor | None,
        time_derivative: bool, laplacian: bool, retain_samples: bool,
    ) -> tuple[EnergyTerms, Tensor | None]:
        if x.ndim != 2 or not len(x) or x.shape[1] != self.geometry.dimension:
            raise ValueError("neural energy expects nonempty [N, dimension] coordinates")
        times = torch.as_tensor(tau, device=x.device, dtype=x.dtype)
        if times.ndim == 0:
            times = times.expand(len(x))
        if times.shape != (len(x),) or not torch.isfinite(times).all() or not (times > 0).all():
            raise ValueError("noise must be positive, scalar or [N]")
        if laplacian and self.config.laplacian == "hutchinson" and probes is None:
            probes = self.sample_probes(x)
        if probes is not None and (probes.ndim != 3 or probes.shape[1:] != x.shape or len(probes) < 1):
            raise ValueError("probes must have shape [K, N, dimension]")
        collected = [[], [], [], []]
        trace_chunks = []
        # Hutchinson directions already live in the zero-COM subspace.
        basis = self.geometry.basis(x) if laplacian and self.config.laplacian == "exact" else None
        for start in range(0, len(x), self.config.batch_size):
            stop = start + self.config.batch_size
            with torch.enable_grad():
                coordinates = x[start:stop].detach().requires_grad_()
                sigma = times[start:stop].detach().clone().requires_grad_(time_derivative)
                energy = self.energy(coordinates, sigma)
                inputs = (coordinates, sigma) if time_derivative else (coordinates,)
                derivatives = torch.autograd.grad(energy.sum(), inputs, create_graph=laplacian)
                gradient = derivatives[0]
                dtau = derivatives[1] if time_derivative else torch.zeros_like(energy)
                trace = torch.zeros_like(energy)
                trace_samples = []
                if laplacian:
                    directions = (basis[:, None].expand(-1, len(coordinates), -1)
                                  if self.config.laplacian == "exact" else probes[:, start:stop])
                    for index, direction in enumerate(directions):
                        hvp = torch.autograd.grad((gradient * direction).sum(), coordinates,
                                                  retain_graph=index < len(directions) - 1)[0]
                        sample = (hvp * direction).sum(1)
                        trace += sample
                        if retain_samples and self.config.laplacian == "hutchinson":
                            trace_samples.append(sample.detach())
                    if self.config.laplacian == "hutchinson":
                        trace /= len(directions)
                if trace_samples:
                    trace_chunks.append(torch.stack(trace_samples))
            for values, value in zip(collected, (energy, self.geometry.project(gradient), trace, dtau)):
                values.append(value.detach())
        return (EnergyTerms(*(torch.cat(values) for values in collected)),
                torch.cat(trace_chunks, dim=1) if trace_chunks else None)
