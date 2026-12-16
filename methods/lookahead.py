"""Denoised look-ahead MIT/EAT paths for LJ13, using the shared VCG-SMC loop.

Phi(x,tau) = gamma E(x,tau) + gamma beta(tau) [U-E_min](m(x,tau))
            - alpha(tau) r(m(x,tau)).
MIT omits the beta term. The map m blends the EDM denoiser with the identity,
and equals the identity at tau_min, so EAT has the exact requested endpoint.
"""

from dataclasses import dataclass, field
import math
from typing import ClassVar

import torch
from torch import Tensor

from .geometry import ZeroCOM
from .particle_paths import ParticleEnergyPath
from .paths import EnergyTerms, PathEvaluation


@dataclass(frozen=True)
class LookAheadConfig:
    blend_sigma: float = 0.04
    spatial_fd_eps: float = 1e-4
    laplacian_probes: int = 4

    def __post_init__(self) -> None:
        if not 0 < self.blend_sigma < math.inf or not 0 < self.spatial_fd_eps < math.inf:
            raise ValueError("look-ahead blend sigma and finite-difference step must be finite and positive")
        if type(self.laplacian_probes) is not int or self.laplacian_probes < 1:
            raise ValueError("look-ahead probe count must be a positive integer")


@dataclass
class DenoisedLookAheadParticlePath(ParticleEnergyPath):
    """Independent residual/reward schedules, as in the original LJ path.

Mapped gradients and time derivatives use exact vector-Jacobian products.
Mapped Hessian-vector products use centered differences of these gradients,
avoiding third derivatives of the EBM. In ``exact`` Laplacian mode all 36
zero-COM directions are summed, but the mapped trace still has FD error.
Hutchinson mode shares probes across model, residual, reward and VCG terms.
"""

    geometry: ZeroCOM = field(default_factory=lambda: ZeroCOM(13, 3))
    lookahead: LookAheadConfig = field(default_factory=LookAheadConfig)
    path_variant: ClassVar[str] = "denoised-lookahead"
    reward_basis_threshold: ClassVar[float] = 0.

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.correction.tau_min < self.lookahead.blend_sigma <= self.correction.tau_max:
            raise ValueError("look-ahead blend sigma must lie in (tau_min, tau_max]")
        if not callable(getattr(self.model.model, "denoiser", None)):
            raise ValueError("look-ahead paths require an EBM with a differentiable denoiser")
        if getattr(self.target, "dimension", self.geometry.dimension) != self.geometry.dimension:
            raise ValueError("target and look-ahead geometry dimensions do not match")

    def _time(self, x: Tensor, tau: Tensor | float) -> Tensor:
        value = torch.as_tensor(tau, device=x.device, dtype=x.dtype)
        if value.ndim != 0 and value.shape != (len(x),):
            raise ValueError("look-ahead noise must be scalar or [N]")
        if not torch.isfinite(value).all() or not (value > 0).all():
            raise ValueError("look-ahead noise must be finite and positive")
        return value

    def terminal_map(self, x: Tensor, tau: Tensor | float, *, preserve_graph: bool = False) -> Tensor:
        """Return m(x,tau), preserving both input and noise graphs on request."""
        tau = self._time(x, tau)
        with torch.enable_grad() if preserve_graph else torch.no_grad():
            x = self.project(x)
            if bool((tau <= self.correction.tau_min).all()):
                return x if preserve_graph else x.detach()
            u = ((tau - self.correction.tau_min) /
                 (self.lookahead.blend_sigma - self.correction.tau_min)).clamp(0.0, 1.0)
            blend = u.pow(3) * (10.0 - 15.0 * u + 6.0 * u.square())
            if blend.ndim:
                blend = blend[:, None]
            denoised = self.model.denoise(x, tau, preserve_graph=preserve_graph)
            mapped = self.project(x + blend * (denoised - x))
        return mapped if preserve_graph else mapped.detach()

    def energy(self, x: Tensor, tau: Tensor | float) -> Tensor:
        tau = self._time(x, tau)
        value = self.gamma * self.model.energy(x, tau)
        beta = self.correction.value(tau)
        alpha = self.reward_schedule.value(tau)
        residual_active = self.aligned and bool((beta != 0).any())
        reward_active = self.reward is not None and bool((alpha != 0).any())
        if residual_active or reward_active:
            mapped = self.terminal_map(x, tau, preserve_graph=torch.is_grad_enabled())
            if residual_active:
                residual = self.target.energy(mapped) - self.model.energy(mapped, self.correction.tau_min)
                value = value + self.gamma * beta * residual
            if reward_active:
                value = value - alpha * self.reward.value(mapped)
        return value

    def _terminal_component(self, mapped: Tensor, component: str) -> tuple[Tensor, Tensor]:
        """Value and gradient at the mapped point, before the map's pullback."""
        if component == "reward":
            if self.reward is None:
                raise ValueError("reward component requires a reward")
            return self.reward.value(mapped), self.reward.gradient(mapped)
        if component != "residual":
            raise ValueError("component must be residual or reward")
        terminal = self.model.terms(mapped, self.correction.tau_min, time_derivative=False, laplacian=False)
        target = self.target.terms(mapped)
        return (self.gamma * (target.energy - terminal.energy),
                self.gamma * (target.gradient - terminal.gradient))

    def _pullback(
        self, x: Tensor, tau: Tensor, components: tuple[str, ...], *, time_derivative: bool,
    ) -> dict[str, EnergyTerms]:
        """Reuse each batch's denoising graph for the active terminal gradients."""
        times = tau.expand(len(x)) if tau.ndim == 0 else tau
        chunks = {name: [] for name in components}
        for start in range(0, len(x), self.model.config.batch_size):
            stop = start + self.model.config.batch_size
            with torch.enable_grad():
                coordinates = x[start:stop].detach().requires_grad_()
                sigma = times[start:stop].detach().clone().requires_grad_(time_derivative)
                mapped = self.terminal_map(coordinates, sigma, preserve_graph=True)
                inputs = (coordinates, sigma) if time_derivative else (coordinates,)
                # Each component needs its own VCG column, even when both use the same map.
                for index, name in enumerate(components):
                    value, gradient = self._terminal_component(mapped.detach(), name)
                    pulled = torch.autograd.grad(
                        mapped, inputs, grad_outputs=gradient.detach(), allow_unused=time_derivative,
                        retain_graph=index + 1 < len(components),
                    )
                    dt = pulled[1] if time_derivative and pulled[1] is not None else torch.zeros_like(value)
                    chunks[name].append((value.detach(), self.project(pulled[0]).detach(), dt.detach()))
        terms = {}
        for name, batches in chunks.items():
            value, gradient, dt = (torch.cat(parts) for parts in zip(*batches))
            terms[name] = EnergyTerms(value, gradient, torch.zeros_like(value), dt)
        return terms

    def _component_terms(
        self, x: Tensor, tau: Tensor, components: tuple[str, ...], directions: Tensor,
    ) -> dict[str, tuple[EnergyTerms, Tensor | None]]:
        terms = self._pullback(x, tau, components, time_derivative=True)
        epsilon = self.lookahead.spatial_fd_eps
        plus = self.project((x[None] + epsilon * directions).flatten(0, 1))
        minus = self.project((x[None] - epsilon * directions).flatten(0, 1))
        shifted = self._pullback(torch.cat((plus, minus)), tau, components, time_derivative=False)
        stochastic = self.model.config.laplacian == "hutchinson"
        result = {}
        for name, term in terms.items():
            forward, backward = shifted[name].gradient.chunk(2)
            products = ((forward - backward) / (2.0 * epsilon)).reshape_as(directions)
            samples = (products * directions).sum(2)
            term.laplacian = samples.mean(0) if stochastic else samples.sum(0)
            result[name] = term, samples if stochastic else None
        return result

    def evaluate(self, x: Tensor, tau: Tensor, *, probes: Tensor | None = None) -> PathEvaluation:
        tau = self._time(x, tau)
        if tau.ndim != 0:
            raise ValueError("path evaluation requires one common scalar noise level")
        active = {}
        reward = self.reward_schedule.active_terms(tau) if self.reward is not None else None
        correction = self.correction.active_terms(tau) if self.aligned else None
        if reward is not None:
            active["reward"] = (*reward, 1.0)
        if correction is not None:
            active["residual"] = (*correction, -1.0)
        stochastic = self.model.config.laplacian == "hutchinson"
        if stochastic:
            if probes is None:
                count = self.lookahead.laplacian_probes if active else self.model.config.probes
                probes = self.model.sample_probes(x, count=count)
            if probes.ndim != 3 or probes.shape[1:] != x.shape or len(probes) < 1 or not torch.isfinite(probes).all():
                raise ValueError("look-ahead probes must be finite [K, N, dimension]")
            directions = self.project(probes)
        else:
            if probes is not None:
                raise ValueError("explicit probes require Hutchinson mode")
            directions = self.geometry.basis(x)[:, None].expand(-1, len(x), -1)
        model, model_samples = self.model.terms_with_probes(
            x, tau, probes=directions if stochastic else None,
            time_derivative=self.potential == "ebfkc", laplacian=self.potential == "ebfkc" or self.use_vcg)
        effective_gradient = torch.zeros_like(x)
        effective_laplacian = torch.zeros_like(model.laplacian)
        effective_dtau = torch.zeros_like(model.time_derivative)
        if stochastic:
            if model_samples is None:
                model_samples = x.new_zeros(len(directions), len(x))
            effective_samples = torch.zeros_like(model_samples)
        else:
            effective_samples = None
        # Keep the original LJ basis order: identity, score, reward, residual.
        fields = [self.project(x), -model.gradient]
        divergences = [self._identity_divergence(x), -model.laplacian]
        divergence_samples = [torch.full_like(model_samples, self.geometry.effective_dimension),
                              -model_samples] if stochastic else []
        mapped = self._component_terms(x, tau, tuple(active), directions) if active else {}
        for component, (coefficient, derivative, sign) in active.items():
            terms, samples = mapped[component]
            effective_gradient += sign * coefficient * terms.gradient
            effective_laplacian += sign * coefficient * terms.laplacian
            effective_dtau += sign * (derivative * terms.energy + coefficient * terms.time_derivative)
            if stochastic:
                effective_samples += sign * coefficient * samples
            threshold = self.reward_basis_threshold if component == "reward" else 0.
            if bool(coefficient > threshold):
                fields.append(coefficient * terms.gradient)
                divergences.append(coefficient * terms.laplacian)
                if stochastic:
                    divergence_samples.append(coefficient * samples)
        return PathEvaluation(
            gradient=self.gamma * model.gradient - effective_gradient,
            laplacian=self.gamma * model.laplacian - effective_laplacian,
            time_derivative=self.gamma * model.time_derivative - effective_dtau,
            model=model,
            reward_gradient=effective_gradient,
            reward_laplacian=effective_laplacian,
            reward_time_derivative=effective_dtau,
            fields=torch.stack(fields, dim=1),
            divergences=torch.stack(divergences, dim=1),
            laplacian_samples=self.gamma * model_samples - effective_samples if stochastic else None,
            reward_laplacian_samples=effective_samples,
            divergence_samples=torch.stack(divergence_samples, dim=2) if stochastic else None,
        )
