"""The original 30-D GMM and an analytic, deliberately imperfect model."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from methods.paths import EnergyTerms


@dataclass
class GaussianMixture:
    means: Tensor
    variance: float
    logits: Tensor | None = None
    noise_variance_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.means.ndim != 2 or min(self.means.shape) < 1:
            raise ValueError("means must have shape [components, dimension]")
        if not self.means.is_floating_point() or not torch.isfinite(self.means).all():
            raise ValueError("means must be finite floating-point numbers")
        if not 0 < self.variance < math.inf or not 0 <= self.noise_variance_scale < math.inf:
            raise ValueError("invalid component variance or noise variance scale")
        if self.logits is None:
            self.logits = self.means.new_zeros(len(self.means))
        if self.logits.shape != (len(self.means),) or not torch.isfinite(self.logits).all():
            raise ValueError("logits must be finite, with one entry per component")
        self.logits = self.logits.to(self.means)

    @property
    def dimension(self) -> int:
        return self.means.shape[1]

    def _components(self, x: Tensor, tau: Tensor | float) -> tuple[Tensor, Tensor]:
        tau = torch.as_tensor(tau, device=x.device, dtype=x.dtype)
        if tau.ndim == 0:
            tau = tau.expand(len(x))
        if x.ndim != 2 or x.shape[1] != self.dimension or tau.shape != (len(x),):
            raise ValueError("expected x [batch, dimension] and scalar or batched tau")
        variance = self.variance + self.noise_variance_scale * tau.square()
        # Matrix products avoid a [particles, components, dimension] allocation.
        distance = (
            x.square().sum(1, keepdim=True) + self.means.square().sum(1)[None, :]
            - 2.0 * x @ self.means.T
        ).clamp_min(0.0)
        log_prob = (
            self.logits.log_softmax(0)[None, :]
            - 0.5 * self.dimension * torch.log(2.0 * torch.pi * variance[:, None])
            - 0.5 * distance / variance[:, None]
        )
        return log_prob, variance

    def energy(self, x: Tensor, tau: Tensor | float = 0.0) -> Tensor:
        log_prob, _ = self._components(x, tau)
        return -torch.logsumexp(log_prob, dim=1)

    def terms(self, x: Tensor, tau: Tensor | float = 0.0) -> EnergyTerms:
        log_prob, variance = self._components(x, tau)
        probabilities = log_prob.softmax(1)
        mean = probabilities @ self.means
        mean_square = probabilities @ self.means.square().sum(1)
        mean_variance = (mean_square - mean.square().sum(1)).clamp_min(0.0)
        distance = ((x - mean).square().sum(1) + mean_variance)
        tau = torch.as_tensor(tau, device=x.device, dtype=x.dtype)
        return EnergyTerms(
            -torch.logsumexp(log_prob, dim=1),
            (x - mean) / variance[:, None],
            self.dimension / variance - mean_variance / variance.square(),
            self.noise_variance_scale * tau * (
                self.dimension / variance - distance / variance.square()
            ),
        )

    def sample(self, count: int, generator: torch.Generator, tau: float = 0.0) -> Tensor:
        if count < 1:
            raise ValueError("sample count must be positive")
        indices = torch.multinomial(self.logits.softmax(0), count, replacement=True, generator=generator)
        noise = torch.randn(
            (count, self.dimension), device=self.means.device, dtype=self.means.dtype,
            generator=generator,
        )
        return self.means[indices] + math.sqrt(
            self.variance + self.noise_variance_scale * tau**2
        ) * noise

    def at_noise(self, tau: float) -> GaussianMixture:
        return GaussianMixture(
            self.means, self.variance + self.noise_variance_scale * tau**2, self.logits
        )

    def squared(self) -> GaussianMixture:
        """Exact normalized p(x)^2, including all cross-component products."""
        means = 0.5 * (self.means[:, None, :] + self.means[None, :, :])
        separation = (self.means[:, None, :] - self.means[None, :, :]).square().sum(-1)
        log_weights = self.logits.log_softmax(0)
        logits = log_weights[:, None] + log_weights[None, :] - separation / (4.0 * self.variance)
        return GaussianMixture(means.flatten(0, 1), self.variance / 2.0, logits.flatten())


@dataclass(frozen=True)
class GMMConfig:
    dimension: int = 30
    components: int = 40
    variance: float = 50.0
    mean_low: float = -40.0
    mean_high: float = 40.0
    mean_perturbation: float = 10.0
    noise_bias: float = 0.1
    seed: int = 42

    def __post_init__(self) -> None:
        values = [self.variance, self.mean_low, self.mean_high, self.mean_perturbation, self.noise_bias]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("GMM parameters must be finite")
        if self.dimension < 1 or self.components < 1 or self.variance <= 0:
            raise ValueError("dimension, components, and variance must be positive")
        if self.mean_high <= self.mean_low or self.mean_perturbation < 0 or self.noise_bias < -1:
            raise ValueError("invalid mean range or model bias")
        if not 0 <= self.seed < 2**32:
            raise ValueError("system seed must be in [0, 2**32)")


def make_gmms(config: GMMConfig, device: torch.device, dtype: torch.dtype) -> tuple[GaussianMixture, GaussianMixture]:
    # Generate the system on CPU so changing the sampling device does not change it.
    means = torch.from_numpy(np.random.RandomState(config.seed).uniform(
        config.mean_low, config.mean_high, (config.components, config.dimension)
    ))
    generator = torch.Generator().manual_seed(config.seed + 1)
    perturbation = torch.randn(means.shape, dtype=torch.float64, generator=generator)
    return (
        GaussianMixture(means.to(device=device, dtype=dtype), config.variance),
        GaussianMixture(
            (means + config.mean_perturbation * perturbation).to(device=device, dtype=dtype),
            config.variance, noise_variance_scale=1.0 + config.noise_bias,
        ),
    )


@dataclass(frozen=True)
class QuadraticReward:
    mean: Tensor
    variance: float = 100.0

    def __post_init__(self) -> None:
        if self.mean.ndim != 1 or not torch.isfinite(self.mean).all() or not 0 < self.variance < math.inf:
            raise ValueError("reward needs a finite vector mean and positive finite variance")

    def value(self, x: Tensor) -> Tensor:
        return -0.5 * (x - self.mean).square().sum(1) / self.variance

    def gradient(self, x: Tensor) -> Tensor:
        return -(x - self.mean) / self.variance

    def laplacian(self, x: Tensor) -> Tensor:
        return x.new_full((len(x),), -x.shape[1] / self.variance)


def reward_mixture(target: GaussianMixture, reward: QuadraticReward) -> GaussianMixture:
    variance = 1.0 / (1.0 / target.variance + 1.0 / reward.variance)
    means = variance * (target.means / target.variance + reward.mean / reward.variance)
    logits = target.logits - 0.5 * (target.means - reward.mean).square().sum(1) / (
        target.variance + reward.variance
    )
    return GaussianMixture(means, variance, logits)


@torch.no_grad()
def sample_power(
    mixture: GaussianMixture, gamma: float, count: int, generator: torch.Generator,
) -> Tensor:
    """Sample normalized p^gamma exactly, using a proven envelope when needed.

    For a_i >= 0, (sum a_i)^gamma <= K^max(gamma-1, 0) sum a_i^gamma.
    This bounds the ratio to a mixture with weights w_i^gamma and variance v/gamma.
    """
    if not 0 < gamma < math.inf or count < 1:
        raise ValueError("gamma and sample count must be positive")
    if gamma == 1.0:
        return mixture.sample(count, generator)
    if gamma == 2.0:
        return mixture.squared().sample(count, generator)
    log_weights = mixture.logits.log_softmax(0)
    proposal = GaussianMixture(mixture.means, mixture.variance / gamma, gamma * log_weights)
    log_c = -0.5 * mixture.dimension * (
        (gamma - 1.0) * math.log(2.0 * math.pi * mixture.variance) + math.log(gamma)
    )
    log_bound = (
        log_c + torch.logsumexp(gamma * log_weights, 0)
        + max(gamma - 1.0, 0.0) * math.log(len(mixture.means))
    )
    accepted, total, attempts = [], 0, 0
    max_attempts = max(100_000, count * 1000)
    while total < count and attempts < max_attempts:
        batch = min(max(4096, 2 * (count - total)), 16384, max_attempts - attempts)
        candidates = proposal.sample(batch, generator)
        log_acceptance = -gamma * mixture.energy(candidates) + proposal.energy(candidates) - log_bound
        if float(log_acceptance.max()) > 1e-5:
            raise RuntimeError("tempered reference rejection envelope was violated")
        uniform = torch.rand(batch, device=candidates.device, dtype=candidates.dtype, generator=generator)
        kept = candidates[uniform.log() < log_acceptance][:count - total]
        accepted.append(kept)
        total += len(kept)
        attempts += batch
    if total != count:
        raise RuntimeError(f"tempered reference accepted only {total}/{count} samples; gamma is too costly")
    return torch.cat(accepted)
