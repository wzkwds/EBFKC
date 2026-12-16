"""A shared VE-SMC loop with variance-controlling guidance."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor

from .paths import EnergyPath, PathEvaluation
from .potentials import weight_potential
from .vcg import (
    Guidance, basis_terms, control_coefficients as control_coefficients,
    fit_control, variance_corrected_log_weight_increment,
)


@dataclass(frozen=True)
class SMCConfig:
    steps: int = 500
    grid_rho: float = 7.0
    ess_threshold: float = 0.9
    vcg_ridge: float = 1e-6
    use_vcg: bool = True
    hutchinson_variance_correction: bool = False
    vcg_solve_float64: bool = False
    vcg_relative_ridge: bool = True

    def __post_init__(self) -> None:
        if self.steps < 1 or not 0 < self.grid_rho < math.inf:
            raise ValueError("steps and grid_rho must be positive")
        if not 0 <= self.ess_threshold <= 1 or not 0 < self.vcg_ridge < math.inf:
            raise ValueError("invalid ESS threshold or VCG regularization")


@dataclass
class SMCResult:
    particles: Tensor
    log_weights: Tensor
    diagnostics: dict[str, Tensor]


@torch.no_grad()
def sample_smc(
    path: EnergyPath, potential_kind: str, initial: Tensor,
    config: SMCConfig, generator: torch.Generator,
    progress: Callable[[int, Tensor], None] | None = None,
    hooks: SMCHooks | None = None,
) -> SMCResult:
    """Follow decreasing noise levels, using delta = tau - next_tau > 0.

    Reweight before each move. Only intermediate steps may resample, so the
    endpoint keeps its particle weights for evaluation and free-energy estimation.
    """
    if initial.ndim != 2 or len(initial) < 2 or not torch.isfinite(initial).all():
        raise ValueError("initial particles must be finite [N, dimension], with N >= 2")
    if getattr(path, "potential", potential_kind) != potential_kind:
        raise ValueError("sampler potential must match the particle path potential")
    if config.use_vcg and not getattr(path, "use_vcg", True):
        raise ValueError("VCG sampling requires a path configured with VCG derivatives")

    hooks = hooks or SMCHooks()
    x = path.project(initial.clone())
    count = len(x)
    log_weights = x.new_full((count,), -math.log(count))
    grid = noise_grid(path, config, x)
    max_bases = path.max_bases
    history = []

    for step, (tau, next_tau) in enumerate(zip(grid[:-1], grid[1:]), start=1):
        delta = tau - next_tau
        x, log_weights = hooks.before_step(x, log_weights, tau, generator)

        # Fit the control under the current weights, before reweighting.
        terms = path.evaluate(x, tau)
        potential = weight_potential(terms, tau, path.gamma, potential_kind)
        if not all(torch.isfinite(t).all() for t in (potential, terms.gradient, terms.fields, terms.divergences)):
            raise FloatingPointError(f"non-finite path terms at step {step}, tau={float(tau):.6g}")
        weights = log_weights.softmax(0)
        guidance = fit_control(terms, potential, weights, config)
        centered = guidance.residual - (weights * guidance.residual).sum()
        stats = _control_statistics(weights, potential, centered, guidance.theta, max_bases)

        # Accumulate log weights and normalize across particles.
        if config.hutchinson_variance_correction:
            increment, variance, correction = _hutchinson_increment(
                terms, tau, path.gamma, potential_kind, guidance, weights, delta,
            )
            stats["hutchinson_variance_of_mean"] = variance.mean()
            stats["log_weight_variance_correction"] = correction.mean()
        else:
            increment = delta * centered
        log_weights = log_weights + increment
        log_weights = log_weights - torch.logsumexp(log_weights, 0)
        if not torch.isfinite(log_weights).all():
            raise RuntimeError(f"non-finite SMC weights at step {step}; increase time resolution")

        # Resample the drift with its particles. A subsequent MALA move invalidates it.
        ess = log_weights.exp().square().sum().reciprocal()
        resampled = (ess < config.ess_threshold * count) & (step < config.steps)
        score, control = terms.score, guidance.control
        if bool(resampled):
            indices = systematic_resample(log_weights, generator)
            log_weights.fill_(-math.log(count))
            x, moved = hooks.after_resample(x[indices], tau, indices, generator)
            if moved:
                updated = path.evaluate(x, tau)
                updated_potential = weight_potential(updated, tau, path.gamma, potential_kind)
                score = updated.score
                control = fit_control(updated, updated_potential, log_weights.softmax(0), config).control
            else:
                score, control = score[indices], control[indices]

        # Euler–Maruyama step for the reverse VE diffusion.
        noise = path.project(torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator))
        drift = 2.0 * tau * score + control
        x = path.project(x + delta * drift + (2.0 * tau * delta).sqrt() * noise)
        x = hooks.after_step(x, next_tau, step, generator)
        if not torch.isfinite(x).all():
            raise FloatingPointError(f"non-finite particles at step {step}, tau={float(tau):.6g}")

        history.append({"ess": ess, "resampled": resampled, **stats})
        if progress is not None:
            progress(step, ess)

    diagnostics = {key: torch.stack([row[key] for row in history]).cpu() for key in history[0]}
    diagnostics["tau"] = grid.cpu()
    x, log_weights = hooks.finish(x, log_weights, grid[-1], generator)
    return SMCResult(x, log_weights, diagnostics)


def noise_grid(path: EnergyPath, config: SMCConfig, like: Tensor) -> Tensor:
    high = path.correction.tau_max ** (1.0 / config.grid_rho)
    low = path.correction.tau_min ** (1.0 / config.grid_rho)
    grid = torch.linspace(high, low, config.steps + 1, device=like.device, dtype=like.dtype).pow(config.grid_rho)
    grid[0], grid[-1] = path.correction.tau_max, path.correction.tau_min
    return grid


def systematic_resample(
    log_weights: Tensor, generator: torch.Generator, *, count: int | None = None,
) -> Tensor:
    """Draw one population by default, or just the replacements for an alive filter."""
    weights = log_weights.softmax(0)
    if count is None:
        count = len(weights)
    positions = (
        torch.arange(count, device=weights.device, dtype=weights.dtype)
        + torch.rand((), device=weights.device, dtype=weights.dtype, generator=generator)
    ) / count
    cdf = weights.cumsum(0)
    cdf[-1] = 1.0
    return torch.searchsorted(cdf, positions, right=True).clamp_max(len(weights) - 1)


class SMCHooks:
    """Optional system-specific filters and invariant Markov moves.

    A move after resampling must request fresh drift/control evaluation when it
    changes coordinates. Hooks never replace the shared SMC weight formula.
    """

    def before_step(self, x, log_weights, tau, generator):
        return x, log_weights

    def after_resample(self, x, tau, indices, generator):
        return x, False

    def after_step(self, x, tau, step, generator):
        return x

    def finish(self, x, log_weights, tau, generator):
        return x, log_weights


def _hutchinson_increment(
    terms: PathEvaluation, tau: Tensor, gamma: float, kind: str,
    guidance: Guidance, weights: Tensor, delta: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Reuse the path's probes for both the potential and the VCG basis."""
    h = basis_terms(terms, probe_samples=True)
    potential = weight_potential(terms, tau, gamma, kind, probe_samples=True)
    return variance_corrected_log_weight_increment(
        guidance.residual, potential, h, guidance.theta, weights, delta,
    )


def _control_statistics(weights, potential, centered_residual, theta, max_bases):
    """Record pre-resampling variances and pad coefficients as basis fields become active."""
    centered_potential = potential - (weights * potential).sum()
    padded_theta = theta.new_zeros(max_bases)
    padded_theta[:len(theta)] = theta
    return {
        "potential_variance": (weights * centered_potential.square()).sum(),
        "residual_variance": (weights * centered_residual.square()).sum(),
        "control_norm": theta.norm(),
        "theta": padded_theta,
    }
