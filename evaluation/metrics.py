"""Shared weighted metrics for vector and particle systems.

MMD is the RFF approximation to Gaussian-kernel MMD (not MMD squared).
SWD averages exact empirical W1 over seeded unit directions in flattened
coordinate space. Neither metric aligns or permutes particle configurations.
Particle systems supply pair_distances to replace the two moment metrics with
RDF W1 and energy W1. RDF denotes the probability distribution of unordered
pair distances, without shell-volume or bulk-density normalization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor


@dataclass(frozen=True)
class MetricConfig:
    bandwidth: float = 20.0
    features: int = 2048
    projections: int = 128
    seed: int = 8042

    def __post_init__(self) -> None:
        if not 0 < self.bandwidth < math.inf or self.features < 1 or self.projections < 1:
            raise ValueError("metric bandwidth and feature/projection counts must be positive")
        if not 0 <= self.seed < 2**63 - 1:
            raise ValueError("metric seed must be in [0, 2**63 - 1)")


def _cdf_at(sorted_values: Tensor, sorted_weights: Tensor, points: Tensor) -> Tensor:
    count = torch.searchsorted(sorted_values.contiguous(), points.contiguous(), right=True)
    cumulative = sorted_weights.cumsum(-1)
    values = cumulative.gather(-1, (count - 1).clamp_min(0))
    return torch.where(count > 0, values, 0.0)


def weighted_w1(x: Tensor, x_weights: Tensor, y: Tensor, y_weights: Tensor) -> Tensor:
    """Exact empirical W1: integrate the stepwise CDF difference on each interval.

    Supports vectors or batches of vectors along the final axis. There is no
    trapezoidal interpolation across jumps, and no resampling of weighted data.
    """
    x, x_order = x.sort(dim=-1)
    y, y_order = y.sort(dim=-1)
    x_weights = (x_weights / x_weights.sum(-1, keepdim=True)).gather(-1, x_order)
    y_weights = (y_weights / y_weights.sum(-1, keepdim=True)).gather(-1, y_order)
    points = torch.cat([x, y], dim=-1).sort(dim=-1).values
    difference = (_cdf_at(x, x_weights, points) - _cdf_at(y, y_weights, points)).abs()
    return (difference[..., :-1] * points.diff(dim=-1)).sum(-1)


def sliced_w1(x: Tensor, weights: Tensor, reference: Tensor, config: MetricConfig) -> Tensor:
    generator = torch.Generator().manual_seed(config.seed + 1)
    directions = torch.randn((config.projections, x.shape[1]), generator=generator, dtype=torch.float64)
    directions = (directions / directions.norm(dim=1, keepdim=True)).to(x)
    reference_weights = reference.new_full((len(reference),), 1.0 / len(reference))
    distances = []
    for chunk in directions.split(32):
        projected = (x @ chunk.T).T.contiguous()
        projected_reference = (reference @ chunk.T).T.contiguous()
        distances.append(weighted_w1(
            projected, weights.expand(len(chunk), -1),
            projected_reference, reference_weights.expand(len(chunk), -1),
        ))
    return torch.cat(distances).mean()


def rff_mmd(x: Tensor, weights: Tensor, reference: Tensor, config: MetricConfig) -> Tensor:
    generator = torch.Generator().manual_seed(config.seed)
    frequencies = torch.randn((x.shape[1], config.features), generator=generator, dtype=torch.float64)
    frequencies = (frequencies / config.bandwidth).to(x)
    phases = (2.0 * torch.pi * torch.rand(config.features, generator=generator, dtype=torch.float64)).to(x)
    squared = x.new_zeros(())
    for start in range(0, config.features, 256):
        omega = frequencies[:, start:start + 256]
        phase = phases[start:start + 256]
        generated_mean = (weights[:, None] * torch.cos(x @ omega + phase)).sum(0)
        reference_mean = torch.cos(reference @ omega + phase).mean(0)
        squared += (generated_mean - reference_mean).square().sum()
    return (2.0 * squared / config.features).clamp_min(0.0).sqrt()


def weighted_covariance(x: Tensor, weights: Tensor, mean: Tensor) -> Tensor:
    denominator = 1.0 - weights.square().sum()
    if float(denominator) <= torch.finfo(x.dtype).eps:
        # A single surviving particle has no unbiased covariance estimate.
        return x.new_full((x.shape[1], x.shape[1]), float("nan"))
    centered = x - mean
    return (centered.T @ (weights[:, None] * centered)) / denominator


def pair_distance_distribution(
    samples: Tensor, weights: Tensor, pair_distances: Callable[[Tensor], Tensor],
) -> tuple[Tensor, Tensor]:
    """Each configuration contributes its weight equally across unordered pairs."""
    pairs = pair_distances(samples)
    if pairs.ndim != 2 or pairs.shape[0] != len(samples) or pairs.shape[1] < 1:
        raise ValueError("pair distances must have shape [N, number_of_pairs]")
    if not torch.isfinite(pairs).all() or (pairs < 0).any():
        raise ValueError("pair distances must be finite and nonnegative")
    pair_weights = weights[:, None].expand_as(pairs) / pairs.shape[1]
    return pairs.flatten(), pair_weights.flatten()


@torch.no_grad()
def evaluate(
    particles: Tensor, log_weights: Tensor, reference: Tensor,
    energy: Callable[[Tensor], Tensor], config: MetricConfig,
    *, pair_distances: Callable[[Tensor], Tensor] | None = None,
) -> dict[str, float]:
    """Evaluate the weighted empirical measure, without terminal resampling.

    energy must be the true target's dimensionless energy: gamma * U/T for
    annealing, or U/T - reward for reward tilting, including for MIT methods.
    The unknown log partition function cancels in nll_abs_diff and energy_w1.
    """
    if particles.ndim < 2 or particles.shape[1:] != reference.shape[1:]:
        raise ValueError("particles and reference must share their coordinate shape")
    if not particles.is_floating_point() or not reference.is_floating_point():
        raise ValueError("metrics require floating point coordinates")
    if len(particles) < 2 or len(reference) < 2 or log_weights.shape != (len(particles),):
        raise ValueError("metrics require at least two particles and reference samples")
    if not torch.isfinite(particles).all() or not torch.isfinite(reference).all():
        raise ValueError("metrics require finite samples")
    log_weights = log_weights.to(particles)
    if torch.isnan(log_weights).any() or torch.isposinf(log_weights).any() or not torch.isfinite(log_weights).any():
        raise ValueError("invalid log weights")
    weights = log_weights.softmax(0)
    reference = reference.to(particles)
    reference_weights = reference.new_full((len(reference),), 1.0 / len(reference))
    sample_energy, reference_energy = energy(particles), energy(reference)
    for values, count in ((sample_energy, len(particles)), (reference_energy, len(reference))):
        if values.shape != (count,) or not torch.isfinite(values).all():
            raise ValueError("target energy must return finite [N] values")
    x, y = particles.flatten(1), reference.flatten(1)
    metrics = {
        "nll_abs_diff": float(((weights * sample_energy).sum() - reference_energy.mean()).abs()),
        "mmd": float(rff_mmd(x, weights, y, config)),
        "swd": float(sliced_w1(x, weights, y, config)),
    }
    if pair_distances is not None:
        pairs, pair_weights = pair_distance_distribution(particles, weights, pair_distances)
        reference_pairs, reference_pair_weights = pair_distance_distribution(reference, reference_weights, pair_distances)
        return metrics | {
            "rdf_w1": float(weighted_w1(pairs, pair_weights, reference_pairs, reference_pair_weights)),
            "energy_w1": float(weighted_w1(sample_energy, weights, reference_energy, reference_weights)),
        }
    mean = (weights[:, None] * x).sum(0)
    reference_mean = y.mean(0)
    covariance = weighted_covariance(x, weights, mean)
    reference_covariance = weighted_covariance(y, reference_weights, reference_mean)
    return metrics | {
        "mean_l2": float((mean - reference_mean).norm()),
        "cov_frobenius": float(torch.linalg.matrix_norm(covariance - reference_covariance)),
    }
