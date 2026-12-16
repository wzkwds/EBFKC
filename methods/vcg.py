"""Variance-controlling guidance for a weighted population of particles."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor

from .paths import PathEvaluation

if TYPE_CHECKING:
    from .smc import SMCConfig


class Guidance(NamedTuple):
    theta: Tensor     # [K] coefficients of the active basis fields
    control: Tensor   # [N, D] drift correction
    residual: Tensor  # [N] potential after applying the control


def fit_control(
    evaluation: PathEvaluation, potential: Tensor, weights: Tensor, config: SMCConfig,
) -> Guidance:
    """Choose a drift correction that minimizes the weighted variance of potential + h @ theta."""
    if not config.use_vcg:
        theta = potential.new_zeros(evaluation.fields.shape[1])
        return Guidance(theta, torch.zeros_like(evaluation.gradient), potential)

    h = basis_terms(evaluation)
    theta = control_coefficients(
        h, potential, weights, config.vcg_ridge,
        solve_float64=config.vcg_solve_float64, relative_ridge=config.vcg_relative_ridge,
    )
    control = torch.einsum("k,nkd->nd", theta, evaluation.fields)
    if config.vcg_solve_float64:
        residual = (potential.double() + h.double() @ theta.double()).to(potential)
    else:
        residual = potential + h @ theta
    return Guidance(theta, control, residual)


def basis_terms(terms: PathEvaluation, *, probe_samples: bool = False) -> Tensor:
    """For each field v_k, compute h_k = div(v_k) + v_k dot score.

    The score term [N, K] is shared by all divergence probes [P, N, K].
    """
    divergence = terms.divergence_samples if probe_samples else terms.divergences
    if divergence is None:
        raise ValueError("Hutchinson variance correction requires a path with per-probe estimates")
    return divergence + (terms.fields * terms.score[:, None, :]).sum(2)


def control_coefficients(
    h: Tensor, potential: Tensor, weights: Tensor, ridge: float, *,
    solve_float64: bool = False, relative_ridge: bool = True,
) -> Tensor:
    """Solve (Cov_w(h) + ridge * I) theta = -Cov_w(h, potential).

    Relative regularization scales the ridge by the mean diagonal of Cov_w(h).
    Molecular paths use an absolute ridge and solve the system in float64.
    """
    output_dtype = h.dtype
    if solve_float64:
        h, potential, weights = h.double(), potential.double(), weights.double()
    h_centered = h - (weights[:, None] * h).sum(0)
    centered_potential = potential - (weights * potential).sum()
    covariance = h_centered.T @ (weights[:, None] * h_centered)
    cross = h_centered.T @ (weights * centered_potential)
    regularizer = ridge
    if relative_ridge:
        regularizer *= covariance.diagonal().mean().clamp_min(torch.finfo(h.dtype).eps)
    return torch.linalg.solve(
        covariance + regularizer * torch.eye(h.shape[1], device=h.device, dtype=h.dtype), -cross
    ).to(output_dtype)


def variance_corrected_log_weight_increment(
    residual: Tensor, potential_samples: Tensor, h_samples: Tensor,
    theta: Tensor, weights: Tensor, delta: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Subtract half the estimated variance of the stochastic log-weight step.

    Shared probes give P coupled draws of the potential [P, N] and h [P, N, K].
    Their sum after fitting theta includes the covariance between both terms.
    The Gaussian correction is approximate for a finite number of probes.
    """
    if (potential_samples.ndim != 2 or h_samples.ndim != 3
            or potential_samples.shape != h_samples.shape[:2]
            or residual.shape != potential_samples.shape[1:] or weights.shape != residual.shape
            or theta.shape != h_samples.shape[2:]):
        raise ValueError("incompatible per-probe potential, VCG, or particle shapes")
    count = len(potential_samples)
    if count < 2:
        raise ValueError("Hutchinson variance correction requires at least two probes")
    samples = (potential_samples + torch.einsum("pnk,k->pn", h_samples, theta)).double()
    variance = ((samples - samples.mean(0)).square().sum(0) / (count * (count - 1))).to(residual)
    correction = 0.5 * delta.square() * variance
    increment = delta * residual - correction
    increment -= (weights * increment).sum()
    if not torch.isfinite(increment).all() or not torch.isfinite(variance).all():
        raise FloatingPointError("non-finite variance-corrected weight increment")
    return increment, variance, correction
