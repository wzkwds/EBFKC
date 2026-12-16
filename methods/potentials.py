"""Feynman–Kac weights for the decreasing noise grid (delta = tau - next_tau > 0).

The path chooses the energy Phi = gamma * E - R. The potential chooses
whether to keep the model's Fokker–Planck residual in the weight update.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from torch import Tensor

from .paths import PathEvaluation


@dataclass(frozen=True)
class Method:
    path: Literal["eat", "mit"]
    potential: Literal["ebfkc", "fkc"]

    def __post_init__(self) -> None:
        if self.path not in ("eat", "mit") or self.potential not in ("ebfkc", "fkc"):
            raise ValueError("choose an eat or mit path and an ebfkc or fkc potential")

    @property
    def aligned(self) -> bool:
        """Only EAT corrects the model energy to the true target at the endpoint."""
        return self.path == "eat"


METHODS = {
    "ebfkc-eat": Method(path="eat", potential="ebfkc"),
    "ebfkc-mit": Method(path="mit", potential="ebfkc"),
    "fkc-eat": Method(path="eat", potential="fkc"),
    "fkc-mit": Method(path="mit", potential="fkc"),
}


def ebfkc_potential(terms: PathEvaluation, tau: Tensor, *, probe_samples: bool = False) -> Tensor:
    """Compute d_tau Phi - tau * Laplacian(Phi) + tau * |grad Phi|^2."""
    laplacian = terms.laplacian_samples if probe_samples else terms.laplacian
    if laplacian is None:
        raise ValueError("path does not provide per-probe Laplacians")
    return (
        terms.time_derivative - tau * laplacian
        + tau * terms.gradient.square().sum(1)
    )


def fkc_potential(
    terms: PathEvaluation, tau: Tensor, gamma: float, *, probe_samples: bool = False,
) -> Tensor:
    """Drop the model residual while retaining the full effective reward R.

    With model score s = -grad E, the potential is
    tau * gamma * (gamma - 1) * |s|^2 - d_tau R + tau * Laplacian(R)
    + 2 * tau * gamma * s dot grad R + tau * |grad R|^2.
    On EAT, R includes the target correction even without a task reward.
    """
    score = -terms.model.gradient
    grad_reward = terms.reward_gradient
    laplacian = terms.reward_laplacian_samples if probe_samples else terms.reward_laplacian
    if laplacian is None:
        raise ValueError("path does not provide per-probe reward Laplacians")
    return (
        tau * gamma * (gamma - 1.0) * score.square().sum(1)
        - terms.reward_time_derivative + tau * laplacian
        + 2.0 * tau * gamma * (score * grad_reward).sum(1)
        + tau * grad_reward.square().sum(1)
    )


def weight_potential(
    evaluation: PathEvaluation, tau: Tensor, gamma: float, kind: str, *, probe_samples: bool = False,
) -> Tensor:
    """Return one potential per particle [N] or per probe and particle [P, N]."""
    if kind == "ebfkc":
        return ebfkc_potential(evaluation, tau, probe_samples=probe_samples)
    if kind == "fkc":
        return fkc_potential(evaluation, tau, gamma, probe_samples=probe_samples)
    raise ValueError("potential must be ebfkc or fkc")
