"""MIT/EAT paths, parameterized by decreasing VE noise tau."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar, Protocol

import torch
from torch import Tensor


@dataclass
class EnergyTerms:
    energy: Tensor
    gradient: Tensor
    laplacian: Tensor
    time_derivative: Tensor


class AnalyticEnergy(Protocol):
    def energy(self, x: Tensor, tau: Tensor | float = 0.0) -> Tensor: ...

    def terms(self, x: Tensor, tau: Tensor | float = 0.0) -> EnergyTerms: ...


class AnalyticReward(Protocol):
    def value(self, x: Tensor) -> Tensor: ...

    def gradient(self, x: Tensor) -> Tensor: ...

    def laplacian(self, x: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class Schedule:
    tau_min: float = 0.005
    tau_max: float = 50.0
    kind: str = "log"
    start: float = 0.5
    power: float = 2.0

    def __post_init__(self) -> None:
        if not 0 < self.tau_min < self.tau_max < math.inf:
            raise ValueError("expected finite 0 < tau_min < tau_max")
        if self.kind not in {"log", "linear", "delayed"}:
            raise ValueError("schedule must be log, linear, or delayed")
        if not 0 <= self.start < 1 or not 0 < self.power < math.inf:
            raise ValueError("invalid schedule start or power")

    def value_and_derivative(self, tau: Tensor) -> tuple[Tensor, Tensor]:
        if self.kind == "log":
            bounded = tau.clamp(self.tau_min, self.tau_max)
            denominator = math.log(self.tau_max / self.tau_min)
            progress = torch.log(self.tau_max / bounded) / denominator
            derivative = -1.0 / (bounded * denominator)
        else:
            progress = (self.tau_max - tau) / (self.tau_max - self.tau_min)
            derivative = torch.full_like(tau, -1.0 / (self.tau_max - self.tau_min))
        derivative = torch.where(
            (tau > self.tau_min) & (tau <= self.tau_max), derivative, 0.0
        )
        progress = progress.clamp(0.0, 1.0)
        if self.kind != "delayed":
            return progress, derivative
        u = ((progress - self.start) / (1.0 - self.start)).clamp(0.0, 1.0)
        v = u.pow(self.power)
        value = v.pow(3) * (10.0 - 15.0 * v + 6.0 * v.square())
        slope = (
            30.0 * v.square() * (1.0 - v).square() * self.power
            * u.clamp_min(torch.finfo(tau.dtype).eps).pow(self.power - 1.0)
            * derivative / (1.0 - self.start)
        )
        return value, torch.where((u > 0) & (u < 1), slope, 0.0)

    def value(self, tau: Tensor) -> Tensor:
        return self.value_and_derivative(tau)[0]

    def active_terms(self, tau: Tensor) -> tuple[Tensor, Tensor] | None:
        """At one SMC step a zero coefficient can still have a nonzero slope."""
        value, slope = self.value_and_derivative(tau)
        return (value, slope) if bool((value != 0) | (slope != 0)) else None


@dataclass
class PathEvaluation:
    """Derivatives of Phi = gamma * E - R and the fields used to fit VCG.

    E is the model energy. R combines the task reward with any EAT correction.
    Scalar terms have shape [N], gradients [N, D], fields [N, K, D] and
    divergences [N, K]. A leading probe dimension P denotes shared trace draws.
    """

    gradient: Tensor
    laplacian: Tensor
    time_derivative: Tensor
    model: EnergyTerms
    reward_gradient: Tensor
    reward_laplacian: Tensor
    reward_time_derivative: Tensor
    fields: Tensor
    divergences: Tensor
    laplacian_samples: Tensor | None = None
    reward_laplacian_samples: Tensor | None = None
    divergence_samples: Tensor | None = None

    @property
    def score(self) -> Tensor:
        return -self.gradient


@dataclass
class EnergyPath:
    """Interpolate from the noisy model towards a tilted target.

    MIT: Phi = gamma * E_tau - alpha(tau) * reward
    EAT: Phi = Phi_MIT + gamma * beta(tau) * (U - E_min)

    E_min is the model energy at tau_min and U is the true energy.
    The aligned (EAT) path adds the correction independently of the choice
    of EBFKC or FKC weights.
    """

    model: AnalyticEnergy
    target: AnalyticEnergy
    gamma: float
    aligned: bool
    correction: Schedule
    reward_schedule: Schedule
    reward: AnalyticReward | None = None

    # The analytic GMM basis uses the raw reward and a separate terminal score.
    scale_reward_basis: ClassVar[bool] = False
    include_terminal_basis: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if not 0 < self.gamma < math.inf:
            raise ValueError("gamma must be finite and positive")
        if (self.correction.tau_min, self.correction.tau_max) != (
            self.reward_schedule.tau_min, self.reward_schedule.tau_max
        ):
            raise ValueError("path schedules must share endpoints")

    def energy(self, x: Tensor, tau: Tensor | float) -> Tensor:
        tau = torch.as_tensor(tau, device=x.device, dtype=x.dtype)
        value = self.gamma * self.model.energy(x, tau)
        if self.reward is not None:
            value = value - self.reward_schedule.value(tau) * self.reward.value(x)
        if self.aligned:
            difference = self.target.energy(x) - self.model.energy(x, self.correction.tau_min)
            value = value + self.gamma * self.correction.value(tau) * difference
        return value

    def project(self, x: Tensor) -> Tensor:
        return x

    @property
    def max_bases(self) -> int:
        correction_bases = 1 + int(self.include_terminal_basis) if self.aligned else 0
        return 2 + int(self.reward is not None) + correction_bases

    def _model_terms(
        self, x: Tensor, tau: Tensor, terminal_active: bool,
    ) -> tuple[EnergyTerms, EnergyTerms | None]:
        model = self.model.terms(x, tau)
        terminal = self.model.terms(x, self.correction.tau_min) if terminal_active else None
        return model, terminal

    def _identity_divergence(self, x: Tensor) -> Tensor:
        return x.new_full((len(x),), x.shape[1])

    def evaluate(self, x: Tensor, tau: Tensor) -> PathEvaluation:
        """Share derivatives between weights, proposal, and VCG bases."""
        correction = self.correction.active_terms(tau) if self.aligned else None
        model, terminal = self._model_terms(x, tau, correction is not None)
        fields, divergences = [], []
        # Both paths include the scheduled task reward.
        grad_r = torch.zeros_like(x)
        lap_r = torch.zeros_like(model.laplacian)
        dt_r = torch.zeros_like(model.time_derivative)
        if self.reward is not None:
            alpha, alpha_prime = self.reward_schedule.value_and_derivative(tau)
            reward_gradient = self.reward.gradient(x)
            reward_laplacian = self.reward.laplacian(x)
            grad_r = alpha * reward_gradient
            lap_r = alpha * reward_laplacian
            dt_r = alpha_prime * self.reward.value(x)
            fields.append(grad_r if self.scale_reward_basis else reward_gradient)
            divergences.append(lap_r if self.scale_reward_basis else reward_laplacian)
        fields.extend([self.project(x), -model.gradient])
        divergences.extend([self._identity_divergence(x), -model.laplacian])

        # Phi subtracts R, so EAT adds gamma * beta * (E_min - U) to R.
        if terminal is not None and correction is not None:
            beta, beta_prime = correction
            target = self.target.terms(x)
            grad_r = grad_r + beta * self.gamma * (terminal.gradient - target.gradient)
            lap_r = lap_r + beta * self.gamma * (terminal.laplacian - target.laplacian)
            dt_r = dt_r + beta_prime * self.gamma * (terminal.energy - target.energy)
            if bool(beta != 0):
                fields.append(self.gamma * target.gradient)
                divergences.append(self.gamma * target.laplacian)
                if self.include_terminal_basis:
                    fields.append(-self.gamma * terminal.gradient)
                    divergences.append(-self.gamma * terminal.laplacian)
        return PathEvaluation(
            gradient=self.gamma * model.gradient - grad_r,
            laplacian=self.gamma * model.laplacian - lap_r,
            time_derivative=self.gamma * model.time_derivative - dt_r,
            model=model,
            reward_gradient=grad_r,
            reward_laplacian=lap_r,
            reward_time_derivative=dt_r,
            fields=torch.stack(fields, dim=1),
            divergences=torch.stack(divergences, dim=1),
        )
