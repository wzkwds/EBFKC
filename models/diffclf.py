"""Conservative DSM and bi-level DiffCLF objectives from the original trainer."""

import math
from contextlib import contextmanager

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .egnn import remove_mean


def compute_loss_edm(model, clean: Tensor, noise_levels: Tensor, *, generator: torch.Generator) -> Tensor:
    indices = torch.randint(len(noise_levels), (len(clean),), device=clean.device, generator=generator)
    times = noise_levels[indices].view(-1, 1, 1).to(clean)
    noise = remove_mean(torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator))
    denoised = remove_mean(model.training_denoiser(times, clean + times * noise))
    variance = model.data_var_scalar.to(clean)
    weights = ((times.square() + variance) / (times.square() * variance)).flatten()
    # Keep the source normalization by ambient dimension, including translations.
    return weights * (denoised - clean).square().flatten(1).sum(1) / math.prod(clean.shape[1:])


def compute_loss_both(
    model, clean: Tensor, log_normalizers: Tensor, noise_levels: Tensor, *, generator: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """Two levels are sampled independently with replacement, sharing diagonal evaluations."""
    batch, shape = len(clean), clean.shape[1:]
    indices = torch.randint(len(noise_levels), (batch, 2), device=clean.device, generator=generator)
    times = noise_levels[indices].view(batch, 2, 1, 1).to(clean)
    expanded = clean[:, None].expand(-1, 2, -1, -1)
    noise = torch.randn(expanded.shape, device=clean.device, dtype=clean.dtype, generator=generator)
    noisy = remove_mean(expanded + times * noise)
    diagonal, denoiser = model.log_prob_and_grad(times.reshape(-1, 1, 1), noisy.reshape(-1, *shape),
                                                return_denoiser=True)
    diagonal = diagonal.view(batch, 2)
    denoiser = remove_mean(denoiser.view(batch, 2, *shape))
    sigma_s, sigma_t = times[:, 0], times[:, 1]
    f_s, f_t = log_normalizers[indices[:, 0]], log_normalizers[indices[:, 1]]
    classification = .5 * F.softplus(model.log_prob(sigma_t, noisy[:, 0]) - f_t - diagonal[:, 0] + f_s)
    classification += .5 * F.softplus(model.log_prob(sigma_s, noisy[:, 1]) - f_s - diagonal[:, 1] + f_t)
    variance = model.data_var_scalar.to(clean)
    weights = ((times.square() + variance) / (times.square() * variance)).flatten()
    denoising = weights * (denoiser - expanded).square().flatten(2).sum(-1).flatten() / math.prod(shape)
    return denoising, classification


class DiffCLFObjective(nn.Module):
    def __init__(self, model, noise_levels: Tensor, classification_weight: float = 1.):
        super().__init__()
        if (noise_levels.ndim != 1 or len(noise_levels) < 2 or not torch.isfinite(noise_levels).all()
                or not (noise_levels > 0).all() or not (noise_levels.diff() > 0).all()):
            raise ValueError("noise levels must be finite, positive, and strictly increasing")
        if not 0 < classification_weight < math.inf:
            raise ValueError("classification weight must be finite and positive; use zero epochs to skip a stage")
        self.model = model
        self.register_buffer("noise_levels", noise_levels)
        self.log_normalizers = nn.Parameter(torch.zeros_like(noise_levels))
        self.classification_weight = classification_weight

    def forward(self, clean: Tensor, stage: str, generator: torch.Generator, *,
                weights: Tensor | None = None) -> dict[str, Tensor]:
        """Average training losses, or sum validation contributions with global frame weights."""
        clean = remove_mean(clean)
        if stage == "dsm":
            denoising = compute_loss_edm(self.model, clean, self.noise_levels, generator=generator)
            classification = torch.zeros_like(denoising)
        elif stage == "diffclf":
            denoising, classification = compute_loss_both(
                self.model, clean, self.log_normalizers, self.noise_levels, generator=generator)
        else:
            raise ValueError("stage must be dsm or diffclf")
        if weights is None:
            denoising, classification = denoising.mean(), classification.mean()
        else:
            # DiffCLF draws two noise levels per frame, with one shared frame weight.
            denoising = (denoising.reshape(len(clean), -1).mean(1) * weights).sum()
            classification = (classification.reshape(len(clean)) * weights).sum()
        return {"loss": denoising + self.classification_weight * classification,
                "denoising": denoising, "classification": classification}

    @torch.no_grad()
    def anchor_log_normalizers(self) -> None:
        self.log_normalizers.sub_(self.log_normalizers[-1].clone())


class ExponentialMovingAverage:
    """Copy the first update, then apply EMA, matching the original model EMA."""
    def __init__(self, model: nn.Module, decay: float = .999):
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay, self.num_updates = decay, 0
        self.shadow = {key: value.detach().clone() for key, value in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for key, value in model.state_dict().items():
            if value.is_floating_point() and self.num_updates:
                self.shadow[key].lerp_(value.detach(), 1 - self.decay)
            else:
                self.shadow[key].copy_(value.detach())
        self.num_updates += 1

    def state_dict(self) -> dict:
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": self.shadow}

    def load_state_dict(self, state: dict) -> None:
        if state["decay"] != self.decay or state["shadow"].keys() != self.shadow.keys():
            raise ValueError("EMA state does not match the model or decay")
        self.num_updates = int(state["num_updates"])
        for key, value in state["shadow"].items():
            self.shadow[key].copy_(value)

    @contextmanager
    def average_parameters(self, model: nn.Module):
        original = {key: value.detach().clone() for key, value in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield
        finally:
            model.load_state_dict(original)
