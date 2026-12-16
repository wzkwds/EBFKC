"""Original DiffCLF conservative EDM energy preconditioning."""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn

from .egnn import remove_mean


class DotEBM(nn.Module):
    """Turn the equivariant EGNN vector output into a scalar energy."""

    def __init__(self, base_net: nn.Module):
        super().__init__()
        self.base_net = base_net
        self.create_graph = True

    def energy(self, time: Tensor, coordinates: Tensor) -> Tensor:
        dimensions = tuple(range(1, coordinates.ndim))
        return torch.sum(self.base_net(time, coordinates) * coordinates, dim=dimensions)

    def log_prob(self, time: Tensor, coordinates: Tensor) -> Tensor:
        return -self.energy(time, coordinates)

    def log_prob_and_grad(self, time: Tensor, coordinates: Tensor) -> tuple[Tensor, Tensor]:
        coordinates_req = coordinates.detach().requires_grad_(True)
        log_prob = self.log_prob(time, coordinates_req)
        gradient = torch.autograd.grad(
            log_prob.sum(),
            coordinates_req,
            create_graph=bool(self.create_graph),
            retain_graph=bool(self.create_graph),
        )[0]
        if not self.create_graph:
            return log_prob.detach(), gradient.detach()
        return log_prob, gradient


class EDMEnergyPreconditioning(nn.Module):
    """Function-preserving port of DiffCLF ``EDMEnergyPreconditioning``.

    Internally, ``log_prob`` and ``log_prob_and_grad`` retain the original
    ``(sigma, x)`` argument order used by the training loss.  The public
    ``energy``, ``score`` and ``denoiser`` methods retain this repository's
    ``(x, sigma)`` inference interface.
    """

    def __init__(
        self,
        base_ebm: DotEBM,
        data_mean: Tensor,
        data_var_scalar: Tensor | float,
        *,
        is_particles: bool = True,
        sigma_floor: float = 1e-4,
    ):
        super().__init__()
        self.base_ebm = base_ebm
        self.data_shape = tuple(data_mean.shape)
        self.dim = math.prod(self.data_shape)
        self.sum_indexes = tuple(range(1, len(self.data_shape) + 1))
        self.is_particles = bool(is_particles)
        self.sigma_floor = float(sigma_floor)
        self.register_buffer("data_mean", data_mean.unsqueeze(0).clone())
        self.register_buffer(
            "data_var_scalar", torch.as_tensor(data_var_scalar).clone().float()
        )
        self.register_buffer("data_mean_norm", torch.sum(torch.square(self.data_mean)))
        self.register_buffer("normalizer_levels", torch.empty(0), persistent=False)
        self.register_buffer("normalizer_values", torch.empty(0), persistent=False)

    @property
    def network(self) -> nn.Module:
        return self.base_ebm.base_net

    @property
    def sigma_data(self) -> float:
        return math.sqrt(float(self.data_var_scalar.detach()))

    def _time(self, sigma: Tensor | float, coordinates: Tensor) -> Tensor:
        value = torch.as_tensor(sigma, device=coordinates.device, dtype=coordinates.dtype)
        batch = coordinates.shape[0]
        if value.ndim == 0:
            value = value.expand(batch)
        elif value.shape[0] != batch:
            if value.numel() == 1:
                value = value.reshape(()).expand(batch)
            else:
                raise ValueError("sigma must be scalar or contain one value per batch item")
        return value.reshape(batch, *([1] * len(self.data_shape))).clamp_min(self.sigma_floor)

    def get_parameters(
        self, time: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        sigma_squared = torch.square(time)
        data_variance = self.data_var_scalar.to(device=time.device, dtype=time.dtype)
        data_mean = self.data_mean.to(device=time.device, dtype=time.dtype)
        alpha_in_squared = data_variance + sigma_squared
        alpha_in = torch.sqrt(alpha_in_squared)
        beta_in = data_mean.expand(time.shape[0], *self.data_shape)
        alpha_out = time * torch.sqrt(data_variance / (data_variance + sigma_squared))
        beta_out = (1.0 - data_variance / (data_variance + sigma_squared)) * data_mean
        alpha_skip = data_variance / (data_variance + sigma_squared)
        log_z = 0.5 * self.data_mean_norm.to(device=time.device, dtype=time.dtype) / (
            data_variance + sigma_squared
        )
        log_z = log_z + 0.5 * self.dim * torch.log(
            2.0 * torch.pi * alpha_in_squared
        )
        return alpha_in, beta_in, alpha_out, beta_out, alpha_skip, log_z.flatten()

    def log_prob(self, time: Tensor, coordinates: Tensor) -> Tensor:
        if self.is_particles:
            coordinates = remove_mean(coordinates)
        alpha_in, beta_in, _, _, _, log_z = self.get_parameters(time)
        sigma_squared = torch.square(time)
        data_variance = self.data_var_scalar.to(
            device=coordinates.device, dtype=coordinates.dtype
        )
        scaled = (coordinates - beta_in) / alpha_in
        log_prob = -0.5 * torch.sum(
            torch.square(coordinates), dim=self.sum_indexes
        ) / torch.square(alpha_in).flatten()
        log_prob = log_prob + torch.sqrt(
            data_variance / sigma_squared.flatten()
        ) * self.base_ebm.log_prob(time, scaled)
        log_prob = log_prob + sigma_squared.flatten() * torch.sum(
            self.data_mean.to(coordinates) * coordinates, dim=self.sum_indexes
        ) / (sigma_squared + data_variance).flatten()
        return log_prob - log_z

    def log_prob_and_grad(
        self, time: Tensor, coordinates: Tensor, return_denoiser: bool = False
    ) -> tuple[Tensor, Tensor]:
        if self.is_particles:
            coordinates = remove_mean(coordinates)
        alpha_in, beta_in, alpha_out, beta_out, alpha_skip, log_z = self.get_parameters(
            time
        )
        sigma_squared = torch.square(time)
        data_variance = self.data_var_scalar.to(
            device=coordinates.device, dtype=coordinates.dtype
        )
        scaled = (coordinates - beta_in) / alpha_in
        base_log_prob, base_gradient = self.base_ebm.log_prob_and_grad(time, scaled)
        log_prob = -0.5 * torch.sum(
            torch.square(coordinates), dim=self.sum_indexes
        ) / torch.square(alpha_in).flatten()
        log_prob = log_prob + torch.sqrt(
            data_variance / sigma_squared.flatten()
        ) * base_log_prob
        log_prob = log_prob + sigma_squared.flatten() * torch.sum(
            self.data_mean.to(coordinates) * coordinates, dim=self.sum_indexes
        ) / (sigma_squared + data_variance).flatten()
        log_prob = log_prob - log_z
        denoiser = alpha_skip * coordinates + alpha_out * base_gradient + beta_out
        if self.is_particles:
            denoiser = remove_mean(denoiser)
        if return_denoiser:
            return log_prob, denoiser
        return log_prob, (denoiser - coordinates) / sigma_squared

    def training_denoiser(self, time: Tensor, coordinates: Tensor) -> Tensor:
        return self.log_prob_and_grad(time, coordinates, return_denoiser=True)[1]

    def set_normalizers(self, levels: Tensor, values: Tensor) -> None:
        levels = torch.as_tensor(levels).detach().flatten()
        values = torch.as_tensor(values).detach().flatten()
        if levels.shape != values.shape:
            raise ValueError("normalizer levels and values must have the same shape")
        self.normalizer_levels = levels.to(
            device=self.data_var_scalar.device, dtype=self.data_var_scalar.dtype
        )
        self.normalizer_values = values.to(
            device=self.data_var_scalar.device, dtype=self.data_var_scalar.dtype
        )

    def normalizing_constant(self, sigma: Tensor | float, coordinates: Tensor) -> Tensor:
        if self.normalizer_levels.numel() == 0:
            return coordinates.new_zeros(coordinates.shape[0])
        sigma_flat = self._time(sigma, coordinates).reshape(coordinates.shape[0], -1)[:, 0]
        levels = self.normalizer_levels.to(sigma_flat)
        distances = torch.abs(
            torch.log(sigma_flat).unsqueeze(1) - torch.log(levels).unsqueeze(0)
        )
        indices = torch.argmin(distances, dim=1)
        return self.normalizer_values.to(sigma_flat)[indices]

    def energy(self, coordinates: Tensor, sigma: Tensor | float) -> Tensor:
        time = self._time(sigma, coordinates)
        return -self.log_prob(time, coordinates) + self.normalizing_constant(
            sigma, coordinates
        )

    def score(
        self, coordinates: Tensor, sigma: Tensor | float, create_graph: bool = False
    ) -> Tensor:
        with torch.enable_grad():
            coordinates_req = (
                coordinates
                if coordinates.requires_grad
                else coordinates.detach().requires_grad_(True)
            )
            gradient = torch.autograd.grad(
                self.energy(coordinates_req, sigma).sum(),
                coordinates_req,
                create_graph=create_graph,
            )[0]
        return -gradient

    def denoiser(
        self, coordinates: Tensor, sigma: Tensor | float, create_graph: bool = False
    ) -> Tensor:
        with torch.set_grad_enabled(create_graph):
            time = self._time(sigma, coordinates)
            if create_graph and not coordinates.requires_grad:
                coordinates = coordinates.detach().requires_grad_(True)
            if self.is_particles:
                coordinates = remove_mean(coordinates)
            alpha_in, beta_in, alpha_out, beta_out, alpha_skip, _ = self.get_parameters(time)
            scaled = (coordinates - beta_in) / alpha_in
            # All denoisers need the input gradient. Only differentiable
            # look-ahead needs a graph through that gradient.
            with torch.enable_grad():
                base_log_prob = self.base_ebm.log_prob(time, scaled.requires_grad_(True))
                base_gradient = torch.autograd.grad(base_log_prob.sum(), scaled, create_graph=create_graph)[0]
            denoiser = alpha_skip * coordinates + alpha_out * base_gradient + beta_out
            return remove_mean(denoiser) if self.is_particles else denoiser


class EDMEnergyModel(EDMEnergyPreconditioning):
    """Current-repository name backed by the original DiffCLF implementation."""

    def __init__(
        self,
        network: nn.Module,
        sigma_data: float = 1.0,
        atom_types: Optional[Tensor] = None,
        sigma_floor: float = 1e-4,
        *,
        data_mean: Optional[Tensor] = None,
        data_var_scalar: Optional[Tensor | float] = None,
    ):
        if atom_types is not None:
            labels = torch.as_tensor(atom_types, dtype=torch.long)
            if labels.shape != network.atom_type_labels.shape:
                raise ValueError("atom_types shape does not match network")
            network.atom_type_labels.copy_(labels)
        if data_mean is None:
            data_mean = torch.zeros(network.num_nodes, network.dimensions)
        variance = sigma_data**2 if data_var_scalar is None else data_var_scalar
        super().__init__(
            DotEBM(network),
            data_mean,
            variance,
            is_particles=True,
            sigma_floor=sigma_floor,
        )
