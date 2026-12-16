"""Molecular look-ahead paths and moves for annealing and umbrella diffusion."""

from dataclasses import dataclass
import math

import torch

from .lookahead import DenoisedLookAheadParticlePath
from .smc import SMCHooks, systematic_resample
from .umbrella import UmbrellaReward
from systems.molecular import rotate_torsion


class ALDPPath(DenoisedLookAheadParticlePath):
    """Physical energies already contain 1/(R T_target).

    Phi = gamma E_tau + beta [U/(R T_target) - gamma E_min](fold(m))
          - alpha reward(fold(m)).

    The umbrella reward is -V/(R T_target) and is active for both paths.
    MIT omits the residual. Both paths fold the final coordinates to the
    reference chirality; only EAT has the physical Boltzmann endpoint.
    """

    # The original umbrella VCG fit omits a nearly zero restraint column.
    # Energy, gradient and weight terms still use the full schedule.
    reward_basis_threshold = 1e-4

    def terminal_map(self, x, tau, *, preserve_graph=False):
        with torch.enable_grad() if preserve_graph else torch.no_grad():
            mapped = super().terminal_map(x, tau, preserve_graph=preserve_graph)
            return self.target.fold_coordinates(mapped)

    def _terminal_component(self, mapped, component):
        if component == "reward" and isinstance(self.reward, UmbrellaReward):
            return self.reward.value_and_grad(mapped)
        if component != "residual":
            return super()._terminal_component(mapped, component)
        terminal = self.model.terms(mapped, self.correction.tau_min,
                                    time_derivative=False, laplacian=False)
        energy, gradient = self.target.energy_and_grad(mapped)
        return energy - self.gamma * terminal.energy, gradient - self.gamma * terminal.gradient

    def _model_energy(self, x, tau):
        size = self.model.config.batch_size
        times = torch.as_tensor(tau, device=x.device, dtype=x.dtype)
        return torch.cat([self.model.energy(x[i:i + size], times[i:i + size] if times.ndim else times)
                          for i in range(0, len(x), size)])

    def _energy_coefficients(self, tau):
        """Signed coefficients for the physical residual and the umbrella restraint."""
        active = {}
        if self.aligned:
            beta = self.correction.value(tau)
            if bool((beta != 0).any()):
                active["residual"] = beta
        if self.reward is not None:
            alpha = self.reward_schedule.value(tau)
            if bool((alpha != 0).any()):
                active["reward"] = -alpha
        return active

    def energy(self, x, tau):
        tau = self._time(x, tau)
        value = self.gamma * self._model_energy(x, tau)
        active = self._energy_coefficients(tau)
        if not active:
            return value
        mapped = self.terminal_map(x, tau)
        if "residual" in active:
            residual = self.target.energy(mapped) - self.gamma * self._model_energy(mapped, self.correction.tau_min)
            value = value + active["residual"] * residual
        if "reward" in active:
            value = value + active["reward"] * self.reward.value(mapped)
        return value

    def energy_and_grad(self, x, tau):
        """First derivatives only, including the detached physical gradient VJP."""
        tau = self._time(x, tau)
        model = self.model.terms(x, tau, time_derivative=False, laplacian=False)
        value, gradient = self.gamma * model.energy, self.gamma * model.gradient
        active = self._energy_coefficients(tau)
        if active:
            terms = self._pullback(x, tau, tuple(active), time_derivative=False)
            for name, coefficient in active.items():
                value = value + coefficient * terms[name].energy
                gradient = gradient + coefficient.unsqueeze(-1) * terms[name].gradient
        return value, gradient


@dataclass(frozen=True)
class MolecularMoveConfig:
    alive_filter: bool = True
    alive_cutoff_beta_u: float = 10.0
    mala_interval: int = 25
    mala_steps: int = 2
    resampling_mala_steps: int = 4
    mala_step_size: float = 0.02
    mala_beta_step_scale: float = 1e-6
    torsion_sweeps: int = 1
    torsion_max_angle: float = math.pi
    mala_start_step: int | None = None
    terminal_mala_steps: int = 0
    terminal_mala_step_size: float = 1.5e-6
    terminal_torsion_sweeps: int = 0

    def __post_init__(self):
        if self.mala_start_step is not None and (type(self.mala_start_step) is not int or self.mala_start_step < 1):
            raise ValueError("mala_start_step must be a positive integer or None")
        for name in ("mala_interval", "mala_steps", "resampling_mala_steps", "torsion_sweeps",
                     "terminal_mala_steps", "terminal_torsion_sweeps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("alive_cutoff_beta_u", "mala_step_size", "mala_beta_step_scale", "torsion_max_angle",
                     "terminal_mala_step_size"):
            if not 0 < getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be finite and positive")
        if self.torsion_max_angle > math.pi:
            raise ValueError("torsion_max_angle must be at most pi")


def mala(path, x, tau, epsilon, steps, generator):
    """Metropolis-adjusted Langevin moves in the zero-COM subspace."""
    rates = []
    energy, gradient = path.energy_and_grad(x, tau)
    for _ in range(steps):
        forward = path.project(x - epsilon * gradient)
        noise = path.project(torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator))
        proposal = path.project(forward + math.sqrt(2 * epsilon) * noise)
        finite = torch.isfinite(proposal).all(1)
        safe = torch.where(finite[:, None], proposal, x)
        proposed_energy, proposed_gradient = path.energy_and_grad(safe, tau)
        reverse = path.project(safe - epsilon * proposed_gradient)
        log_ratio = (energy.double() - proposed_energy.double()
                     - (x.double() - reverse.double()).square().sum(1) / (4 * epsilon)
                     + (safe.double() - forward.double()).square().sum(1) / (4 * epsilon))
        valid = finite & torch.isfinite(proposed_gradient).all(1) & torch.isfinite(log_ratio)
        uniform = torch.rand(len(x), device=x.device, dtype=torch.float64, generator=generator)
        accepted = valid & (uniform.log() < log_ratio.clamp(max=0))
        x = torch.where(accepted[:, None], safe, x)
        energy = torch.where(accepted, proposed_energy, energy)
        gradient = torch.where(accepted[:, None], proposed_gradient, gradient)
        rates.append(accepted.double().mean())
    return x, float(torch.stack(rates).mean())


def torsion_metropolis(path, x, tau, config, generator, *, sweeps=None):
    energy = path.energy(x, tau).double()
    rates = []
    for _ in range(config.torsion_sweeps if sweeps is None else sweeps):
        for definition in path.target.torsion_definitions:
            angles = (2 * torch.rand(len(x), device=x.device, dtype=x.dtype, generator=generator) - 1) * config.torsion_max_angle
            coordinates = x.reshape(len(x), path.geometry.particles, 3)
            proposal = path.project(rotate_torsion(coordinates, definition, angles).flatten(1))
            finite = torch.isfinite(proposal).all(1)
            proposal = torch.where(finite[:, None], proposal, x)
            proposed_energy = path.energy(proposal, tau).double()
            ratio = energy - proposed_energy
            uniform = torch.rand(len(x), device=x.device, dtype=torch.float64, generator=generator)
            accepted = finite & torch.isfinite(ratio) & (uniform.log() < ratio.clamp(max=0))
            x = torch.where(accepted[:, None], proposal, x)
            energy = torch.where(accepted, proposed_energy, energy)
            rates.append(accepted.double().mean())
    return x, float(torch.stack(rates).mean())


class ALDPMoves(SMCHooks):
    """Original alive/resample/periodic move ordering, with explicit diagnostics."""

    def __init__(self, path: ALDPPath, config: MolecularMoveConfig):
        self.path, self.config = path, config
        self.fallback = None
        self.roots = None
        self.last_state = None
        self.completed_steps = 0
        self._parents = []
        self.diagnostics = {"alive": [], "moves": [], "ancestry": [], "ancestry_events": []}

    @property
    def parent_indices(self):
        """One parent row per selection event. Generation zero is the initial population."""
        if self._parents:
            return torch.stack(self._parents).cpu()
        return torch.empty((0, 0 if self.roots is None else len(self.roots)), dtype=torch.long)

    def _select(self, indices, operation, tau, *, fallback=False, terminal=False):
        roots, source = self.fallback[2:] if fallback else (self.roots, len(self._parents))
        self.roots = roots[indices]
        self._parents.append(indices.detach().clone())
        self.diagnostics["ancestry_events"].append({
            "step": self.completed_steps if terminal else self.completed_steps + 1,
            "tau": float(tau), "operation": operation,
            "source_generation": source, "target_generation": len(self._parents),
        })

    def _remember(self, x, log_weights, tau):
        self.last_state = {"particles": x.detach().clone(), "log_weights": log_weights.detach().clone(),
                           "tau": float(tau), "completed_steps": self.completed_steps}

    def _filter(self, x, log_weights, tau, generator, *, terminal=False):
        if self.roots is None:
            self.roots = torch.arange(len(x), device=x.device)
        beta = float(self.path.correction.value(tau)) if self.path.aligned else 0.0
        stats = {"step": self.completed_steps, "tau": float(tau), "terminal": terminal,
                 "filtered": 0, "fallback": False, "threshold": None}
        if not self.config.alive_filter or beta == 0:
            self.diagnostics["alive"].append(stats)
            return x, log_weights
        mapped = self.path.terminal_map(x, tau)
        energy, gradient = self.path.target.energy_and_grad(mapped)
        threshold = self.config.alive_cutoff_beta_u / max(beta, 1e-12)
        valid = torch.isfinite(energy) & torch.isfinite(gradient).all(1) & (energy < threshold)
        stats.update(filtered=int((~valid).sum()), threshold=threshold)
        if not bool(valid.any()):
            if self.fallback is None or terminal:
                self.diagnostics["alive"].append(stats)
                raise FloatingPointError(f"alive filter rejected every particle at tau={float(tau):.6g}")
            old_x, old_weights = self.fallback[:2]
            indices = systematic_resample(old_weights, generator, count=len(x))
            self._select(indices, "alive_filter_fallback", tau, fallback=True)
            x = old_x[indices]
            log_weights = torch.full_like(log_weights, -math.log(len(x)))
            stats["fallback"] = True
        elif not bool(valid.all()):
            normalized = log_weights.masked_fill(~valid, -torch.inf).log_softmax(0)
            live = valid.nonzero().flatten()
            dead = (~valid).nonzero().flatten()
            replacements = live[systematic_resample(normalized[live], generator, count=len(dead))]
            indices = torch.arange(len(x), device=x.device)
            indices[dead] = replacements
            self._select(indices, "terminal_alive_filter" if terminal else "alive_filter", tau, terminal=terminal)
            x = x[indices]
            log_weights = normalized + math.log(len(live) / len(x))
            log_weights[dead] = -math.log(len(x))
            log_weights = log_weights.log_softmax(0)
        self.fallback = (x.detach().clone(), log_weights.detach().clone(), self.roots.clone(), len(self._parents))
        self.diagnostics["alive"].append(stats)
        return x, log_weights

    def before_step(self, x, log_weights, tau, generator):
        self._remember(x, log_weights, tau)
        x, log_weights = self._filter(x, log_weights, tau, generator)
        self._remember(x, log_weights, tau)
        return x, log_weights

    def _move_schedule(self, tau):
        beta = float(self.path.correction.value(tau))
        if self.path.reward is None:
            # Annealing uses the same move schedule for MIT and EAT.
            return beta
        return max(beta if self.path.aligned else 0., float(self.path.reward_schedule.value(tau)))

    def _epsilon(self, tau):
        return min(self.config.mala_step_size, self.config.mala_beta_step_scale / max(self._move_schedule(tau), 1e-4))

    def _mala(self, x, tau, steps, generator, trigger):
        terminal = trigger == "terminal"
        epsilon = self.config.terminal_mala_step_size if terminal else self._epsilon(tau)
        x, rate = mala(self.path, x, tau, epsilon, steps, generator)
        step = self.completed_steps if terminal else self.completed_steps + 1
        self.diagnostics["moves"].append({"step": step, "tau": float(tau),
                                          "trigger": trigger, "kind": "mala", "steps": steps,
                                          "epsilon": epsilon, "acceptance": rate})
        return x

    def _torsions(self, x, tau, sweeps, generator, trigger):
        x, rate = torsion_metropolis(self.path, x, tau, self.config, generator, sweeps=sweeps)
        step = self.completed_steps if trigger == "terminal" else self.completed_steps + 1
        self.diagnostics["moves"].append({"step": step, "tau": float(tau), "trigger": trigger,
                                          "kind": "torsion", "sweeps": sweeps, "acceptance": rate})
        return x

    def after_resample(self, x, tau, indices, generator):
        self._select(indices, "resampling", tau)
        # Resample-move is immediate, independent of the periodic MALA clock.
        if self.config.resampling_mala_steps:
            return self._mala(x, tau, self.config.resampling_mala_steps, generator, "resampling"), True
        return x, False

    def after_step(self, x, tau, step, generator):
        config = self.config
        periodic = (config.mala_interval > 0 and step % config.mala_interval == 0
                    and float(tau) > self.path.correction.tau_min * (1 + 1e-7)
                    and config.mala_steps > 0
                    and (step >= config.mala_start_step if config.mala_start_step is not None
                         else self._move_schedule(tau) > 1e-4))
        if periodic:
            x = self._mala(x, tau, config.mala_steps, generator, "periodic")
            if config.torsion_sweeps:
                x = self._torsions(x, tau, config.torsion_sweeps, generator, "periodic")
        self.completed_steps = step
        self.diagnostics["ancestry"].append({"step": step, "unique_roots": len(self.roots.unique())})
        return x

    def finish(self, x, log_weights, tau, generator):
        x = self.path.target.fold_coordinates(self.path.project(x))
        self._remember(x, log_weights, tau)
        x, log_weights = self._filter(x, log_weights, tau, generator, terminal=True)
        # These moves preserve the restrained endpoint and its particle weights.
        if self.config.terminal_mala_steps:
            x = self._mala(x, tau, self.config.terminal_mala_steps, generator, "terminal")
        if self.config.terminal_torsion_sweeps:
            x = self._torsions(x, tau, self.config.terminal_torsion_sweeps, generator, "terminal")
        if self.config.terminal_mala_steps or self.config.terminal_torsion_sweeps:
            x = self.path.target.fold_coordinates(self.path.project(x))
        self._remember(x, log_weights, tau)
        masses = torch.zeros(len(x), device=x.device, dtype=torch.float64)
        masses.scatter_add_(0, self.roots, log_weights.double().softmax(0))
        self.diagnostics["terminal_unique_roots"] = len(self.roots.unique())
        self.diagnostics["terminal_root_ess"] = float(masses.square().sum().reciprocal())
        return x, log_weights
