"""Train the denoiser first, then jointly fit it and the DiffCLF normalizers."""

from __future__ import annotations

import time
from pathlib import Path

import torch

from .checkpoints import TrainingRun
from .state import TrainingState, initialize_training


def train(args) -> Path:
    state = initialize_training(args)
    config = state.config
    with TrainingRun(args, state) as run:
        train_stage(state, run, "dsm", epochs=config.dsm_epochs, batch_size=config.dsm_batch_size)
        train_stage(state, run, "diffclf", epochs=config.diffclf_epochs, batch_size=config.diffclf_batch_size)
        return run.finish()


def train_stage(state: TrainingState, run: TrainingRun, stage: str, *, epochs: int, batch_size: int):
    """Epoch targets include previously completed epochs. Zero skips the stage."""
    completed = state.completed[stage]
    if completed >= epochs:
        return
    if completed == 0:
        initial = validation_loss(state, stage)
        run.emit({"event": "stage_start", "stage": stage, "initial_ema_validation": initial})

    for epoch in range(completed + 1, epochs + 1):
        started = time.perf_counter()
        training = train_epoch(state, run, stage, epoch, batch_size)
        validation = validation_loss(state, stage)
        row = {
            "event": "epoch", "stage": stage, "epoch": epoch, "step": state.step,
            "train": training, "ema_validation": validation, "seconds": time.perf_counter() - started,
        }
        state.completed[stage] = epoch
        state.history.append(row)
        improved = state.best[stage] is None or validation["loss"] < state.best[stage]
        if improved:
            state.best[stage] = validation["loss"]
        run.record_epoch(row, improved=improved, stage_end=epoch == epochs)


def train_epoch(state: TrainingState, run: TrainingRun, stage: str, epoch: int, batch_size: int) -> dict:
    """Shuffle uniform data once. Draw weighted OPES frames with replacement."""
    samples = state.data["train"]
    weights = state.data.get("train_weights")
    shuffle = state.generators["shuffle"]
    if weights is None:
        order = torch.randperm(len(samples), generator=shuffle)
    else:
        order = torch.multinomial(weights, len(samples), replacement=True, generator=shuffle)

    objective = state.objective
    optimizer = state.optimizers[stage]
    generator = state.generators[stage]
    totals = dict.fromkeys(("loss", "denoising", "classification", "gradient_norm"), 0.)
    objective.model.train()
    for indices in order.split(batch_size):
        clean = samples[indices].to(objective.noise_levels)
        objective.zero_grad(set_to_none=True)
        losses = objective(clean, stage, generator)
        if not torch.isfinite(losses["loss"]):
            raise FloatingPointError(f"non-finite {stage} loss at step {state.step + 1}")
        losses["loss"].backward()
        norm = gradient_norm_and_clip(objective.parameters(), state.config.gradient_clip)
        optimizer.step()

        if stage == "diffclf":
            objective.anchor_log_normalizers()
            state.ema_normalizers.lerp_(objective.log_normalizers.detach(), 1 - state.config.ema_decay)
        state.ema.update(objective.model)
        state.step += 1

        metrics = {key: float(value.detach()) for key, value in losses.items()}
        metrics["gradient_norm"] = float(norm)
        for key, value in metrics.items():
            totals[key] += value * len(indices)
        if run.log_every and state.step % run.log_every == 0:
            run.emit({"event": "step", "stage": stage, "epoch": epoch, "step": state.step, **metrics})
    return {key: value / len(samples) for key, value in totals.items()}


def gradient_norm_and_clip(parameters, maximum: float) -> torch.Tensor:
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients:
        raise FloatingPointError("training produced no gradients")
    norm = torch.stack([g.detach().double().square().sum() for g in gradients]).sum().sqrt()
    if not torch.isfinite(norm):
        raise FloatingPointError("non-finite training gradient")
    if maximum:
        scale = (maximum / norm.clamp_min(1e-300)).clamp_max(1.)
        for gradient in gradients:
            gradient.mul_(scale.to(gradient))
    return norm


def validation_loss(state: TrainingState, stage: str) -> dict:
    """Use a fixed validation stream and global frame weights across all batches."""
    config, objective = state.config, state.objective
    model = objective.model
    samples = state.data["validation"]
    weights = state.data.get("validation_weights")
    generator = torch.Generator(device=state.device).manual_seed(config.seed + (31 if stage == "dsm" else 32))
    totals = dict.fromkeys(("loss", "denoising", "classification"), 0.)
    normalizers = objective.log_normalizers.detach().clone()
    with state.ema.average_parameters(model):
        try:
            model.eval().requires_grad_(False)
            model.base_ebm.create_graph = False
            with torch.no_grad():
                objective.log_normalizers.copy_(state.ema_normalizers)
            for offset in range(0, len(samples), config.validation_batch_size):
                section = slice(offset, offset + config.validation_batch_size)
                batch = samples[section].to(objective.noise_levels)
                # Conservative denoisers still need input derivatives at validation time.
                with torch.enable_grad():
                    if weights is None:
                        losses = objective(batch, stage, generator)
                    else:
                        losses = objective(batch, stage, generator, weights=weights[section].to(state.device))
                for key, value in losses.items():
                    if not torch.isfinite(value):
                        raise FloatingPointError("non-finite validation loss")
                    totals[key] += float(value.detach()) * (len(batch) if weights is None else 1)
        finally:
            with torch.no_grad():
                objective.log_normalizers.copy_(normalizers)
            model.train().requires_grad_(True)
            model.base_ebm.create_graph = True
    return totals if weights is not None else {key: value / len(samples) for key, value in totals.items()}
