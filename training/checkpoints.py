"""Read training checkpoints and publish resumable, completed epochs."""

from __future__ import annotations

import json
import platform
import signal
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from evaluation.output import git_revision, write_json
from models.checkpoint import save_training_checkpoint
from systems.lj import DISTANCE_REGULARIZATION


def load_checkpoint(args):
    path = args.resume or args.init_checkpoint
    if path is None:
        return None
    payload = torch.load(path.expanduser(), map_location="cpu", weights_only=True)
    if args.resume:
        saved = payload.get("training_state") if isinstance(payload, dict) else None
        if not isinstance(saved, dict) or saved.get("version") != 1:
            raise ValueError("resume requires a trainer checkpoint; use --init-checkpoint for legacy model weights")
        config = payload.get("config")
        if not isinstance(config, dict) or not config.get("training") or not config.get("data"):
            raise ValueError("resume requires the saved training settings and reference data identities")
    return payload


def restore_progress(state, payload):
    """Restore the stochastic training process after the online model has been loaded."""
    saved = payload["training_state"]
    split = state.data["split"]
    if split.keys() != saved["split"].keys() or any(
        not torch.equal(indices, saved["split"][name]) for name, indices in split.items()
    ):
        raise ValueError("resume data partition changed")
    completed = saved["completed_epochs"]
    if state.config.dsm_epochs < completed["dsm"] or state.config.diffclf_epochs < completed["diffclf"]:
        raise ValueError("resume epoch targets cannot precede completed epochs")
    if completed["diffclf"] and state.config.dsm_epochs != completed["dsm"]:
        raise ValueError("cannot resume DSM after DiffCLF has started")
    if saved["rng_device_type"] != state.device.type:
        raise ValueError("exact resume requires the same device type; use --init-checkpoint to change it")

    state.step = payload["step"]
    state.completed = completed.copy()
    state.best = saved["best"].copy()
    state.history = saved["history"].copy()
    state.ema.load_state_dict(payload["ema"])
    state.ema_normalizers.copy_(payload["ema_log_normalizers"])
    for stage, optimizer in state.optimizers.items():
        optimizer.load_state_dict(saved["optimizers"][stage])
    for name, generator in state.generators.items():
        generator.set_state(saved["rng"][name])


def run_config(args, state):
    """Keep the model description usable by the sampling and input preparation scripts."""
    system = state.system
    origin = args.resume or args.init_checkpoint
    config = {
        "system": system.name, "physical_system": system.physical_system, "model": state.model_config,
        "training": asdict(state.config), "data": state.data["metadata"],
        "initialization": None if origin is None else {
            "path": str(origin.expanduser().resolve()),
            "mode": "resume_online_optimizer_and_rng" if args.resume else "ema_weights_fresh_optimizers",
        },
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "cuda": torch.version.cuda, "device": str(state.device), "threads": args.threads},
    }
    if system.name == "lj":
        config["distance_regularization"] = DISTANCE_REGULARIZATION
    elif system.molecular:
        config.update(train_temperature=system.temperature, coordinate_unit="nanometer",
                      translation_constraint="unweighted_zero_com",
                      reference_chirality_sign=state.data["reference_chirality_sign"])
    return config


def _terminate(signum, frame):
    raise KeyboardInterrupt("training terminated")


class TrainingRun:
    """Keep last.pt at the latest completed epoch, even if the next epoch fails."""

    def __init__(self, args, state):
        self.state = state
        self.config = run_config(args, state)
        self.log_every = args.log_every
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
        name = f"{state.system.name}_training_{stamp}_seed{state.config.seed}"
        self.output = (args.output_dir or Path("results") / name).expanduser().resolve()
        self.summary = {
            "status": "running", "completed_epochs": state.completed.copy(), "step": state.step,
            "resume_policy": "last.pt resumes exactly from the most recent completed epoch",
        }
        revision = git_revision()
        if revision:
            self.summary["git_revision"] = revision

    def __enter__(self):
        if self.output.exists() and any(self.output.iterdir()):
            raise FileExistsError("training output directory must be new or empty")
        self.output.mkdir(parents=True, exist_ok=True)
        write_json(self.output / "config.json", self.config)
        self.save("last.pt")
        write_json(self.output / "summary.json", self.summary)
        self.started = time.perf_counter()
        self.previous_sigterm = signal.signal(signal.SIGTERM, _terminate)
        return self

    def emit(self, row):
        line = json.dumps(row, allow_nan=False)
        with (self.output / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        print(line, flush=True)

    def save(self, name):
        state = self.state
        objective = state.objective
        payload = {
            "format_version": 1, "model": objective.model.state_dict(), "ema": state.ema.state_dict(),
            "noise_levels": objective.noise_levels, "log_normalizers": objective.log_normalizers,
            "ema_log_normalizers": state.ema_normalizers, "config": self.config,
            "data_statistics": state.data["statistics"], "step": state.step,
            "training_state": {
                "version": 1, "completed_epochs": state.completed, "best": state.best, "history": state.history,
                "split": state.data["split"], "rng_device_type": state.device.type,
                "rng": {key: generator.get_state() for key, generator in state.generators.items()},
                "optimizers": {key: optimizer.state_dict() for key, optimizer in state.optimizers.items()},
            },
        }
        path = self.output / name
        save_training_checkpoint(path, payload)
        return path

    def record_epoch(self, row, *, improved, stage_end):
        stage = row["stage"]
        self.save("last.pt")
        self.summary.update(completed_epochs=self.state.completed.copy(), step=self.state.step,
                            best=self.state.best.copy())
        if improved:
            self.save(f"best_{stage}.pt")
        if stage_end:
            self.save(f"{stage}.pt")
        write_json(self.output / "summary.json", self.summary)
        self.emit(row)

    def finish(self) -> Path:
        path = self.save("final.pt")
        self.summary.update(status="complete", checkpoint=str(path))
        return path

    def __exit__(self, exc_type, error, traceback):
        signal.signal(signal.SIGTERM, self.previous_sigterm)
        if error is not None:
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            self.summary.update(status=status, error=str(error), checkpoint=str(self.output / "last.pt"))
        self.summary["elapsed_seconds"] = time.perf_counter() - self.started
        write_json(self.output / "summary.json", self.summary)
        if error is None:
            self.emit({"event": "complete", **self.summary})
