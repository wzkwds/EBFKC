"""Persist ALDP annealing runs and replay their equally weighted terminal draws."""

from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import platform
import time
import traceback
from zoneinfo import ZoneInfo

import torch

from systems.aldp import AlanineDipeptide
from systems.aldp_inputs import load_aldp_reference
from systems.assets import file_sha256
from systems.torch_energy import with_energy_backend

from .aldp import ALDPMetricConfig, evaluate_aldp, plot_aldp
from .output import git_revision, write_json


def _stamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def save_summary(directory, runs):
    summary = {"runs": runs}
    revision = git_revision()
    if revision:
        summary["git_revision"] = revision
    write_json(directory / f"aldp_summary_{_stamp()}.json", summary)


class ALDPResults:
    """Record a sampling snapshot on failure and preserve completed samples for reevaluation."""

    def __init__(self, inputs, args, *, method, seed, device, sampler, moves):
        self.inputs, self.args, self.device, self.moves = inputs, args, device, moves
        self.output = args.output_dir / f"aldp_annealing_{method}_{_stamp()}_seed{seed}"
        self.output.mkdir(parents=True, exist_ok=False)
        assets = inputs.specification["assets"]
        path = moves.path
        self.config = {
            "format_version": 1, "system": "aldp", "task": "annealing", "method": method,
            "seed": seed, "probe_seed": seed + 1, "particles": args.particles, "gamma": inputs.gamma,
            "experiment": inputs.specification["experiment"], "smc": asdict(sampler),
            "molecular_moves": asdict(moves.config), "correction": asdict(path.correction),
            "lookahead": asdict(path.lookahead), "derivatives": asdict(path.model.config),
            "model_config": inputs.checkpoint["config"]["model"],
            "checkpoint_physical_system": inputs.checkpoint["config"].get("physical_system"),
            "physical_target": inputs.target.manifest, "input_manifest": str(args.manifest.resolve()),
            "inputs": {role: {"path": str(location)} for role, location in inputs.paths.items()},
            "device": str(device), "dtype": args.dtype, "python": platform.python_version(),
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "terminal_sampling": "Fold chirality, apply the EAT alive filter if enabled, then resample systematically.",
        }
        write_json(self.output / "config.json", self.config, default=_json_default)
        self.manifest = {
            "status": "running", "method": method, "seed": seed, "particles": args.particles,
            "use_vcg": sampler.use_vcg, "output": str(self.output.resolve()),
            "target_reference_sha256": assets["target_reference"].get("sha256"),
        }
        write_json(self.output / "manifest.json", self.manifest)
        print(f"Starting {method}: seed={seed}, N={args.particles}, steps={args.steps}, "
              f"VCG={sampler.use_vcg}, output={self.output}", flush=True)
        self.started = time.perf_counter()

    def save_samples(self, result, indices, seconds):
        particles = result.particles.reshape(-1, 22, 3)
        samples = particles[indices].cpu()
        torch.save({
            "samples": samples, "particles": particles.cpu(), "log_weights": result.log_weights.cpu(),
            "terminal_indices": indices.cpu(), "root_ids": self.moves.roots.cpu(),
        }, self.output / "samples.pt")
        torch.save(result.diagnostics, self.output / "diagnostics.pt")
        write_json(self.output / "molecular_diagnostics.json", self.moves.diagnostics)
        self.manifest.update(
            status="sampled", sampling_seconds=seconds, samples_sha256=file_sha256(self.output / "samples.pt"),
            final_ess=float(result.log_weights.softmax(0).square().sum().reciprocal()),
            resampling_count=int(result.diagnostics["resampled"].sum()),
            alive_replacements=sum(row["filtered"] for row in self.moves.diagnostics["alive"]),
        )
        write_json(self.output / "manifest.json", self.manifest)
        return samples

    def evaluate(self, samples):
        metrics = evaluate_samples(
            samples, self.inputs.target_reference["samples"], self.inputs.target, self.config,
            self.args, self.device, source=self.output, output=self.output,
        )
        self.manifest.update(status="complete", metrics=metrics)

    def record_failure(self, error):
        sampling = self.manifest["status"] == "running"
        self.manifest.update(
            status="sampling_failed" if sampling else "evaluation_failed",
            error=f"{type(error).__name__}: {error}", completed_steps=self.moves.completed_steps,
        )
        if sampling and self.moves.last_state is not None:
            snapshot = {key: value.cpu() if isinstance(value, torch.Tensor) else value
                        for key, value in self.moves.last_state.items()}
            torch.save(snapshot, self.output / "partial_state.pt")
            write_json(self.output / "molecular_diagnostics.json", self.moves.diagnostics)
        (self.output / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        traceback.print_exc()

    def finish(self):
        self.manifest["elapsed_seconds"] = time.perf_counter() - self.started
        write_json(self.output / "manifest.json", self.manifest)
        return self.manifest["status"] == "complete", self.manifest


def evaluate_samples(samples, reference, target, config, args, device, *, source, output):
    """Use terminal draws for both immediate evaluation and replay."""
    if tuple(samples.shape) != (config["particles"], 22, 3) or not torch.isfinite(samples).all():
        raise ValueError("saved samples must be finite [N, 22, 3] matching the run configuration")
    tolerance = 64 * torch.finfo(samples.dtype).eps * max(1.0, float(samples.abs().max()))
    if float(samples.mean(1).abs().max()) > tolerance or not bool(target.support_mask(samples).all()):
        raise ValueError("saved samples violate the zero-COM/reference-chirality contract")
    started = time.perf_counter()
    metric = ALDPMetricConfig(samples=args.metric_samples, seed=args.metric_seed, bins=args.plot_bins)
    metrics, metadata, plots = evaluate_aldp(samples, reference, target, metric, device=device)
    output.mkdir(parents=True, exist_ok=True)
    if not args.no_plots:
        plot_aldp(plots, output, config["method"], bins=args.plot_bins)
    write_json(output / "metrics.json", metrics)
    write_json(output / "evaluation.json", {
        **metadata, "metric_config": asdict(metric), "method": config["method"],
        "source_run": str(source.resolve()), "reference": config["inputs"]["target_reference"],
        "physical_target": target.manifest, "device": str(device), "dtype": "float64",
        "plots": not args.no_plots, "elapsed_seconds": time.perf_counter() - started,
    }, default=_json_default)
    print(f"{config['method']}: energy-W2={metrics['energy_w2']:.6g}, torus-W2={metrics['torus_w2']:.6g}", flush=True)
    return metrics


def evaluate_saved(source, args, device):
    """Validate a saved endpoint and rebuild only the physical target needed for metrics."""
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config.get("system") != "aldp" or config.get("task") != "annealing":
        raise ValueError("evaluation requires an ALDP annealing run")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("samples_sha256") != file_sha256(source / "samples.pt"):
        raise ValueError("saved samples SHA-256 does not match the run manifest")
    samples = torch.load(source / "samples.pt", map_location="cpu", weights_only=True)["samples"]
    asset = config["inputs"]["target_reference"]
    reference_path = args.target_reference or Path(asset["path"])
    temperature = config["experiment"]["target_temperature"]
    # Earlier runs stored the reference identity in the configuration.
    reference = load_aldp_reference(
        reference_path, config["model_config"], temperature=temperature,
        expected_sha256=manifest.get("target_reference_sha256", asset.get("sha256")),
    )
    target = AlanineDipeptide(config["model_config"], temperature=temperature,
                              physical_system=config["checkpoint_physical_system"])
    try:
        target.condition_on_reference_chirality(reference["samples"])
        target = with_energy_backend(target, args.energy_backend, compile=args.torch_energy_compile,
                                     chunk_size=args.torch_energy_chunk_size)
        output = source / f"evaluation_{_stamp()}"
        evaluate_samples(samples, reference["samples"], target, config, args, device, source=source, output=output)
        return output
    finally:
        target.close()
