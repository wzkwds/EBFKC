"""Reference validation and weighted evaluation for DW4 and LJ13 sampling runs."""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from methods.smc import systematic_resample
from systems.assets import file_sha256
from systems.particles import task_system
from systems.reference import ParticleSystem, load_reference

from .metrics import MetricConfig, evaluate
from .output import git_revision, write_json


def reference_paths(system_name: str, args: argparse.Namespace, tasks: tuple[str, ...]) -> dict[str, Path]:
    if args.reference and len(set(tasks)) != 1:
        raise ValueError("--reference requires one task; use --annealing-reference and --reward-reference for both")
    paths = {}
    for task in set(tasks):
        specific = getattr(args, f"{task}_reference")
        if args.reference and specific:
            raise ValueError(f"use only one of --reference and --{task}-reference")
        path = specific or args.reference
        if path is None:
            raise ValueError(f"provide --{task}-reference (generate it with sample_reference.py --system {system_name} --task {task}), "
                             "or use --no-evaluation for sampling only")
        paths[task] = path.expanduser().resolve()
    return paths


def reference_baseline(
    payload: dict, target: ParticleSystem, count: int, config: MetricConfig,
) -> dict:
    """A diagnostic reference split, keeping every chain in only one partition.

    This is a finite-sample comparison, not a calibrated acceptance threshold.
    Legacy files without chain IDs cannot establish a disjoint-chain baseline.
    """
    chains = payload.get("chain_ids")
    if chains is None:
        return {"status": "unavailable", "reason": "reference has no chain IDs"}
    unique = chains.unique()
    if len(unique) < 2:
        return {"status": "unavailable", "reason": "reference has fewer than two chains"}
    generator = torch.Generator().manual_seed(config.seed)
    order = unique[torch.randperm(len(unique), generator=generator)]
    left = torch.isin(chains, order[:len(order) // 2]).nonzero().flatten()
    right = torch.isin(chains, order[len(order) // 2:]).nonzero().flatten()
    if min(len(left), len(right)) < 2:
        return {"status": "unavailable", "reason": "chain split has fewer than two samples per side"}
    left = left[torch.randperm(len(left), generator=generator)[:count]]
    samples = payload["samples"].to(torch.float64)
    baseline = evaluate(samples[left], samples.new_zeros(len(left)), samples[right],
                        target.energy, config, pair_distances=target.pair_distances)
    return {"status": "complete", "metrics": baseline, "sample_count": len(left), "reference_count": len(right),
            "sample_chain_count": int(chains[left].unique().numel()),
            "reference_chain_count": int(chains[right].unique().numel()), "seed": config.seed,
            "selection": "seeded disjoint chain halves; random sample subset from the first half",
            "interpretation": "finite-sample diagnostic; not an acceptance threshold"}


def prepare_evaluation(
    system_type: type[ParticleSystem], args: argparse.Namespace, path: Path, run_config: dict,
) -> dict:
    name = system_type.name
    if run_config.get("system_name", name) != name:
        raise ValueError(f"evaluation requires a run for {name.upper()}")
    base = system_type(**run_config["system"])
    parameters = {"gamma": run_config["gamma"], "reward_lambda_prime": run_config["reward_lambda_prime"] or 0.0}
    config = MetricConfig(args.mmd_bandwidth, args.mmd_features, args.swd_projections, args.metric_seed)
    payload = load_reference(path, base, run_config["task"], **parameters)
    if len(payload["samples"]) < 2:
        raise ValueError("evaluation requires at least two reference samples")
    target = task_system(base, run_config["task"], **parameters)
    reference = {"path": str(path), "count": len(payload["samples"]), "spec": payload["reference_spec"]}
    if payload.get("reference_validation"):
        reference["validation"] = payload["reference_validation"]
    pair_count = base.particles * (base.particles - 1) // 2
    metadata = {
        "metric_config": asdict(config), "device": "cpu", "dtype": "float64",
        "weighting": "normalized SMC weights on particles; no terminal resampling or sample filtering",
        "metric_space": "flattened zero-COM Cartesian coordinates for MMD and SWD",
        "mmd_definition": "Gaussian-kernel MMD estimated with seeded random Fourier features (not squared)",
        "swd_definition": "mean weighted empirical W1 over seeded unit directions",
        "rdf_definition": f"unordered pair-distance probability distribution; configuration weight divided by {pair_count}",
        "energy_definition": "gamma * U/T" if run_config["task"] == "annealing" else "U/T - reward",
        "energy_source": "true task target, shared by EAT and MIT",
        "target_system": asdict(target),
        "reference": reference,
        "reference_baseline": reference_baseline(payload, target, run_config["particles"], config),
        "plots": {"enabled": not args.no_plots, "bins": args.plot_bins, "support": "full", "formats": ["png", "pdf"]},
    }
    return {"reference": payload["samples"].to(torch.float64), "target": target, "config": config, "metadata": metadata}


def load_run_config(source: Path) -> dict:
    """Check the saved endpoint before replay, including runs with the earlier report format."""
    provenance = source / "provenance.json"
    if provenance.exists():
        recorded = json.loads(provenance.read_text(encoding="utf-8"))
        if not {"samples_sha256", "run_config_sha256"} <= recorded.keys():
            raise ValueError(f"incomplete run provenance in {source}")
    else:
        # Older sampling-only runs had no report. Their tensor checks still run at evaluation.
        report = source / "evaluation.json"
        recorded = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {}
    for name, key in (("samples.pt", "samples_sha256"), ("config.json", "run_config_sha256")):
        if key in recorded and file_sha256(source / name) != recorded[key]:
            raise ValueError(f"{name} has changed since sampling in {source}")
    return json.loads((source / "config.json").read_text(encoding="utf-8"))


def evaluate_output(
    source: Path, output: Path, run_config: dict, context: dict, args: argparse.Namespace, *, data=None,
) -> dict:
    """Use the same weighted particles for immediate evaluation and offline replay."""
    if data is None:
        data = torch.load(source / "samples.pt", map_location="cpu", weights_only=True)
    target = context["target"]
    particles = target.coordinates(data["particles"])
    if len(particles) != run_config["particles"]:
        raise ValueError("saved particle count does not match the run configuration")
    tolerance = 64 * torch.finfo(particles.dtype).eps * max(1., float(particles.abs().max()))
    if float(particles.mean(1).abs().max()) > tolerance:
        raise ValueError(f"saved {target.name.upper()} particles must have zero center of mass")
    particles, log_weights = particles.to(torch.float64), data["log_weights"].to(torch.float64)
    started = time.perf_counter()
    metrics = evaluate(particles, log_weights, context["reference"], target.energy, context["config"],
                       pair_distances=target.pair_distances)
    output.mkdir(parents=True, exist_ok=True)
    if not args.no_plots:
        from evaluation.particle_plots import plot_distributions

        plot_distributions(particles, log_weights, context["reference"], target.energy, target.pair_distances,
                           task=run_config["task"], method=run_config["method"], output=output, bins=args.plot_bins,
                           system_label=f"{target.name.upper()}{target.particles}")
    write_json(output / "metrics.json", metrics)
    write_json(output / "evaluation.json", {
        **context["metadata"], "metrics": metrics,
        "task": run_config["task"], "method": run_config["method"],
        "source_run": str(source.resolve()), "particle_count": len(particles),
        "final_ess": float(log_weights.softmax(0).square().sum().reciprocal()),
        "evaluation_seconds": time.perf_counter() - started,
    })
    return metrics


def save_samples(output, system, result, resampling_rng):
    """Keep the weighted endpoint for metrics and export a separate unweighted sample."""
    indices = systematic_resample(result.log_weights, resampling_rng)
    particles = system.coordinates(result.particles)
    data = {
        "particles": particles.cpu(), "log_weights": result.log_weights.cpu(),
        "samples": particles[indices].cpu(),
    }
    torch.save(data, output / "samples.pt")
    write_json(output / "provenance.json", {
        "samples_sha256": file_sha256(output / "samples.pt"),
        "run_config_sha256": file_sha256(output / "config.json"),
    })
    diagnostics = {key: value.numpy() for key, value in result.diagnostics.items()}
    np.savez_compressed(output / "diagnostics.npz", **diagnostics)
    return data


class ParticleResults:
    """Keep completed runs and sampled particles available if evaluation fails."""

    def __init__(self, root: Path, system: str, stamp: str):
        self.root = root.expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        self.stamp = stamp
        self.system = system
        self.path = self.root / f"{system}_batch_{stamp}.json"
        self.runs = []
        self.manifest = {
            "status": "running", "runs": self.runs,
            "versions": {"python": platform.python_version(), "torch": str(torch.__version__), "cuda": torch.version.cuda},
        }
        revision = git_revision()
        if revision:
            self.manifest["git_revision"] = revision
        write_json(self.path, self.manifest)

    def start(self, config, seed):
        task, method = config["task"], config["method"]
        output = self.root / f"{self.system}_{task}_{method}_{self.stamp}_seed{seed}"
        output.mkdir(exist_ok=False)
        write_json(output / "config.json", config)
        record = {"task": task, "method": method, "seed": seed, "directory": str(output), "status": "running"}
        self.runs.append(record)
        write_json(self.path, self.manifest)
        print(json.dumps({"event": "start", **record}), flush=True)
        return output

    def sampled(self, result, seconds):
        self.runs[-1].update(
            status="sampled", sampling_seconds=seconds,
            final_ess=float(result.log_weights.softmax(0).square().sum().reciprocal()),
            resampling_events=int(result.diagnostics["resampled"].sum()),
        )
        write_json(self.path, self.manifest)

    def complete(self, metrics):
        record = self.runs[-1]
        if metrics is not None:
            record["metrics"] = metrics
        record["status"] = "complete"
        write_json(self.path, self.manifest)
        print(json.dumps({"event": "complete", **record}), flush=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, traceback):
        if error is None:
            self.manifest["status"] = "complete"
        else:
            self.manifest.update(status="failed", error=str(error))
            if self.runs and self.runs[-1]["status"] != "complete":
                self.runs[-1]["status"] = "failed"
        write_json(self.path, self.manifest)
