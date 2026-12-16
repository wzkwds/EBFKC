"""Save GMM samples, figures and per-seed statistics."""

from __future__ import annotations

import csv
import json
import math
import platform
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch

from methods.smc import systematic_resample
from .output import git_revision, write_json


def json_safe(value):
    """Store undefined metrics as JSON null, e.g. covariance with one surviving particle."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"], row["method"]].append(row["metrics"])

    summary = []
    for (task, method), runs in groups.items():
        metrics = {}
        for key in runs[0]:
            values = np.array([run[key] for run in runs], dtype=float)
            finite = values[np.isfinite(values)]
            metrics[key] = {
                "mean": float(finite.mean()) if len(finite) else None,
                "std": float(finite.std(ddof=1)) if len(finite) > 1 else None,
                "valid_runs": len(finite),
            }
        summary.append({"task": task, "method": method, "runs": len(runs), "metrics": metrics})
    return summary


class GMMResults:
    """Write each run immediately and keep only the current seed's plot data in memory."""

    def __init__(self, args, system, sampler, device):
        self.root = args.output_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
        self.summary_path = self.root / f"gmm_summary_{self.stamp}.json"
        self.revision = git_revision()
        self.versions = {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__}
        self.axes = None if args.no_plots else tuple(args.plot_axes)
        self.sampler = sampler
        self.settings = {
            "system": asdict(system), "sampler": asdict(sampler),
            "particles": args.particles, "reference_samples": args.reference_samples,
            "device": str(device), "dtype": args.dtype, "threads": args.threads, "plot_axes": args.plot_axes,
        }
        self.rows = []
        self.comparison = []

    def save(self, task, method, result, *, seeds, reference, metrics, baseline_metrics, seconds):
        seed = seeds["run"]
        output = self.root / f"gmm_{task.name}_{method}_{self.stamp}_seed{seed}"
        output.mkdir(exist_ok=False)
        reward = task.reward
        write_json(output / "config.json", {
            **self.settings, "task": task.name, "method": method, "gamma": task.gamma,
            "reward": None if reward is None else {"mean": reward.mean.tolist(), "variance": reward.variance},
            "correction": asdict(task.correction), "reward_schedule": asdict(task.reward_schedule),
            "metric": asdict(task.metric), "seeds": seeds,
        })

        # Only the exported unweighted draws use terminal resampling.
        rng = torch.Generator(device=result.particles.device).manual_seed(seeds["final_resampling"])
        indices = systematic_resample(result.log_weights, rng)
        particles, log_weights = result.particles.cpu(), result.log_weights.cpu()
        torch.save({
            "particles": particles, "log_weights": log_weights,
            "samples": result.particles[indices].cpu(), "reference": reference.cpu(),
            "target_means": task.target.means.cpu(), "model_means": task.model.means.cpu(),
        }, output / "samples.pt")
        diagnostics = {key: value.numpy() for key, value in result.diagnostics.items()}
        np.savez_compressed(output / "diagnostics.npz", **diagnostics)

        scores = {"metrics": metrics, "reference_baseline": baseline_metrics, "sampling_seconds": seconds}
        write_json(output / "metrics.json", json_safe({
            **scores, "final_ess": float(log_weights.exp().square().sum().reciprocal()),
            "resampling_count": int(diagnostics["resampled"].sum()),
            "undefined_metrics": [key for key, value in metrics.items() if not math.isfinite(value)],
        }))
        run = {"task": task.name, "method": method, "seed": seed}
        self.rows.append({**run, **scores, "directory": str(output)})
        self._write_summary("partial")

        if self.axes is not None:
            from .gmm_plots import plot_diagnostics, plot_distribution

            weights = log_weights.softmax(0).numpy()
            plot_distribution(particles.numpy(), weights, reference.cpu().numpy(), task.name, method, output, self.axes)
            plot_diagnostics(diagnostics, len(particles), self.sampler.ess_threshold, output)
            self.comparison.append({"method": method, "particles": particles.numpy(), "weights": weights})

        print(json.dumps(json_safe({
            **run, "metrics": metrics, "reference_baseline_swd": baseline_metrics["swd"],
            "sampling_seconds": seconds, "output": str(output),
        })), flush=True)

    def plot_comparison(self, task, seed, reference):
        if len(self.comparison) > 1:
            from .gmm_plots import plot_comparison

            output = self.root / f"gmm_{task}_comparison_{self.stamp}_seed{seed}"
            plot_comparison(self.comparison, reference.cpu().numpy(), task, output, self.axes)
        self.comparison.clear()

    def _write_summary(self, status):
        manifest = {
            "status": status, "runs": self.rows, "summary": summarize(self.rows),
            "versions": self.versions,
            "standard_deviation": "sample standard deviation (ddof=1)",
        }
        if self.revision:
            manifest["git_revision"] = self.revision
        write_json(self.summary_path, json_safe(manifest))
        csv_path = self.summary_path.with_suffix(".csv")
        temporary = csv_path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            columns = ["task", "method", "seed", *self.rows[0]["metrics"], "sampling_seconds", "directory"]
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in self.rows:
                writer.writerow({**row, **json_safe(row["metrics"])})
        temporary.replace(csv_path)
        return manifest

    def finish(self) -> dict:
        manifest = self._write_summary("complete")
        print(f"Summary: {self.summary_path}", flush=True)
        return manifest
