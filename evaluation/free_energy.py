"""Per-seed umbrella reconstruction, reference comparisons and seed summaries."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from methods.free_energy_profile import EDGES, HISTOGRAM_GRID, KDE_GRID, free_energy_profile
from methods.umbrella import reduced_bias, window_centers
from methods.weighted_mbar import neighbor_overlap, weighted_mbar
from systems.openmm_energy import K_BOLTZMANN_KJ_PER_MOL_K


LIMITS = {
    "aldp": {"rmse_kj_mol": 1.5, "low_energy_rmse_kj_mol": 1.5, "absolute_delta_f_error_kj_mol": 1.5},
    "ala4": {"rmse_kj_mol": 3., "low_energy_rmse_kj_mol": 2., "absolute_delta_f_error_kj_mol": 2.},
}


def _json_array(values):
    return [float(x) if np.isfinite(x) else None for x in values]


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _errors(free, delta, reference):
    if reference is None:
        return {
            "covered_points": int(np.isfinite(free).sum()), "grid_points": len(free),
            "rmse_kj_mol": None, "mae_kj_mol": None, "low_energy_points": None,
            "low_energy_rmse_kj_mol": None, "low_energy_mae_kj_mol": None,
            "delta_f_kj_mol": delta, "delta_f_error_kj_mol": None, "absolute_delta_f_error_kj_mol": None,
        }
    target = reference["free_energy_kj_mol"]
    finite = np.isfinite(free) & np.isfinite(target)
    error = free - target
    low = finite & (target <= 15.)
    baseline = reference["delta_f_kj_mol"]
    delta_error = None if delta is None or baseline is None else float(delta - baseline)
    return {
        "covered_points": int(finite.sum()), "grid_points": len(target),
        "rmse_kj_mol": float(np.sqrt(np.mean(error[finite] ** 2))) if finite.any() else None,
        "mae_kj_mol": float(np.mean(np.abs(error[finite]))) if finite.any() else None,
        "low_energy_points": int(low.sum()),
        "low_energy_rmse_kj_mol": float(np.sqrt(np.mean(error[low] ** 2))) if low.any() else None,
        "low_energy_mae_kj_mol": float(np.mean(np.abs(error[low]))) if low.any() else None,
        "delta_f_kj_mol": delta, "delta_f_error_kj_mol": delta_error,
        "absolute_delta_f_error_kj_mol": abs(delta_error) if delta_error is not None else None,
    }


def _analyze_seed(config, seed, windows, reference, mass):
    windows = sorted(windows, key=lambda w: w["window_index"])
    count = config["windows"]
    if [w["window_index"] for w in windows] != list(range(count)):
        raise ValueError(f"seed {seed} requires the complete set of unique window indices")
    centers = torch.tensor([w["center"] for w in windows], dtype=torch.float64)
    if not torch.allclose(centers, window_centers(count), rtol=0, atol=1e-6):
        raise ValueError(f"seed {seed} window centers disagree with the periodic grid")
    angles = torch.stack([torch.as_tensor(w["angles"], dtype=torch.float64, device="cpu") for w in windows])
    log_w = torch.stack([torch.as_tensor(w["log_weights"], dtype=torch.float64, device="cpu") for w in windows])
    if angles.shape != (count, config["particles"]) or log_w.shape != angles.shape or not angles.isfinite().all():
        raise ValueError(f"seed {seed} needs a finite angle and matching log weight for every particle")
    roots = np.asarray([w["root_ess"] for w in windows], dtype=np.float64)
    if roots.shape != (count,) or not np.isfinite(roots).all() or (roots <= 0).any():
        raise ValueError(f"seed {seed} needs a positive root ESS for each window")
    bias = reduced_bias(angles.reshape(1, -1), centers[:, None], config["spring"], config["temperature"])
    normalized_weights = log_w.softmax(dim=1).numpy()
    counts = None
    if mass == "ancestry":
        counts = np.minimum(roots, 1. / np.square(normalized_weights).sum(axis=1))
    result = weighted_mbar(bias.numpy(), log_w.numpy(), counts)
    connectivity = neighbor_overlap(result["overlap"])
    profiles, delta = free_energy_profile(
        angles.flatten().numpy(), result["target_log_weights"], config["system"],
        K_BOLTZMANN_KJ_PER_MOL_K * config["temperature"])
    window_histograms = np.stack([
        np.histogram((a + math.pi) % (2 * math.pi) - math.pi, EDGES, weights=w)[0]
        for a, w in zip(angles.numpy(), normalized_weights)
    ])
    arrays = {**result, **profiles, "centers": centers.numpy(), "angles": angles.numpy(),
              "log_weights": log_w.numpy(), "root_ess": roots, "window_histograms": window_histograms}
    missing_bins = int(np.isnan(profiles["histogram_free_energy_kj_mol"]).sum())
    warnings = []
    if count < 2:
        warnings.append("A single umbrella window cannot establish overlap.")
    if connectivity["weak_edges"]:
        warnings.append(f"Neighbor overlap below {connectivity['threshold']} for {connectivity['weak_edges']}.")
    if not connectivity["connected"]:
        warnings.append("The periodic neighbor graph is disconnected. Relative basin weights may be unreliable.")
    if missing_bins:
        warnings.append(f"{missing_bins} of 60 histogram bins have no positive-weight samples.")
    if delta is None:
        warnings.append("Both angular basins must have positive mass to estimate delta F.")
    metrics = {
        "seed": seed, "mass": mass, "iterations": result["iterations"],
        "target_ess": result["target_ess"], "window_ess": result["window_ess"].tolist(),
        "root_ess": roots.tolist(), "effective_counts": result["effective_counts"].tolist(),
        "overlap": connectivity, "overlap_scalar": result["overlap_scalar"],
        "empty_histogram_bins": missing_bins, "warnings": warnings,
        **_errors(profiles["free_energy_kj_mol"], delta, reference),
    }
    if config["system"] == "ala4" and all("phi" in w for w in windows):
        phi = np.stack([np.asarray(w["phi"], dtype=np.float64) for w in windows])
        if phi.shape != (*angles.shape, 3) or not np.isfinite(phi).all():
            raise ValueError("Ala-4 backbone phi angles must be finite [particles, 3] per window")
        # The three bits encode nonnegative phi1, phi2 and phi3, in that order.
        basin = (phi.reshape(-1, 3) >= 0) @ np.array([4, 2, 1])
        probabilities = np.bincount(basin, weights=result["target_weights"], minlength=8)
        arrays["basin_probabilities"] = probabilities
        metrics["basin_probabilities"] = probabilities.tolist()
    return arrays, metrics


def _summarize(config, mass, records, reference):
    estimates = np.stack([arrays["free_energy_kj_mol"] for arrays, _ in records])
    valid = np.isfinite(estimates)
    count = valid.sum(axis=0)
    mean = np.nansum(estimates, axis=0) / count.clip(min=1)
    mean[count == 0] = np.nan
    # Pointwise sample standard deviation of the zero-minimum seed profiles.
    variance = np.nansum((estimates - mean) ** 2, axis=0) / (count - 1).clip(min=1)
    std = np.where(count > 1, np.sqrt(variance), np.nan)
    mean -= np.nanmin(mean)
    metrics = [entry for _, entry in records]
    deltas = [entry["delta_f_kj_mol"] for entry in metrics]
    delta = float(np.mean(deltas)) if None not in deltas else None
    mean_metrics = _errors(mean, delta, reference)
    mean_metrics["delta_f_std_kj_mol"] = (
        float(np.std(deltas, ddof=1)) if delta is not None and len(deltas) > 1 else None)
    if all("basin_probabilities" in row for row in metrics):
        mean_metrics["basin_probabilities"] = np.mean(
            [row["basin_probabilities"] for row in metrics], axis=0).tolist()
    reasons = []
    if reference is None:
        reasons.append("No MD reference was supplied.")
    elif reference["delta_f_kj_mol"] is None or not np.isfinite(reference["free_energy_kj_mol"]).all():
        reasons.append("The MD reference lacks full profile coverage or one angular basin.")
    if config["method"] != "ebfkc-eat":
        reasons.append("The physical reference acceptance test applies only to EBFKC on EAT.")
    if len(metrics) < 5:
        reasons.append("At least five independent seeds are required.")
    if config["windows"] < 2 or any(not entry["overlap"]["connected"] for entry in metrics):
        reasons.append("Every seed must have a connected set of umbrella windows.")
    if (count < len(metrics)).any() or delta is None:
        reasons.append("Every seed needs full profile coverage and both angular basins.")
    limits = LIMITS[config["system"]]
    passed = None if reasons else all(mean_metrics[key] <= threshold for key, threshold in limits.items())
    return {
        "system": config["system"], "method": config["method"], "mass": mass,
        "estimator_target": "physical" if config["method"].endswith("-eat") else "learned",
        "seeds": config["seeds"], "per_seed": metrics, "mean_metrics": mean_metrics,
        "reference": reference.get("source") if reference is not None else None,
        "reference_delta_f_kj_mol": reference["delta_f_kj_mol"] if reference is not None else None,
        "grid": records[0][0]["grid"].tolist(), "seed_counts": count.tolist(),
        "mean_free_energy_kj_mol": _json_array(mean), "std_free_energy_kj_mol": _json_array(std),
        "acceptance": {"passed": passed, "limits": limits, "reasons": reasons},
    }


def analyze_run(run_dir: Path, config: dict, windows_by_seed: dict[int, list[dict]],
                reference: dict | None = None, mass: str = "ess", plots: bool = True) -> dict:
    """Reconstruct seeds independently without requiring the checkpoint or OpenMM."""
    seeds = config["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) != set(windows_by_seed):
        raise ValueError("analysis requires exactly the configured seeds, without duplicates")
    if mass not in {"ess", "ancestry"} or config["system"] not in LIMITS:
        raise ValueError("unsupported window mass or molecular system")
    grid = HISTOGRAM_GRID if config["system"] == "aldp" else KDE_GRID
    if reference is not None:
        target = np.asarray(reference["free_energy_kj_mol"], dtype=np.float64)
        delta = reference["delta_f_kj_mol"]
        if (np.shape(reference["grid"]) != grid.shape or not np.allclose(reference["grid"], grid, rtol=0, atol=1e-9)
                or target.shape != grid.shape or np.isinf(target).any() or not np.isfinite(target).any()
                or (delta is not None and not np.isfinite(delta))):
            raise ValueError("invalid MD reference or mismatched free-energy grid")
        # An empty histogram bin carries no information about the reference energy.
        reference = {**reference, "free_energy_kj_mol": target - np.nanmin(target)}
    records = []
    for seed in seeds:
        arrays, metrics = _analyze_seed(config, seed, windows_by_seed[seed], reference, mass)
        directory = run_dir / f"seed_{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "mbar.npz", **arrays)
        columns = {"angle_rad": grid, "free_energy_kj_mol": arrays["free_energy_kj_mol"]}
        if reference is not None:
            columns["reference_kj_mol"] = reference["free_energy_kj_mol"]
        np.savetxt(directory / "free_energy.csv", np.column_stack(list(columns.values())),
                   delimiter=",", comments="", header=",".join(columns))
        _write_json(directory / "metrics.json", metrics)
        records.append((arrays, metrics))
    summary = _summarize(config, mass, records, reference)
    _write_json(run_dir / "summary.json", summary)
    if plots:
        from .free_energy_plots import plot_run

        plot_run(run_dir / "figures", summary, reference, [arrays for arrays, _ in records])
    return summary
