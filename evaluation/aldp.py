"""Exact empirical energy/torus W2 and ALDP distribution figures."""

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class ALDPMetricConfig:
    samples: int = 1000
    seed: int = 8042
    bins: int = 60

    def __post_init__(self):
        if not 2 <= self.samples <= 5000:
            raise ValueError("metric samples must lie in [2, 5000] to bound the dense OT cost")
        if self.bins < 4:
            raise ValueError("plot bins must be at least four")


def energy_wasserstein2(left, right):
    import ot

    left, right = np.asarray(left, dtype=np.float64).reshape(-1), np.asarray(right, dtype=np.float64).reshape(-1)
    if not len(left) or not len(right) or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("energy W2 requires nonempty finite samples")
    squared = ot.emd2_1d(left, right, metric="sqeuclidean", dense=False)
    return math.sqrt(max(0.0, float(squared)))


def torus_wasserstein2(left, right):
    import ot

    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if (left.ndim != 2 or right.ndim != 2 or left.shape[1] != 2 or right.shape[1] != 2
            or not len(left) or not len(right) or not np.isfinite(left).all() or not np.isfinite(right).all()):
        raise ValueError("torus W2 requires nonempty finite [N, 2] angles in radians")
    if len(left) * len(right) > 25_000_000:
        raise ValueError("torus W2 dense cost exceeds the 5000-by-5000 evaluation budget")
    cost = np.empty((len(left), len(right)), dtype=np.float64)
    for start in range(0, len(left), 256):
        delta = left[start:start + 256, None] - right[None]
        wrapped = np.remainder(delta + math.pi, 2 * math.pi) - math.pi
        cost[start:start + 256] = np.square(wrapped).sum(2)
    squared, log = ot.emd2(ot.unif(len(left)), ot.unif(len(right)), cost,
                           numItermax=1_000_000, log=True)
    if log.get("warning"):
        raise RuntimeError(f"torus OT solver did not converge: {log['warning']}")
    return math.sqrt(max(0.0, float(squared)))


def distribution_metrics(energy, angles, reference_energy, reference_angles):
    return {"energy_w2": energy_wasserstein2(energy, reference_energy),
            "torus_w2": torus_wasserstein2(angles, reference_angles)}


def evaluate_aldp(samples, reference, target, config, *, device):
    """Evaluate equally weighted terminal samples; never discard invalid particles."""
    generator = torch.Generator().manual_seed(config.seed)
    count = min(config.samples, len(samples))
    if count < 2 or len(reference) < 2 * count:
        raise ValueError("evaluation needs >=2 samples and >=2N reference frames")
    selected = torch.randperm(len(samples), generator=generator)[:count]
    reference_indices = torch.randperm(len(reference), generator=generator)[:count]
    midpoint = len(reference) // 2
    baseline_left = torch.randperm(midpoint, generator=generator)[:count]
    baseline_right = midpoint + torch.randperm(len(reference) - midpoint, generator=generator)[:count]

    def observables(x):
        x = x.to(device=device, dtype=torch.float64)
        energies = target.energy(x).detach().cpu().numpy()
        angles = target.phi_psi(x).detach().cpu().numpy()
        if not np.isfinite(energies).all() or not np.isfinite(angles).all():
            raise ValueError("non-finite physical observables; evaluation does not filter invalid samples")
        return energies, angles

    # Validate the whole output, including samples outside the metric subset.
    all_energy, all_angles = observables(samples)
    reference_energy, reference_angles = observables(reference[reference_indices])
    left_energy, left_angles = observables(reference[baseline_left])
    right_energy, right_angles = observables(reference[baseline_right])
    metrics = distribution_metrics(all_energy[selected], all_angles[selected], reference_energy, reference_angles)
    baseline = distribution_metrics(left_energy, left_angles, right_energy, right_angles)
    metadata = {
        "sample_count": count, "reference_count": count, "metric_seed": config.seed,
        "weighting": "equal terminal samples obtained by systematic resampling; no filtering during evaluation",
        "energy_definition": "exact empirical 1D W2 of U/(R*T_target), dimensionless",
        "torus_definition": "exact empirical joint W2 of (phi, psi), shortest periodic squared Euclidean cost, radians",
        "sample_indices": selected.tolist(), "reference_indices": reference_indices.tolist(),
        "reference_baseline": {
            "metrics": baseline, "sample_count_per_side": count,
            "selection": "seeded subsets from disjoint first/second frame halves; no chain IDs are available",
            "interpretation": "finite-sample diagnostic, not independent chains or a calibrated acceptance threshold",
            "left_indices": baseline_left.tolist(), "right_indices": baseline_right.tolist(),
        },
        "energy_summary": {"min": float(all_energy.min()), "median": float(np.median(all_energy)),
                           "max": float(all_energy.max()), "mean": float(all_energy.mean())},
    }
    # Full reference angles give the plots a stable view of all modes.
    plot_reference_angles = target.phi_psi(reference.to(dtype=torch.float64)).cpu().numpy()
    plots = {"angles": all_angles, "reference_angles": plot_reference_angles,
             "energy": all_energy, "reference_energy": reference_energy}
    return metrics, metadata, plots


def plot_aldp(data, output: Path, method: str, *, bins=60):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    edges = np.linspace(-math.pi, math.pi, bins + 1)
    ticks = [-math.pi, -math.pi / 2, 0, math.pi / 2, math.pi]
    labels = [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
    histograms = [np.histogram2d(x[:, 0], x[:, 1], bins=(edges, edges), density=True)[0]
                  for x in (data["reference_angles"], data["angles"])]
    norm = LogNorm(vmin=1e-4, vmax=max(float(h.max()) for h in histograms))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), constrained_layout=True)
    for ax, hist, title in zip(axes, histograms, ("Reference (300 K)", f"{method.upper()} ({len(data['angles'])} samples)")):
        mesh = ax.pcolormesh(edges, edges, hist.T, norm=norm, cmap="viridis", rasterized=True)
        ax.set(xlabel=r"$\phi$ (rad)", ylabel=r"$\psi$ (rad)", title=title, aspect="equal")
        ax.set_xticks(ticks, labels)
        ax.set_yticks(ticks, labels)
    fig.colorbar(mesh, ax=axes, label="Probability density (rad$^{-2}$)")
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"ramachandran.{suffix}", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    for index, ax in enumerate(axes):
        for key, label in (("reference_angles", "Reference (300 K)"), ("angles", method.upper())):
            ax.hist(data[key][:, index], bins=edges, density=True, histtype="step", linewidth=1.7, label=label)
        ax.set(xlim=(-math.pi, math.pi), xlabel=(r"$\phi$ (rad)" if index == 0 else r"$\psi$ (rad)"),
               ylabel="Probability density (rad$^{-1}$)")
        ax.set_xticks(ticks, labels)
        ax.legend(frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"dihedral_marginals.{suffix}", dpi=170)
    plt.close(fig)
