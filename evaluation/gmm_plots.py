"""Headless, shareable plots of weighted GMM samples and SMC diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize


LABELS = {
    "ebfkc-eat": "EBFKC on EAT",
    "ebfkc-mit": "EBFKC on MIT",
    "fkc-eat": "FKC on EAT",
    "fkc-mit": "FKC on MIT",
}
COLORS = ["#176B87", "#E6903A", "#B34866", "#7466A1"]


def _save(fig: plt.Figure, path: Path) -> None:
    for suffix in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def _histograms(arrays: list[np.ndarray], weights: list[np.ndarray | None], axes: tuple[int, int]):
    coordinates = [array[:, axes] for array in arrays]
    combined = np.concatenate(coordinates)
    lower, upper = combined.min(0), combined.max(0)
    padding = np.maximum((upper - lower) * 0.04, 0.1)
    limits = list(zip(lower - padding, upper + padding))
    histograms = [np.histogram2d(a[:, 0], a[:, 1], bins=64, range=limits, weights=w, density=True)
                  for a, w in zip(coordinates, weights)]
    return histograms, limits


def plot_distribution(
    particles: np.ndarray, weights: np.ndarray, reference: np.ndarray,
    task: str, method: str, output: Path, axes: tuple[int, int] = (0, 1),
) -> None:
    histograms, limits = _histograms([reference, particles], [None, weights], axes)
    norm = Normalize(0, max(h[0].max() for h in histograms))
    fig, panels = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for panel, (hist, x_edges, y_edges), title in zip(panels[0], histograms, ["Reference", LABELS[method]]):
        panel.pcolormesh(x_edges, y_edges, hist.T, cmap="Blues", norm=norm, rasterized=True)
        panel.set(xlabel=f"x[{axes[0]}]", ylabel=f"x[{axes[1]}]", title=title)
    for panel, coordinate, bounds in zip(panels[1], axes, limits):
        bins = np.linspace(*bounds, 65)
        panel.hist(reference[:, coordinate], bins=bins, density=True, histtype="step", lw=1.8,
                   color="#333333", label="Reference")
        panel.hist(particles[:, coordinate], bins=bins, weights=weights, density=True,
                   histtype="step", lw=1.6, color=COLORS[list(LABELS).index(method)], label=LABELS[method])
        panel.set(xlabel=f"x[{coordinate}]", ylabel="Marginal density")
        panel.legend(frameon=False, fontsize=9)
    fig.suptitle(f"GMM · {task} · {particles.shape[1]} dimensions\nWeighted 2-D projection and marginals", fontsize=14)
    _save(fig, output / "distribution")


def plot_diagnostics(diagnostics: dict[str, np.ndarray], count: int, threshold: float, output: Path) -> None:
    fig, panels = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    steps = np.arange(1, len(diagnostics["ess"]) + 1)
    ess = diagnostics["ess"] / count
    panels[0].plot(steps, ess, lw=1, color=COLORS[0])
    resampled = diagnostics["resampled"].astype(bool)
    panels[0].scatter(steps[resampled], ess[resampled], s=7, color=COLORS[1], label="Resampled")
    panels[0].axhline(threshold, color="0.6", ls="--", lw=1)
    panels[0].set(xlabel="Step", ylabel="ESS / particles", ylim=(0, 1.03), title="Before resampling")
    panels[0].legend(frameon=False)
    panels[1].plot(steps, np.maximum(diagnostics["potential_variance"], 1e-20), label="Before VCG", color="0.55")
    panels[1].plot(steps, np.maximum(diagnostics["residual_variance"], 1e-20), label="After VCG", color=COLORS[0])
    panels[1].set(xlabel="Step", ylabel="Weighted potential variance", yscale="log")
    panels[1].legend(frameon=False)
    _save(fig, output / "ess")


def plot_comparison(
    records: list[dict], reference: np.ndarray, task: str, output: Path,
    axes: tuple[int, int] = (0, 1),
) -> None:
    arrays = [reference] + [record["particles"] for record in records]
    weights = [None] + [record["weights"] for record in records]
    histograms, _ = _histograms(arrays, weights, axes)
    norm = Normalize(0, max(h[0].max() for h in histograms))
    fig, panels = plt.subplots(1, len(arrays), figsize=(3.5 * len(arrays), 3.7), layout="constrained", squeeze=False)
    titles = ["Reference"] + [LABELS[record["method"]] for record in records]
    for panel, (hist, x_edges, y_edges), title in zip(panels[0], histograms, titles):
        panel.pcolormesh(x_edges, y_edges, hist.T, cmap="Blues", norm=norm, rasterized=True)
        panel.set(xlabel=f"x[{axes[0]}]", ylabel=f"x[{axes[1]}]", title=title)
    fig.suptitle(f"GMM · {task} · weighted 2-D projection · shared axes and density scale")
    _save(fig, output)
