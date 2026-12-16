"""Weighted pair-distance and target-energy distributions, rendered headlessly."""

from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor

from .metrics import pair_distance_distribution


@torch.no_grad()
def plot_distributions(
    particles: Tensor, log_weights: Tensor, reference: Tensor,
    energy: Callable[[Tensor], Tensor], pair_distances: Callable[[Tensor], Tensor],
    *, task: str, method: str, output: Path, bins: int = 80, system_label: str = "DW4",
) -> None:
    """Use shared, full-support bins; save densities for reproducing both figures."""
    if bins < 2:
        raise ValueError("distribution plots require at least two bins")
    particles = particles.detach().cpu().to(torch.float64)
    reference = reference.detach().cpu().to(torch.float64)
    weights = log_weights.detach().cpu().to(torch.float64).softmax(0)
    reference_weights = reference.new_full((len(reference),), 1.0 / len(reference))
    pairs, pair_weights = pair_distance_distribution(particles, weights, pair_distances)
    ref_pairs, ref_pair_weights = pair_distance_distribution(reference, reference_weights, pair_distances)
    potential, path = method.split("-")
    label = f"{potential.upper()} on {path.upper()}"
    color = {"ebfkc-eat": "#176B87", "ebfkc-mit": "#E6903A",
             "fkc-eat": "#B34866", "fkc-mit": "#7466A1"}[method]
    observables = (
        ("rdf", pairs, pair_weights, ref_pairs, ref_pair_weights,
         "Pair distance", "RDF (pair-distance probability density)"),
        ("energy", energy(particles), weights, energy(reference), reference_weights,
         "Target energy (dimensionless)", "Target-energy distribution"),
    )
    histograms = {}
    output.mkdir(parents=True, exist_ok=True)
    for name, values, w, ref_values, ref_w, xlabel, title in observables:
        values, w, ref_values, ref_w = (v.numpy() for v in (values, w, ref_values, ref_w))
        edges = np.histogram_bin_edges(np.concatenate((values[w > 0], ref_values)), bins=bins)
        density = np.histogram(values, bins=edges, weights=w, density=True)[0]
        ref_density = np.histogram(ref_values, bins=edges, weights=ref_w, density=True)[0]
        histograms.update({f"{name}_edges": edges, f"{name}_density": density,
                           f"{name}_reference_density": ref_density})
        fig, panel = plt.subplots(figsize=(7, 4.3), layout="constrained")
        try:
            panel.stairs(ref_density, edges, color="#333333", lw=1.8, label="Reference")
            panel.stairs(density, edges, color=color, lw=1.6, label=label)
            panel.set(xlabel=xlabel, ylabel="Probability density", title=f"{system_label} · {task}\n{title}")
            panel.legend(frameon=False)
            panel.set_ylim(bottom=0)
            for suffix in ("png", "pdf"):
                fig.savefig(output / f"{name}.{suffix}", dpi=180, bbox_inches="tight")
        finally:
            plt.close(fig)
    np.savez_compressed(output / "distributions.npz", **histograms)
