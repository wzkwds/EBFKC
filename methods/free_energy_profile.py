"""Periodic free-energy profiles shared by MD references and diffusion estimates."""

import math

import numpy as np


EDGES = np.linspace(-math.pi, math.pi, 61)
HISTOGRAM_GRID = (EDGES[1:] + EDGES[:-1]) / 2
KDE_GRID = np.linspace(-math.pi, math.pi, 101)
KDE_BANDWIDTH = 0.1


def free_energy_profile(angles, log_weights, system, rt):
    """The histogram has no pseudocounts. The KDE matches the Ala-4 OPES grid."""
    log_weights = log_weights - np.logaddexp.reduce(log_weights)
    wrapped = (angles + math.pi) % (2 * math.pi) - math.pi
    bins = np.clip(np.searchsorted(EDGES, wrapped, side="right") - 1, 0, len(HISTOGRAM_GRID) - 1)
    log_prob = np.full(len(HISTOGRAM_GRID), -np.inf)
    np.logaddexp.at(log_prob, bins, log_weights)
    histogram = np.where(np.isfinite(log_prob), rt * (log_prob.max() - log_prob), np.nan)
    grid, free = HISTOGRAM_GRID, histogram
    if system == "ala4":
        grid = KDE_GRID
        # A full OPES trajectory has 100,000 frames. Bound the KDE workspace.
        log_density = np.empty_like(grid)
        for i, point in enumerate(grid):
            diff = (point - wrapped + math.pi) % (2 * math.pi) - math.pi
            log_density[i] = np.logaddexp.reduce(log_weights - 0.5 * (diff / KDE_BANDWIDTH) ** 2)
        free = rt * (log_density.max() - log_density)
    # Use unsmoothed, unbinned sample weights for both systems.
    positive = np.logaddexp.reduce(log_weights[wrapped >= 0])
    negative = np.logaddexp.reduce(log_weights[wrapped < 0])
    delta = float(-rt * (positive - negative)) if np.isfinite([positive, negative]).all() else None
    return {
        "grid": grid, "free_energy_kj_mol": free, "histogram_grid": HISTOGRAM_GRID,
        "histogram_free_energy_kj_mol": histogram, "histogram_probability": np.exp(log_prob),
        "histogram_counts": np.bincount(bins, minlength=len(HISTOGRAM_GRID)),
    }, delta
