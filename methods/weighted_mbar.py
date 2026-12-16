"""Weighted MBAR for windows sharing the same (possibly learned) base density."""

import math
from collections.abc import Sequence

import numpy as np


def _logsumexp(x, axis=None):
    shift = x.max(axis=axis, keepdims=True)
    return (shift + np.log(np.exp(x - shift).sum(axis=axis, keepdims=True))).squeeze(axis)


def weighted_mbar(
    bias_kn, log_weights_by_window: Sequence, effective_counts=None, *,
    tolerance: float = 1e-12, max_iterations: int = 100_000,
) -> dict:
    """Remove known reduced umbrella biases from weighted SMC samples.

    Row k of bias_kn is the positive reduced bias from window k evaluated
    on all samples, concatenated in window order. Each window contributes
    normalized SMC weights times its effective count (by default its ESS).
    The shared base potential cancels. All calculations use CPU float64.
    """
    bias = np.asarray(bias_kn, dtype=np.float64)
    if (bias.ndim != 2 or not all(bias.shape) or not np.isfinite(bias).all()
            or len(log_weights_by_window) != len(bias)):
        raise ValueError("expected finite [windows, samples] biases and one log-weight vector per window")
    if not 0 < tolerance < math.inf or type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("tolerance and max_iterations must be positive")
    normalized = []
    for i, values in enumerate(log_weights_by_window):
        local = np.asarray(values, dtype=np.float64)
        if local.ndim != 1 or not len(local) or not np.isfinite(local.max()):
            raise ValueError(f"window {i} needs valid log weights with at least one positive weight")
        local = local - local.max()
        normalized.append(local - _logsumexp(local))
    if sum(map(len, normalized)) != bias.shape[1]:
        raise ValueError("bias columns must match the concatenated samples")
    ess = np.array([1. / np.exp(2 * local).sum() for local in normalized])
    counts = ess if effective_counts is None else np.asarray(effective_counts, dtype=np.float64)
    if counts.shape != ess.shape or not np.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError("effective counts must be positive and finite for every window")

    log_counts = np.log(counts)
    log_alpha = np.concatenate([w + c for w, c in zip(normalized, log_counts)])
    free = np.zeros(len(bias))
    for iteration in range(1, max_iterations + 1):
        log_den = _logsumexp((log_counts + free)[:, None] - bias, axis=0)
        update = -_logsumexp((log_alpha - log_den)[None, :] - bias, axis=1)
        update -= update[0]
        change = np.max(np.abs(update - free))
        free = update
        if change < tolerance:
            break
    else:
        raise RuntimeError(f"weighted MBAR did not converge after {max_iterations} iterations")

    logits = (log_counts + free)[:, None] - bias
    log_den = _logsumexp(logits, axis=0)
    target_log_weights = log_alpha - log_den
    target_log_weights -= _logsumexp(target_log_weights)
    weights = np.exp(target_log_weights)
    # O_ij is the expectation under window i of the posterior probability
    # of membership in j. This also handles samples of zero statistical mass.
    log_state = logits - log_den
    log_contribution = log_alpha + log_state
    contribution = np.exp(log_contribution - _logsumexp(log_contribution, axis=1)[:, None])
    overlap = contribution @ np.exp(log_state).T
    eigenvalues = np.sort(np.linalg.eigvals(overlap).real)[::-1]
    return {
        "target_log_weights": target_log_weights, "target_weights": weights,
        "target_ess": float(1 / (weights @ weights)),
        "window_ess": ess, "effective_counts": counts,
        "window_free_energies_reduced": free, "iterations": iteration,
        "overlap": overlap, "overlap_eigenvalues": eigenvalues,
        "overlap_scalar": float(1 - eigenvalues[1]) if len(bias) > 1 else 1.,
    }


def neighbor_overlap(overlap, threshold: float = 0.03) -> dict:
    """Test the periodic ring including the edge from the last window to zero."""
    matrix = np.asarray(overlap, dtype=np.float64)
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) < 1
            or not np.isfinite(matrix).all() or not 0 <= threshold <= 1):
        raise ValueError("expected a square overlap matrix and a threshold in [0, 1]")
    if len(matrix) == 1:
        return {"threshold": threshold, "connected": True, "weak_edges": [],
                "minimum": None, "median": None, "symmetric_overlap": []}
    index = np.arange(len(matrix))
    if len(matrix) == 2:
        index = index[:1]
    next_index = (index + 1) % len(matrix)
    symmetric = (matrix[index, next_index] + matrix[next_index, index]) / 2
    weak = np.column_stack((index, next_index))[symmetric < threshold]
    # Removing one edge leaves a path through all nodes of a ring.
    connected = len(weak) == 0 or (len(matrix) > 2 and len(weak) == 1)
    return {"threshold": threshold, "connected": connected, "weak_edges": weak.tolist(),
            "minimum": float(symmetric.min()), "median": float(np.median(symmetric)),
            "symmetric_overlap": symmetric.tolist()}
