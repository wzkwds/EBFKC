"""Trajectory holdouts and training statistics for alanine peptides."""

import math
from pathlib import Path

import torch

from systems.aldp_inputs import load_aldp_reference
from systems.aldp_spec import PHI_ATOMS, PSI_ATOMS, RNE_PHYSICAL_SYSTEM, RNE_TOPOLOGY
from systems.ala4 import PHI_ATOMS as ALA4_PHI, PSI_ATOMS as ALA4_PSI
from systems.ala4_spec import ALA4_TOPOLOGY
from systems.molecular import dihedral_angle
from .ala4_data import load_ala4_reference


def _source(path, payload):
    validation = payload["reference_validation"].copy()
    digest = validation.pop("sha256")
    return {"path": str(path), "sha256": digest, "spec": payload["metadata"], "validation": validation}


def _trajectory_id(metadata):
    source = metadata.get("source_metadata", {})
    identity = metadata.get("trajectory_id") or source.get("source") or metadata.get("source_file")
    if not isinstance(identity, str) or not identity:
        raise ValueError("molecular references require trajectory_id or source trajectory metadata")
    return identity


def estimate_validation_gap(samples: torch.Tensor) -> tuple[int, dict]:
    """Use twice the largest initial-positive-sequence correlation time, in frames.

    Only the candidate training prefix is inspected. Circular torsions are
    represented by sin/cos; FFT autocovariances use the number of available pairs.
    This estimates a separation interval, not independence of the two blocks.
    """
    count = len(samples)
    if count < 8:
        raise ValueError("automatic validation gap needs >= 8 training frames; set --validation-gap explicitly")
    torsions = {"phi": PHI_ATOMS, "psi": PSI_ATOMS}
    if samples.shape[1] == 42:
        torsions = {f"{name}{i}": atoms for name, group in (("phi", ALA4_PHI), ("psi", ALA4_PSI))
                    for i, atoms in enumerate(group, 1)}
    coordinates = samples.double()
    angles = torch.stack([dihedral_angle(coordinates, atoms) for atoms in torsions.values()], 1)
    features = torch.cat((angles.sin(), angles.cos()), 1)
    features -= features.mean(0)
    size = 1 << (2 * count - 1).bit_length()
    spectrum = torch.fft.rfft(features, n=size, dim=0)
    max_lag = min(count // 4, 10000)
    covariance = torch.fft.irfft(spectrum.abs().square(), n=size, dim=0)[:max_lag + 1]
    covariance /= torch.arange(count, count - max_lag - 1, -1, dtype=torch.float64)[:, None]
    if (covariance[0] <= 1e-14).any():
        raise ValueError("torsions have insufficient variation to estimate a gap; set --validation-gap explicitly")
    correlation = covariance / covariance[0]
    times, truncated = [], []
    for channel in correlation.T:
        # Sum adjacent lag pairs until the first nonpositive pair (Geyer's IPS).
        pairs = channel[:2 * ((max_lag + 1) // 2)].reshape(-1, 2).sum(1)
        stop = (pairs <= 0).nonzero().flatten()
        end = int(stop[0]) if len(stop) else len(pairs)
        times.append(max(1., -1. + 2. * float(pairs[:end].sum())))
        truncated.append(not len(stop))
    gap = max(1, math.ceil(2 * max(times)))
    return gap, {"method": "twice_max_torsion_initial_positive_sequence_time", "prefix_frames": count,
                 "max_lag": max_lag, "correlation_times_frames": times, "truncated": truncated,
                 "features": [f"{fn}_{angle}" for fn in ("sin", "cos") for angle in torsions],
                 "interpretation": "trajectory separation estimate; not independent chains"}


def _partition_weights(payload, indices):
    log_weights = payload.get("log_weights")
    if log_weights is None:
        return None
    # Normalize only after splitting. Validation and excluded frames have no
    # effect on training probabilities, even for very different log weights.
    selected = log_weights[indices]
    if not torch.isfinite(selected).any():
        raise ValueError("reference partition has no positive importance weights")
    return selected.softmax(0)


def _statistics(train, weights):
    if weights is None:
        mean, variance = train.mean(0), train.var(0)
    else:
        correction = 1. - weights.square().sum()
        if float(correction) <= 0:
            raise ValueError("training importance weights are degenerate")
        mean = torch.einsum("n,nij->ij", weights, train)
        variance = torch.einsum("n,nij->ij", weights, (train - mean).square()) / correction
    scalar = float(variance.mean())
    if not 0 < scalar < math.inf:
        raise ValueError("training variance must be finite and positive")
    return {"count": len(train), "mean": mean, "std": variance.sqrt(),
            "data_var_scalar": scalar, "scope": "training partition only"}


def prepare_molecular_data(
    data: Path, validation_data: Path | None, fraction: float, seed: int, *, system: str, temperature: float,
    validation_gap: int | None = None, previous_metadata: dict | None = None,
) -> dict:
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be in (0, 1)")
    if validation_gap is not None and validation_gap < 0:
        raise ValueError("validation gap must be nonnegative")
    data = data.expanduser().resolve()
    if system == "aldp":
        features = RNE_TOPOLOGY

        def load_reference(path):
            return load_aldp_reference(path, temperature=temperature, physical_system=RNE_PHYSICAL_SYSTEM)
    elif system == "ala4" and temperature == 300.:
        features = ALA4_TOPOLOGY
        load_reference = load_ala4_reference
    else:
        raise ValueError("expected ALDP or Ala-4 at 300 K")
    payload = load_reference(data)
    source = _source(data, payload)
    samples = payload["samples"]
    if previous_metadata:
        if source["sha256"] != previous_metadata["training_reference"]["sha256"]:
            raise ValueError("resume reference data changed")
        if validation_gap is not None and validation_gap != previous_metadata["validation_gap"]:
            raise ValueError("cannot change validation gap during resume")
    gap, gap_diagnostic = 0, None
    excluded = torch.empty(0, dtype=torch.long)
    if validation_data is not None:
        if validation_gap not in (None, 0):
            raise ValueError("--validation-gap applies only to a single-trajectory holdout")
        validation_data = validation_data.expanduser().resolve()
        if validation_data.samefile(data):
            raise ValueError("validation must come from a different trajectory")
        validation = load_reference(validation_data)
        validation_source = _source(validation_data, validation)
        if (source["sha256"] == validation_source["sha256"] or
                _trajectory_id(payload["metadata"]) == _trajectory_id(validation["metadata"])):
            raise ValueError("validation must come from a different trajectory")
        if source["validation"]["reference_chirality_sign"] != validation_source["validation"]["reference_chirality_sign"]:
            raise ValueError("training and validation references have different chirality")
        train_indices = torch.arange(len(samples))
        validation_indices = torch.arange(len(validation["samples"]))
        train, valid = samples, validation["samples"]
        mode = "independent_reference_files"
    else:
        metadata = payload["metadata"]
        selection = metadata.get("source_metadata", {}).get("selection")
        if metadata.get("frame_order") != "time" and selection != "all source frames in original order":
            raise ValueError("blocked validation requires time-ordered frames; provide --validation-data")
        _trajectory_id(metadata)
        boundary = len(samples) - max(1, round(len(samples) * fraction))
        if previous_metadata:
            gap, gap_diagnostic = previous_metadata["validation_gap"], previous_metadata["gap_diagnostic"]
        elif validation_gap is None:
            gap, gap_diagnostic = estimate_validation_gap(samples[:boundary])
        else:
            gap, gap_diagnostic = validation_gap, {"method": "explicit_frame_gap"}
        if boundary - gap < 2:
            raise ValueError("validation gap leaves fewer than two training frames; use an independent validation trajectory")
        train_indices = torch.arange(boundary - gap)
        excluded = torch.arange(boundary - gap, boundary)
        validation_indices = torch.arange(boundary, len(samples))
        train, valid = samples[train_indices], samples[validation_indices]
        validation_source = source
        validation = payload
        mode = "blocked_trajectory_holdout"
    if previous_metadata:
        if (mode != previous_metadata["split_mode"] or
                validation_source["sha256"] != previous_metadata["validation_reference"]["sha256"]):
            raise ValueError("resume validation source or split mode changed")
    if len(train) < 2 or len(valid) < 1:
        raise ValueError("training requires >= 2 samples and validation requires >= 1 sample")
    train, valid = train.double().contiguous(), valid.double().contiguous()
    train_weights = _partition_weights(payload, train_indices)
    validation_weights = _partition_weights(validation, validation_indices)
    result = {
        "train": train, "validation": valid,
        "train_weights": train_weights, "validation_weights": validation_weights,
        "split": {"train_indices": train_indices, "validation_indices": validation_indices, "excluded_indices": excluded},
        "metadata": {"training_reference": source, "validation_reference": validation_source,
                     "split_mode": mode, "split_seed": seed, "validation_fraction": fraction,
                     "validation_gap": gap, "gap_diagnostic": gap_diagnostic, "excluded_count": len(excluded),
                     "train_count": len(train), "validation_count": len(valid)},
        "statistics": _statistics(train, train_weights),
        "model_features": features,
        "reference_chirality_sign": source["validation"]["reference_chirality_sign"],
    }
    if system == "ala4":
        result["metadata"].update(
            data_weighting="uniform" if train_weights is None else "importance_resampling",
            importance_ess=len(train) if train_weights is None else float(1. / train_weights.square().sum()),
            validation_weighting="uniform" if validation_weights is None else "importance_weighted_mean",
        )
    return result


def prepare_aldp_data(data, validation_data, fraction, seed, *, temperature=800., **options):
    return prepare_molecular_data(data, validation_data, fraction, seed, system="aldp",
                                  temperature=temperature, **options)
