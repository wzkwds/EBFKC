"""Validated base-distribution data and deterministic, chain-disjoint splits."""

from pathlib import Path

import torch

from systems.dw import DoubleWell
from systems.reference import ParticleSystem, load_reference


def _load_source(path: Path, base: ParticleSystem) -> tuple[dict, dict]:
    payload = load_reference(path, base, "base", include_sha256=True)
    source = {"path": str(path), "sha256": payload["file_sha256"], "spec": payload["reference_spec"]}
    if "reference_validation" in payload:
        source["validation"] = payload["reference_validation"]
    return payload, source


def prepare_data(
    data: Path, validation_data: Path | None, fraction: float, seed: int,
    *, base: ParticleSystem | None = None, previous_metadata: dict | None = None,
) -> dict:
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be in (0, 1)")
    base = DoubleWell() if base is None else base
    data = data.expanduser().resolve()
    payload, source = _load_source(data, base)
    samples = payload["samples"]
    if validation_data is not None:
        validation_data = validation_data.expanduser().resolve()
        if validation_data.samefile(data):
            raise ValueError("training and validation must use different data")
        validation, validation_source = _load_source(validation_data, base)
        if source["sha256"] == validation_source["sha256"]:
            raise ValueError("training and validation must use different data")
        if (payload["reference_spec"]["sampling_config"].get("seed_value") ==
                validation["reference_spec"]["sampling_config"].get("seed_value")):
            raise ValueError("independent validation data must use a different reference seed")
        train_indices = torch.arange(len(samples))
        validation_indices = torch.arange(len(validation["samples"]))
        train, valid = samples, validation["samples"]
        mode = "independent_reference_files"
    else:
        generator = torch.Generator().manual_seed(seed)
        chains = payload.get("chain_ids")
        if chains is None:
            sampling = payload["reference_spec"]["sampling_config"]
            if sampling["num_samples"] != sampling["num_chains"]:
                raise ValueError("reference has repeated or unknown chains without IDs; provide --validation-data")
            groups = torch.arange(len(samples))
            mode = "one_sample_per_chain_declared_in_metadata"
        else:
            groups = chains
            mode = "disjoint_chain_ids"
        unique = groups.unique()
        if len(unique) < 2:
            raise ValueError("at least two independent chains are required for a validation split")
        order = unique[torch.randperm(len(unique), generator=generator)]
        count = max(1, min(len(unique) - 1, round(len(unique) * fraction)))
        validation_mask = torch.isin(groups, order[:count])
        train_indices = (~validation_mask).nonzero().flatten()
        validation_indices = validation_mask.nonzero().flatten()
        train, valid = samples[train_indices], samples[validation_indices]
        validation_source = source
    if previous_metadata is not None:
        if (mode != previous_metadata["split_mode"]
                or source["sha256"] != previous_metadata["training_reference"]["sha256"]
                or validation_source["sha256"] != previous_metadata["validation_reference"]["sha256"]):
            raise ValueError("resume reference data changed")
    if len(train) < 2 or len(valid) < 1:
        raise ValueError("training requires >= 2 samples and validation requires >= 1 sample")
    train, valid = train.double().contiguous(), valid.double().contiguous()
    variance = float(train.var(dim=0).mean())
    if not 0 < variance < float("inf"):
        raise ValueError("training variance must be finite and positive")
    return {
        "train": train, "validation": valid,
        "split": {"train_indices": train_indices, "validation_indices": validation_indices},
        "metadata": {"training_reference": source, "validation_reference": validation_source,
                     "split_mode": mode, "split_seed": seed, "validation_fraction": fraction,
                     "train_count": len(train), "validation_count": len(valid)},
        "statistics": {"count": len(train), "mean": train.mean(0), "std": train.std(0),
                       "data_var_scalar": variance, "scope": "training partition only"},
    }
