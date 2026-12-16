"""Build and load particle and molecular DiffCLF energy checkpoints."""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import torch

from .edm import EDMEnergyModel
from .egnn import EGNNAtom, EGNNDynamics


def atom_topology(model: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate compact atom labels and an undirected bond graph from a config."""
    count = int(model["num_nodes"])
    stored = model.get("atom_type_labels", model.get("atom_types"))
    if stored is None:
        raise ValueError("molecular checkpoints require atom_type_labels")
    labels = torch.as_tensor(stored)
    if labels.shape != (count,) or labels.dtype == torch.bool or labels.is_floating_point() or (labels < 0).any():
        raise ValueError("atom_type_labels must contain one nonnegative integer per atom")
    labels = labels.long()
    if "atom_types" in model and not torch.equal(labels, torch.as_tensor(model["atom_types"])):
        raise ValueError("atom_types and atom_type_labels disagree")
    adjacency = torch.zeros(count, count, dtype=torch.bool)
    if "bonds" not in model and "adjacency" not in model:
        raise ValueError("molecular checkpoints require bonds or adjacency")
    if "bonds" in model:
        for pair in model["bonds"]:
            if (len(pair) != 2 or any(type(index) is not int for index in pair)
                    or not all(0 <= index < count for index in pair) or pair[0] == pair[1]):
                raise ValueError("invalid molecular bond indices")
            left, right = pair
            if adjacency[left, right]:
                raise ValueError("duplicate molecular bond")
            adjacency[left, right] = adjacency[right, left] = True
    if "adjacency" in model:
        stored_adjacency = torch.as_tensor(model["adjacency"])
        if (stored_adjacency.shape != (count, count) or not ((stored_adjacency == 0) | (stored_adjacency == 1)).all()
                or not torch.equal(stored_adjacency, stored_adjacency.T) or stored_adjacency.diagonal().any()):
            raise ValueError("adjacency must be a symmetric binary matrix with no self bonds")
        if "bonds" in model and not torch.equal(adjacency, stored_adjacency.bool()):
            raise ValueError("bonds and adjacency disagree")
        adjacency = stored_adjacency.bool()
    return labels, adjacency


def build_energy_model(config: dict) -> EDMEnergyModel:
    model = config["model"]
    atoms = {"aldp": 22, "ala4": 42}.get(config.get("system"))
    network_type = model.get("network_type", "egnn_atom" if atoms else "egnn_dynamics_homogeneous_particles")
    if network_type not in {"egnn_atom", "egnn_dynamics_homogeneous_particles"}:
        raise ValueError(f"unsupported energy network type: {network_type}")
    if atoms and (network_type != "egnn_atom" or (model["num_nodes"], model["dimensions"]) != (atoms, 3)):
        raise ValueError(f"{config['system']} requires a {atoms}-atom, three-dimensional EGNNAtom model")
    atomistic = network_type == "egnn_atom"
    options = {
        "num_nodes": int(model["num_nodes"]), "dimensions": int(model["dimensions"]),
        "hidden_nf": int(model.get("hidden_nf", model.get("hidden_dim", 128 if atomistic else 32))),
        "n_layers": int(model.get("n_layers", model.get("layers", 4))),
        "time_embedding_dim": int(model.get("time_embedding_dim", model.get("noise_dim", 128 if atomistic else 64))),
        "attention": bool(model.get("attention", True)), "tanh": bool(model.get("tanh", False)),
        "use_pos_embedding": bool(model.get("use_pos_embedding", True)),
    }
    if min(options[key] for key in ("num_nodes", "dimensions", "hidden_nf", "n_layers", "time_embedding_dim")) < 1:
        raise ValueError("model dimensions and layer count must be positive")
    variance = float(model.get("data_var_scalar", float(model.get("sigma_data", 1.0))**2))
    floor = float(model.get("sigma_floor", 1e-4))
    if not 0 < variance < math.inf or not 0 < floor < math.inf:
        raise ValueError("data variance and sigma floor must be finite and positive")
    mean = torch.as_tensor(model.get("data_mean", torch.zeros(options["num_nodes"], options["dimensions"])),
                           dtype=torch.float32)
    if mean.shape != (options["num_nodes"], options["dimensions"]) or not torch.isfinite(mean).all():
        raise ValueError("invalid data mean")
    if atomistic:
        labels, adjacency = atom_topology(model)
        embedding = int(model.get("atom_type_embedding_dim", 64))
        if embedding < 1:
            raise ValueError("atom type embedding dimension must be positive")
        network = EGNNAtom(**options, atom_type_labels=labels.tolist(),
                           bonds=adjacency.triu(1).nonzero().tolist(), atom_type_embedding_dim=embedding)
    else:
        network = EGNNDynamics(**options, recurrent=bool(model.get("recurrent", True)),
                              aggregation=model.get("aggregation", "sum"))
    return EDMEnergyModel(network, data_mean=mean, data_var_scalar=variance, sigma_floor=floor)


def load_energy_model(
    path: str | Path, *, device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float64, use_ema: bool = True,
    expected_system: str = "dw", expected_shape: tuple[int, int] = (4, 2),
) -> tuple[EDMEnergyModel, dict]:
    """Load a checkpoint and return both the energy model and its metadata."""
    payload = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    model = restore_energy_model(payload, device=device, dtype=dtype, use_ema=use_ema,
                                 expected_system=expected_system, expected_shape=expected_shape)
    return model, payload


def restore_energy_model(
    payload: dict, *, device: torch.device, dtype: torch.dtype, use_ema: bool,
    expected_system: str, expected_shape: tuple[int, int],
) -> EDMEnergyModel:
    """Validate and restore an already loaded checkpoint, retaining input derivatives."""
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError("unsupported energy checkpoint format")
    required = {"config", "model", "noise_levels", "log_normalizers"}
    if missing := required - payload.keys():
        raise ValueError(f"checkpoint is missing fields: {sorted(missing)}")
    config = payload["config"]
    if config.get("system") != expected_system:
        raise ValueError("checkpoint system does not match the requested system")
    specification = config.get("model", {})
    if (specification.get("num_nodes"), specification.get("dimensions")) != expected_shape:
        raise ValueError("checkpoint coordinate shape does not match the requested system")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("energy model dtype must be float32 or float64")
    if use_ema:
        if not isinstance(payload.get("ema"), dict) or "shadow" not in payload["ema"]:
            raise ValueError("checkpoint has no EMA model weights")
        state = payload["ema"]["shadow"]
    else:
        state = payload["model"]
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) and torch.isfinite(v).all() for v in state.values()):
        raise ValueError("checkpoint model weights must be finite tensors")
    levels = payload["noise_levels"]
    values = payload.get("ema_log_normalizers") if use_ema else None
    if values is None:
        values = payload["log_normalizers"]
    if not isinstance(levels, torch.Tensor) or not isinstance(values, torch.Tensor):
        raise ValueError("checkpoint noise levels and normalizers must be tensors")
    if levels.ndim != 1 or len(levels) < 2 or values.shape != levels.shape:
        raise ValueError("invalid checkpoint normalizer shape")
    if not torch.isfinite(levels).all() or not (levels > 0).all() or not torch.isfinite(values).all():
        raise ValueError("invalid checkpoint normalizer values")
    if not (levels.diff() > 0).all():
        raise ValueError("checkpoint noise levels must be strictly increasing")
    # Model construction must not change the caller's sampling RNG stream.
    with torch.random.fork_rng(devices=[]):
        # Load into the requested dtype directly; loading float64 training state
        # into a float32 module first would silently round resumed parameters.
        model = build_energy_model(config).to(dtype=dtype)
    if isinstance(model.network, EGNNAtom):
        # load_state_dict would otherwise silently replace the config's topology.
        for name in ("atom_type_labels", "adj"):
            key = f"base_ebm.base_net.{name}"
            if key not in state or not torch.equal(state[key], getattr(model.network, name)):
                raise ValueError(f"checkpoint topology buffer {name} disagrees with model config")
    model.load_state_dict(state, strict=True)
    if not (model.data_var_scalar > 0).all():
        raise ValueError("checkpoint data variance must be positive")
    model = model.to(device=device, dtype=dtype)
    model.set_normalizers(levels, values)
    model.eval().requires_grad_(False)
    return model


def save_training_checkpoint(path: Path, payload: dict) -> None:
    """Atomically save a CPU-only, weights_only-compatible training checkpoint."""
    def cpu(value):
        if isinstance(value, torch.Tensor):
            if not torch.isfinite(value).all():
                raise FloatingPointError("cannot save a checkpoint containing non-finite tensors")
            return value.detach().cpu()
        if isinstance(value, dict):
            return {key: cpu(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(cpu(item) for item in value)
        return value

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(cpu(payload), temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
