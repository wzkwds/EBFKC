"""Prepare the training split, energy model, optimizers and independent random streams."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import torch

from configs.training import TrainingConfig, resolve_config
from models.checkpoint import atom_topology, build_energy_model, restore_energy_model
from models.diffclf import DiffCLFObjective, ExponentialMovingAverage
from systems.ala4_spec import validate_training_checkpoint as validate_ala4_checkpoint
from systems.aldp_inputs import validate_training_checkpoint as validate_aldp_checkpoint
from systems.dw import DoubleWell
from systems.lj import DISTANCE_REGULARIZATION, LennardJones
from .aldp_data import prepare_molecular_data
from .checkpoints import load_checkpoint, restore_progress
from .data import prepare_data
from .systems import TrainingSystem, training_system


@dataclass
class TrainingState:
    system: TrainingSystem
    config: TrainingConfig
    data: dict
    model_config: dict
    objective: DiffCLFObjective
    ema: ExponentialMovingAverage
    ema_normalizers: torch.Tensor
    optimizers: dict[str, torch.optim.Optimizer]
    generators: dict[str, torch.Generator]
    step: int = 0
    completed: dict[str, int] = field(default_factory=lambda: {"dsm": 0, "diffclf": 0})
    best: dict[str, float | None] = field(default_factory=lambda: {"dsm": None, "diffclf": None})
    history: list[dict] = field(default_factory=list)

    @property
    def device(self) -> torch.device:
        return self.objective.noise_levels.device


def initialize_training(args) -> TrainingState:
    """Warm starts use EMA weights. Resume also restores the online optimizer and RNG state."""
    if args.threads < 1 or args.log_every < 0:
        raise ValueError("threads must be positive and log-every nonnegative")
    torch.set_num_threads(args.threads)
    name = args.device
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("supported training devices are cpu and cuda")

    checkpoint = load_checkpoint(args)
    system = training_system(args.system, checkpoint, args.train_temperature)
    previous = checkpoint["config"] if args.resume else None
    config = resolve_config(args, system, previous["training"] if previous else None)
    data = load_data(args, system, config, previous["data"] if previous else None)
    if checkpoint is None:
        model, specification, levels, normalizers = new_model(args, system, data, config, device)
    else:
        model, specification, levels, normalizers = model_from_checkpoint(args, system, data, config, device, checkpoint)

    objective = DiffCLFObjective(model, levels, config.classification_weight)
    with torch.no_grad():
        objective.log_normalizers.copy_(normalizers)

    # DSM updates the network alone. DiffCLF jointly learns the noise-level normalizers.
    state = TrainingState(
        system=system, config=config, data=data, model_config=specification, objective=objective,
        ema=ExponentialMovingAverage(model, config.ema_decay),
        ema_normalizers=normalizers.detach().clone(),
        optimizers={
            "dsm": torch.optim.Adam(model.parameters(), lr=config.dsm_learning_rate),
            "diffclf": torch.optim.Adam(objective.parameters(), lr=config.diffclf_learning_rate),
        },
        generators={
            "shuffle": torch.Generator().manual_seed(config.seed + 1),
            "dsm": torch.Generator(device=device).manual_seed(config.seed + 2),
            "diffclf": torch.Generator(device=device).manual_seed(config.seed + 3),
        },
    )
    if args.resume:
        restore_progress(state, checkpoint)
    return state


def load_data(args, system, config, previous):
    """Reuse the saved split and validate each input identity as the dataset is loaded."""
    data, validation = args.data, args.validation_data
    if previous is not None:
        data = data or Path(previous["training_reference"]["path"])
        if validation is None and previous["split_mode"] == "independent_reference_files":
            validation = Path(previous["validation_reference"]["path"])
    if data is None:
        raise ValueError("--data is required for a new training run")
    if system.molecular:
        return prepare_molecular_data(
            data, validation, config.validation_fraction, config.seed + 10, system=system.name,
            temperature=system.temperature, validation_gap=args.validation_gap, previous_metadata=previous,
        )
    if args.validation_gap is not None or args.atom_type_embedding_dim is not None:
        raise ValueError("--validation-gap and --atom-type-embedding-dim require --system aldp or ala4")
    base = DoubleWell() if system.name == "dw" else LennardJones()
    return prepare_data(data, validation, config.validation_fraction, config.seed + 10,
                        base=base, previous_metadata=previous)


def new_model(args, system, data, config, device):
    dtype = getattr(torch, config.dtype)
    settings = system.model_defaults.copy()
    for key in settings:
        override = getattr(args, key)
        if override is not None:
            settings[key] = override
    count, low, high = settings["noise_levels"], settings["sigma_min"], settings["sigma_max"]
    if count < 2 or not 0 < low < high < math.inf:
        raise ValueError("require >= 2 noise levels and finite 0 < sigma-min < sigma-max")
    specification = {
        "network_type": system.network_type, "num_nodes": system.particles, "dimensions": system.dimensions,
        "hidden_nf": settings["hidden_dim"], "n_layers": settings["layers"],
        "time_embedding_dim": settings["time_embedding_dim"],
        "attention": True, "tanh": False, "recurrent": not system.molecular, "aggregation": "sum", "use_pos_embedding": True,
        "data_mean": [[0.] * system.dimensions for _ in range(system.particles)],
        "data_var_scalar": data["statistics"]["data_var_scalar"], "sigma_floor": low,
    }
    if system.molecular:
        specification.update(data["model_features"], atom_type_embedding_dim=settings["atom_type_embedding_dim"])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        model = build_energy_model({"system": system.name, "model": specification}).to(device=device, dtype=dtype)
    levels = torch.logspace(math.log10(low), math.log10(high), count, device=device, dtype=dtype)
    return model, specification, levels, torch.zeros_like(levels)


def model_from_checkpoint(args, system, data, config, device, payload):
    """Preserve the checkpoint architecture, noise grid and physical system."""
    dtype = getattr(torch, config.dtype)
    overrides = {"hidden_dim": "hidden_nf", "layers": "n_layers", "time_embedding_dim": "time_embedding_dim"}
    if system.molecular:
        overrides["atom_type_embedding_dim"] = "atom_type_embedding_dim"
    model = restore_energy_model(payload, device=device, dtype=dtype, use_ema=args.resume is None,
                                 expected_system=system.name, expected_shape=(system.particles, system.dimensions))
    specification = payload["config"]["model"]
    levels = model.normalizer_levels
    for option, key in overrides.items():
        if getattr(args, option) is not None and getattr(args, option) != specification[key]:
            raise ValueError(f"--{option.replace('_', '-')} conflicts with the checkpoint")
    grid = {"noise_levels": len(levels), "sigma_min": float(levels[0]), "sigma_max": float(levels[-1])}
    for option, expected in grid.items():
        value = getattr(args, option)
        if value is not None and not math.isclose(value, expected, rel_tol=1e-6):
            raise ValueError(f"--{option.replace('_', '-')} conflicts with the checkpoint")
    if system.molecular:
        path = (args.resume or args.init_checkpoint).expanduser()
        if system.name == "ala4":
            validate_ala4_checkpoint(payload, path)
        else:
            validate_aldp_checkpoint(path, payload, system.temperature)
        if any(not torch.equal(left, right) for left, right in
               zip(atom_topology(specification), atom_topology(data["model_features"]))):
            raise ValueError("checkpoint topology does not match the molecular training data")
        chirality = data["reference_chirality_sign"]
        if payload["config"].get("reference_chirality_sign", chirality) != chirality:
            raise ValueError("checkpoint and training reference have different chirality")
    elif payload["config"].get("physical_system", system.physical_system) != system.physical_system:
        # Legacy particle checkpoints omit physics and use the standard base system.
        raise ValueError(f"checkpoint physical system does not match the {system.name.upper()} base distribution")
    if (system.name == "lj" and
            payload["config"].get("distance_regularization", DISTANCE_REGULARIZATION) != DISTANCE_REGULARIZATION):
        raise ValueError("checkpoint LJ distance regularization does not match")
    return model.requires_grad_(True), specification, levels, model.normalizer_values
