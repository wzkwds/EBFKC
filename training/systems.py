"""Lightweight system descriptions and defaults for shared EBM training."""

from dataclasses import asdict, dataclass, field
import math

from systems.aldp_spec import RNE_PHYSICAL_SYSTEM
from systems.ala4_spec import ALA4_PHYSICAL_SYSTEM
from systems.dw import DoubleWell
from systems.lj import LennardJones


@dataclass(frozen=True)
class TrainingSystem:
    name: str
    particles: int
    dimensions: int
    physical_system: dict
    network_type: str = "egnn_dynamics_homogeneous_particles"
    temperature: float | None = None
    model_defaults: dict = field(default_factory=lambda: {
        "hidden_dim": 32, "layers": 4, "time_embedding_dim": 64,
        "noise_levels": 512, "sigma_min": .01, "sigma_max": 50.,
    })
    training_defaults: dict = field(default_factory=dict)

    @property
    def molecular(self) -> bool:
        return self.network_type == "egnn_atom"


def training_system(requested: str | None, inherited: dict | None, temperature: float | None = None) -> TrainingSystem:
    if inherited is not None:
        if not isinstance(inherited, dict) or not isinstance(inherited.get("config"), dict):
            raise ValueError("checkpoint must contain a system configuration")
        name = inherited["config"].get("system")
        if name not in ("dw", "lj", "aldp", "ala4"):
            raise ValueError("checkpoint system must be dw, lj, aldp, or ala4")
        if requested is not None and requested != name:
            raise ValueError("--system conflicts with the checkpoint system")
    else:
        name = requested or "dw"
    if name in ("aldp", "ala4"):
        inherited_temperature = inherited["config"].get("train_temperature") if inherited else None
        if temperature is not None and inherited_temperature is not None and temperature != inherited_temperature:
            raise ValueError("--train-temperature conflicts with the checkpoint")
        if temperature is None:
            temperature = inherited_temperature if inherited_temperature is not None else (300. if name == "ala4" else 800.)
        if not 0 < temperature < math.inf:
            raise ValueError("training temperature must be finite and positive")
        if name == "ala4":
            if temperature != 300.:
                raise ValueError("the Ala-4 training temperature must be 300 K")
            return TrainingSystem(
                name, 42, 3, ALA4_PHYSICAL_SYSTEM.copy(), "egnn_atom", temperature,
                {"hidden_dim": 128, "layers": 6, "time_embedding_dim": 128, "atom_type_embedding_dim": 64,
                 "noise_levels": 512, "sigma_min": .002, "sigma_max": 80.},
                {"dsm_epochs": 500, "diffclf_epochs": 0, "dsm_batch_size": 384, "dsm_learning_rate": 3e-5,
                 "diffclf_batch_size": 64, "diffclf_learning_rate": 5e-7, "classification_weight": .05,
                 "validation_batch_size": 64, "seed": 20260620},
            )
        return TrainingSystem(
            name, 22, 3, RNE_PHYSICAL_SYSTEM.copy(), "egnn_atom", temperature,
            {"hidden_dim": 32, "layers": 4, "time_embedding_dim": 128, "atom_type_embedding_dim": 64,
             "noise_levels": 512, "sigma_min": .002, "sigma_max": 80.},
            {"dsm_epochs": 200, "diffclf_epochs": 200, "dsm_batch_size": 512,
             "diffclf_batch_size": 256, "diffclf_learning_rate": 5e-4},
        )
    if temperature is not None:
        raise ValueError("--train-temperature requires --system aldp or ala4")
    factories = {"dw": DoubleWell, "lj": LennardJones}
    if name not in factories:
        raise ValueError("training system must be dw, lj, aldp, or ala4")
    base = factories[name]()
    return TrainingSystem(name, base.particles, base.dimensions, asdict(base))
