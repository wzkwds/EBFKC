"""DSM and DiffCLF settings for new runs, EMA initialization and exact resume."""

import math
from dataclasses import dataclass, fields

from training.systems import TrainingSystem


@dataclass(frozen=True)
class TrainingConfig:
    dsm_epochs: int = 100
    diffclf_epochs: int = 100
    dsm_batch_size: int = 1024
    diffclf_batch_size: int = 512
    validation_batch_size: int = 512
    dsm_learning_rate: float = 5e-4
    diffclf_learning_rate: float = 2e-4
    classification_weight: float = 1.0
    gradient_clip: float = 10.0
    ema_decay: float = .999
    validation_fraction: float = .1
    seed: int = 20260720
    dtype: str = "float32"

    def __post_init__(self):
        if min(self.dsm_epochs, self.diffclf_epochs) < 0 or self.dsm_epochs + self.diffclf_epochs < 1:
            raise ValueError("epoch counts must be nonnegative and at least one stage must run")
        if min(self.dsm_batch_size, self.diffclf_batch_size, self.validation_batch_size) < 1:
            raise ValueError("batch sizes must be positive")
        if not all(0 < value < math.inf for value in
                   (self.dsm_learning_rate, self.diffclf_learning_rate, self.classification_weight)):
            raise ValueError("learning rates and classification weight must be finite and positive")
        if not 0 <= self.gradient_clip < math.inf or not 0 <= self.ema_decay < 1:
            raise ValueError("invalid gradient clip or EMA decay")
        if not 0 < self.validation_fraction < 1 or not 0 <= self.seed < 2**63 - 100:
            raise ValueError("invalid validation fraction or seed")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("training dtype must be float32 or float64")


def resolve_config(args, system: TrainingSystem, previous: dict | None = None) -> TrainingConfig:
    """Inherit system defaults for fresh optimizers and saved hyperparameters for resume."""
    defaults = system.training_defaults if previous is None else previous
    values = {}
    for field in fields(TrainingConfig):
        name = field.name
        override = getattr(args, name)
        if previous is not None and name not in previous:
            raise ValueError(f"missing training setting {name} in resume checkpoint")
        inherited = defaults.get(name, field.default)
        if previous is not None and name not in ("dsm_epochs", "diffclf_epochs"):
            if override is not None and override != inherited:
                raise ValueError(f"cannot change {name} during resume; use --init-checkpoint for a fresh training run")
        values[name] = inherited if override is None else override
    return TrainingConfig(**values)
