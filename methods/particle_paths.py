"""Ordinary particle MIT/EAT paths with the original zero-COM VCG bases."""

from dataclasses import dataclass, field

from torch import Tensor

from .derivatives import NeuralEnergy
from .geometry import ZeroCOM
from .paths import EnergyPath, EnergyTerms


@dataclass
class ParticleEnergyPath(EnergyPath):
    model: NeuralEnergy
    geometry: ZeroCOM = field(default_factory=lambda: ZeroCOM(4, 2))
    potential: str = "ebfkc"
    use_vcg: bool = True
    scale_reward_basis = True
    include_terminal_basis = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.geometry != self.model.geometry or self.potential not in ("ebfkc", "fkc"):
            raise ValueError("invalid particle path geometry or potential")

    def project(self, x: Tensor) -> Tensor:
        return self.geometry.project(x)

    def _identity_divergence(self, x: Tensor) -> Tensor:
        return x.new_full((len(x),), self.geometry.effective_dimension)

    def _model_terms(
        self, x: Tensor, tau: Tensor, terminal_active: bool,
    ) -> tuple[EnergyTerms, EnergyTerms | None]:
        current_laplacian = self.potential == "ebfkc" or self.use_vcg
        # Common probes preserve current/terminal cancellation and couple weights to VCG.
        probes = self.model.sample_probes(x) if current_laplacian or terminal_active else None
        model = self.model.terms(x, tau, probes=probes, time_derivative=self.potential == "ebfkc",
                                 laplacian=current_laplacian)
        terminal = (self.model.terms(x, self.correction.tau_min, probes=probes, time_derivative=False)
                    if terminal_active else None)
        return model, terminal
