"""Restrained Ala-2 dynamics at 300 K and unbiased MBAR sample weights."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
import math
from pathlib import Path

import torch

from methods.umbrella import reduced_bias, window_centers
from methods.weighted_mbar import neighbor_overlap, weighted_mbar
from systems.aldp import build_aldp_openmm_system
from systems.aldp_spec import PHI_ATOMS
from systems.molecular import dihedral_angle, find_backbone_torsions


TEMPERATURE_K = 300.


@dataclass(frozen=True)
class MDSettings:
    windows: int = 25
    spring: float = 100.
    steps: int = 1_000_000
    equilibrate_steps: int = 50_000
    report_interval: int = 1_000
    seed: int = 20260621
    platform: str = "auto"
    precision: str = "mixed"
    threads: int = 1

    def __post_init__(self):
        if self.windows < 2 or not 0 < self.spring < math.inf:
            raise ValueError("need at least two windows and a positive finite spring")
        if self.report_interval < 1 or self.steps < 1 or self.steps % self.report_interval:
            raise ValueError("production steps must be a positive multiple of the report interval")
        if self.equilibrate_steps < 0 or self.threads < 1:
            raise ValueError("need nonnegative equilibration steps and positive CPU threads")
        if self.seed < 1 or self.seed + self.windows > 2**31:
            raise ValueError("OpenMM requires positive 32-bit seeds for all windows")


def restrained_system(center: float, spring: float):
    """Keep the bias in group 1 so group 0 reports the physical energy."""
    import openmm
    from openmm import app

    system, topology, _ = build_aldp_openmm_system()
    phi, _ = find_backbone_torsions(topology)
    if phi.atoms != PHI_ATOMS or system.getNumParticles() != 22 or system.getNumConstraints():
        raise ValueError("expected the unconstrained Ala-2 topology")
    for force in system.getForces():
        force.setForceGroup(0)
    restraint = openmm.CustomTorsionForce(
        "0.5*k*min(d,6.283185307179586-d)^2; d=abs(theta-center)"
    )
    restraint.addPerTorsionParameter("k")
    restraint.addPerTorsionParameter("center")
    restraint.addTorsion(*phi.atoms, [spring, center])
    restraint.setForceGroup(1)
    system.addForce(restraint)
    # The coordinates are distributed alongside the ff96 topology in openmmtools.
    package = Path(find_spec("openmmtools").origin).parent
    crd = package / "data/alanine-dipeptide-gbsa/alanine-dipeptide.crd"
    return system, topology, app.AmberInpcrdFile(str(crd)).positions


def sample_window(settings: MDSettings, index: int) -> dict:
    """Use a fresh integrator per window so resuming does not reuse its RNG stream."""
    import openmm
    from openmm import app, unit

    center = float(window_centers(settings.windows)[index])
    system, topology, positions = restrained_system(center, settings.spring)
    temperature = TEMPERATURE_K * unit.kelvin
    integrator = openmm.LangevinMiddleIntegrator(temperature, 1 / unit.picosecond, 2 * unit.femtosecond)
    seed = settings.seed + index
    integrator.setRandomNumberSeed(seed)
    platform = properties = None
    if settings.platform != "auto":
        platform = openmm.Platform.getPlatformByName(settings.platform)
        properties = {"Threads": str(settings.threads)} if settings.platform == "CPU" else {}
        if "Precision" in platform.getPropertyNames():
            properties["Precision"] = settings.precision
    simulation = app.Simulation(topology, system, integrator, platform, properties)
    simulation.context.setPositions(positions)
    simulation.minimizeEnergy()
    simulation.context.setVelocitiesToTemperature(temperature, seed)
    simulation.step(settings.equilibrate_steps)

    count = settings.steps // settings.report_interval
    coordinates = torch.empty((count, 22, 3), dtype=torch.float64)
    energy = torch.empty(count, dtype=torch.float64)
    for frame in range(count):
        simulation.step(settings.report_interval)
        state = simulation.context.getState(getPositions=True, getEnergy=True, groups={0})
        coordinates[frame] = torch.from_numpy(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        energy[frame] = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    return {
        "index": index, "center": center, "platform": simulation.context.getPlatform().getName(),
        "angles": dihedral_angle(coordinates, PHI_ATOMS), "physical_energy_kj_mol": energy,
    }


def reconstruct(settings: MDSettings, windows: list[dict]) -> dict:
    """Pool equally weighted MD frames. The same physical energy cancels in every state."""
    centers = window_centers(settings.windows)
    angles = torch.stack([window["angles"] for window in windows])
    biases = reduced_bias(angles.flatten(), centers[:, None], settings.spring, TEMPERATURE_K)
    result = weighted_mbar(biases.numpy(), torch.zeros_like(angles).numpy())
    return {
        "angles": angles.flatten(),
        "log_weights": torch.from_numpy(result["target_log_weights"]),
        "centers": centers,
        "physical_energy_kj_mol": torch.stack([w["physical_energy_kj_mol"] for w in windows]),
        "platforms": [w["platform"] for w in windows],
        "target_ess": result["target_ess"],
        "overlap": torch.from_numpy(result["overlap"]),
        "neighbor_overlap": neighbor_overlap(result["overlap"]),
    }
