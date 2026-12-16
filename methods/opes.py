"""Unconstrained Ala-4 dynamics with a three-angle PLUMED OPES bias."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

import numpy as np
import torch

from models.checkpoint import atom_topology, save_training_checkpoint
from systems.ala4 import AlanineTetrapeptide, PHI_ATOMS, PSI_ATOMS, chirality_signs
from systems.ala4_spec import ALA4_PHYSICAL_SYSTEM, ALA4_TOPOLOGY
from systems.molecular import dihedral_angle
from systems.openmm_energy import K_BOLTZMANN_KJ_PER_MOL_K


TEMPERATURE = 300.0
BIAS_GROUP = 1


@dataclass(frozen=True)
class OPESConfig:
    """One femtosecond per step, with one frame per picosecond by default."""

    steps: int = 100_000_000
    equilibrate_steps: int = 500_000
    pace: int = 1000
    checkpoint_interval: int = 1_000_000
    seed: int = 42

    def __post_init__(self):
        if self.equilibrate_steps < 0 or self.pace < 1 or self.steps < 1 or self.steps % self.pace:
            raise ValueError("require nonnegative equilibration and a positive production length divisible by pace")
        if self.checkpoint_interval < 10 * self.pace or self.checkpoint_interval % self.pace:
            raise ValueError("checkpoints must span at least ten whole OPES intervals for adaptive bandwidths")
        if not 1 <= self.seed < 2**31 - 1:
            raise ValueError("require positive 32-bit seeds for equilibration and production")

    def segments(self, start=0):
        for first in range(start, self.steps, self.checkpoint_interval):
            yield first, min(first + self.checkpoint_interval, self.steps)


def plumed_input(config: OPESConfig, directory: Path, start: int) -> str:
    """PLUMED numbers atoms from one. Only phi1, phi2 and phi3 drive the bias."""
    root = directory.resolve().as_posix()
    if any(char.isspace() for char in root):
        raise ValueError("use a --run-dir without spaces for PLUMED")
    lines = ["RESTART"] if start else []
    # Some PLUMED builds distribute OPES as an optional loadable module.
    module = Path(sys.prefix) / "lib/ebfkc_opes.so"
    if module.is_file():
        lines.append(f"LOAD FILE={module.as_posix()}")
    for i, indices in enumerate(PHI_ATOMS, 1):
        atoms = ",".join(str(index + 1) for index in indices)
        lines.append(f"phi{i}: TORSION ATOMS={atoms} NOPBC")
    restart = f" STATE_RFILE={root}/restart.state" if start else ""
    lines.append(f"opes: OPES_METAD ARG=phi1,phi2,phi3 TEMP={TEMPERATURE:g} PACE={config.pace} "
                 f"BARRIER=40 NLIST ADAPTIVE_SIGMA_STRIDE={10 * config.pace} "
                 f"FILE={root}/KERNELS_{start} STATE_WFILE={root}/opes.state "
                 f"STATE_WSTRIDE={config.checkpoint_interval}{restart}")
    lines.append(f"FLUSH STRIDE={config.checkpoint_interval}")
    return "\n".join(lines) + "\n"


def _simulation(molecule, args, seed):
    import openmm
    from openmm import app

    # OpenMM's native units are K, inverse ps and ps.
    integrator = openmm.LangevinMiddleIntegrator(TEMPERATURE, 1.0, 0.001)
    integrator.setRandomNumberSeed(seed)
    platforms = [openmm.Platform.getPlatform(i) for i in range(openmm.Platform.getNumPlatforms())]
    if args.platform.lower() == "auto":
        platform = max(platforms, key=lambda p: p.getSpeed())
    else:
        platform = next((p for p in platforms if p.getName().lower() == args.platform.lower()), None)
        if platform is None:
            raise ValueError(f"OpenMM platform {args.platform!r} is unavailable")
    options = {"Precision": args.precision, "Threads": str(args.threads)}
    properties = {k: v for k, v in options.items() if k in platform.getPropertyNames()}
    return app.Simulation(molecule.topology, molecule.system, integrator, platform, properties)


def _sample_segment(simulation, frames: int, pace: int):
    from openmm import unit

    coordinates = np.empty((frames, 42, 3), dtype=np.float32)
    bias = np.empty(frames, dtype=np.float64)
    for i in range(frames):
        simulation.integrator.step(pace)
        # The isolated force group gives V_OPES for exactly these coordinates.
        state = simulation.context.getState(getPositions=True, getEnergy=True, groups={BIAS_GROUP})
        coordinates[i] = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        bias[i] = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    return torch.from_numpy(coordinates), torch.from_numpy(bias)


def _simulate(directory: Path, config: OPESConfig, args):
    try:
        import openmm
        from openmmplumed import PlumedForce
    except ImportError as error:
        raise ImportError("Ala-4 OPES requires openmm-plumed>=2.0.1 and PLUMED with OPES enabled") from error

    checkpoint = directory / "checkpoint.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint.is_file() else None
    start = saved["step"] if saved else 0
    script = plumed_input(config, directory, start)
    (directory / "plumed.dat").write_text(script, encoding="utf-8")
    molecule = AlanineTetrapeptide(ALA4_TOPOLOGY)
    if saved:
        (directory / "restart.state").write_bytes(saved["opes"])
    if any(force.getForceGroup() == BIAS_GROUP for force in molecule.system.getForces()):
        raise ValueError("the OPES force must have its own force group")
    force = PlumedForce(script)
    force.setForceGroup(BIAS_GROUP)
    molecule.system.addForce(force)
    # Check the PLUMED build before paying for a long unbiased equilibration.
    try:
        simulation = _simulation(molecule, args, config.seed + 1)
    except openmm.OpenMMException as error:
        if "I cannot understand line: OPES_METAD" in str(error):
            raise ImportError("this PLUMED build lacks OPES_METAD, install PLUMED with the OPES module") from error
        raise
    if saved:
        simulation.context.loadCheckpoint(saved["openmm"])
        if simulation.currentStep != start:
            raise ValueError("OpenMM and OPES checkpoint steps disagree")
    else:
        unbiased = AlanineTetrapeptide(ALA4_TOPOLOGY)
        warmup = _simulation(unbiased, args, config.seed)
        warmup.context.setPositions(unbiased.positions.numpy())
        warmup.minimizeEnergy()
        warmup.context.setVelocitiesToTemperature(TEMPERATURE, config.seed)
        warmup.step(config.equilibrate_steps)
        state = warmup.context.getState(getPositions=True, getVelocities=True)
        del warmup
        simulation.context.setState(state)
        simulation.context.setTime(0.)
        simulation.currentStep = 0

    for first, end in config.segments(start):
        samples, bias = _sample_segment(simulation, (end - first) // config.pace, config.pace)
        save_training_checkpoint(directory / f"frames_{end}.pt", {"samples": samples, "bias": bias})
        if end < config.steps:
            # Commit both restart states together, after the corresponding frames.
            snapshot = (directory / "opes.state").read_bytes()
            if not snapshot:
                raise RuntimeError("PLUMED did not write the OPES checkpoint")
            save_training_checkpoint(checkpoint, {"step": end, "opes": snapshot,
                                                  "openmm": simulation.context.createCheckpoint()})
        print(f"OPES production step {end}/{config.steps}", flush=True)


def analyze(directory: Path, config: OPESConfig, output: Path):
    """Reweight in log space and retain the original trajectory order for training."""
    positions, biases = [], []
    for first, end in config.segments():
        segment = torch.load(directory / f"frames_{end}.pt", map_location="cpu", weights_only=True)
        frames = (end - first) // config.pace
        if segment["samples"].shape != (frames, 42, 3) or segment["bias"].shape != (frames,):
            raise ValueError(f"trajectory and OPES bias must match at step {end}")
        positions.append(segment["samples"])
        biases.append(segment["bias"])
    samples = torch.cat(positions)
    bias = torch.cat(biases).double()
    if not (chirality_signs(samples) == 1).all():
        raise ValueError("the OPES trajectory must match the chirality of AAA.pdb")
    log_weights = (bias / (K_BOLTZMANN_KJ_PER_MOL_K * TEMPERATURE)).log_softmax(0)
    coordinates = samples.double()
    phi = torch.stack([dihedral_angle(coordinates, atoms) for atoms in PHI_ATOMS], dim=-1)
    psi = torch.stack([dihedral_angle(coordinates, atoms) for atoms in PSI_ATOMS], dim=-1)
    labels, adjacency = atom_topology(ALA4_TOPOLOGY)
    save_training_checkpoint(output, {
        "samples": samples, "atom_types": labels, "adjacency": adjacency,
        "angles": phi[:, 2], "phi": phi, "psi": psi, "bias_kj_mol": bias, "log_weights": log_weights,
        "metadata": {
            "system": "ala4", "method": "opes", "temperature_k": TEMPERATURE, "cv": "phi3",
            "constraints": "none", "coordinate_unit": "nanometer", "physical_system": ALA4_PHYSICAL_SYSTEM,
            "num_frames": len(samples), "frame_order": "time", "trajectory_id": f"opes-seed-{config.seed}",
            "simulation": {"config": {**asdict(config), "timestep_fs": 1., "friction_per_ps": 1.,
                                      "barrier_kj_mol": 40., "bias_cvs": ["phi1", "phi2", "phi3"]}},
        },
    })
    print(f"Saved {len(samples)} weighted Ala-4 frames to {output}")


def run(args):
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    torch.set_num_threads(args.threads)
    output = args.output.expanduser()
    directory = (args.run_dir or output.with_suffix(".run")).expanduser()
    if output.exists():
        raise FileExistsError(f"reference already exists: {output}")
    if output.resolve() == directory.resolve():
        raise ValueError("choose distinct paths for --output and --run-dir")
    settings = directory / "config.json"
    if args.analyze_only:
        config = OPESConfig(**json.loads(settings.read_text(encoding="utf-8")))
    else:
        config = OPESConfig(args.steps, args.equilibrate_steps, args.pace, args.checkpoint_interval, args.seed)
        if args.resume:
            if json.loads(settings.read_text(encoding="utf-8")) != asdict(config):
                raise ValueError("resume requires the original OPES settings")
        else:
            if directory.exists() and any(directory.iterdir()):
                raise FileExistsError(f"OPES run already exists in {directory}, use --resume or a new directory")
            directory.mkdir(parents=True, exist_ok=True)
            settings.write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
        if not (directory / f"frames_{config.steps}.pt").exists():
            _simulate(directory, config, args)
    analyze(directory, config, output)
