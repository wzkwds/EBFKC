"""CLI overrides, molecular presets and compatibility checks for umbrella runs."""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import asdict
from pathlib import Path

from methods.aldp import MolecularMoveConfig
from methods.potentials import METHODS
from methods.umbrella_sampling import sampler_settings, schedules
from systems.free_energy_inputs import CUSTOM_CHECKPOINT_SOURCES, SYSTEMS, checkpoint_asset, preset


DEFAULT_METHOD = "ebfkc-eat"


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run 300 K umbrella diffusion and reconstruct a one-dimensional free-energy profile.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--system", choices=SYSTEMS, help="Start a new molecular experiment")
    mode.add_argument("--resume", type=Path, metavar="RUN_DIR", help="Compute missing windows of an existing run")
    mode.add_argument("--evaluate-only", type=Path, nargs="+", metavar="RUN_DIR",
                      help="Reconstruct complete saved runs without loading an EBM or OpenMM")
    parser.add_argument("--run-dir", type=Path, help="Fixed output directory, shared by independent window workers")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--window-index", type=int, help="Only run this zero-based window, without MBAR")
    parser.add_argument("--checkpoint", type=Path,
                        help="Use a compatible 300 K Ala-2 checkpoint or an Ala-4 model from train_ebm.py. "
                             "On resume, supply the same checkpoint at its new location.")

    # Omitted sampling options inherit the preset or the saved run value.
    umbrella = parser.add_argument_group("umbrella windows")
    umbrella.add_argument("--method", choices=(*METHODS, "all"), help=f"Default: {DEFAULT_METHOD}")
    umbrella.add_argument("--seeds", nargs="+", type=int, help="Independent full profiles (default: 42)")
    umbrella.add_argument("--windows", type=int, help="Number of equally spaced torsion centers")
    umbrella.add_argument("--spring", type=float, help="Restraint strength in kJ/mol/rad^2")
    umbrella.add_argument("--reward-start", type=float)
    umbrella.add_argument("--positive-reward-start", type=float, help="Override for positive window centers")

    smc = parser.add_argument_group("SMC and derivatives")
    smc.add_argument("--particles", type=int)
    smc.add_argument("--steps", type=int)
    smc.add_argument("--ess-threshold", type=float)
    smc.add_argument("--vcg-ridge", type=float)
    smc.add_argument("--no-vcg", dest="use_vcg", action="store_false", default=None)
    smc.add_argument("--laplacian-probes", type=int)
    smc.add_argument("--derivative-batch-size", type=int)
    smc.add_argument("--hutchinson-variance-correction", action="store_true", default=None)

    moves = parser.add_argument_group("molecular moves")
    moves.add_argument("--no-alive-filter", dest="alive_filter", action="store_false", default=None)
    moves.add_argument("--alive-cutoff-beta-u", type=float)
    for field in ("mala-start-step", "mala-interval", "mala-steps", "resampling-mala-steps",
                  "terminal-mala-steps", "torsion-sweeps", "terminal-torsion-sweeps"):
        moves.add_argument("--" + field, type=int)
    for field in ("mala-step-size", "mala-beta-step-scale", "terminal-mala-step-size", "torsion-max-angle"):
        moves.add_argument("--" + field, type=float)

    analysis = parser.add_argument_group("reference and MBAR")
    reference = analysis.add_mutually_exclusive_group()
    reference.add_argument("--reference", type=Path, metavar="PATH",
                           help="MD trajectory from umbrella_md.py or opes.py (auto-detected in data/)")
    reference.add_argument("--no-reference", action="store_true",
                           help="Reconstruct free energies without comparing to a local MD reference")
    analysis.add_argument("--mbar-mass", choices=("ess", "ancestry"), default="ess",
                          help="Weight windows by particle ESS, optionally capped by root ESS")
    analysis.add_argument("--no-plots", action="store_true")

    runtime = parser.add_argument_group("energy backend and runtime")
    runtime.add_argument("--device", default="auto")
    runtime.add_argument("--threads", type=int, default=1)
    runtime.add_argument("--log-every", type=int, default=100)
    runtime.add_argument("--dtype", choices=("float32", "float64"))
    runtime.add_argument("--energy-backend", choices=("torch", "openmm"))
    runtime.add_argument("--torch-energy-compile", action=argparse.BooleanOptionalAction, default=None,
                         help="Opt into torch.compile on CUDA systems with Triton installed")
    runtime.add_argument("--torch-energy-chunk-size", type=int)
    return parser


def build_config(system, method, args):
    data = preset(system)
    data["assets"]["checkpoint"] = checkpoint_asset(data, args.checkpoint)
    sampling = data.pop("sampling")
    sampling.update(
        seeds=[42], dtype="float32", energy_backend="torch", torch_energy_compile=False,
        torch_energy_chunk_size=1024, use_vcg=True, hutchinson_variance_correction=False,
    )
    moves = asdict(MolecularMoveConfig(**data["moves"]))
    for options in (sampling, moves):
        for key in options:
            value = getattr(args, key, None)
            if value is not None:
                options[key] = value
    config = {**data, **sampling, "moves": moves, "task": "free_energy", "method": method}
    validate_config(config)
    return config


def with_released_assets(config, spec):
    """Resolve prior asset locations without changing saved window fingerprints."""
    released = spec["assets"]["checkpoint"]
    original = {**released, "path": released["source"], "sha256": released["source_sha256"]}
    assets = config.get("assets", {}).copy()
    if assets.get("checkpoint") == original:
        assets["checkpoint"] = released
    structure = spec["assets"].get("structure")
    if structure and assets.get("structure") == {**structure, "path": "assets/ala4/AAA.pdb"}:
        assets["structure"] = structure
    return {**config, "assets": assets}


def validate_config(config):
    spec = preset(config["system"])
    config = with_released_assets(config, spec)
    # Older runs included a bundled reference in their sampling fingerprint.
    # Ignore it only during validation, leaving the original window hashes intact.
    if "reference" in config.get("assets", {}):
        config = {**config, "assets": {k: v for k, v in config["assets"].items() if k != "reference"}}
    # Offline MBAR needs only the saved checkpoint identity. Sampling verifies the file.
    checkpoint = config.get("assets", {}).get("checkpoint", {})
    if checkpoint.get("source") == CUSTOM_CHECKPOINT_SOURCES[config["system"]]:
        if (set(checkpoint) != {"source", "path", "sha256"}
                or not isinstance(checkpoint["path"], str) or not checkpoint["path"]
                or not isinstance(checkpoint["sha256"], str)
                or not re.fullmatch("[0-9a-f]{64}", checkpoint["sha256"])):
            raise ValueError("invalid custom checkpoint record")
        spec["assets"]["checkpoint"] = checkpoint
    if (config.get("task") != "free_energy" or config["method"] not in METHODS
            or any(config.get(k) != v for k, v in spec.items() if k not in {"sampling", "moves"})):
        raise ValueError("run does not match the pinned 300 K molecular assets or system")
    seeds = config["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("seeds must be distinct nonnegative integers")
    if (config["particles"] < 2 or config["windows"] < 1 or config["torch_energy_chunk_size"] < 1
            or not 0 < config["spring"] < math.inf):
        raise ValueError("need at least two particles and positive windows, chunk size and spring")
    if config["hutchinson_variance_correction"] and config["laplacian_probes"] < 2:
        raise ValueError("Hutchinson variance correction requires two or more probes")
    sampler_settings(config)
    schedules(config, -1.)
    schedules(config, 1.)


def validate_overrides(args, config, *, comparison):
    """Resume and replay may change execution and analysis options only."""
    saved = {**config, **config["moves"]}
    if comparison:
        saved["method"] = "all"
    for key, value in vars(args).items():
        if key in saved and value is not None and value != saved[key]:
            raise ValueError(f"--{key.replace('_', '-')} cannot override the saved run")
