#!/usr/bin/env python3
"""Train a DW4, LJ13, ALDP, or Ala-4 EBM with DSM and optional joint DSM + DiffCLF."""

import argparse
from dataclasses import fields
from pathlib import Path

from configs.training import TrainingConfig
from training.systems import training_system
from training.trainer import train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="""Ala-4 training
  python train_ebm.py --system ala4 --data data/ala4_opes_300K.pt

Use the unconstrained 300 K OPES trajectory with samples [N, 42, 3] in nm,
log_weights, atom_types, adjacency and simulation metadata. Training samples
frames with replacement according to their importance weights. The default
runs 500 DSM epochs. Set --diffclf-epochs to a positive value for joint training.
Use the resulting final.pt with free_energy.py --system ala4 --checkpoint PATH.""")
    inputs = parser.add_argument_group("training and validation data")
    inputs.add_argument("--system", choices=("dw", "lj", "aldp", "ala4"),
                        help="Fresh model default: dw; inherited from --resume or --init-checkpoint")
    inputs.add_argument("--data", type=Path, help="Validated base-distribution reference; inherited on resume")
    inputs.add_argument("--validation-data", type=Path,
                        help="Independent base reference; otherwise split by chain (DW/LJ) or time block (peptides)")
    inputs.add_argument("--validation-gap", type=int,
                        help="Molecular holdout gap in frames, estimated by default from training-prefix torsions")
    inputs.add_argument("--train-temperature", type=float,
                        help="Temperature in kelvin (ALDP default 800, Ala-4 fixed at 300)")

    source = parser.add_argument_group("initialization").add_mutually_exclusive_group()
    source.add_argument("--init-checkpoint", type=Path, help="Start from checkpoint EMA with fresh optimizers")
    source.add_argument("--resume", type=Path, help="Restore a training checkpoint; epoch counts are total targets")

    dsm = parser.add_argument_group("denoising score matching (DSM)")
    diffclf = parser.add_argument_group("joint denoising and diffusion classification (DiffCLF)")
    shared = parser.add_argument_group("shared training settings")
    aldp_defaults = training_system("aldp", None).training_defaults
    ala4_defaults = training_system("ala4", None).training_defaults
    for field in fields(TrainingConfig):
        help_text = f"Default: {field.default}; inherited on resume"
        if field.name in aldp_defaults or field.name in ala4_defaults:
            help_text = (f"Defaults to {field.default} for DW/LJ, {aldp_defaults.get(field.name, field.default)} "
                         f"for ALDP and {ala4_defaults.get(field.name, field.default)} for Ala-4. Inherited on resume")
        if field.name in ("dsm_epochs", "diffclf_epochs"):
            help_text += "; zero skips this stage for a new run"
        if field.name == "gradient_clip":
            help_text += "; zero disables gradient clipping"
        options = {"choices": ("float32", "float64")} if field.name == "dtype" else {}
        group = shared
        if field.name.startswith("dsm_"):
            group = dsm
        elif field.name.startswith("diffclf_") or field.name == "classification_weight":
            group = diffclf
        group.add_argument(f"--{field.name.replace('_', '-')}", type=type(field.default), help=help_text, **options)

    model = parser.add_argument_group("energy model and noise grid")
    model.add_argument("--hidden-dim", type=int, help="Defaults to 128 for Ala-4 and 32 for other systems")
    model.add_argument("--layers", type=int, help="Defaults to 6 for Ala-4 and 4 for other systems")
    model.add_argument("--time-embedding-dim", type=int, help="Defaults to 64 for DW/LJ and 128 for peptides")
    model.add_argument("--atom-type-embedding-dim", type=int, help="Peptide atom embedding size (default 64)")
    model.add_argument("--noise-levels", type=int, help="Fresh model default: 512 log-spaced levels")
    model.add_argument("--sigma-min", type=float, help="Defaults to 0.01 for DW/LJ and 0.002 for peptides")
    model.add_argument("--sigma-max", type=float, help="Defaults to 50 for DW/LJ and 80 for peptides")

    runtime = parser.add_argument_group("runtime and output")
    runtime.add_argument("--device", default="auto")
    runtime.add_argument("--threads", type=int, default=1)
    runtime.add_argument("--log-every", type=int, default=100, help="Step logging interval; epoch logs are always saved")
    runtime.add_argument("--output-dir", type=Path,
                         help="New run directory; default: results/SYSTEM_training_TIMESTAMP_seedSEED")
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())
