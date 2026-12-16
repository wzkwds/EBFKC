#!/usr/bin/env python3
"""Generate the 300 K Ala-4 OPES trajectory for free energy estimation and EBM training."""

import argparse
from pathlib import Path

from methods.opes import OPESConfig, run


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--system", choices=("ala4",), default="ala4")
    parser.add_argument("--output", type=Path, default=Path("data/ala4_opes_300K.pt"))
    parser.add_argument("--run-dir", type=Path, help="Defaults to the output path with a .run suffix")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Resume from the last OpenMM and OPES checkpoint")
    mode.add_argument("--analyze-only", action="store_true", help="Reweight saved segments without OpenMM or PLUMED")
    parser.add_argument("--steps", type=int, default=OPESConfig.steps, help="Production steps at 1 fs per step")
    parser.add_argument("--equilibrate-steps", type=int, default=OPESConfig.equilibrate_steps,
                        help="Unbiased steps after energy minimization")
    parser.add_argument("--pace", type=int, default=OPESConfig.pace, help="Steps between OPES updates and saved frames")
    parser.add_argument("--checkpoint-interval", type=int, default=OPESConfig.checkpoint_interval,
                        help="Production steps between restart checkpoints")
    parser.add_argument("--seed", type=int, default=OPESConfig.seed, help="Initial random seed")
    parser.add_argument("--platform", default="auto", help="OpenMM platform, e.g. CUDA, CPU or Reference")
    parser.add_argument("--precision", choices=("single", "mixed", "double"), default="mixed",
                        help="OpenMM precision on supported platforms")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
