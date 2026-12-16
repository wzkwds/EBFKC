#!/usr/bin/env python3
"""Generate or validate DW4/LJ13 base, annealing, and reward reference data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from systems.dw import DoubleWell
from systems.lj import LennardJones
from systems.reference import ReferenceConfig, generate_reference, load_reference, reference_spec, save_reference


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=("dw", "lj"), default="dw")
    parser.add_argument("--task", choices=("base", "annealing", "reward", "all"), default="base",
                        help="base generates EBM training data; all uses independent task seeds")
    parser.add_argument("--reference", type=Path, help="Load and validate an existing reference instead of generating")
    parser.add_argument("--output", type=Path, help="Explicit output filename for one task")
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Store references as <system>_<task>_seed<seed>.pt in this directory")
    parser.add_argument("--num-samples", type=int, default=8192)
    parser.add_argument("--num-chains", type=int, default=None, help="Default: min(num_samples, 8192)")
    parser.add_argument("--burn-in", type=int, default=100_000)
    parser.add_argument("--sample-interval", type=int, default=50_000)
    parser.add_argument("--dt", type=float, default=5e-4)
    parser.add_argument("--friction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--reward-lambda-prime", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, help="Base temperature (DW: 1.5; LJ: 1.0)")
    parser.add_argument("--confinement", type=float, help="Base confinement (DW: 0.05; LJ: 1.0)")
    parser.add_argument("--epsilon", type=float, help="LJ pair-energy scale (default: 1.0)")
    parser.add_argument("--sigma", type=float, help="LJ pair-distance scale (default: 1.0)")
    parser.add_argument("--minimum-distance", type=float, help="LJ squared-distance offset scale (default: 1e-6)")
    parser.add_argument("--lj-init-noise", type=float, default=0.03,
                        help="LJ icosahedron perturbation standard deviation (default: 0.03)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=10_000)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def run(args: argparse.Namespace) -> list[Path]:
    if args.task == "all" and (args.output or args.reference):
        raise ValueError("--task all requires --data-dir and cannot use --output or --reference")
    if args.reference and (args.output or args.overwrite):
        raise ValueError("--reference cannot be combined with --output or --overwrite")
    if args.threads < 1 or args.log_every < 0:
        raise ValueError("threads must be positive and log-every nonnegative")
    torch.set_num_threads(args.threads)
    options = {key: getattr(args, key) for key in ("temperature", "confinement") if getattr(args, key) is not None}
    lj_options = {key: getattr(args, key) for key in ("epsilon", "sigma", "minimum_distance") if getattr(args, key) is not None}
    if args.system == "dw" and (lj_options or args.lj_init_noise != 0.03):
        raise ValueError("LJ physical and initialization options require --system lj")
    base = DoubleWell(**options) if args.system == "dw" else LennardJones(**options, **lj_options)
    parameters = {"gamma": args.gamma, "reward_lambda_prime": args.reward_lambda_prime}
    if args.reference:
        reference = args.reference.expanduser()
        payload = load_reference(reference, base, args.task, **parameters)
        print(json.dumps({"event": "loaded", "path": str(reference), "task": args.task,
                          "shape": list(payload["samples"].shape),
                          "validation": payload.get("reference_validation", {})}))
        return [reference]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    outputs = []
    tasks = ("base", "annealing", "reward") if args.task == "all" else (args.task,)
    for index, task in enumerate(tasks):
        config = ReferenceConfig(
            num_samples=args.num_samples,
            num_chains=min(args.num_samples, 8192) if args.num_chains is None else args.num_chains,
            burn_in=args.burn_in, sample_interval=args.sample_interval,
            dt=args.dt, friction=args.friction, seed=args.seed + index * 1000,
            lj_init_noise=args.lj_init_noise,
        )
        output = (args.output or args.data_dir / f"{args.system}_{task}_seed{config.seed}.pt").expanduser()
        if output.exists() and not args.overwrite:
            spec = reference_spec(base, task, config, dtype, **parameters)
            try:
                payload = load_reference(output, base, task, **parameters)
                if payload["reference_spec"] != spec:
                    raise ValueError("generation settings differ")
            except ValueError as error:
                option = "--data-dir" if args.task == "all" else "--output"
                raise ValueError(
                    f"Cannot reuse {output} ({error}). Choose another {option} or pass --overwrite."
                ) from error
            event = "cached"
        else:
            payload = generate_reference(base, task, config, device=device, dtype=dtype, **parameters,
                                         progress=lambda row: print(json.dumps(row), flush=True), log_every=args.log_every)
            save_reference(output, payload, overwrite=args.overwrite)
            event = "saved"
        print(json.dumps({"event": event, "task": task, "path": str(output),
                          "shape": list(payload["samples"].shape)}), flush=True)
        outputs.append(output)
    return outputs


if __name__ == "__main__":
    run(build_parser().parse_args())
