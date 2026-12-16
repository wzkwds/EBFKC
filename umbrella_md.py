#!/usr/bin/env python3
"""Generate the 300 K Ala-2 umbrella MD reference without a diffusion checkpoint."""

import argparse
from dataclasses import asdict, fields
from pathlib import Path
import tempfile

import torch

from methods.umbrella import window_centers
from methods.umbrella_md import MDSettings, TEMPERATURE_K, reconstruct, sample_window
from systems.aldp_spec import RNE_PHYSICAL_SYSTEM


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--system", choices=("aldp",), default="aldp")
    parser.add_argument("--output", type=Path, default=Path("data/aldp_umbrella_300K.pt"))
    parser.add_argument("--resume", action="store_true", help="Reuse completed windows with the same settings")
    parser.add_argument("--windows", type=int, default=MDSettings.windows, help="Periodic phi windows")
    parser.add_argument("--spring", type=float, default=MDSettings.spring, help="Restraint in kJ/mol/rad^2")
    parser.add_argument("--steps", type=int, default=MDSettings.steps, help="Production steps per window")
    parser.add_argument("--equilibrate-steps", type=int, default=MDSettings.equilibrate_steps,
                        help="Equilibration steps per window")
    parser.add_argument("--report-interval", type=int, default=MDSettings.report_interval,
                        help="Steps between saved frames")
    parser.add_argument("--seed", type=int, default=MDSettings.seed, help="Seed of the first window")
    parser.add_argument("--platform", choices=("auto", "CPU", "Reference", "CUDA", "OpenCL"),
                        default=MDSettings.platform, help="OpenMM platform")
    parser.add_argument("--precision", choices=("single", "mixed", "double"), default=MDSettings.precision,
                        help="Precision for explicit CUDA or OpenCL")
    parser.add_argument("--threads", type=int, default=MDSettings.threads, help="Threads for --platform CPU")
    return parser


def _save(path, payload):
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        torch.save(payload, staged)
        staged.replace(path)


def run(args):
    settings = MDSettings(**{f.name: getattr(args, f.name) for f in fields(MDSettings)})
    output = args.output.expanduser()
    directory = output.with_suffix(".run")
    if output.exists():
        raise FileExistsError(f"reference already exists: {output}")
    if directory.exists() and not args.resume:
        raise FileExistsError(f"use --resume to reuse completed windows in {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {
        "system": "aldp", "method": "umbrella_md", "cv": "phi", "temperature_k": TEMPERATURE_K,
        "constraints": "none", "physical_system": RNE_PHYSICAL_SYSTEM, "timestep_fs": 2.,
        "friction_per_ps": 1., "settings": asdict(settings),
    }
    windows = []
    for index, center in enumerate(window_centers(settings.windows)):
        path = directory / f"window_{index:02d}.pt"
        cached = path.is_file()
        if cached:
            row = torch.load(path, map_location="cpu", weights_only=True)
            if row["metadata"] != metadata or row["index"] != index or row["center"] != float(center):
                raise ValueError(f"settings or window mismatch in {path}")
        else:
            row = {**sample_window(settings, index), "metadata": metadata}
        for key in ("angles", "physical_energy_kj_mol"):
            values = row[key]
            if values.shape != (settings.steps // settings.report_interval,) or not torch.isfinite(values).all():
                raise ValueError(f"invalid {key} for window {index}")
        if not cached:
            _save(path, row)
        windows.append(row)
        print(f"{'Loaded' if cached else 'Saved'} {path} ({row['platform']})", flush=True)

    result = reconstruct(settings, windows)
    _save(output, {**result, "metadata": metadata})
    if not result["neighbor_overlap"]["connected"]:
        print("Warning: umbrella windows are disconnected. Relative basin weights may be unreliable.")
    return output


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    try:
        print(run(args))
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
