#!/usr/bin/env python3
"""Validate and copy pretrained or newly trained ALDP inputs into a portable package.

Supply the pretrained checkpoint with the public RNE-ALDP HDF5 trajectories
or the original .pt references. Use --from-training with a train_ebm.py
checkpoint and its .pt data. The package contains aldp.json and local .pt files.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import tempfile

import torch

from models.checkpoint import atom_topology
from systems.aldp_inputs import DEFAULT_PRESET, ROLES, annealing_preset, load_aldp_inputs
from systems.aldp_spec import RNE_PHYSICAL_SYSTEM, RNE_TOPOLOGY
from systems.assets import file_sha256
from systems.torch_energy import add_energy_backend_arguments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--from-training", action="store_true", help="Build a new manifest from a train_ebm.py checkpoint")
    parser.add_argument("--base-reference", type=Path,
                        help="Reference at the training temperature; inherited from --from-training checkpoint if omitted")
    parser.add_argument("--target-reference", type=Path, required=True, help="Reference at the annealing target temperature")
    parser.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    parser.add_argument("--output-dir", type=Path, default=Path("data/aldp"))
    parser.add_argument("--threads", type=int, default=1)
    add_energy_backend_arguments(parser)
    return parser


def convert_rne_trajectory(source: Path, destination: Path, temperature: int) -> dict:
    """Keep all frames in the original RNE atom order and nanometer units."""
    import h5py

    with h5py.File(source, "r") as trajectory:
        coordinates = trajectory["coordinates"]
        if coordinates.attrs.get("units") not in (b"nanometers", "nanometers", b"nm", "nm"):
            raise ValueError(f"{source} must contain coordinates in nanometers")
        topology = json.loads(trajectory["topology"][0])
        atoms = [atom for chain in topology["chains"] for residue in chain["residues"]
                 for atom in residue["atoms"]]
        atoms.sort(key=lambda atom: atom["index"])
        element_ids = {"H": 0, "C": 1, "N": 2, "O": 3}
        labels, adjacency = atom_topology({
            "num_nodes": RNE_TOPOLOGY["num_nodes"], "bonds": topology["bonds"],
            "atom_types": [element_ids[atom["element"]] for atom in atoms],
        })
        expected_labels, expected_adjacency = atom_topology(RNE_TOPOLOGY)
        if not torch.equal(labels, expected_labels) or not torch.equal(adjacency, expected_adjacency):
            raise ValueError(f"{source} does not match the RNE atom order and bonds")
        samples = torch.from_numpy(coordinates[:])
    torch.save({
        "samples": samples, "atom_types": labels, "adjacency": adjacency,
        "metadata": {
            "system": "aldp", "temperature_k": temperature, "coordinate_unit": "nanometer",
            "physical_system": RNE_PHYSICAL_SYSTEM, "frame_order": "time",
            "trajectory_id": f"JJHE/RNE-ALDP/{source.name}",
        },
    }, destination)
    return {"path": destination.name, "source": source.name, "frames": len(samples)}


def run(args: argparse.Namespace) -> Path:
    if args.threads < 1:
        raise ValueError("threads must be positive")
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    torch.set_num_threads(args.threads)
    references = (args.base_reference, args.target_reference)
    hdf5 = [p is not None and p.suffix.lower() in (".h5", ".hdf5") for p in references]
    if any(hdf5):
        if args.from_training or args.preset != DEFAULT_PRESET or not all(hdf5):
            raise ValueError("RNE HDF5 input requires both trajectories and the pretrained Ala-2 preset")
        with tempfile.TemporaryDirectory(prefix="aldp-rne-") as temporary:
            spec = annealing_preset()
            spec["acquisition"] = {"kind": "RNE-ALDP", "entrypoint": "prepare_aldp.py",
                                   "source": "https://huggingface.co/datasets/JJHE/RNE-ALDP"}
            args = copy.copy(args)
            experiment = spec["experiment"]
            for role, temperature in (("base_reference", experiment["train_temperature"]),
                                      ("target_reference", experiment["target_temperature"])):
                source = getattr(args, role)
                destination = Path(temporary) / spec["assets"][role]["path"]
                spec["assets"][role] = convert_rne_trajectory(source, destination, temperature)
                setattr(args, role, destination)
            args.preset = Path(temporary) / "aldp.json"
            args.preset.write_text(json.dumps(spec))
            return prepare_package(args, output)
    return prepare_package(args, output)


def prepare_package(args: argparse.Namespace, output: Path) -> Path:
    if not args.from_training and args.base_reference is None:
        raise ValueError("--base-reference is required unless using --from-training")
    inputs = load_aldp_inputs(
        args.preset, checkpoint=args.checkpoint, base_reference=args.base_reference,
        target_reference=args.target_reference, from_training=args.from_training,
        energy_backend=args.energy_backend, torch_energy_compile=args.torch_energy_compile,
        torch_energy_chunk_size=args.torch_energy_chunk_size)
    try:
        manifest = copy.deepcopy(inputs.specification)
        manifest["resolved_gamma"] = inputs.gamma
        manifest["physical_system"] = inputs.target.manifest
        manifest["validation"] = {"reference_centering": "unweighted, on load; source files unchanged",
                                  "reference_order": "preserved", "energy_checks": {}}
        for role, data in (("base_reference", inputs.base_reference), ("target_reference", inputs.target_reference)):
            x = data["samples"]
            indices = torch.linspace(0, len(x) - 1, min(8, len(x))).long()
            energy, gradient = inputs.target.energy_and_grad(x[indices].double())
            if not torch.isfinite(energy).all() or not torch.isfinite(gradient).all():
                raise FloatingPointError(f"non-finite OpenMM energy/gradient in {role}")
            manifest["validation"]["energy_checks"][role] = {
                "indices": indices.tolist(), "reduced_energy_at_target_temperature": energy.tolist(),
            }
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".aldp-inputs-", dir=output.parent) as temporary:
            staging = Path(temporary) / "package"
            staging.mkdir()
            for role in ROLES:
                name = Path(manifest["assets"][role]["path"]).name
                destination = staging / name
                if destination.exists() or name == "aldp.json":
                    raise ValueError("ALDP asset filenames must be distinct")
                shutil.copyfile(inputs.paths[role], destination)
                expected = manifest["assets"][role].get("sha256")
                if expected is not None and file_sha256(destination) != expected:
                    raise ValueError(f"{role} changed while preparing the package")
                manifest["assets"][role]["path"] = name
            (staging / "aldp.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
            staging.rename(output)
    finally:
        inputs.target.close()
    return output / "aldp.json"


if __name__ == "__main__":
    print(run(build_parser().parse_args()))
