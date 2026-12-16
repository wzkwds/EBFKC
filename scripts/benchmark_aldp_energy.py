"""Validate and time ALDP physical backends and one EAT path evaluation.

Run from the repository root with python -m scripts.benchmark_aldp_energy.
The production ALDP path exercises the shared look-ahead derivatives with a real
checkpoint. Use aldp.py for annealing sampling.
First calls (which can include compilation and context setup) are recorded apart
from warmed calls. Existing PyTorch disk compilation caches may be reused.
Accuracy is checked against OpenMM Reference with float64 model derivatives.
The requested model dtype is used for timings; float32 CUDA reductions can vary
between calls, and finite differences amplify that variation. Differences between
timed outputs are retained as diagnostics, separate from the accuracy checks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time

import torch

from evaluation.output import git_revision
from methods.derivatives import DerivativeConfig, NeuralEnergy
from methods.aldp import ALDPPath
from methods.geometry import ZeroCOM
from methods.lookahead import LookAheadConfig
from methods.paths import Schedule
from methods.potentials import weight_potential
from systems.aldp import AlanineDipeptide
from systems.aldp_inputs import load_aldp_inputs
from systems.assets import file_sha256
from systems.torch_energy import BatchedTorchEnergy


def make_audit_path(model, target, *, gamma=8 / 3, sigma_min=0.002, sigma_max=80.0, batch_size=512):
    geometry = ZeroCOM(22, 3)
    parameter = next(model.parameters())
    generator = torch.Generator(device=parameter.device).manual_seed(117)
    learned = NeuralEnergy(model, geometry, DerivativeConfig("hutchinson", 4, "normal", batch_size), generator)
    schedule = Schedule(sigma_min, sigma_max, "delayed", 0.999, 3.0)
    return ALDPPath(
        model=learned, target=target, gamma=gamma, aligned=True,
        correction=schedule, reward_schedule=schedule, reward=None, geometry=geometry,
        potential="ebfkc", use_vcg=True, lookahead=LookAheadConfig(4 * sigma_min, 1e-4, 4),
    )


def audit_terms(path, x, tau, probes):
    evaluation = path.evaluate(x, tau, probes=probes)
    result = {name: getattr(evaluation, name) for name in
              ("gradient", "laplacian", "time_derivative", "fields", "divergences")}
    result["ebfkc_potential"] = weight_potential(evaluation, tau, path.gamma, "ebfkc")
    result["fkc_potential"] = weight_potential(evaluation, tau, path.gamma, "fkc")
    result["vcg_h"] = evaluation.divergences + (evaluation.fields * evaluation.score[:, None, :]).sum(2)
    return result


def difference(actual, expected):
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise FloatingPointError("non-finite backend comparison")
    delta = (actual.double() - expected.double()).abs()
    return {"max_absolute": float(delta.max()), "relative_rms": float(
        delta.square().mean().sqrt() / expected.double().square().mean().sqrt().clamp_min(1e-30))}


def measure(function, device, repeats):
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    synchronize()
    start = time.perf_counter()
    result = function()
    synchronize()
    first = time.perf_counter() - start
    for _ in range(2):
        result = function()
    synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        result = function()
    synchronize()
    return {"first_call_seconds": first, "warm_seconds_per_call": (time.perf_counter() - start) / repeats}, result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("data/aldp/aldp.json"))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--openmm-platform", choices=("auto", "Reference", "CPU", "CUDA"), default="auto")
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--path-particles", type=int, default=128)
    parser.add_argument("--learned-batch-size", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--path-repeats", type=int, default=3)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--skip-path", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/aldp_energy_benchmark.json"))
    return parser


def run(args):
    if min(args.batch_size, args.path_particles, args.learned_batch_size, args.repeats, args.path_repeats, args.chunk_size) < 1:
        raise ValueError("batch sizes and repeat counts must be positive")
    torch.set_num_threads(1)
    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    inputs = load_aldp_inputs(args.inputs, device=device, dtype=dtype)
    oracle = batched = None
    try:
        requested = max(args.batch_size, args.path_particles)
        if requested > len(inputs.target_reference["samples"]):
            raise ValueError("benchmark requests more frames than the target reference contains")
        indices = torch.linspace(0, len(inputs.target_reference["samples"]) - 1, requested).long()
        frames = inputs.target_reference["samples"][indices].double()
        platform_name = ("CUDA" if device.type == "cuda" else "Reference") if args.openmm_platform == "auto" else args.openmm_platform
        config = inputs.checkpoint["config"]
        def build(platform="Reference"):
            target = AlanineDipeptide(config["model"], temperature=inputs.target.temperature,
                                     physical_system=config.get("physical_system"), platform=platform,
                                     device_index=str(device.index or 0) if platform == "CUDA" else None)
            target.condition_on_reference_chirality(frames)
            return target
        oracle = build(platform_name)
        batched = BatchedTorchEnergy(build(), compile=args.compile, chunk_size=args.chunk_size)
        e0, g0 = inputs.target.energy_and_grad(frames[:8])
        e, g = batched.energy_and_grad(frames[:8])
        torch.testing.assert_close(e, e0, rtol=1e-8, atol=1e-5)
        torch.testing.assert_close(g, g0, rtol=1e-6, atol=1e-4)
        report = {
            "status": "running", "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                "cuda": torch.version.cuda, "device": str(device),
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
            "inputs_sha256": file_sha256(args.inputs), "assets": inputs.specification["assets"],
            "workload": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "accuracy_reference_platform": "Reference", "accuracy_float64_cpu": {
                "energy": difference(e, e0), "gradient": difference(g, g0)},
            "timing_note": "First calls may reuse disk compilation caches; warmed calls exclude first-call setup.",
            "physical_evaluation": {},
        }
        print(json.dumps({"event": "cpu_accuracy", **report["accuracy_float64_cpu"]}), flush=True)
        x = frames[:args.batch_size].to(device=device, dtype=dtype)
        for operation in ("energy_and_grad", "energy", "grad_energy"):
            results, timings = {}, {}
            for name, target in (("openmm", oracle), ("torch", batched)):
                timing, results[name] = measure(lambda: getattr(target, operation)(x), device, args.repeats)
                timing["microseconds_per_frame"] = timing["warm_seconds_per_call"] * 1e6 / len(x)
                timings[name] = timing
                print(json.dumps({"event": operation, "backend": name, **timing}), flush=True)
            pairs = zip(results["torch"], results["openmm"]) if operation == "energy_and_grad" else [(results["torch"], results["openmm"])]
            accuracy = []
            for actual, expected in pairs:
                accuracy.append(difference(actual, expected))
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-3)
            timings["output_difference"] = accuracy
            timings["warm_speedup"] = timings["openmm"]["warm_seconds_per_call"] / timings["torch"]["warm_seconds_per_call"]
            report["physical_evaluation"][operation] = timings
        if not args.skip_path:
            experiment = inputs.specification["experiment"]
            x = frames[:args.path_particles].to(device=device, dtype=dtype).flatten(1)
            geometry = ZeroCOM(22, 3)
            probes = geometry.project(torch.randn((4, *x.shape), device=device, dtype=dtype,
                                                  generator=torch.Generator(device=device).manual_seed(117)))
            tau = x.new_tensor(2 * experiment["sigma_min"])
            timings, results = {}, {}
            for name, target in (("openmm", oracle), ("torch", batched)):
                path = make_audit_path(inputs.model, target, gamma=inputs.gamma,
                                       sigma_min=experiment["sigma_min"], sigma_max=experiment["sigma_max"],
                                       batch_size=args.learned_batch_size)
                timings[name], results[name] = measure(lambda: audit_terms(path, x, tau, probes), device, args.path_repeats)
                print(json.dumps({"event": "eat_path_evaluation", "backend": name, **timings[name]}), flush=True)
            timed_difference = {}
            for key in results["torch"]:
                actual, expected = results["torch"][key], results["openmm"][key]
                timed_difference[key] = difference(actual, expected)
            report["eat_path_evaluation"] = {**timings, "timed_output_difference": timed_difference,
                "warm_speedup": timings["openmm"]["warm_seconds_per_call"] / timings["torch"]["warm_seconds_per_call"],
                "scope": "One EAT look-ahead path evaluation, including shared probes, potentials and VCG bases; no SMC transitions."}
        # Validate the selected execution mode on the selected device, including
        # compiled CUDA. Reference, rather than CUDA OpenMM, is the accuracy oracle.
        exact_frames = frames[:8].to(device=device)
        e, g = batched.energy_and_grad(exact_frames)
        e0, g0 = inputs.target.energy_and_grad(exact_frames)
        report["accuracy_float64_device"] = {"energy": difference(e, e0), "gradient": difference(g, g0)}
        torch.testing.assert_close(e, e0, rtol=1e-8, atol=1e-5)
        torch.testing.assert_close(g, g0, rtol=1e-6, atol=1e-4)
        if not args.skip_path:
            inputs.model.to(dtype=torch.float64)
            x = frames[:args.path_particles].to(device=device).flatten(1)
            probes = geometry.project(torch.randn((4, *x.shape), device=device, dtype=torch.float64,
                                                  generator=torch.Generator(device=device).manual_seed(117)))
            results = {}
            for name, target in (("reference", inputs.target), ("torch", batched)):
                path = make_audit_path(inputs.model, target, gamma=inputs.gamma,
                                       sigma_min=experiment["sigma_min"], sigma_max=experiment["sigma_max"],
                                       batch_size=args.learned_batch_size)
                results[name] = audit_terms(path, x, x.new_tensor(2 * experiment["sigma_min"]), probes)
            accuracy = {key: difference(actual, results["reference"][key]) for key, actual in results["torch"].items()}
            report["eat_accuracy_float64"] = {"reference_platform": "Reference", "differences": accuracy,
                                               "tolerance": {"rtol": 2e-6, "atol": 2e-3}}
            for key, actual in results["torch"].items():
                torch.testing.assert_close(actual, results["reference"][key], rtol=2e-6, atol=2e-3, msg=key)
            print(json.dumps({"event": "eat_accuracy_float64", "status": "passed"}), flush=True)
        report.update(status="complete", openmm_target=oracle.manifest, torch_target=batched.manifest)
        revision = git_revision()
        if revision:
            report["git_revision"] = revision
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"event": "complete", "output": str(args.output)}), flush=True)
        return report
    finally:
        for target in (inputs.target, oracle, batched):
            if target is not None:
                target.close()


if __name__ == "__main__":
    run(build_parser().parse_args())
