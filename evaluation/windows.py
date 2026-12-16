"""Persistent umbrella windows shared by samplers, resume workers and offline MBAR."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from copy import deepcopy
from pathlib import Path

import torch

from configs.free_energy import validate_config
from methods.umbrella import window_centers
from methods.umbrella_sampling import window_seed
from systems.molecular import dihedral_angle


def _canonical_json(config):
    return json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(config):
    return hashlib.sha256(_canonical_json(config).encode()).hexdigest()


def _publish(path, write):
    """Publish only complete immutable files, even with concurrent GPU workers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with stream:
            write(stream)
        os.link(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def _analysis_row(row):
    # The analysis only needs torsions and weights, even for many seeds.
    return {k: row[k] for k in ("window_index", "center", "angles", "phi", "log_weights", "root_ess")}


class WindowStore:
    """Bind every window to the exact saved settings, before resolving any legacy paths."""

    def __init__(self, directory: Path, config: dict):
        self.directory = directory
        self._config = deepcopy(config)
        self._digest = fingerprint(self._config)

    @property
    def config(self) -> dict:
        # Callers may resolve asset paths without altering the saved configuration.
        return deepcopy(self._config)

    @classmethod
    def open(cls, directory: Path) -> WindowStore:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        expected = config.pop("config_sha256", None)
        store = cls(directory, config)
        if store._digest != expected:
            raise ValueError(f"modified or incomplete configuration in {directory}")
        validate_config(config)
        return store

    def prepare(self) -> None:
        path = self.directory / "config.json"
        document = {**self._config, "config_sha256": self._digest}
        data = json.dumps(document, indent=2, allow_nan=False) + "\n"
        try:
            _publish(path, lambda stream: stream.write(data.encode("utf-8")))
        except FileExistsError:
            # JSON numbers such as 1 and 1.0 compare equal in Python but hash differently.
            saved = json.loads(path.read_text(encoding="utf-8"))
            if _canonical_json(saved) != _canonical_json(document):
                raise ValueError(f"configuration mismatch in {self.directory}, use a separate run directory")

    def path(self, seed: int, index: int) -> Path:
        return self.directory / f"seed_{seed}" / "windows" / f"window_{index:02d}.pt"

    def read(self, seed: int, index: int) -> dict:
        row = torch.load(self.path(seed, index), map_location="cpu", weights_only=True)
        self._validate(row, seed, index)
        return _analysis_row(row)

    def save(self, seed: int, index: int, row: dict) -> dict:
        """If another worker finishes first, use its validated window."""
        path = self.path(seed, index)
        # A pre-existing identity must match even if its grid and method look identical.
        row = {"config_sha256": self._digest, **row}
        self._validate(row, seed, index)
        try:
            _publish(path, lambda stream: torch.save(row, stream))
        except FileExistsError:
            return self.read(seed, index)
        print(f"Saved {path} ({row['seconds']:.1f}s, ESS={row['ess']:.2f}, "
              f"root ESS={row['root_ess']:.2f})", flush=True)
        return _analysis_row(row)

    def available(self, window_index=None):
        """Load the compact MBAR inputs and list exactly the jobs still missing."""
        indices = range(self._config["windows"]) if window_index is None else [window_index]
        windows = {seed: [] for seed in self._config["seeds"]}
        pending = []
        for seed in windows:
            for index in indices:
                if self.path(seed, index).exists():
                    windows[seed].append(self.read(seed, index))
                else:
                    pending.append((seed, index))
        return windows, pending

    def complete(self):
        windows, missing = self.available()
        if missing:
            seed, index = missing[0]
            raise ValueError(
                f"{self.directory} has {len(missing)} missing windows, beginning with seed {seed}, window {index}. "
                "Use --resume to complete sampling before MBAR."
            )
        return windows

    def _validate(self, row, seed, index):
        config = self._config
        expected = {
            "config_sha256": self._digest, "seed": seed, "window_index": index,
            "system": config["system"], "method": config["method"], "temperature": config["temperature"],
            "window_seed": window_seed(config["system"], seed, index),
            "center": float(window_centers(config["windows"])[index]), "spring": config["spring"],
        }
        if not isinstance(row, dict) or any(row.get(k) != v for k, v in expected.items()):
            raise ValueError(f"window {index} does not match the saved configuration and seed {seed}")
        required = ("samples_nm", "log_weights", "root_ids", "angles", "phi", "psi")
        if any(not isinstance(row.get(key), torch.Tensor) for key in required) or "root_ess" not in row:
            raise ValueError(f"incomplete terminal data in window {index}")
        n = config["particles"]
        samples, weights, roots = row["samples_nm"], row["log_weights"], row["root_ids"]
        if (samples.shape != (n, config["atoms"], 3) or not torch.isfinite(samples).all()
                or any(t.shape != (n,) for t in (weights, roots, row["angles"]))
                or not torch.isfinite(weights).all() or roots.dtype != torch.long
                or roots.min() < 0 or roots.max() >= n):
            raise ValueError(f"invalid terminal samples or weights in window {index}")
        angles = dihedral_angle(samples.double(), tuple(config["cv_atoms"]))
        masses = torch.zeros(n, dtype=torch.float64).scatter_add_(0, roots, weights.double().softmax(0))
        residues = 1 if config["system"] == "aldp" else 3
        if (row["phi"].shape != (n, residues) or row["psi"].shape != (n, residues)
                or not torch.isfinite(row["phi"]).all() or not torch.isfinite(row["psi"]).all()
                or not torch.equal(row["phi"][:, -1], row["angles"])
                or not torch.allclose(angles, row["angles"].double(), rtol=0, atol=1e-8)
                or not math.isclose(row["root_ess"], float(1 / masses.square().sum()), rel_tol=1e-5)):
            raise ValueError(f"inconsistent CV or root weights in window {index}")
