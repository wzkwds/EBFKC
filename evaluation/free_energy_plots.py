"""Free-energy profiles, seed uncertainty and umbrella sampling diagnostics."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {"ebfkc-eat": "#08776B", "ebfkc-mit": "#6762AD", "fkc-eat": "#C66518", "fkc-mit": "#BB4269"}
NAMES = {"aldp": "Ala-2", "ala4": "Ala-4"}


def _method_label(method):
    potential, path = method.upper().split("-")
    return f"{potential} on {path}"


def _axes(title, ylabel):
    fig, ax = plt.subplots(figsize=(7.3, 4.4), constrained_layout=True)
    ax.set_title(title, loc="left", fontweight="bold", pad=12)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE5E8", lw=0.7)
    return fig, ax


def _angles(ax, system):
    labels = [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
    ax.set_xticks(np.linspace(-np.pi, np.pi, 5), labels)
    ax.set(xlim=(-np.pi, np.pi), xlabel=(r"$\phi$ (rad)" if system == "aldp" else r"$\phi_3$ (rad)"))


def _save(fig, directory, stem, *, pdf=False):
    fig.savefig(directory / f"{stem}.png", dpi=180)
    if pdf:
        fig.savefig(directory / f"{stem}.pdf")
    plt.close(fig)


def _reference(ax, system, reference):
    if reference is None:
        return
    target = np.asarray(reference["free_energy_kj_mol"])
    label = "Umbrella MD" if system == "aldp" else "OPES reference"
    ax.plot(reference["grid"], target - np.nanmin(target), color="#202832", lw=2.1, label=label)


def _estimate(ax, summary, *, subtract=0, overlay=False):
    grid, method = summary["grid"], summary["method"]
    mean = np.asarray(summary["mean_free_energy_kj_mol"], dtype=float) - subtract
    std = np.asarray(summary["std_free_energy_kj_mol"], dtype=float)
    color = COLORS[method]
    if np.isfinite(std).any():
        ax.fill_between(grid, mean - std, mean + std, color=color, alpha=0.13 if overlay else 0.18,
                        lw=0, label=None if overlay else "±1 seed SD")
    ax.plot(grid, mean, color=color, ls="--" if method.endswith("mit") else "-",
            lw=2.1 if method.startswith("ebfkc") else 1.6, label=_method_label(method))


def plot_comparison(output_dir: Path, summaries: list[dict], reference: dict | None = None):
    """Overlay independent method means on their shared angular grid."""
    output_dir.mkdir(parents=True, exist_ok=True)
    system = summaries[0]["system"]
    if any(row["system"] != system or row["grid"] != summaries[0]["grid"] for row in summaries):
        raise ValueError("method comparisons require the same system and angular grid")
    has_band = any(np.isfinite(np.asarray(s["std_free_energy_kj_mol"], dtype=float)).any() for s in summaries)
    for stem, title, ylabel in (
        ("free_energy_comparison", "free energy by method", "Free energy (kJ/mol)"),
        ("free_energy_error_comparison", "deviation from reference", "Free-energy error (kJ/mol)"),
    ):
        if reference is None and stem == "free_energy_error_comparison":
            for extension in ("png", "pdf"):
                (output_dir / f"{stem}.{extension}").unlink(missing_ok=True)
            continue
        fig, ax = _axes(f"{NAMES[system]} {title}", ylabel)
        _angles(ax, system)
        if stem == "free_energy_comparison":
            _reference(ax, system, reference)
            subtract = 0
        else:
            ax.axhline(0, color="#202832", lw=1)
            target = np.asarray(reference["free_energy_kj_mol"])
            subtract = target - np.nanmin(target)
        for summary in summaries:
            _estimate(ax, summary, subtract=subtract, overlay=True)
        ax.legend(ncol=3 if stem == "free_energy_comparison" else 2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.18), frameon=False, fontsize=9,
                  title="Shading shows ±1 seed SD" if has_band else None, title_fontsize=9)
        _save(fig, output_dir, stem, pdf=True)


def plot_run(directory: Path, summary: dict, reference: dict | None, records: list[dict]):
    directory.mkdir(parents=True, exist_ok=True)
    system, method = summary["system"], summary["method"]
    name = NAMES[system]
    seeds = len(records)
    label = f"{seeds} seed" + ("s" if seeds != 1 else "")
    fig, ax = _axes(f"{name} free energy  ·  {label}", "Free energy (kJ/mol)")
    _angles(ax, system)
    _reference(ax, system, reference)
    _estimate(ax, summary)
    ax.legend(frameon=False, ncol=2, fontsize=9)
    _save(fig, directory, "free_energy", pdf=True)

    if reference is not None:
        target = np.asarray(reference["free_energy_kj_mol"])
        fig, ax = _axes(f"{name} deviation from reference  ·  {label}", "Free-energy error (kJ/mol)")
        _angles(ax, system)
        ax.axhline(0, color="#202832", lw=1)
        _estimate(ax, summary, subtract=target - np.nanmin(target))
        ax.legend(frameon=False, ncol=2, fontsize=9)
        _save(fig, directory, "free_energy_error")
    else:
        (directory / "free_energy_error.png").unlink(missing_ok=True)

    n = len(records[0]["centers"])
    ticks = np.arange(0, n, max(1, (n + 11) // 12))
    caption = f"{name}  ·  {_method_label(method)}  ·  {label}"
    fig, ax = _axes(f"Window distributions\n{caption}", "Window index")
    _angles(ax, system)
    ax.set_yticks(ticks)
    ax.grid(False)
    histograms = np.mean([r["window_histograms"] for r in records], axis=0)
    mesh = ax.imshow(histograms, aspect="auto", origin="lower", interpolation="nearest",
                     extent=(-np.pi, np.pi, -0.5, n - 0.5), cmap="viridis", vmin=0)
    fig.colorbar(mesh, ax=ax, label="Biased probability per bin")
    _save(fig, directory, "window_distributions")

    fig, ax = _axes(f"MBAR overlap\n{caption}", "Source window")
    ax.set_xlabel("Destination window")
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.grid(False)
    overlap = np.mean([r["overlap"] for r in records], axis=0)
    mesh = ax.imshow(overlap, origin="lower", interpolation="nearest", cmap="magma", vmin=0)
    fig.colorbar(mesh, ax=ax, label="Mean overlap")
    _save(fig, directory, "overlap_matrix")

    fig, ax = _axes(f"Effective sample size\n{caption}", "Effective sample size")
    ax.set_xlabel("Window index")
    ax.set_xticks(ticks)
    for key, color, legend in (("window_ess", COLORS[method], "Particle ESS"),
                                ("root_ess", "#34455F", "Root ESS")):
        values = np.stack([r[key] for r in records])
        mean = values.mean(axis=0)
        if seeds > 1:
            ax.fill_between(np.arange(n), values.min(axis=0), values.max(axis=0), color=color, alpha=0.14)
        ax.plot(np.arange(n), mean, marker="o", ms=3.6, color=color, label=legend)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, ncol=2, title="Bands show seed ranges" if seeds > 1 else None)
    _save(fig, directory, "window_ess")
