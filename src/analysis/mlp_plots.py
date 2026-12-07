"""Report figures for the MLP stage: AUC vs output shift, AUC vs length, ROC curves, confusion matrices."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.analysis.plots import FIG_WIDTH, GRID, MONOBIT_COLOR, TEXT_MUTED, _polish_ticks, pl
from src.analysis.separability import output_shift

TARGET_AUC = 0.93
FEATURES_COLOR = "#2a78d6"
BITS_COLOR = "#1a9e6b"
INPUT_LABELS = {"features": "MLP (cechy)", "bits": "MLP (surowe bity)", "monobit": "test monobitowy"}
INPUT_COLORS = {"features": FEATURES_COLOR, "bits": BITS_COLOR, "monobit": MONOBIT_COLOR}
LENGTH_LABEL = "długość ciągu [bity]"
LENGTH_COLORS = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#184f95", "#0d366b"]


def load_results(*result_dirs: str) -> pd.DataFrame:
    """Concatenate mlp_results.csv files; later directories win for duplicate (input, generator, n_bits)."""
    frames = [pd.read_csv(Path(d) / "mlp_results.csv") for d in result_dirs]
    table = pd.concat(frames, ignore_index=True).drop_duplicates(["input", "generator", "n_bits"], keep="last")
    table["shift"] = [None if g == "control" else output_shift(g) for g in table["generator"]]
    return table


def auc_vs_shift(table: pd.DataFrame, output: Path) -> Path:
    data = table[(table["input"] == "features") & (table["generator"] != "control")]
    control = table[(table["input"] == "features") & (table["generator"] == "control")]["auc"].mean()
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 2.8))
    lengths = sorted(data["n_bits"].unique())
    for color, n_bits in zip(LENGTH_COLORS, lengths):
        part = data[data["n_bits"] == n_bits].sort_values("shift")
        # Shifts 1-7 were not measured: draw shift 0 as an isolated point instead of a misleading line to 8.
        measured = part[part["shift"] >= 8]
        ax.plot(measured["shift"], measured["auc"], marker="o", ms=3, lw=1.3, color=color, label=f"{n_bits} b")
        ax.plot(part[part["shift"] == 0]["shift"], part[part["shift"] == 0]["auc"], marker="o", ms=3, ls="",
                color=color)
    ax.axhline(TARGET_AUC, color="#c0392b", ls="--", lw=0.9)
    ax.text(data["shift"].min(), TARGET_AUC + 0.008, f"cel: {pl(TARGET_AUC, 2)}", color="#c0392b", fontsize=7)
    ax.axhline(control, color=TEXT_MUTED, ls=":", lw=0.9)
    ax.text(data["shift"].min() + 0.2, control + 0.012, "kontrola (csprng vs csprng)", color=TEXT_MUTED, fontsize=7)
    ax.set_xlabel("przesunięcie wyjścia LCG [bity stanu]")
    ax.set_ylabel("ROC-AUC (zbiór testowy)")
    ax.set_xticks(sorted(data["shift"].unique()))
    _polish_ticks(ax.yaxis, 1)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(title="długość ciągu", ncol=3, frameon=False, loc="center left", bbox_to_anchor=(0.05, 0.4))
    path = output / "mlp_auc_vs_shift.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def auc_vs_length(table: pd.DataFrame, output: Path, shifts: list[int]) -> Path:
    fig, axes = plt.subplots(1, len(shifts), figsize=(FIG_WIDTH, 2.4), sharey=True)
    for ax, shift in zip(np.atleast_1d(axes), shifts):
        part = table[table["shift"] == shift]
        for kind in INPUT_LABELS:
            rows = part[part["input"] == kind].sort_values("n_bits")
            if len(rows):
                ax.plot(rows["n_bits"], rows["auc"], marker="o", ms=3, lw=1.3, color=INPUT_COLORS[kind],
                        label=INPUT_LABELS[kind])
        ax.axhline(TARGET_AUC, color="#c0392b", ls="--", lw=0.9)
        ax.set_xscale("log", base=2)
        ax.set_xticks([64, 256, 1024, 4096])
        ax.set_xticklabels(["64", "256", "1024", "4096"])
        ax.set_title(f"przesunięcie {shift}")
        ax.set_xlabel(LENGTH_LABEL)
        ax.grid(axis="y", color=GRID, lw=0.6)
    np.atleast_1d(axes)[0].set_ylabel("ROC-AUC")
    _polish_ticks(np.atleast_1d(axes)[0].yaxis, 1)
    np.atleast_1d(axes)[0].legend(frameon=False, loc="center right")
    path = output / "mlp_auc_vs_length.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def roc_curves(predictions: Path, output: Path, configs: list[tuple[str, int]]) -> Path:
    """One panel per (generator, n_bits); MLP and monobit curves from the saved test-set scores."""
    fig, axes = plt.subplots(1, len(configs), figsize=(FIG_WIDTH, 2.6), sharey=True)
    for ax, (generator, n_bits) in zip(np.atleast_1d(axes), configs):
        for kind in INPUT_LABELS:
            file = predictions / f"{kind}_{generator}_n{n_bits}.npz"
            if not file.exists():
                continue
            with np.load(file) as data:
                fpr, tpr, _ = roc_curve(data["y_test"], data["scores"])
            ax.plot(fpr, tpr, lw=1.3, color=INPUT_COLORS[kind], label=INPUT_LABELS[kind])
        ax.plot([0, 1], [0, 1], color=TEXT_MUTED, ls=":", lw=0.8)
        ax.set_title(f"przesunięcie {output_shift(generator)}, {n_bits} b")
        ax.set_xlabel("odsetek fałszywych alarmów")
        ax.set_aspect("equal")
        _polish_ticks(ax.xaxis, 1)
        _polish_ticks(ax.yaxis, 1)
    np.atleast_1d(axes)[0].set_ylabel("odsetek wykrytych LCG")
    np.atleast_1d(axes)[0].legend(frameon=False, loc="lower right")
    path = output / "mlp_roc.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def confusion_matrices(table: pd.DataFrame, output: Path, configs: list[tuple[str, int]]) -> Path:
    fig, axes = plt.subplots(1, len(configs), figsize=(FIG_WIDTH, 2.4))
    for ax, (generator, n_bits) in zip(np.atleast_1d(axes), configs):
        row = table[(table["input"] == "features") & (table["generator"] == generator)
                    & (table["n_bits"] == n_bits)].iloc[0]
        matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=float)
        share = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(matrix[i, j])}\n({pl(100 * share[i, j], 1)}%)", ha="center", va="center",
                        color="white" if share[i, j] > 0.5 else "black", fontsize=7)
        ax.set_xticks([0, 1], ["csprng", "LCG"])
        ax.set_yticks([0, 1], ["csprng", "LCG"])
        ax.set_xlabel("przewidywana klasa")
        ax.set_title(f"przesunięcie {output_shift(generator)}, {n_bits} b")
        for side in ax.spines.values():
            side.set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("klasa rzeczywista")
    path = output / "mlp_confusion.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_mlp(result_dirs: list[str], output: str, shifts: list[int], roc_lengths: list[int]) -> None:
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    table = load_results(*result_dirs)
    predictions = Path(result_dirs[0]) / "predictions"
    name = lambda s: "lcg" if s == 16 else f"lcg_shift{s}"
    configs = [(name(s), n) for s in shifts for n in roc_lengths]
    paths = [auc_vs_shift(table, output_dir), auc_vs_length(table, output_dir, shifts),
             roc_curves(predictions, output_dir, configs), confusion_matrices(table, output_dir, configs)]
    for path in paths:
        print(f"figure -> {path}")
