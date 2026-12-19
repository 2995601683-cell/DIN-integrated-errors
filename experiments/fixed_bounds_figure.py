"""Plot measured weighted residuals and evaluated bounds for the fixed objective."""
import argparse
import json
from pathlib import Path

from continuous_figures import BLUE, GREEN, ORANGE, ROOT, SOURCE, STYLE, axes_for_horizons
import matplotlib.pyplot as plt
import numpy as np


CONDITIONS = (("L1", 1, 0, "0", GREEN, "o"),
              ("L2", 2, 0, "0", ORANGE, "s"),
              ("rho_critical", 2, 1/14, "1/14", BLUE, "D"))
HORIZONS = 2.0 ** np.arange(6, 13)


def fixed_bounds_figure(data):
    fig, axes = plt.subplots(1, 2, figsize=(5.05, 2.78))
    fig.subplots_adjust(left=.133, right=.97, bottom=.18, top=.70, wspace=.55)
    for ax, model, title in zip(axes, ("force", "report"), ("(a)  External force", "(b)  Gradient reports")):
        axes_for_horizons(ax, "Weighted residual or bound", (2.8e-4, 13),
                          (1e-3, 1e-2, 1e-1, 1, 10), xlim=(52, 5040), xticks=(1e2, 1e3))
        ax.set_title(title, pad=4)
        for i, (condition, p, rho, rho_label, color, marker) in enumerate(CONDITIONS):
            rows = sorted((r for r in data["rows"] if r["model"] == model and
                           r["condition"] == condition and r["tight"]), key=lambda r: r["T"])
            if not np.array_equal([r["T"] for r in rows], HORIZONS):
                raise ValueError(f"Incomplete horizon series for {model}, {condition}")
            if not all(r["p"] == p and r["rho"] == rho and r["solver_success"] for r in rows):
                raise ValueError(f"Unexpected parameters or solver failure for {model}, {condition}")
            residual = np.array([r["A"] for r in rows])
            bound = np.array([r["upper"] for r in rows])
            if not (np.isfinite([residual, bound]).all() and (residual > 0).all() and (bound > 0).all()):
                raise ValueError("The log-scale figure requires finite positive observations and bounds")
            label = rf"$p={p},\ \rho={rho_label}$"
            ax.plot(HORIZONS, residual, color=color, lw=1.15, marker=marker, ms=3.3,
                    mfc="white", mew=.75, label=label + ": residual")
            # Stagger bound markers across the measured horizons to distinguish near-overlaps.
            ax.plot(HORIZONS, bound, color=color, lw=.85, ls=(0, (4, 2.5)),
                    marker=marker, ms=3.3, mfc="white", mew=.75, markevery=(i, 3),
                    label=label + ": bound")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, handlelength=2.0,
               handletextpad=.45, columnspacing=1.25, frameon=False,
               labelspacing=.34, borderaxespad=.3, fontsize=8)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=SOURCE.with_name("fixed_results.json"))
    parser.add_argument("--output", type=Path, default=ROOT/"generated")
    parser.add_argument("--png-dir", type=Path)
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig = fixed_bounds_figure(data)
        name = "complexity_explicit_bounds_expanded"
        fig.savefig(args.output/(name+".pdf"), metadata={"CreationDate": None, "ModDate": None})
        if args.png_dir:
            args.png_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.png_dir/(name+".png"), dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
