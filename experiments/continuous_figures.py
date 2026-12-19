"""Draw the budget and regularity figures from the archived difficult-family records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parent / "additions/complexity_20261030/results/hard_results.json"
HORIZONS = 2.0 ** np.arange(8, 21)
BLUE, ORANGE, GREEN = "#00678c", "#ad5028", "#397143"
BUDGETS = ((0, "0"), (1/28, "1/28"), (1/14, "1/14"), (1/7, "1/7"))
REGULARITIES = ((0, "0", 2, "2", GREEN, "o"),
                (0.5, "1/2", 11/6, "11/6", ORANGE, "s"),
                (1, "1", 7/4, "7/4", BLUE, "D"))
STYLE = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
         "axes.titlesize": 9, "axes.linewidth": .65, "axes.grid": False,
         "pdf.fonttype": 42, "savefig.facecolor": "white"}


def axes_for_horizons(ax, label, bounds, yticks, *, xlim=(215, 1.25e6), xticks=(1e3, 1e4, 1e5, 1e6)):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*bounds)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.minorticks_off()
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.7, width=.6, pad=2)
    ax.set_xlabel(r"Horizon $T$", labelpad=1.5)
    ax.set_ylabel(label, labelpad=1.5)


def horizon_values(rows):
    rows = sorted(rows, key=lambda r: r["T"])
    if not np.array_equal([r["T"] for r in rows], HORIZONS):
        raise ValueError("Expected one sampled minimum at each of the thirteen horizons")
    values = np.array([r["m_grid"] for r in rows])
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("The logarithmic ordinate requires finite positive residuals")
    return values


def budget_series(rows, rho, schedule, normalized=True):
    cases = [r for r in rows if r["rho"] == rho and r["schedule"] == schedule and r["nu"] == 1]
    loop = horizon_values(r for r in cases if r["kind"] == "loop")
    platform = horizon_values(r for r in cases if r["kind"] == "platform")
    residual = np.maximum(loop, platform)
    return residual / residual[0] if normalized else residual


def budget_figure(data):
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.5))
    fig.subplots_adjust(left=.108, right=.985, bottom=.135, top=.80, wspace=.24, hspace=.18)
    guide = (HORIZONS / HORIZONS[0]) ** (-4/7)
    groups = [[budget_series(data["rows"], r, code, normalized=False)
               for code in ("baseline", "optimal")] for r, _ in BUDGETS]
    ymin, ymax = np.min(groups), np.max(groups)
    for i, ((rho,label), pair) in enumerate(zip(BUDGETS,groups)):
        for row in range(2):
            ax = axes[row,i]
            bounds, ticks = ((.0063,1.35), [.01,.1,1]) if row==0 else (
                (ymin/1.35,ymax*1.35),10.0**np.arange(np.ceil(np.log10(ymin/1.35)),np.floor(np.log10(ymax*1.35))+1))
            ylabel = (r"Residual / $C_{\mathrm{init}}$" if row==0 else "Raw residual") if i==0 else ""
            axes_for_horizons(ax,ylabel,bounds,ticks,xticks=(1e3,1e4,1e5,1e6))
            ax.tick_params(labelsize=7.3,labelleft=(i==0),labelbottom=(row==1))
            if row==0:
                ax.set_xlabel("")
                ax.set_title(rf"({'abcd'[i]})  $\rho={label}$",pad=3)
            for residual,color,marker,ms in zip(pair,(ORANGE,BLUE),("s","D"),(4.1,2.65)):
                y=residual/residual[0] if row==0 else residual
                ax.plot(HORIZONS,y,color=color,lw=1.15)
                ax.plot(HORIZONS,y,ls="none",color=color,marker=marker,ms=ms,mfc="white",mew=.7,zorder=4)
            if row==0:
                ref, = ax.plot(HORIZONS,guide,color="#444444",lw=.85,ls=(0,(4,3)),label=r"$(T/256)^{-4/7}$")
    ad_line = Line2D([], [], color=BLUE, lw=1.15, marker="D", ms=2.9, mew=.75,
                     mfc="white", label="Adapted friction")
    base_line = Line2D([], [], color=ORANGE, lw=1.15, marker="s", ms=4.8, mew=.75,
                       mfc="white", label="Baseline friction")
    fig.legend(handles=[ad_line, base_line, ref], loc="upper center", ncol=3,
               frameon=False, handlelength=2, columnspacing=1.3, borderaxespad=.28)
    return fig


def regularity_figure(data):
    fig, ax = plt.subplots(figsize=(5.05, 2.95))
    fig.subplots_adjust(left=.14, right=.97, bottom=.17, top=.788)
    axes_for_horizons(ax, r"Residual / $C_0$", (2.8e-4, .093), [.001, .01])
    scale = data["constants"]["C0"]
    handles, labels = [], []
    checks, guides = [], []
    for nu, nu_label, q, q_label, color, marker in REGULARITIES:
        rows = [r for r in data["rows"] if r["kind"] == "unforced" and r["nu"] == nu]
        y = horizon_values(rows) / scale
        guide = 1.20 * y[-1] * (HORIZONS / HORIZONS[-1]) ** (-1/q)
        guide_line, = ax.plot(HORIZONS, guide, color=color, ls=(0, (4, 2.5)), lw=.85, zorder=1)
        traj, = ax.plot(HORIZONS, y, color=color, lw=1.15, marker=marker,
                        ms=3.5, mfc="white", mew=.75, zorder=2)
        audit = [r for r in data["audits"] if r["kind"] == "unforced"
                 and r["nu"] == nu and r["tight"]]
        if not audit or not all(r["solver_success"] for r in audit):
            raise ValueError("Missing independent ODE check")
        cross, = ax.plot([r["T"] for r in audit], [r["m_force"]/scale for r in audit],
                         ls="none", marker="x", ms=6.2, mew=1.1, color=color, zorder=3)
        handles.append(traj)
        labels.append(rf"$\nu={nu_label},\ q={q_label}$")
        checks.append(cross)
        guides.append(guide_line)
    from matplotlib.legend_handler import HandlerTuple
    fig.legend(handles,labels,loc="upper center",ncol=3,handlelength=2,
               handletextpad=.52,columnspacing=1.85,frameon=False,
               borderaxespad=.14,fontsize=8.9)
    fig.legend([tuple(checks),tuple(guides)],["Direct ODE check",r"Guide $CT^{-1/q}$"],
               handler_map={tuple:HandlerTuple(ndivide=None, pad=.20)},loc="upper center",
               bbox_to_anchor=(.5,.912),frameon=False,ncol=2,handlelength=4.6,
               handletextpad=.58,columnspacing=1.85,borderaxespad=.1,fontsize=8.4)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=ROOT/"generated")
    parser.add_argument("--png-dir", type=Path)
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    if args.png_dir:
        args.png_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, make in (("complexity_friction_tail", budget_figure),
                           ("complexity_holder_regularity", regularity_figure)):
            fig = make(data)
            fig.savefig(args.output/(name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
            if args.png_dir:
                fig.savefig(args.png_dir/(name + ".png"), dpi=300)
            plt.close(fig)


if __name__ == "__main__":
    main()
