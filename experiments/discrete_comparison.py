"""Generate the two manuscript figures; --export DIR also saves PNGs, pairs and CSVs."""
import argparse
import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
METHODS = {"GD": ("#397143", "o"), "HB": ("#ad5028", "s"), "DIN": ("#00678c", "D")}
GAMMA, BETA = 2.0, 0.06
# step, window for objective/path, window for gradient panels, full run
CASES = {1: (1/24, 50, 200, 800), 2: (1/400, 250, 1000, 4000)}


def objective(x):
    if len(x) == 1:
        return x[0]**2 + 2*np.sin(x[0])**2
    s = x @ (x * [1., 100.])
    return s + s/(1+s)


def gradient(x):
    if len(x) == 1:
        return 2*x + 2*np.sin(2*x)
    scaled = x * [1., 100.]
    s = x @ scaled
    return 2 * (1 + (1+s)**-2) * scaled


def run(dim, step, updates, method, *, gamma=GAMMA, din_beta=BETA):
    delta = np.sqrt(step)
    u = gamma*delta
    mass, decay = -np.expm1(-u), np.exp(-u)
    left, right = mass/u-decay, 1-mass/u
    beta = din_beta if method == "DIN" else 0.
    x = np.full(dim, 3.)
    increment = np.zeros_like(x)
    accumulator = np.zeros_like(x)
    g = previous_g = gradient(x)
    mean = x
    positions = np.empty((updates+1, dim))
    averages = np.empty_like(positions)
    metrics = np.empty((updates+1, 4))
    for k in range(updates+1):
        positions[k], averages[k] = x, mean
        metrics[k] = objective(x), np.linalg.norm(x), np.linalg.norm(g), np.linalg.norm(gradient(mean))
        if k == updates:
            break
        if method == "GD":
            increment = -step*g
        else:
            increment = (1-u)*increment - step*g - beta*delta*(g-previous_g)
        old_x, x = x, x+increment
        previous_g, g = g, gradient(x)
        # Exact exponential integral of the piecewise-linear interpolant.
        accumulator = decay*accumulator + left*old_x + right*x
        mean = accumulator / -np.expm1(-u*(k+1))
    return positions, averages, metrics


def panel(ax, traces, dim, index, stop, label):
    plane = (index == 1 and dim == 2)
    titles = [r"$f(x_k)$", r"$|x_k|$" if dim == 1 else r"$(x_{k,1},\,x_{k,2})$",
              r"$\|\nabla f(x_k)\|$", r"$\min_{0\leq j\leq k}\|\nabla f(\bar{x}_j)\|$"]
    for i, (name,(color, marker)) in enumerate(METHODS.items()):
        pos, _, metrics = traces[name]
        if plane:
            xx, yy = pos[:stop+1].T
            # Early steps show the direction changes; later iterates bunch near the origin.
            marks = [3, 7, 13, 24, 45, 80, 150, stop]
        else:
            yy = metrics[:stop+1, index]
            if index == 3:
                yy = np.minimum.accumulate(yy)
            xx = np.arange(stop+1)
            marks = (3+2*i, max(5,stop//9))
        ax.plot(xx, yy, color=color, ls="-", lw=1.06 if plane else 1.15, label=name,
                marker=marker, markersize=2.9, markevery=marks, markeredgewidth=.75,
                markerfacecolor="white")
    ax.set_title("("+label+")  "+titles[index], pad=4)
    if plane:
        # The two labeled spatial axes span the full range of the iterates.
        ax.margins(.065)
        ax.set_xticks([0,1,2,3])
        ax.set_yticks([-2,-1,0,1,2,3])
        ax.annotate(r"$k=0$", (3.,3.), xytext=(-4,-1), textcoords="offset points",
                    ha="right",va="top",fontsize=7.5)
        ax.set_xlabel(r"$x_{k,1}$", labelpad=1)
        ax.set_ylabel(r"$x_{k,2}$", labelpad=0)
    else:
        ax.set_yscale("log", nonpositive="mask")
        if index == 1:
            ax.set_ylim(1e-8, 6)
            ticks = [1e-8,1e-4,1]
        else:
            ax.set_ylim(1e-13, 2e1 if dim == 1 else 1.2e3)
            ticks = [1e-12,1e-8,1e-4,1,1e3]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.set_xlim(0, stop)
        ax.set_xticks(np.linspace(0,stop,6 if index < 2 else 5))
        ax.set_xlabel(r"Iteration $k$", labelpad=1.5)
    ax.minorticks_off()
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(length=2.7,width=.6,pad=2)
    assert len(ax.lines)==len(METHODS) and all(l.get_linestyle()=="-" for l in ax.lines)


def figure(traces, dim, indices):
    both = len(indices)==4
    fig, axes = plt.subplots(2 if both else 1,2,squeeze=False,
                             figsize=(5.05,4.18 if both else 2.24))
    fig.subplots_adjust(left=.105, right=.956, bottom=.105 if both else .22,
                        top=.835 if both else .74, wspace=.32,hspace=.63)
    for ax,index in zip(axes.flat,indices):
        stop = CASES[dim][1 if index < 2 else 2]
        panel(ax,traces,dim,index,stop,"abcd"[index])
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",
               ncol=3,frameon=False,borderaxespad=.35 if both else 0,
               handlelength=2,columnspacing=2.)
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export",type=Path)
    out=parser.parse_args().export
    if out:
        out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix","font.size":9,
                         "axes.titlesize":9,"axes.linewidth":.65,"axes.grid":False,"pdf.fonttype":42})
    (PROJECT/"generated").mkdir(exist_ok=True)
    summary=[]
    for dim,(step,early,_,cap) in CASES.items():
        traces={name:run(dim, step, cap, name) for name in METHODS}
        fig=figure(traces,dim,(0,1,2,3))
        base=f"discrete_comparison_{dim}d"
        fig.savefig(PROJECT/"generated"/(base+".pdf"))
        if out:
            fig.savefig(out/(base+".pdf"))
            fig.savefig(out/(base+".png"),dpi=300)
            for pair,name in [((0,1),"objective_path"),((2,3),"gradients")]:
                small=figure(traces,dim,pair)
                small.savefig(out/f"{name}_{dim}d.pdf")
                small.savefig(out/f"{name}_{dim}d.png",dpi=300)
                plt.close(small)
            with gzip.open(out/f"traces_{dim}d.csv.gz","wt",newline="",encoding="utf-8") as f:
                w=csv.writer(f)
                w.writerow(["method","k",*[f"x{i+1}" for i in range(dim)],
                            *[f"average_x{i+1}" for i in range(dim)],"objective",
                            "distance_to_origin","current_gradient","average_gradient","best_average_gradient"])
                for name,(positions,averages,m) in traces.items():
                    best=np.minimum.accumulate(m[:,3])
                    for k in range(cap+1):
                        w.writerow([name,k,*positions[k],*averages[k],*m[k],best[k]])
        plt.close(fig)
        for name,(pos,_,m) in traces.items():
            hits=[np.flatnonzero(m[:,j]<=1e-10) for j in range(4)]
            row=[dim,name,*[int(h[0]) if h.size else None for h in hits],
                 float(np.min(pos[:early+1,-1]))]
            print(*row)
            summary.append(row)
    if out:
        with (out/"first_hits.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f)
            w.writerow(["dimension","method","first_objective","first_distance_to_origin",
                        "first_current_gradient","first_min_average_gradient","min_last_coordinate_in_path_panel"])
            w.writerows(summary)


if __name__=="__main__":
    main()
