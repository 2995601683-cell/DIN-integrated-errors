"""Plot the locally refined part of the common validation grid (Figure S3)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
import pandas as pd

ROOT = Path(__file__).resolve().parent

def draw(language, scores, selected):
    zh = language == "zh"
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ("FandolSong", "SimSun", "Noto Serif CJK SC")
                 if name in fonts), "sans-serif") if zh else "STIXGeneral"
    styles = [("F", "#ad5028", "s", "-", "外力" if zh else "External force"),
              ("R", "#00678c", "D", (0, (4, 2)), "梯度报告误差" if zh else "Gradient-report error")]
    with plt.rc_context({"font.family":font, "font.size":8.4, "mathtext.fontset":"stix",
                         "pdf.fonttype":42, "axes.linewidth":0.7, "path.simplify":False}):
        fig, axes = plt.subplots(2, 1, figsize=(3.48, 3.36), sharex=True, sharey=True)
        fig.subplots_adjust(left=.22, right=.96, bottom=.15, top=.865, hspace=.35)
        for ax, method, panel in zip(axes, ("HB", "DIN"), ("(a)", "(b)")):
            for channel, color, marker, linestyle, label in styles:
                data = scores[(scores.method==method) & (scores.channel==channel) &
                              scores.gamma.between(.25, .375)].sort_values("gamma")
                ax.plot(data.gamma, data.minimum, color=color, ls=linestyle, lw=.95)
                pick = selected.loc[(channel,method)]
                ax.plot(pick.gamma, pick.minimum, color=color, marker=marker,
                        ms=4.8, mfc="none", lw=0, mew=.85, zorder=4)
            ax.set_yscale("log")
            ax.set_ylim(4.5e-10,3e-7)
            ax.yaxis.set_major_locator(FixedLocator([1e-9,1e-8,1e-7]))
            ax.set_yticklabels([r"$10^{-9}$", r"$10^{-8}$", r"$10^{-7}$"])
            ax.grid(axis="y",color="#e1e1e1",lw=.45)
            ax.spines[["right","top"]].set_visible(False)
            ax.set_title(panel+" "+method,loc="left",fontsize=8.4,pad=1)
            ax.tick_params(length=2.8)
        axes[1].set(xlim=(.248,.377),xticks=[.25,.28,.31,.34,.37],
                    xlabel=r"常摩擦 $\gamma$" if zh else r"Constant friction $\gamma$")
        fig.text(.025,.51,r"验证集 $m_T$ 中位数" if zh else r"Median validation $m_T$",
                 rotation=90,va="center")
        handles = [Line2D([], [], color=color, ls=line, lw=.95, marker=marker,
                          ms=4.5, mfc="none", mew=.85, label=label)
                   for _, color, marker, line, label in styles]
        fig.legend(handles=handles, loc="upper center", frameon=False,
                   ncol=2, columnspacing=.9, handletextpad=.4)
        target = ROOT/"figures"/language
        target.mkdir(parents=True,exist_ok=True)
        for ext in ("pdf","png"):
            fig.savefig(target/("FigS3_Coupled20."+ext),dpi=360,facecolor="white")
        plt.close(fig)

if __name__ == "__main__":
    data = pd.read_csv(ROOT/"friction_check/budget93_validation.csv")
    scores = data.groupby(["channel","method","gamma"],as_index=False).minimum.median()
    selected = pd.read_csv(ROOT/"friction_check/budget93_choices.csv").set_index(["channel","method"])
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--language",choices=["en","zh","both"],default="en")
    requested=ap.parse_args().language
    for language in (["en","zh"] if requested=="both" else [requested]):
        draw(language,scores,selected)
