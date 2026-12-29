"""Render the fixed-batch stamp-size comparison."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, NullLocator

STYLES = {
    "fft_2d": ("2D FFT", "#224b8f", "s", "--"),
    "fft_xy": ("Two-axis FFT", "#224b8f", "o", "-"),
    "midpoint_2d": ("2D midpoint", "#a33b79", "s", "--"),
    "midpoint_xy": ("Two-axis midpoint", "#a33b79", "o", "-"),
    "taylor": ("2D Taylor", "#a35c11", "s", "--"),
    "taylor_separable": ("Two-axis Taylor", "#a35c11", "o", "-"),
    "erf": ("erf", "#087b60", "o", "-"),
    "galsim_fft": ("GalSim FFT", "#555960", "D", "-"),
    "galsim_real": ("GalSim real-space", "#555960", "D", "--"),
    "jax": ("JAX-GalSim FFT", "#555960", "D", "-."),
}
SIDES = (16, 32, 64, 128)
ORDER = ("fft_2d", "midpoint_2d", "taylor", "galsim_fft", "galsim_real",
         "fft_xy", "midpoint_xy", "taylor_separable", "erf", "jax")


def plot(csv_path, output):
    with csv_path.open(newline="") as handle:
        data = {(r["backend"],r["method"],int(r["side"])):r
                for r in csv.DictReader(handle) if r["status"]=="ok"}
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.linewidth": .75, "pdf.fonttype": 42,
        "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.55, 3.5))
    fig.subplots_adjust(left=.12, right=.975, bottom=.28, top=.89, wspace=.36)
    for ax, (device,title) in zip(axes,(("cpu","(a) Xeon CPU"),("cuda","(b) A100 CUDA"))):
        for method, (_,color,marker,line) in STYLES.items():
            rows = [data.get((device,method,n)) for n in SIDES]
            batch_slots = [float(r["median_us_per_star"]) if r else float("nan") for r in rows]
            ranges = [[float(r[f"{q}_us_per_star"]) if r else float("nan") for r in rows]
                      for q in ("p10","p90")]
            if not any(rows):
                continue
            hollow = method == "erf"
            ax.plot(SIDES, batch_slots, color=color, linestyle=line, marker=marker,
                    markerfacecolor="none" if hollow else color, ms=7 if hollow else 4.3,
                    lw=1.3)
            ax.fill_between(SIDES,*ranges,color=color,alpha=.16,linewidth=0)
        ax.set_xscale("log",base=2)
        ax.set_yscale("log")
        ax.set_xlim(14.5, 141)
        ax.set_xticks(SIDES,[str(n) for n in SIDES])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(LogLocator(base=10,numticks=6))
        ax.set_axisbelow(True)
        ax.grid(which="major",color="0.88")
        ax.set_title(title,loc="left",pad=7,fontweight="bold")
        ax.set_xlabel("Stamp side (pixels)")
        ax.set_ylabel(r"Wall time ($\mu$s/star)")
    plotted={method for _,method,_ in data}
    styles=[STYLES[m] for m in ORDER if m in plotted]
    handles=[Line2D([],[],label=label,color=color,marker=marker,linestyle=line,ms=5.0 if label=="erf" else 4.2,lw=1.3,
                    markerfacecolor="none" if label=="erf" else color)
             for label,color,marker,line in styles]
    fig.legend(handles=handles,loc="lower center",ncols=min(5,len(handles)),bbox_to_anchor=(.5,.04),
               frameon=False,fontsize=8.3,columnspacing=1.05,handletextpad=.45,handlelength=1.8)
    fig.savefig(output)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    plot(args.csv,args.output)
