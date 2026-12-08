"""Draw manuscript figure 11 from the saved time-mean velocity errors."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import pandas as pd

SOURCE = Path(__file__).resolve().parent / "data" / "figure11.csv"
MODELS = [("YBJ", "#002BFF", "o"), ("TSB", "#7A3E9D", "^"), ("YBJ+", "#00A85A", "+")]


def plot(data, output):
    style = {
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 9,
        "axes.titlesize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 1.4, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": .8, "ytick.major.width": .8,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 3, figsize=(134/25.4, 87/25.4), sharex=True, sharey="row")
        fig.subplots_adjust(left=.099, right=.901, bottom=.145, top=.81, wspace=.21, hspace=.48)
        for row, end in enumerate((10, 50)):
            window = data[data.window == f"0-{end}IP"]
            pse = window[window.model == "PSE"].sort_values("vertical_mode")
            for col, (model, colour, marker) in enumerate(MODELS):
                ax = axes[row, col]
                ax.set_yscale("log")
                ax.set_xlim(.3, 32.7)
                ax.set_ylim(*((.004, 7) if row == 0 else (.08, 30)))
                ax.xaxis.set_major_locator(FixedLocator([1, 8, 16, 24, 32]))
                ax.yaxis.set_major_locator(FixedLocator([.01, .1, 1] if row == 0 else [.1, 1, 10]))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.xaxis.set_minor_locator(NullLocator())
                ax.set_axisbelow(True)
                ax.grid(axis="y", which="major", color="#c8c8c8", linewidth=.5)
                for variant, line, face, edge in [
                    ("dominant_only", (0, (3.5, 2.3)), "white", "#666666"),
                    ("first_order", "-", colour, colour),
                ]:
                    trace = window[(window.model == model) & (window.reconstruction == variant)]
                    trace = trace.sort_values("vertical_mode")
                    ax.plot(trace.vertical_mode, trace.mean_nre_percent, color=edge, ls=line,
                            marker=marker, mfc=face, ms=4.4 if marker == "+" else 3.3,
                            mew=.95 if marker == "+" else .75, lw=.95)
                ax.plot(pse.vertical_mode, pse.mean_nre_percent, color="#B2182B", marker="s",
                        ms=3, mew=.6, lw=.95)
                panel = chr(ord("a") + 3 * row + col)
                ax.text(-.09, 1.045, rf"($\mathit{{{panel}}}$)", transform=ax.transAxes,
                        ha="left", va="bottom", fontsize=10, clip_on=False)
                ax.text(.96, .94, f"0-{end} IP", transform=ax.transAxes, ha="right", va="top", fontsize=8)
                if row == 0:
                    ax.set_title(model.replace("+", r"$^{+}$"), pad=5)
                if col == 0:
                    ax.set_ylabel(r"$\overline{\mathrm{NRE}}$ (%)", labelpad=3)
        fig.supxlabel(r"Integer wavenumber $n$", x=.5, y=.035, fontsize=9)
        keys = [
            Line2D([], [], color="#666666", ls=(0, (3.5, 2.3)), marker="o", mfc="white", ms=3, lw=.95),
            Line2D([], [], color="#111111", marker="o", ms=3, lw=.95),
            Line2D([], [], color="#B2182B", marker="s", ms=3, lw=.95),
        ]
        legend = fig.legend(keys, ["Dominant only", "With diagnostic component", "PSE"],
                            loc="upper center", bbox_to_anchor=(.5, .995), ncol=3, fontsize=8.5,
                            frameon=True, fancybox=False, edgecolor="black", framealpha=1,
                            borderpad=.4, columnspacing=1.5, handlelength=2.4)
        legend.get_frame().set_linewidth(.8)
        fig.savefig(output)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=Path("figure11.pdf"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot(pd.read_csv(args.input), args.output)
