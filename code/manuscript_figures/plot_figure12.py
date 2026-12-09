"""Draw manuscript figure 12 from the four saved PSE error pairs."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parent / "data" / "figure12.csv"


def plot(data, output):
    """Plot NRE percentages, with an offset line proportional to epsilon."""
    data = data.sort_values("epsilon")
    x = data["epsilon"].to_numpy()
    style = {
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 10, "axes.labelsize": 11,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9.5, "axes.linewidth": 1.4,
        "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}",
        "xtick.direction": "out", "ytick.direction": "out", "xtick.top": False, "ytick.right": False,
        "xtick.major.width": .64, "ytick.major.width": .64, "xtick.major.size": 2.24, "ytick.major.size": 2.24,
        "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "black", "legend.framealpha": 1.,
        "savefig.dpi": 600, "savefig.facecolor": "white", "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(4.6, 3.25))
        fig.subplots_adjust(left=.13, right=.87, bottom=.19, top=.96)
        ax.loglog(x, data["time_mean_nre_percent"], '-o', color='#242424', lw=1.25,
                  ms=5, mfc='white', mew=1.1, label='time mean')
        ax.loglog(x, data["endpoint_nre_percent"], '-s', color='#002BFF', lw=1.25,
                  ms=4.8, mfc='white', mew=1.1, label='endpoint')
        guide_x = np.array([.010, .054])
        ax.loglog(guide_x, 86 * guide_x, '--', color='#777777', lw=1.05)
        ax.text(.0185, 2.05, r'$\propto\epsilon$', color='#555555', fontsize=11, usetex=True)
        ax.set(xlim=(.0069, .078), ylim=(.37, 11.5), xlabel=r'$\epsilon$', ylabel='NRE (%)')
        ax.xaxis.label.set_usetex(True)
        ax.xaxis.set_major_locator(FixedLocator(x))
        ax.xaxis.set_major_formatter(FixedFormatter([format(value, '.3g') for value in x]))
        ax.yaxis.set_major_locator(FixedLocator([.5, 1, 2, 4, 8]))
        ax.yaxis.set_major_formatter(FixedFormatter(['0.5', '1', '2', '4', '8']))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.legend(loc='upper left', frameon=False, handlelength=2.0, borderaxespad=.65)
        fig.savefig(output)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=Path('figure12.pdf'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot(pd.read_csv(args.input), args.output)
