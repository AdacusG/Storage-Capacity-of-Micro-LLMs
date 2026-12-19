"""Figure for the placeholder test: normal runs vs runs where the second
character is predicted from the key and a fixed placeholder token.

Reads char_order_summary.json from the normal sweep and the placeholder
sweep (run scripts/analyze_char_order.py on each first).

(a) For facts recalled at the end, which position was right first.
(b) First- and second-character accuracy over training in both setups.

Example:
    python scripts/plot_placeholder.py results/char_order results/placeholder --out figures/placeholder.png
"""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reference palette (dataviz skill).
ACCENT = "#2a78d6"
DARK = "#1c5cab"
LIGHT = "#86b6ef"
GREY = "#c3c2b7"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
PATHS = {"pos2 first": ("Second character first", ACCENT), "both at once": ("Both within 100 epochs", GREY),
         "pos1 first": ("First character first", DARK)}
SETUPS = {"normal": "Normal\n(sees true first char)", "placeholder": "Placeholder\n(first char hidden)"}


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_SECONDARY)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("normal", type=Path, help="sweep with normal runs (e.g. results/char_order)")
    parser.add_argument("placeholder", type=Path, help="sweep with placeholder runs")
    parser.add_argument("--out", type=Path, default=Path("figures/placeholder.png"))
    args = parser.parse_args()

    runs = {
        "normal": json.loads((args.normal / "char_order_summary.json").read_text())["normal"],
        "placeholder": json.loads((args.placeholder / "char_order_summary.json").read_text())["placeholder"],
    }

    plt.rcParams.update({"font.size": 9.5, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(10, 8), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    grid = fig.add_gridspec(2, 1, height_ratios=[0.55, 1], hspace=0.55)

    ax = fig.add_subplot(grid[0])
    for row, setup in enumerate(SETUPS):
        totals = Counter()
        for run in runs[setup]:
            totals.update(run["paths"])
        n = sum(totals.values())
        left = 0.0
        for path, (label, color) in PATHS.items():
            share = totals[path] / n
            ax.barh(row, share, left=left, height=0.5, color=color, edgecolor=SURFACE, linewidth=2,
                    label=label if row == 0 else None)
            ink = SURFACE if color in (ACCENT, DARK) else TEXT
            ax.text(left + share / 2, row, f"{share:.0%}", ha="center", va="center", fontsize=9, color=ink)
            left += share
    ax.set_yticks(range(len(SETUPS)))
    ax.set_yticklabels(list(SETUPS.values()), color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of facts recalled at the end, by which character was right first", color=TEXT_SECONDARY)
    ax.set_title("(a) Which character comes first", loc="left", fontsize=10.5, fontweight="bold", color=TEXT)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.1), ncol=3, frameon=False, fontsize=8.5, labelcolor=TEXT)
    style(ax)

    ax = fig.add_subplot(grid[1])
    ends = []
    for setup, dash in (("normal", "-"), ("placeholder", (0, (4, 2)))):
        epochs = [a["epoch"] for a in runs[setup][0]["accuracy"]]
        for pos, color in (("pos1", DARK), ("pos2", LIGHT)):
            acc = [statistics.mean(r["accuracy"][t][pos] for r in runs[setup]) for t in range(len(epochs))]
            ax.plot(epochs, acc, color=color, linestyle=dash, linewidth=2)
            name = "First" if pos == "pos1" else "Second"
            ends.append((acc[-1], f"{name}, {setup}: {acc[-1]:.0%}", epochs[-1]))
    # End labels, nudged apart so lines that finish close together stay readable.
    last = math.inf
    for value, label, epoch in sorted(ends, reverse=True):
        y = min(value, last - 0.05)
        ax.text(epoch + 15, y, label, va="center", fontsize=8.5, color=TEXT)
        last = y
    ax.plot([], [], color=DARK, linewidth=2, label="First character")
    ax.plot([], [], color=LIGHT, linewidth=2, label="Second character")
    ax.plot([], [], color=TEXT_SECONDARY, linestyle="-", label="Normal")
    ax.plot([], [], color=TEXT_SECONDARY, linestyle=(0, (4, 2)), label="Placeholder")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=TEXT)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 1400)
    ax.set_xticks(range(0, 1001, 200))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xlabel("Epoch", color=TEXT_SECONDARY)
    ax.set_ylabel("Accuracy (greedy, teacher forced)", color=TEXT_SECONDARY)
    ax.set_title("(b) Accuracy of each character over training", loc="left", fontsize=10.5, fontweight="bold",
                 color=TEXT)
    style(ax)

    n = len(runs["placeholder"])
    fig.suptitle("Without the first character as a cue, the second character loses its head start",
                 x=0.06, y=0.985, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.06, 0.948, f"d_model 36 · 10,000 facts · 1000 epochs · {n} init seeds per setup, same facts",
             ha="left", fontsize=9, color=TEXT_SECONDARY)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.84, bottom=0.08)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
