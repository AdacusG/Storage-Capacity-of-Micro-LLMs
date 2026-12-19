"""Figure for the character-order study, from <sweep>/char_order_summary.json.

(a) Test B: for facts recalled at the end, which value position was right
    first, with values written normally and backwards.
(b) Test A: accuracy of the second-position prediction over training, given
    the true first character vs a wrong one, against chance.

Run scripts/analyze_char_order.py first.

Example:
    python scripts/plot_char_order.py results/char_order --out figures/char_order.png
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reference palette (dataviz skill).
ACCENT = "#2a78d6"
LIGHT = "#86b6ef"
DARK = "#1c5cab"
GREY = "#c3c2b7"
REF = "#8a8984"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
PATHS = {"pos2 first": ("Second position first", ACCENT), "both at once": ("Both within 100 epochs", GREY),
         "pos1 first": ("First position first", DARK)}
LAYOUTS = {"normal": "Values as written", "reversed": "Values reversed"}


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_SECONDARY)


def panel_order(ax, summary: dict) -> None:
    layouts = [k for k in LAYOUTS if k in summary]
    for row, layout in enumerate(layouts):
        totals = Counter()
        for run in summary[layout]:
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
    ax.set_yticks(range(len(layouts)))
    ax.set_yticklabels([LAYOUTS[k] for k in layouts], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of facts recalled at epoch 1000, by which position was right first", color=TEXT_SECONDARY)
    ax.set_title("(a) Reversing the characters changes nothing: the second position comes first",
                 loc="left", fontsize=10.5, fontweight="bold", color=TEXT)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.1), ncol=3, frameon=False, fontsize=8.5, labelcolor=TEXT)
    style(ax)


def panel_wrong_first(ax, summary: dict) -> None:
    for layout, dash in (("normal", "-"), ("reversed", (0, (4, 2)))):
        if layout not in summary:
            continue
        runs = summary[layout]
        epochs = [s["epoch"] for s in runs[0]["test_a"]]
        mean = lambda key, t: statistics.mean(r["test_a"][t][key] for r in runs)
        true = [mean("pos2_acc_true_pos1", t) for t in range(len(epochs))]
        wrong = [mean("pos2_acc_wrong_pos1", t) for t in range(len(epochs))]
        ax.plot(epochs, true, color=ACCENT, linestyle=dash, linewidth=2)
        ax.plot(epochs, wrong, color=REF, linestyle=dash, linewidth=2)
        if layout == "normal":
            ax.text(epochs[-1] + 20, true[-1], f"True first character\n{true[-1]:.0%}", va="center", fontsize=8.5,
                    color=TEXT)
            ax.text(epochs[-1] + 20, wrong[-1] + 0.05, f"Wrong first character\n{wrong[-1]:.1%}", va="bottom",
                    fontsize=8.5, color=TEXT)
    chance = 1 / 26
    ax.axhline(chance, color=GREY, linewidth=1, linestyle=(0, (1, 2)))
    ax.text(10, chance - 0.035, f"Chance ({chance:.1%})", fontsize=8, color=TEXT_SECONDARY, va="top")
    ax.plot([], [], color=TEXT_SECONDARY, linestyle="-", label=LAYOUTS["normal"])
    ax.plot([], [], color=TEXT_SECONDARY, linestyle=(0, (4, 2)), label=LAYOUTS["reversed"])
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.92), frameon=False, fontsize=8.5, labelcolor=TEXT)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0, 1280)
    ax.set_xticks(range(0, 1001, 200))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xlabel("Epoch", color=TEXT_SECONDARY)
    ax.set_ylabel("Second-position accuracy", color=TEXT_SECONDARY)
    ax.set_title("(b) Second-position knowledge needs the right first character", loc="left", fontsize=10.5,
                 fontweight="bold", color=TEXT)
    style(ax)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--out", type=Path, default=Path("figures/char_order.png"))
    args = parser.parse_args()

    summary = json.loads((args.sweep / "char_order_summary.json").read_text())
    n_runs = len(summary["normal"])
    plt.rcParams.update({"font.size": 9.5, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(10, 8), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    grid = fig.add_gridspec(2, 1, height_ratios=[0.55, 1], hspace=0.55)
    panel_order(fig.add_subplot(grid[0]), summary)
    panel_wrong_first(fig.add_subplot(grid[1]), summary)
    fig.suptitle("The second position is learned first, and only together with the first character",
                 x=0.06, y=0.985, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.06, 0.948, f"d_model 36 · 1000 epochs · {n_runs} init seeds per layout, same 10,000 facts · "
             "wrong first character = average over the 25 incorrect letters", ha="left", fontsize=9,
             color=TEXT_SECONDARY)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.84, bottom=0.08)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
