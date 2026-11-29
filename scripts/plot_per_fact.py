"""Figure for the partial-knowledge study, from <sweep>/per_fact_summary.json.

(a) Where each size's stored bits come from at the final epoch, split by
    which value characters the model gets right.
(b) For one size, the share of facts in each group over training.
(c) For one size, how many of the seeds recall each fact, against what
    independent seeds would give.

Run scripts/analyze_per_fact.py first.

Example:
    python scripts/plot_per_fact.py results/per_fact_log --out figures/per_fact.png
"""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reference palette (dataviz skill). One color per group in every panel.
GROUP_STYLE = {
    "both": ("Both characters right (recalled)", "#2a78d6"),
    "second_only": ("Second character only", "#86b6ef"),
    "first_only": ("First character only", "#1c5cab"),
    "neither": ("Neither", "#c3c2b7"),
}
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"


def mean(values) -> float:
    return statistics.mean(values)


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_SECONDARY)


def panel_sources(ax, summary: dict) -> None:
    sizes = list(summary)
    for row, d in enumerate(sizes):
        runs = summary[d]["runs"]
        left = 0.0
        for g, (label, color) in GROUP_STYLE.items():
            share = mean(r["group_bits"][g] / r["total_bits"] for r in runs)
            ax.barh(row, share, left=left, height=0.55, color=color, edgecolor=SURFACE, linewidth=2,
                    label=label if row == 0 else None)
            if share >= 0.06:
                ink = SURFACE if color in ("#2a78d6", "#1c5cab") else TEXT
                ax.text(left + share / 2, row, f"{share:.0%}", ha="center", va="center", fontsize=9, color=ink)
            left += share
    ax.set_yticks(range(len(sizes)))
    ax.set_yticklabels([f"d_model {d}\n{summary[d]['num_params'] / 1000:.0f}k params" for d in sizes], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of stored bits at epoch 1000", color=TEXT_SECONDARY)
    ax.set_title("(a) Where the stored bits come from", loc="left", fontsize=10.5, fontweight="bold", color=TEXT)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=4, frameon=False, fontsize=8.5, labelcolor=TEXT)
    style(ax)


def panel_over_time(ax, summary: dict, d: str) -> None:
    runs = summary[d]["runs"]
    epochs = [s["epoch"] for s in runs[0]["over_time"]]
    for g, (label, color) in GROUP_STYLE.items():
        share = [mean(r["over_time"][t]["group_facts"][g] for r in runs) for t in range(len(epochs))]
        ax.plot(epochs, share, color=color, linewidth=2, marker="o", markersize=3.5)
        if share[-1] >= 0.03:  # tiny end values sit on top of each other
            ax.text(epochs[-1] + 25, share[-1], f"{share[-1]:.0%}", va="center", fontsize=8.5, color=TEXT)
    ax.set_ylim(0, 1)
    ax.set_xlim(0, epochs[-1] + 110)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xlabel("Epoch", color=TEXT_SECONDARY)
    ax.set_ylabel("Share of facts", color=TEXT_SECONDARY)
    ax.set_title(f"(b) d_model {d}: second character learned first", loc="left", fontsize=10.5, fontweight="bold",
                 color=TEXT)
    style(ax)


def panel_cross_seed(ax, summary: dict, d: str) -> None:
    cs = summary[d]["cross_seed"]["seeds_recalling"]
    ks = range(len(cs["observed"]))
    ax.bar([k - 0.18 for k in ks], cs["observed"], 0.34, color=GROUP_STYLE["both"][1], label="Observed")
    ax.bar([k + 0.18 for k in ks], cs["independent"], 0.34, color=GROUP_STYLE["neither"][1],
           label="If seeds were independent")
    ax.set_xticks(list(ks))
    ax.set_xlabel(f"Number of seeds (of {len(ks) - 1}) that recall the fact", color=TEXT_SECONDARY)
    ax.set_ylabel("Share of facts", color=TEXT_SECONDARY)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    # Headroom so the legend and note sit above the bars.
    ax.set_ylim(0, max(cs["observed"] + cs["independent"]) * 1.45)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    corr = summary[d]["cross_seed"]["fact_bits_correlation_mean"]
    ax.set_title(f"(c) d_model {d}: which facts get learned is random", loc="left", fontsize=10.5,
                 fontweight="bold", color=TEXT)
    ax.text(0.98, 0.95, f"Per-fact bits correlation\nbetween seeds: {corr:.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8.5, color=TEXT_SECONDARY)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=TEXT)
    style(ax)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--over_time", default="36", help="d_model for panel (b)")
    parser.add_argument("--cross_seed", default="32", help="d_model for panel (c)")
    parser.add_argument("--out", type=Path, default=Path("figures/per_fact.png"))
    args = parser.parse_args()

    summary = json.loads((args.sweep / "per_fact_summary.json").read_text())
    n_runs = len(next(iter(summary.values()))["runs"])
    plt.rcParams.update({"font.size": 9.5, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(11, 8.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    grid = fig.add_gridspec(2, 2, height_ratios=[0.8, 1], hspace=0.42, wspace=0.28)
    panel_sources(fig.add_subplot(grid[0, :]), summary)
    panel_over_time(fig.add_subplot(grid[1, 0]), summary, args.over_time)
    panel_cross_seed(fig.add_subplot(grid[1, 1]), summary, args.cross_seed)

    fig.suptitle("Small models store much of their knowledge as partial facts, starting with the second character",
                 x=0.06, y=0.985, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.06, 0.95, f"Per-fact, per-character loss (teacher forced) · 1000-epoch cap · {n_runs} init seeds "
             "per size, same 10,000 facts", ha="left", fontsize=9, color=TEXT_SECONDARY)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.85, bottom=0.07)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
