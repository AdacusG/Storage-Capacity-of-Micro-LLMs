"""Figure for the group-size study, from <sweep>/group_size_summary.json.

(a) Second-character accuracy (true first character given) over early
    training, one line per number of first-character letters k.
(b) Epoch at which second-character accuracy reaches 50%, against how many
    facts share each first character (N/k), one dot per seed.

Run scripts/analyze_group_size.py first.

Example:
    python scripts/plot_group_size.py results/group_size --out figures/group_size.png
"""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reference palette (dataviz skill): one hue, darker = more first-character letters (narrower lookup).
SHADES = ["#b7d3f6", "#6da7ec", "#2a78d6", "#104281"]
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_SECONDARY)
    ax.grid(axis="y", color=GRID, linewidth=0.8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--max_epoch", type=int, default=500, help="right edge of panel (a)")
    parser.add_argument("--out", type=Path, default=Path("figures/group_size.png"))
    args = parser.parse_args()

    summary = json.loads((args.sweep / "group_size_summary.json").read_text())
    ks = sorted(summary, key=int)
    n_runs = len(summary[ks[0]])
    N = summary[ks[0]][0]["N"]

    plt.rcParams.update({"font.size": 9.5, "font.family": "DejaVu Sans"})
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 5), dpi=200, gridspec_kw={"width_ratios": [1.35, 1]})
    fig.patch.set_facecolor(SURFACE)

    for k, color in zip(ks, SHADES):
        runs = summary[k]
        epochs = [e for e in runs[0]["epochs"] if e <= args.max_epoch]
        acc = [statistics.mean(r["snapshots"][r["epochs"].index(e)]["acc2"] for r in runs) for e in epochs]
        ax_a.plot(epochs, acc, color=color, linewidth=2, label=f"k = {k} ({N / int(k):,.0f} facts per group)")
    ax_a.axhline(0.5, color=TEXT_SECONDARY, linewidth=0.8, linestyle=(0, (1, 2)))
    # Legend, not end labels: the lines cross late in training, where labels would collide.
    handles, labels = ax_a.get_legend_handles_labels()
    ax_a.legend(handles[::-1], labels[::-1], loc="lower right", frameon=False, fontsize=8.5, labelcolor=TEXT)
    ax_a.set_xlim(0, args.max_epoch)
    ax_a.set_xticks(range(0, args.max_epoch + 1, 100))
    ax_a.set_ylim(0, 1)
    ax_a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax_a.set_xlabel("Epoch", color=TEXT_SECONDARY)
    ax_a.set_ylabel("Second-character accuracy", color=TEXT_SECONDARY)
    ax_a.set_title("(a) Second character, given the true first", loc="left", fontsize=10.5, fontweight="bold",
                   color=TEXT)
    style(ax_a)

    for k, color in zip(ks, SHADES):
        group = N / int(k)
        t50 = [r["acc2_50_epoch"] for r in summary[k] if r["acc2_50_epoch"] is not None]
        ax_b.scatter([group] * len(t50), t50, s=36, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        mean = statistics.mean(t50)
        ax_b.plot([group / 1.12, group * 1.12], [mean, mean], color=TEXT, linewidth=1.5, zorder=4)
        ax_b.text(group, max(t50) + 8, f"k = {k}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
    ax_b.set_xscale("log")
    ax_b.set_xticks([N / int(k) for k in ks])
    ax_b.set_xticklabels([f"{N / int(k):,.0f}" for k in ks])
    ax_b.minorticks_off()
    ax_b.set_ylim(0, 260)
    ax_b.set_xlabel("Facts sharing each first character (log scale)", color=TEXT_SECONDARY)
    ax_b.set_ylabel("Epoch where accuracy reaches 50%", color=TEXT_SECONDARY)
    ax_b.set_title("(b) Bigger groups, slower learning", loc="left", fontsize=10.5, fontweight="bold", color=TEXT)
    ax_b.text(0.02, 0.04, "Dots = seeds, bar = mean", transform=ax_b.transAxes, fontsize=8, color=TEXT_SECONDARY)
    style(ax_b)

    fig.suptitle("The second character is learned faster when the first character narrows the lookup",
                 x=0.06, y=0.98, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.06, 0.915, f"First character uses k letters, second always 26 · d_model 36 · {N:,} facts · "
             f"{n_runs} init seeds per k · 1000-epoch cap", ha="left", fontsize=9, color=TEXT_SECONDARY)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.12, wspace=0.25)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
