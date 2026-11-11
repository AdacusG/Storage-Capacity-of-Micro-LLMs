"""Bar chart: bits stored per d_model against a per-model limit.

The limit for each model is min(ref_rate * num_params, max_bits): the ~2
bits/param reference, capped at what the dataset holds (N * log2(V)). Bits
stored is the mean over unique runs pooled from the given sweeps, with a
whisker from the lowest to the highest run. A seed pair that appears in more
than one sweep (e.g. init 0 / data 0 in both seed modes) is counted once.

Example:
    python scripts/plot_bits_vs_limit.py results/full_size_init results/full_size_data \
        --out figures/bits_vs_limit.png
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reference palette (dataviz skill): one accent, one quiet grey, text tokens.
ACCENT = "#2a78d6"
LIMIT = "#c3c2b7"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"


def load_runs(sweep_dirs: list[Path]) -> dict[int, list[dict]]:
    """Unique runs per d_model, keyed by (init_seed, data_seed)."""
    by_size: dict[int, dict[tuple[int, int], dict]] = defaultdict(dict)
    for sweep in sweep_dirs:
        for path in sorted((sweep / "runs").glob("*.json")):
            run = json.loads(path.read_text())
            cfg = run["config"]
            by_size[cfg["d_model"]].setdefault((cfg["init_seed"], cfg["data_seed"]), run)
    return {d: list(runs.values()) for d, runs in sorted(by_size.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweeps", type=Path, nargs="+", help="results/<sweep> directories")
    parser.add_argument("--ref_rate", type=float, default=2.0, help="reference bits per parameter")
    parser.add_argument("--out", type=Path, default=Path("figures/bits_vs_limit.png"))
    args = parser.parse_args()

    runs = load_runs(args.sweeps)
    sizes = list(runs)
    params = [runs[d][0]["num_params"] for d in sizes]
    max_bits = runs[sizes[0]][0]["max_bits"]
    limits = [min(args.ref_rate * p, max_bits) for p in params]
    bits = [[r["bits_stored"] for r in runs[d]] for d in sizes]
    means = [statistics.mean(b) for b in bits]

    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    x = range(len(sizes))
    width = 0.34
    gap = 0.02
    lim_x = [i - width / 2 - gap for i in x]
    bit_x = [i + width / 2 + gap for i in x]
    ax.bar(lim_x, limits, width, color=LIMIT, label=f"Limit: min({args.ref_rate:g} bits/param × params, dataset)", zorder=2)
    ax.bar(bit_x, means, width, color=ACCENT, label="Bits stored (mean of runs; whisker = lowest to highest)", zorder=2)
    ax.vlines(bit_x, [min(b) for b in bits], [max(b) for b in bits], color=TEXT, linewidth=1.2, zorder=3)

    for xi, lim in zip(lim_x, limits):
        ax.text(xi, lim + 1500, f"{lim / 1000:.1f}k", ha="center", va="bottom", fontsize=8.5, color=TEXT_SECONDARY)
    for xi, b, mean, lim in zip(bit_x, bits, means, limits):
        # Surface-colored box keeps the label readable where it crosses the dataset line.
        ax.text(
            xi, max(b) + 1500, f"{mean / 1000:.1f}k\n{mean / lim:.0%}", ha="center", va="bottom", fontsize=8.5,
            color=TEXT, zorder=4, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1),
        )

    ax.axhline(max_bits, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(-0.55, max_bits + 1500, f"Dataset holds {max_bits:,.0f} bits", fontsize=8.5, color=TEXT_SECONDARY, va="bottom")

    ax.set_xticks(list(x))
    ax.set_xticklabels([f"d_model {d}\n{p / 1000:.0f}k params" for d, p in zip(sizes, params)], color=TEXT)
    ax.set_xlim(-0.6, len(sizes) - 0.4)
    ax.set_ylim(0, max_bits * 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_ylabel("Bits stored", color=TEXT)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_SECONDARY)

    n_runs = len(bits[0])
    fig.suptitle(
        "Small models store more than the 2 bits/param limit; larger ones hit the dataset ceiling",
        x=0.06, y=0.97, ha="left", fontsize=12, fontweight="bold", color=TEXT,
    )
    fig.text(
        0.06, 0.905,
        f"Bits stored vs. per-model limit at a 1000-epoch cap · {n_runs} unique runs per size · "
        "% = bits stored ÷ limit",
        ha="left", fontsize=9, color=TEXT_SECONDARY,
    )
    # Legend in one row between the subtitle and the plot, clear of the bars.
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False, fontsize=8.5, labelcolor=TEXT)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.14)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor=SURFACE)
    print(f"wrote {args.out}")
    for d, p, lim, mean, b in zip(sizes, params, limits, means, bits):
        print(f"d_model {d}: params {p}, limit {lim:.0f}, mean {mean:.0f} ({mean / lim:.1%}), runs {len(b)}, range {min(b):.0f}-{max(b):.0f}")


if __name__ == "__main__":
    main()
