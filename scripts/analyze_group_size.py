"""Group-size study: does a narrower lookup make the second character easier?

Reads a sweep over V where the first value character uses k = V/26 letters
and the second always uses 26 (see configs/group_size.json), with per-fact
snapshots from --fact_log_every. About N/k facts share each first
character, so a smaller k means a wider lookup for the second character.

For each k it reports, averaged over seeds and per snapshot: second-character
accuracy and bits (given the true first character), first-character
accuracy and its bits as a fraction of its own maximum log2(k), and the
epoch at which second-character accuracy first reaches 50%.

Writes <sweep>/group_size_summary.json and prints a summary.

Example:
    python scripts/analyze_group_size.py results/group_size
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import torch

SECOND_ALPHABET = 26


def snapshot(nll: torch.Tensor, correct: torch.Tensor, k: int) -> dict:
    bits1 = math.log2(k) - nll[:, 0].double() / math.log(2)
    bits2 = math.log2(SECOND_ALPHABET) - nll[:, 1].double() / math.log(2)
    return {
        "acc1": correct[:, 0].double().mean().item(),
        "acc2": correct[:, 1].double().mean().item(),
        "frac1": bits1.mean().item() / math.log2(k),
        "frac2": bits2.mean().item() / math.log2(SECOND_ALPHABET),
        "recall": correct.all(dim=1).double().mean().item(),
    }


def first_crossing(epochs: list[int], values: list[float], level: float) -> float | None:
    """Epoch where values first reach level, linearly interpolated between snapshots."""
    for (e0, v0), (e1, v1) in zip(zip(epochs, values), zip(epochs[1:], values[1:])):
        if v0 < level <= v1:
            return e0 + (level - v0) / (v1 - v0) * (e1 - e0)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--epochs", type=int, nargs="+", default=[50, 100, 200, 500], help="snapshots to print")
    args = parser.parse_args()

    by_k = defaultdict(list)
    for path in sorted((args.sweep / "runs").glob("*.json")):
        result = json.loads(path.read_text())
        cfg = result["config"]
        k = cfg["V"] // SECOND_ALPHABET
        log = torch.load(path.with_suffix(".facts.pt"))
        epochs = log["epochs"].tolist()
        snaps = [snapshot(n, c, k) for n, c in zip(log["nll"], log["correct"])]
        by_k[k].append({
            "init_seed": cfg["init_seed"],
            "N": cfg["N"],
            "epochs": epochs,
            "snapshots": snaps,
            "acc2_50_epoch": first_crossing(epochs, [s["acc2"] for s in snaps], 0.5),
            "success": result["success"],
            "epochs_run": result["epochs_run"],
        })

    summary = {str(k): runs for k, runs in sorted(by_k.items())}
    out = args.sweep / "group_size_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}")

    show = args.epochs
    print("\n   k  facts/group  second-char acc at " + " / ".join(f"e{e}" for e in show)
          + "   first-char share of its max at " + " / ".join(f"e{e}" for e in show) + "   e(acc2=50%)")
    for k, runs in sorted(by_k.items()):
        def at(key, e):
            vals = [r["snapshots"][r["epochs"].index(e)][key] for r in runs if e in r["epochs"]]
            return f"{statistics.mean(vals):.2f}" if vals else "  - "
        t50 = [r["acc2_50_epoch"] for r in runs if r["acc2_50_epoch"] is not None]
        t50_text = f"{statistics.mean(t50):.0f}" if t50 else "never"
        done = ", ".join(f"seed {r['init_seed']} stopped at {r['epochs_run']}" for r in runs if r["success"])
        print(f"{k:4d}  {runs[0]['N'] / k:11.0f}  " + " / ".join(at("acc2", e) for e in show)
              + "                    " + " / ".join(at("frac1", e) for e in show)
              + f"            {t50_text}" + (f"   ({done})" if done else ""))


if __name__ == "__main__":
    main()
