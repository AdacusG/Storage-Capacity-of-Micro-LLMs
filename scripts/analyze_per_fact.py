"""Where stored bits live: per-fact, per-character breakdown of a logged sweep.

Reads results/<sweep>/runs/*.json and the matching *.facts.pt snapshots
written when training with --fact_log_every. Each value has two characters,
so a fact falls in one of four groups by which characters the model gets
right greedily (teacher forced): both (an exactly recalled fact), first only,
second only, or neither. Bits per character are log2(26) minus that
character's NLL in bits; a fact's bits are the sum of its two characters and
can be negative when the model is confidently wrong. Groups are summed
without clipping, so they add up to the run's unclipped bits stored.

Writes <sweep>/per_fact_summary.json and prints a summary.

Example:
    python scripts/analyze_per_fact.py results/per_fact_log
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import torch

GROUPS = ("both", "first_only", "second_only", "neither")


def load(sweep: Path) -> dict[int, list[dict]]:
    """Runs per d_model, each with its config and fact log."""
    runs = defaultdict(list)
    for path in sorted((sweep / "runs").glob("*.json")):
        result = json.loads(path.read_text())
        log = torch.load(path.with_suffix(".facts.pt"))
        runs[result["config"]["d_model"]].append({"result": result, "log": log})
    return dict(sorted(runs.items()))


def char_bits(nll: torch.Tensor, alphabet: int) -> torch.Tensor:
    """Bits stored per character, [..., value_len], from NLL in nats."""
    return math.log2(alphabet) - nll.double() / math.log(2)


def group_masks(correct: torch.Tensor) -> dict[str, torch.Tensor]:
    """Boolean masks over facts for each group, from [N, 2] correctness flags."""
    c1, c2 = correct[:, 0], correct[:, 1]
    return {"both": c1 & c2, "first_only": c1 & ~c2, "second_only": ~c1 & c2, "neither": ~c1 & ~c2}


def snapshot_stats(nll: torch.Tensor, correct: torch.Tensor, alphabet: int) -> dict:
    bits = char_bits(nll, alphabet)
    fact_bits = bits.sum(dim=1)
    total = fact_bits.sum().item()
    masks = group_masks(correct)
    return {
        "total_bits": total,
        "char_bits": [bits[:, i].sum().item() for i in range(bits.shape[1])],
        "group_facts": {g: masks[g].float().mean().item() for g in GROUPS},
        "group_bits": {g: fact_bits[masks[g]].sum().item() for g in GROUPS},
    }


def cross_seed(correct_by_seed: list[torch.Tensor], bits_by_seed: list[torch.Tensor]) -> dict:
    """Do runs that see the same facts recall the same ones?

    Compares how many seeds recall each fact against what independent seeds
    with the same per-seed recall rates would give (a Poisson binomial).
    """
    recalled = torch.stack([c.all(dim=1) for c in correct_by_seed]).double()  # [seeds, N]
    seeds = recalled.shape[0]
    observed = torch.bincount(recalled.sum(dim=0).long(), minlength=seeds + 1).double()
    observed /= observed.sum()
    expected = [1.0] + [0.0] * seeds  # P(k seeds recall a fact), built one seed at a time
    for p in recalled.mean(dim=1).tolist():
        expected = [expected[k] * (1 - p) + (expected[k - 1] * p if k else 0.0) for k in range(seeds + 1)]
    fact_bits = torch.stack(bits_by_seed)  # [seeds, N]
    corr = torch.corrcoef(fact_bits)
    pairs = [corr[i, j].item() for i in range(seeds) for j in range(i + 1, seeds)]
    return {
        "seeds_recalling": {"observed": observed.tolist(), "independent": expected},
        "fact_bits_correlation_mean": statistics.mean(pairs),
        "fact_bits_correlation_min": min(pairs),
        "fact_bits_correlation_max": max(pairs),
    }


def key_blind_bits(value_ids: torch.Tensor, V: int) -> float:
    """Bits a model gets without using the key, by predicting value frequencies.

    The realized values are not exactly uniform, so a model that only learns
    their empirical distribution scores N * (log2(V) - entropy) > 0 bits.
    That part is not memorization of any fact.
    """
    counts = torch.bincount(value_ids, minlength=V).double()
    p = counts[counts > 0] / counts.sum()
    entropy = -(p * p.log2()).sum().item()
    return len(value_ids) * (math.log2(V) - entropy)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--alphabet", type=int, default=26, help="value alphabet size")
    args = parser.parse_args()

    summary = {}
    for d_model, runs in load(args.sweep).items():
        finals = []
        for run in runs:
            log = run["log"]
            stats = snapshot_stats(log["nll"][-1], log["correct"][-1], args.alphabet)
            # The logged snapshot must agree with the run's own headline number.
            assert abs(stats["total_bits"] - (run["result"]["max_bits"] - run["result"]["nll_bits"])) < 1.0
            stats["over_time"] = [
                {"epoch": int(e), **snapshot_stats(n, c, args.alphabet)}
                for e, n, c in zip(log["epochs"].tolist(), log["nll"], log["correct"])
            ]
            finals.append(stats)
        same_facts = len({r["result"]["config"]["data_seed"] for r in runs}) == 1
        summary[d_model] = {
            "num_params": runs[0]["result"]["num_params"],
            "max_bits": runs[0]["result"]["max_bits"],
            "key_blind_bits": key_blind_bits(runs[0]["log"]["value_ids"], runs[0]["result"]["config"]["V"]),
            "runs": finals,
            "cross_seed": cross_seed(
                [r["log"]["correct"][-1] for r in runs],
                [char_bits(r["log"]["nll"][-1], args.alphabet).sum(dim=1) for r in runs],
            )
            if same_facts and len(runs) > 1
            else None,
        }

    out = args.sweep / "per_fact_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}")
    for d_model, s in summary.items():
        finals = s["runs"]
        mean = lambda f: statistics.mean(f(r) for r in finals)
        total = mean(lambda r: r["total_bits"])
        print(
            f"\nd_model {d_model} ({s['num_params']} params, {len(finals)} runs): {total:.0f} bits stored, "
            f"of which up to {s['key_blind_bits']:.0f} need no key"
        )
        print(f"  char 1 / char 2 bits: {mean(lambda r: r['char_bits'][0]):.0f} / {mean(lambda r: r['char_bits'][1]):.0f}")
        for g in GROUPS:
            share = mean(lambda r: r["group_bits"][g] / r["total_bits"])
            facts = mean(lambda r: r["group_facts"][g])
            print(f"  {g:11s}: {facts:6.1%} of facts, {share:6.1%} of bits")
        if s["cross_seed"]:
            cs = s["cross_seed"]
            obs = " ".join(f"{x:.3f}" for x in cs["seeds_recalling"]["observed"])
            ind = " ".join(f"{x:.3f}" for x in cs["seeds_recalling"]["independent"])
            print(f"  facts recalled by 0..k seeds, observed:    {obs}")
            print(f"  facts recalled by 0..k seeds, independent: {ind}")
            print(f"  per-fact bits correlation across seeds: {cs['fact_bits_correlation_mean']:.3f}")


if __name__ == "__main__":
    main()
