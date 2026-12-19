"""Why is the second value character learned first? Two tests on a logged sweep.

Reads results/<sweep>/runs/*.json with their *.facts.pt and *.models.pt
snapshots (train with --fact_log_every and --save_models). Positions are
positions in the value: pos1 is predicted from the key, pos2 from the key
plus the true pos1 character.

Test A (wrong first character): for every fact and saved snapshot, feed the
key with each of the 26 possible pos1 characters and check the pos2
prediction. If it is right only with the true pos1, the model uses pos1 as
part of its lookup; if it stays right with a wrong one, pos2 is known from
the key alone.

Test B (reversed values): compares runs with values written normally and
backwards. For every fact recalled at the end, finds which position was
right first. If pos2 still comes first in reversed runs, the effect follows
the position, not which character sits there.

Writes <sweep>/char_order_summary.json and prints a summary.

Example:
    python scripts/analyze_char_order.py results/char_order
"""

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import make_facts, reverse_values  # noqa: E402
from eval import encode_facts  # noqa: E402
from model import MicroTransformer, ModelConfig  # noqa: E402
from tokenizers import CharTokenizer  # noqa: E402

PATHS = ("pos2 first", "both at once", "pos1 first")


def rebuild(cfg: dict, device: str):
    """The run's dataset tokens, tokenizer and an empty model of its shape."""
    dataset = make_facts(cfg["N"], cfg["V"], cfg["data_seed"], key_len=cfg["key_len"])
    if cfg.get("reverse_values"):
        dataset = reverse_values(dataset)
    tokenizer = CharTokenizer(dataset.chars)
    tokens = encode_facts(dataset, tokenizer, device)
    model = MicroTransformer(
        ModelConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=tokens.shape[1] - 1,
            n_layer=cfg["n_layer"],
            n_head=cfg["n_head"],
            d_model=cfg["d_model"],
            mlp_ratio=cfg["mlp_ratio"],
            dropout=cfg["dropout"],
            tie_weights=cfg["tie_weights"],
        )
    ).to(device)
    return dataset, tokenizer, tokens, model


@torch.no_grad()
def wrong_first_char(model, tokens: torch.Tensor, prompt_len: int, letter_ids: list[int], batch: int = 512) -> dict:
    """pos2 accuracy and bits with the true pos1 character vs each wrong one."""
    model.eval()
    letters = torch.tensor(letter_ids, device=tokens.device)
    pos1 = prompt_len  # index of the first value character in a fact's tokens
    right_true, right_wrong, bits_true, bits_wrong, invariant = [], [], [], [], []
    for start in range(0, len(tokens), batch):
        t = tokens[start : start + batch]
        B, A = len(t), len(letters)
        x = t[:, : pos1 + 1].unsqueeze(1).repeat(1, A, 1)  # [B, A, prompt + 1]
        x[:, :, pos1] = letters  # every possible pos1 character
        logits = model(x.view(B * A, -1))[:, -1].view(B, A, -1)  # pos2 prediction
        target = t[:, pos1 + 1]
        logp = torch.log_softmax(logits.double(), dim=-1).gather(-1, target.view(B, 1, 1).expand(B, A, 1)).squeeze(-1)
        correct = logits.argmax(dim=-1) == target.unsqueeze(1)  # [B, A]
        is_true = letters.unsqueeze(0) == t[:, pos1].unsqueeze(1)  # [B, A], one True per row
        right_true.append(correct[is_true])
        right_wrong.append(correct[~is_true].view(B, A - 1).double().mean(dim=1))
        bits_true.append(math.log2(A) + logp[is_true] / math.log(2))
        bits_wrong.append((math.log2(A) + logp[~is_true].view(B, A - 1) / math.log(2)).mean(dim=1))
        invariant.append(correct.all(dim=1))
    right_true = torch.cat(right_true)
    right_wrong = torch.cat(right_wrong)
    known = right_true  # facts whose pos2 is right with the true pos1
    return {
        "pos2_acc_true_pos1": right_true.double().mean().item(),
        "pos2_acc_wrong_pos1": right_wrong.mean().item(),
        "pos2_bits_true_pos1": torch.cat(bits_true).mean().item(),
        "pos2_bits_wrong_pos1": torch.cat(bits_wrong).mean().item(),
        # Of the facts whose pos2 is known: how often it survives a wrong pos1.
        "known_pos2_kept_with_wrong_pos1": right_wrong[known].mean().item() if known.any() else float("nan"),
        "known_pos2_right_for_every_pos1": torch.cat(invariant)[known].double().mean().item() if known.any() else float("nan"),
    }


def learning_paths(correct: torch.Tensor) -> Counter:
    """For facts recalled at the last snapshot, which position was right first."""
    both = correct.all(dim=2)  # [S, N]
    first = both.double().argmax(dim=0)
    paths = Counter()
    for i in torch.nonzero(both[-1]).flatten().tolist():
        t = int(first[i])
        if t == 0:
            continue
        c1, c2 = correct[t - 1, i].tolist()
        paths["pos2 first" if c2 and not c1 else "pos1 first" if c1 and not c2 else "both at once"] += 1
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweep", type=Path)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    groups = defaultdict(list)
    for path in sorted((args.sweep / "runs").glob("*.json")):
        result = json.loads(path.read_text())
        cfg = result["config"]
        log = torch.load(path.with_suffix(".facts.pt"))
        test_a = []
        # Test A needs saved weights, and is meaningless when the first
        # character is hidden behind a placeholder.
        if path.with_suffix(".models.pt").exists() and not cfg.get("placeholder_first"):
            states = torch.load(path.with_suffix(".models.pt"))
            dataset, tokenizer, tokens, model = rebuild(cfg, device)
            prompt_len = len(tokenizer.encode(dataset[0].prompt))
            letter_ids = tokenizer.encode(dataset.value_alphabet)
            for epoch, state in zip(log["epochs"].tolist(), states):
                model.load_state_dict(state)
                test_a.append({"epoch": epoch, **wrong_first_char(model, tokens, prompt_len, letter_ids)})
        bits = math.log2(26) - log["nll"][-1].double() / math.log(2)
        layout = ("placeholder" if cfg.get("placeholder_first")
                  else "reversed" if cfg.get("reverse_values") else "normal")
        groups[layout].append({
            "init_seed": cfg["init_seed"],
            "paths": dict(learning_paths(log["correct"])),
            "pos_bits": [bits[:, 0].sum().item(), bits[:, 1].sum().item()],
            "accuracy": [
                {"epoch": e, "pos1": c[:, 0].double().mean().item(), "pos2": c[:, 1].double().mean().item()}
                for e, c in zip(log["epochs"].tolist(), log["correct"])
            ],
            "test_a": test_a,
        })

    out = args.sweep / "char_order_summary.json"
    out.write_text(json.dumps(groups, indent=2))
    print(f"wrote {out}")
    for name, runs in groups.items():
        print(f"\n{name} ({len(runs)} runs)")
        totals = Counter()
        for r in runs:
            totals.update(r["paths"])
        n = sum(totals.values())
        print("  recalled facts, which position was right first: "
              + ", ".join(f"{p} {totals[p] / n:.0%}" for p in PATHS))
        p1 = statistics.mean(r["pos_bits"][0] for r in runs)
        p2 = statistics.mean(r["pos_bits"][1] for r in runs)
        print(f"  bits at epoch {runs[0]['accuracy'][-1]['epoch']}: pos1 {p1:.0f}, pos2 {p2:.0f} ({p2 / (p1 + p2):.0%} in pos2)")
        print("  epoch  pos1 acc  pos2 acc")
        for t in range(len(runs[0]["accuracy"])):
            rows = [r["accuracy"][t] for r in runs]
            print(f"  {rows[0]['epoch']:5d}  {statistics.mean(x['pos1'] for x in rows):8.3f}  "
                  f"{statistics.mean(x['pos2'] for x in rows):8.3f}")
        if not runs[0]["test_a"]:
            continue
        print("  epoch  pos2 acc (true pos1)  pos2 acc (wrong pos1)  known pos2 kept with wrong pos1")
        for t in range(len(runs[0]["test_a"])):
            rows = [r["test_a"][t] for r in runs]
            m = lambda k: statistics.mean(x[k] for x in rows)
            print(f"  {rows[0]['epoch']:5d}  {m('pos2_acc_true_pos1'):20.3f}  {m('pos2_acc_wrong_pos1'):21.3f}  "
                  f"{m('known_pos2_kept_with_wrong_pos1'):30.3f}")


if __name__ == "__main__":
    main()
