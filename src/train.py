"""Train one micro-transformer on one synthetic fact dataset.

Two seeds are kept apart:
  init_seed  seeds torch's global generator: weight initialization (and
             dropout masks, if dropout is on).
  data_seed  generates the facts and, through its own torch.Generator, the
             per-epoch shuffling order.

Convergence, the cap and which checkpoint is measured follow docs/metrics.md
sections 5 and 6.

Learning rate: linear warmup from 0 over `warmup_epochs`, then cosine decay to
`min_lr_ratio * lr` at `max_epochs`. The schedule spans the full cap, so it is
identical for every run in a sweep; a run that reaches the target early stops
partway down the decay.

Example:
    python src/train.py --N 1000 --V 100 --d_model 32 --init_seed 0 --data_seed 0
"""

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn

from data import DEFAULT_KEY_LEN, make_facts, make_fresh_facts, reverse_values, shuffle_values
from eval import encode_facts, evaluate, per_fact_nll, per_token_nll
from model import MicroTransformer, ModelConfig, count_params
from tokenizers import CharTokenizer


# Token fed in place of the first value character when placeholder_first is on.
# Not in any key or value alphabet, so it carries no information.
PLACEHOLDER = "_"


class PlaceholderInput(nn.Module):
    """Feeds the model a fixed token instead of the token at `position`.

    Only the input changes: targets stay the true characters, and positions
    before `position` (including the one that predicts it) are unaffected
    because attention is causal.
    """

    def __init__(self, model: nn.Module, position: int, token_id: int):
        super().__init__()
        self.model = model
        self.position = position
        self.token_id = token_id

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        if idx.shape[1] > self.position:
            idx = idx.clone()
            idx[:, self.position] = self.token_id
        return self.model(idx)


@dataclass(frozen=True)
class TrainConfig:
    # data
    N: int = 1000
    V: int = 100
    key_len: int = DEFAULT_KEY_LEN
    reverse_values: bool = False  # write values backwards (character-order study)
    placeholder_first: bool = False  # hide the first value character from later positions (character-order study)
    # seeds
    init_seed: int = 0
    data_seed: int = 0
    shuffle_seed: int = -1  # >= 0: permute values across keys (metrics.md section 7)
    # model
    n_layer: int = 2
    n_head: int = 2
    d_model: int = 32
    mlp_ratio: int = 4
    dropout: float = 0.0
    tie_weights: bool = True
    # optimization
    lr: float = 1e-3  # peak learning rate, reached at the end of warmup
    warmup_epochs: int = 5
    min_lr_ratio: float = 0.1  # final learning rate as a fraction of lr
    weight_decay: float = 0.0
    batch_size: int = 64
    # convergence
    target_recall: float = 0.99
    max_epochs: int = 200
    # logging
    fact_log_every: int = 0  # > 0: log every fact's per-character NLL every this many epochs, and at the end
    save_models: bool = False  # with fact_log_every: also save the model weights at each snapshot
    device: str = "auto"  # "auto" picks cuda, then xpu, then cpu


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def lr_multiplier(step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float) -> float:
    """Factor on the peak learning rate at optimizer step `step` (0-based)."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def train(cfg: TrainConfig, verbose: bool = False) -> dict:
    # warn_only: a few CUDA ops have no deterministic implementation.
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = resolve_device(cfg.device)

    dataset = make_facts(cfg.N, cfg.V, cfg.data_seed, key_len=cfg.key_len)
    if cfg.shuffle_seed >= 0:
        dataset = shuffle_values(dataset, cfg.shuffle_seed)
    if cfg.reverse_values:
        dataset = reverse_values(dataset)
    tokenizer = CharTokenizer(dataset.chars + PLACEHOLDER if cfg.placeholder_first else dataset.chars)
    tokens = encode_facts(dataset, tokenizer, device)
    prompt_len = len(tokenizer.encode(dataset[0].prompt))
    order_rng = torch.Generator().manual_seed(cfg.data_seed)

    torch.manual_seed(cfg.init_seed)
    model = MicroTransformer(
        ModelConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=tokens.shape[1] - 1,
            n_layer=cfg.n_layer,
            n_head=cfg.n_head,
            d_model=cfg.d_model,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
            tie_weights=cfg.tie_weights,
        )
    ).to(device)
    num_params, num_params_non_embedding = count_params(model)
    # `net` is what gets trained and evaluated; `model` is the weights.
    net = PlaceholderInput(model, prompt_len, tokenizer.encode(PLACEHOLDER)[0]) if cfg.placeholder_first else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(cfg.N / cfg.batch_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: lr_multiplier(
            step, cfg.warmup_epochs * steps_per_epoch, cfg.max_epochs * steps_per_epoch, cfg.min_lr_ratio
        ),
    )

    def measure(epoch: int, train_loss_bits: float | None) -> dict:
        row = {"epoch": epoch, "train_loss_bits": train_loss_bits, "lr": optimizer.param_groups[0]["lr"]}
        row.update(evaluate(net, tokens, prompt_len, cfg.V))
        if verbose:
            print(
                f"epoch {epoch:3d}  recall {row['recall']:.4f}  "
                f"bits {row['bits_stored']:.1f} / {dataset.max_bits:.1f}"
            )
        return row

    # Epoch 0 is the untrained model: bits_stored should be ~0 (metrics.md section 7).
    history = [measure(0, None)]
    # Per-fact, per-character snapshots for the partial-knowledge analysis.
    # Evaluation only, so training is unchanged whether or not this is on.
    fact_log: dict[str, list] = {"epochs": [], "nll": [], "correct": []}

    def log_facts(epoch: int) -> None:
        nll, correct = per_token_nll(net, tokens, prompt_len)
        fact_log["epochs"].append(epoch)
        fact_log["nll"].append(nll)
        fact_log["correct"].append(correct)
        if cfg.save_models:
            fact_log.setdefault("model_states", []).append(
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            )

    if cfg.fact_log_every > 0:
        log_facts(0)
    success = False
    start_time = time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        net.train()
        order = torch.randperm(cfg.N, generator=order_rng).to(device)
        loss_nats = 0.0
        for start in range(0, cfg.N, cfg.batch_size):
            batch = tokens[order[start : start + cfg.batch_size]]
            # Same objective as the metric: value tokens only, so no capacity
            # is spent modelling the random keys.
            nll, _ = per_fact_nll(net, batch, prompt_len)
            optimizer.zero_grad(set_to_none=True)
            nll.mean().backward()
            optimizer.step()
            scheduler.step()
            loss_nats += nll.detach().sum().item()

        history.append(measure(epoch, loss_nats / cfg.N / math.log(2)))
        if cfg.fact_log_every > 0 and epoch % cfg.fact_log_every == 0:
            log_facts(epoch)
        if history[-1]["recall"] >= cfg.target_recall:
            success = True
            break

    final = history[-1]
    if cfg.fact_log_every > 0 and fact_log["epochs"][-1] != final["epoch"]:
        log_facts(final["epoch"])
    fresh = make_fresh_facts(dataset, cfg.data_seed + 1)
    if cfg.reverse_values:
        fresh = reverse_values(fresh)
    fresh_eval = evaluate(net, encode_facts(fresh, tokenizer, device), prompt_len, cfg.V)
    result = {
        "config": asdict(cfg),
        "device": str(device),
        "num_params": num_params,
        "num_params_non_embedding": num_params_non_embedding,
        "max_bits": dataset.max_bits,
        "success": success,
        # Censored runs are recorded as "cap", never as a number.
        "epochs_to_target": final["epoch"] if success else "cap",
        "epochs_run": final["epoch"],
        # Headline numbers come from the final epoch. On a censored run they
        # are a lower bound on capacity.
        "recall": final["recall"],
        "nll_bits": final["nll_bits"],
        "bits_stored": final["bits_stored"],
        "bytes_stored": final["bits_stored"] / 8,
        "bits_per_param": final["bits_stored"] / num_params,
        "fraction_of_max": final["fraction_of_max"],
        "best_bits_stored": max(row["bits_stored"] for row in history),
        # Sanity check on never-trained facts: bits_stored should be ~0.
        "fresh_bits_stored": fresh_eval["bits_stored"],
        "fresh_nll_bits": fresh_eval["nll_bits"],
        "train_seconds": time.time() - start_time,
        "history": history,
    }
    if cfg.fact_log_every > 0:
        result["fact_log"] = {
            "epochs": torch.tensor(fact_log["epochs"]),
            "nll": torch.stack(fact_log["nll"]),  # [snapshots, N, value_len], nats
            "correct": torch.stack(fact_log["correct"]),  # [snapshots, N, value_len]
            "value_ids": torch.tensor([f.value_id for f in dataset]),
        }
        if cfg.save_models:
            result["fact_log"]["model_states"] = fact_log["model_states"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for f in fields(TrainConfig):
        if f.type is bool:
            parser.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=f.default)
        else:
            parser.add_argument(f"--{f.name}", type=f.type, default=f.default)
    parser.add_argument("--out", type=Path, help="write the full result as JSON to this path")
    args = vars(parser.parse_args())
    out = args.pop("out")

    result = train(TrainConfig(**args), verbose=True)
    fact_log = result.pop("fact_log", None)
    model_states = fact_log.pop("model_states", None) if fact_log is not None else None
    summary = {k: v for k, v in result.items() if k not in ("history", "config")}
    print(json.dumps(summary, indent=2))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        if fact_log is not None:
            # Tensors are too large for the JSON; saved next to it.
            torch.save(fact_log, out.with_suffix(".facts.pt"))
        if model_states is not None:
            # One state dict per snapshot, in the order of fact_log["epochs"].
            torch.save(model_states, out.with_suffix(".models.pt"))


if __name__ == "__main__":
    main()
