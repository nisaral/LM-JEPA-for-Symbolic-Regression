"""Does the JEPA term help? Train with and without it over several seeds and compare.

    python ablation.py                 # 10 seeds, writes ablation_results.json
    python ablation.py --seeds 2 --epochs 5   # quick check

Same model and hyperparameters as the notebook, except that the constant ``pi`` is no
longer renamed as if it were a variable. Each seed draws its own train/val/test split,
shared by both arms. Identical equations, if a CSV has any, are merged before splitting.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics

import pandas as pd
import sympy as sp
import torch
import torch.nn.functional as F
from torch import nn

PAD, BOS, EOS = 0, 1, 2
MAX_LEN = 64
CONSTANTS = {"pi"}
FUNCTIONS = {"exp", "sqrt", "sin", "cos", "tan", "log", "ln", "arcsin", "arccos", "arctan",
             "asin", "acos", "atan", "tanh", "sinh", "cosh", "abs"}


def to_prefix(expr) -> list[str]:
    if expr is sp.pi:
        return ["pi"]
    if expr.is_Symbol:
        return [str(expr)]
    if expr.is_Number:
        return [str(float(expr))]
    tokens = [type(expr).__name__.lower()]
    for arg in expr.args:
        tokens += to_prefix(arg)
    return tokens


def parse(formula: str) -> list[str]:
    names = set(re.findall(r"[A-Za-z_]\w*", formula)) - FUNCTIONS - CONSTANTS
    local = {n: sp.Symbol(n) for n in names}
    local.update(pi=sp.pi, ln=sp.log, arcsin=sp.asin, arccos=sp.acos, arctan=sp.atan, abs=sp.Abs)
    return to_prefix(sp.sympify(formula, locals=local))


def standardize(tokens: list[str], operators: set[str]) -> list[str]:
    """Second view: rename variables to s_1, s_2, ... in order of appearance."""
    names: dict[str, str] = {}
    out = []
    for tok in tokens:
        is_number = tok.lstrip("-").replace(".", "", 1).replace("e", "", 1).replace("-", "", 1).isdigit()
        if tok in operators or tok in CONSTANTS or is_number:
            out.append(tok)
        else:
            out.append(names.setdefault(tok, f"s_{len(names) + 1}"))
    return out


OPERATORS = {"add", "mul", "pow", "exp", "log", "sin", "cos", "tan", "sqrt", "abs",
             "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "sign", "ceiling", "floor"}


def load_data(path: str):
    formulas = pd.read_csv(path)["Formula"].dropna().astype(str)
    equations = list(dict.fromkeys(tuple(parse(f)) for f in formulas))  # drop duplicates, keep order
    views = [(list(e), standardize(list(e), OPERATORS)) for e in equations]
    vocab = {"<PAD>": PAD, "<BOS>": BOS, "<EOS>": EOS}
    for pair in views:
        for tokens in pair:
            for tok in tokens:
                vocab.setdefault(tok, len(vocab))

    def encode(tokens):
        ids = [BOS] + [vocab[t] for t in tokens] + [EOS]
        ids = ids[:MAX_LEN]
        return ids + [PAD] * (MAX_LEN - len(ids))

    pairs = torch.tensor([[encode(a), encode(b)] for a, b in views])
    return pairs, len(vocab)


class Model(nn.Module):
    def __init__(self, vocab: int, d: int = 128):
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(vocab, d, padding_idx=PAD)
        pos = torch.arange(MAX_LEN).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe = torch.zeros(MAX_LEN, d)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.drop = nn.Dropout(0.1)
        layer = nn.TransformerEncoderLayer(d, 4, 256, 0.1, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
        self.head = nn.Linear(d, vocab)
        self.predictor = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.LayerNorm(2 * d), nn.Linear(2 * d, d))
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def encode(self, ids):
        causal = torch.ones(ids.size(1), ids.size(1), dtype=torch.bool).triu(1)
        x = self.drop(self.emb(ids) * math.sqrt(self.d) + self.pe[: ids.size(1)])
        return self.body(x, mask=causal, src_key_padding_mask=ids == PAD)

    def lm(self, ids):
        logits = self.head(self.encode(ids))[:, :-1]
        return logits, ids[:, 1:]

    def lm_loss(self, ids):
        logits, target = self.lm(ids)
        return F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=PAD)

    def last_state(self, ids):
        h = self.encode(ids)
        return h[torch.arange(len(ids)), (ids != PAD).sum(1) - 1]

    def jepa_loss(self, view1, view2):
        predicted = F.normalize(self.predictor(self.last_state(view1)), dim=-1)
        with torch.no_grad():
            target = F.normalize(self.last_state(view2), dim=-1)
        return F.mse_loss(predicted, target)


def run(pairs, vocab: int, seed: int, lam: float, epochs: int) -> dict[str, float]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    order = list(range(len(pairs)))
    rng.shuffle(order)  # the split depends only on the seed, so both arms see the same data
    n_train, n_val = int(0.8 * len(order)), int(0.1 * len(order))
    train, val, test = order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]

    model = Model(vocab)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state = float("inf"), None
    for _ in range(epochs):
        model.train()
        rng.shuffle(train)
        for i in range(0, len(train) - 15, 16):
            batch = pairs[train[i:i + 16]]
            loss = model.lm_loss(batch[:, 0])
            if lam and rng.random() >= 0.3:  # JEPA-loss dropout, as in the notebook
                loss = loss + lam * model.jepa_loss(batch[:, 0], batch[:, 1])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            score = model.lm_loss(pairs[val][:, 0]).item()  # pick the checkpoint on the same metric for both arms
        if score < best:
            best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits, target = model.lm(pairs[test][:, 0])
        mask = target != PAD
        hit = (logits.argmax(-1) == target) & mask
        return {
            "token_accuracy": hit.sum().item() / mask.sum().item(),
            "exact_match": (hit.sum(1) == mask.sum(1)).float().mean().item(),
            "perplexity": math.exp(model.lm_loss(pairs[test][:, 0]).item()),
        }


def summarize(rows: list[dict]) -> dict:
    """Mean and spread per arm, plus the per-seed (paired) difference."""
    out = {}
    for metric in rows[0]["jepa"]:
        with_jepa = [r["jepa"][metric] for r in rows]
        without = [r["baseline"][metric] for r in rows]
        diff = [a - b for a, b in zip(with_jepa, without)]
        spread = statistics.stdev if len(rows) > 1 else lambda _: 0.0
        out[metric] = {
            "jepa": [statistics.mean(with_jepa), spread(with_jepa)],
            "baseline": [statistics.mean(without), spread(without)],
            "difference": [statistics.mean(diff), spread(diff)],
            "seeds_where_jepa_higher": sum(d > 0 for d in diff),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="FeynmanEquations.csv")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--out", default="ablation_results.json")
    args = ap.parse_args()

    pairs, vocab = load_data(args.csv)
    print(f"{len(pairs)} unique equations, vocabulary {vocab}", flush=True)
    rows = []
    for seed in range(args.seeds):
        row = {"seed": seed,
               "jepa": run(pairs, vocab, seed, args.lam, args.epochs),
               "baseline": run(pairs, vocab, seed, 0.0, args.epochs)}
        rows.append(row)
        print(f"seed {seed}: token accuracy {row['jepa']['token_accuracy']:.3f} with JEPA, "
              f"{row['baseline']['token_accuracy']:.3f} without", flush=True)
    result = {"equations": len(pairs), "epochs": args.epochs, "lambda": args.lam,
              "summary": summarize(rows), "runs": rows}
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
