"""Two reality checks for the model, both on CPU.

1. Is the Transformer better than counting? Compare it with bigram and trigram models
   on the same ten splits as ``ablation.py`` (needs ablation_results.json).
2. Does it carry over to physics formulas outside the Feynman table? Train on all 100
   equations with variables renamed s_1, s_2, ... and predict unseen formulas.

    python real_formulas.py
"""
from __future__ import annotations

import json
import math
import random
import statistics
from collections import Counter, defaultdict

import pandas as pd
import torch

from ablation import BOS, EOS, MAX_LEN, OPERATORS, PAD, Model, load_data, parse, standardize

torch.set_num_threads(4)

# Textbook formulas that are not in the AI-Feynman table.
REAL = {
    "pendulum period": "2*pi*sqrt(L/g)",
    "Kepler's third law": "sqrt(4*pi**2*a**3/(G*M))",
    "escape velocity": "sqrt(2*G*M/r)",
    "Schwarzschild radius": "2*G*M/c**2",
    "projectile range": "v**2*sin(2*theta)/g",
    "free fall height": "h0 - g*t**2/2",
    "Stefan-Boltzmann power": "sigma*A*T**4",
    "RC discharge": "V0*exp(-t/(R*C))",
    "radioactive decay": "N0*exp(-k*t)",
    "Arrhenius rate": "A*exp(-E/(R*T))",
    "Michaelis-Menten": "V*S/(K+S)",
    "drag force": "rho*v**2*C*A/2",
    "Reynolds number": "rho*v*L/mu",
    "logistic growth": "K/(1+(K-P)/P*exp(-r*t))",
    "lens formula": "u*f/(u-f)",
    "Carnot efficiency": "1 - Tc/Th",
}


def ngram_accuracy(train: list[list[int]], test: list[list[int]], order: int) -> float:
    """Predict each next token from the previous order-1 tokens, backing off when unseen."""
    tables = [defaultdict(Counter) for _ in range(order)]
    for seq in train:
        for i in range(1, len(seq)):
            for n in range(order):
                if i >= n:
                    tables[n][tuple(seq[i - n:i])][seq[i]] += 1
    hit = total = 0
    for seq in test:
        for i in range(1, len(seq)):
            for n in reversed(range(order)):
                context = tuple(seq[i - n:i]) if i >= n else None
                if context is not None and context in tables[n]:
                    hit += tables[n][context].most_common(1)[0][0] == seq[i]
                    break
            total += 1
    return hit / total


def unpad(rows) -> list[list[int]]:
    return [[t for t in row if t != PAD] for row in rows.tolist()]


def against_counting() -> None:
    pairs, _ = load_data("FeynmanEquations.csv")
    with open("ablation_results.json", encoding="utf-8") as f:
        runs = json.load(f)["runs"]
    scores = defaultdict(list)
    for run in runs:
        order = list(range(len(pairs)))
        random.Random(run["seed"]).shuffle(order)  # same split as ablation.run
        n_train, n_val = int(0.8 * len(order)), int(0.1 * len(order))
        train, test = unpad(pairs[order[:n_train]][:, 0]), unpad(pairs[order[n_train + n_val:]][:, 0])
        scores["transformer + JEPA"].append(run["jepa"]["token_accuracy"])
        scores["transformer"].append(run["baseline"]["token_accuracy"])
        for name, n in (("bigram counts", 2), ("trigram counts", 3)):
            scores[name].append(ngram_accuracy(train, test, n))
    print("## held-out Feynman equations, token accuracy over", len(runs), "splits")
    for name, values in scores.items():
        print(f"  {name:20} {statistics.mean(values):.3f} +/- {statistics.stdev(values):.3f}")


def renamed(formulas) -> list[list[str]]:
    return [standardize(parse(f), OPERATORS) for f in formulas]


def outside_the_dataset() -> None:
    known = renamed(pd.read_csv("FeynmanEquations.csv")["Formula"].dropna().astype(str))
    new = {name: tokens for name, tokens in zip(REAL, renamed(REAL.values())) if tokens not in known}
    print(f"\n## {len(new)} textbook formulas not in the table "
          f"({len(REAL) - len(new)} dropped: same structure as a training equation)")
    vocab = {"<PAD>": PAD, "<BOS>": BOS, "<EOS>": EOS}
    for tokens in known + list(new.values()):
        for t in tokens:
            vocab.setdefault(t, len(vocab))

    def ids(tokens):
        return ([BOS] + [vocab[t] for t in tokens] + [EOS])[:MAX_LEN]

    train = [ids(t) for t in known]
    test = [ids(t) for t in new.values()]
    for name, n in (("bigram counts", 2), ("trigram counts", 3)):
        print(f"  {name:20} {ngram_accuracy(train, test, n):.3f}")

    def padded(rows):
        return torch.tensor([r + [PAD] * (MAX_LEN - len(r)) for r in rows])

    x, y = padded(train), padded(test)
    accuracy, solved = [], []
    for seed in range(3):
        torch.manual_seed(seed)
        rng = random.Random(seed)
        model = Model(len(vocab))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
        order = list(range(len(x)))
        for _ in range(50):
            rng.shuffle(order)
            for i in range(0, len(order), 16):
                opt.zero_grad()
                model.lm_loss(x[order[i:i + 16]]).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            logits, target = model.lm(y)
            mask = target != PAD
            hit = (logits.argmax(-1) == target) & mask
            accuracy.append(hit.sum().item() / mask.sum().item())
            done = 0
            for seq in test:  # give the first half, let the model write the rest
                out = seq[: max(2, len(seq) // 2)]
                while len(out) < MAX_LEN and out[-1] != EOS:
                    step = model.head(model.encode(torch.tensor([out])))[0, -1]
                    out.append(int(step.argmax()))
                done += out == seq
            solved.append(done)
    print(f"  {'transformer':20} {statistics.mean(accuracy):.3f} +/- {statistics.stdev(accuracy):.3f}")
    print(f"  completed exactly from the first half: {solved} of {len(test)} (one number per seed)")
    assert not math.isnan(accuracy[0])


if __name__ == "__main__":
    against_counting()
    outside_the_dataset()
