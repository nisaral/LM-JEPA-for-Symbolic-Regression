# LM-JEPA for Symbolic Regression (GSoC 2026 test task, ML4SCI / SYMBA)

[![Stars](https://img.shields.io/github/stars/nisaral/LM-JEPA-for-Symbolic-Regression?style=flat)](https://github.com/nisaral/LM-JEPA-for-Symbolic-Regression/stargazers) [![Last commit](https://img.shields.io/github/last-commit/nisaral/LM-JEPA-for-Symbolic-Regression)](https://github.com/nisaral/LM-JEPA-for-Symbolic-Regression/commits/main) [![Issues](https://img.shields.io/github/issues/nisaral/LM-JEPA-for-Symbolic-Regression)](https://github.com/nisaral/LM-JEPA-for-Symbolic-Regression/issues) ![PyTorch](https://img.shields.io/badge/PyTorch-notebook-EE4C2C) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nisaral/LM-JEPA-for-Symbolic-Regression/blob/main/LM_JEPA_Symbolic_Regression_GSoC2026.ipynb)

**30-second quickstart:** click *Open in Colab* above and choose *Runtime → Run all* (dependencies install inside the notebook).

A single notebook, [`LM_JEPA_Symbolic_Regression_GSoC2026.ipynb`](LM_JEPA_Symbolic_Regression_GSoC2026.ipynb),
written for the ML4SCI SYMBA GSoC 2026 evaluation tasks:

- **Common Task 1.1:** preprocess and tokenize the AI-Feynman equations (`FeynmanEquations.csv`).
  Formulas are parsed with SymPy and converted to prefix (Polish) notation; vocabulary in `feynman_vocab.json`.
- **Specific Task 2.7:** train a small Transformer with an LLM-JEPA style objective
  (next-token loss + an embedding-space loss between two "views" of each equation: original
  variable names vs. standardized names `s_1, s_2, ...`), and compare with a plain Transformer LM.

## Does JEPA help? Not measurably here

Ten seeds, each with its own 80 / 10 / 10 split shared by both models (`python ablation.py`,
full output in [`ablation_results.json`](ablation_results.json)). Mean ± standard deviation:

| Metric (held-out equations) | LM-JEPA (λ = 0.5) | Baseline (no JEPA) | Difference per seed |
|---|---|---|---|
| Token accuracy | 0.431 ± 0.070 | 0.427 ± 0.069 | +0.004 ± 0.014 |
| Exact equation match | 0.000 | 0.000 | 0.000 |
| Perplexity (lower is better) | 14.8 ± 4.1 | 14.7 ± 3.8 | +0.1 ± 0.6 |

JEPA had the higher token accuracy on 5 of the 10 seeds. At this size (100 equations) there
is no evidence that the JEPA term helps, and neither model reproduces a held-out equation.
Both metrics are teacher-forced: the model sees the true previous tokens.

One limit of the data: after renaming variables, the 100 equations have only 89 distinct
structures, so some test structures also appear in training.

## Reality checks (`python real_formulas.py`)

**Against counting**, same ten splits, token accuracy:

| Model | Held-out Feynman equations |
|---|---|
| Trigram counts | 0.454 ± 0.051 |
| Transformer + JEPA | 0.431 ± 0.070 |
| Transformer | 0.427 ± 0.068 |
| Bigram counts | 0.368 ± 0.049 |

The Transformer does not beat a trigram count here.

**Outside the table:** 15 textbook formulas (pendulum period, escape velocity, RC discharge, ...),
with models trained on all 100 equations in renamed-variable form. Token accuracy: Transformer
(no JEPA, 3 seeds) 0.497 ± 0.012, trigram 0.456, bigram 0.379. Given the first half of a formula,
it completed none of the 15 exactly. The formulas were picked by hand, so read this as a smoke test.

**What it cannot do:** the model only ever sees formula tokens. It takes no measurements, so it
cannot yet recover an equation from data, which is what symbolic regression means.

## The notebook

Model: pre-LN Transformer, d_model 128, 4 layers, 4 heads; JEPA predictor MLP; 50 epochs,
LR 3e-4. Its saved outputs are a single run on one split (token accuracy 0.449 with JEPA,
0.422 without), a gap the ten-seed run above does not reproduce. The notebook also renames
`pi` as a variable in the second view; `ablation.py` fixes that.

## Files

| File | What |
|---|---|
| `LM_JEPA_Symbolic_Regression_GSoC2026.ipynb` | Full pipeline with outputs |
| `ablation.py` | The with/without-JEPA comparison over several seeds, as a script |
| `real_formulas.py` | Comparison with n-gram counts, and unseen textbook formulas |
| `FeynmanEquations.csv` | AI-Feynman equation table (Udrescu & Tegmark, 2019) |
| `feynman_vocab.json` | Token vocabulary |
| `lm_jepa_symbolic_regression.pt` | Saved checkpoint (PyTorch pickle; load only if you trust it) |
| `*.png` | Tokenization stats, training curves, embedding PCA |

## Run

```bash
pip install -r requirements.txt
python ablation.py                       # 10 seeds; took about 10 minutes on a desktop CPU
python ablation.py --seeds 2 --epochs 5  # quick check
```

Or open the notebook in Jupyter or Colab and run all cells (it installs its own dependencies:
torch, pandas, numpy, matplotlib, seaborn, scikit-learn, sympy, tqdm). A GPU is optional;
the model is small.

## Next steps

- Symbolic-equivalence accuracy on free-running generation (SymPy `simplify(a - b) == 0`), and a sweep over λ.
- Larger synthetic pre-training set; EMA target encoder; conditioning on numeric data points.
- Compare against a standard symbolic-regression baseline (e.g. PySR).

## Contributing / Help wanted

Contributions are welcome, including small ones. The equivalence metric and the PySR baseline under Next steps are well-scoped starter tasks. Look for [good first issue](https://github.com/nisaral/LM-JEPA-for-Symbolic-Regression/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) and [help wanted](https://github.com/nisaral/LM-JEPA-for-Symbolic-Regression/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) issues, read [CONTRIBUTING.md](CONTRIBUTING.md), and open an issue if you want to discuss an idea first.

## References

- Udrescu & Tegmark (2019), *AI Feynman: a Physics-Inspired Method for Symbolic Regression*, arXiv:1905.11481
- Huang, LeCun & Balestriero (2025), *LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures*, arXiv:2509.14252

## License

[MIT](LICENSE)
