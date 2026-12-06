# Distribution-Free Risk-Controlled Adaptive Evidence Acquisition for Hallucination-Resistant Small Language Models

Code accompanying the paper

> **A. Rahaman (2026).** *Distribution-Free Risk-Controlled Adaptive Evidence Acquisition for Hallucination-Resistant Small Language Models.*

A single script, `rcaea_v3_colab.py`, implements RC-AEA (prefix replay,
bounded-loss reduction of the selective risk, Hoeffding–Bentkus and betting
p-values, Pareto testing and Holm) and reproduces every table and figure of the
paper with fixed seeds. All results come from the simulator of Section 5.1; no
external data are used. The script also contains the protocol for real small
language models (Appendix B), which is switched off by default.

## Quick start

```bash
git clone https://github.com/asif1424/Distribution-Free-Risk.git
cd Distribution-Free-Risk
pip install -r requirements.txt
python rcaea_v3_colab.py
```

The full run takes about **2 minutes** on 2 CPU cores (about 5 minutes on a
standard Colab CPU). Tables are printed to the console and figures are saved
to `figures/`. In a notebook the figures are shown inline instead. The console
output of the verified run is in [`expected_output.txt`](expected_output.txt).

## What the script reproduces

| Console label | Content | Paper |
|---|---|---|
| UNIT CHECKS | Type-I error of the HB and WSR p-values at the null boundary | Section 5.2 |
| TABLE 0 | Simulator diagnostics: accuracy, AUROC, ECE after k passages | **Table 1** |
| TABLE 1, TABLE 2 (E1/E2) | Validity and efficiency at every risk level, with oracles | **Tables 2–3**, **Figures 1–2** |
| TABLE 2b | Paired comparison against best fixed-k under the same bound | **Table 4** |
| TABLE 3 (E3) | Effect of the calibration size n | **Table 5**, **Figure 3** |
| TABLE 4 (E4) | True risk of every stopping rule; non-monotonicity counts | **Table 9**, **Figures 4–5** |
| TABLE 5 (E5) | Value of adaptivity against confidence quality | **Table 6**, **Figure 6** |
| TABLE 6 (E6) | Distribution shift and re-calibration | **Table 7** |
| TABLE 7 (E7) | Minimum n to certify a zero-error policy vs the lower bound | **Table 8**, Proposition 2 |
| SANITY CHECK | Repeated-split evaluation on 4,000 simulated logs | Section 6.8 |
| `RUN_REAL_SLM` | Protocol for real SLM rollouts (HotpotQA, Qwen2.5-0.5B) | Appendix B (not run) |

## Using RC-AEA on your own logs

`rcaea_on_logs` and `rcaea_repeated_splits` apply the method to logged rollouts
of any model: an array `corr` of shape (N, K+1) with the correctness after
reading k = 0, …, K passages, and an array `score` of the same shape with the
model's confidence. See Section 6.8 and Appendix B of the paper.

```python
res = rcaea_repeated_splits(corr, score, alpha=0.10, risk="joint", family="union", reps=200)
```

## Real small language models (Appendix B)

Set `RUN_REAL_SLM = True` in the script to generate rollouts with
Qwen2.5-0.5B-Instruct on HotpotQA (distractor setting) and evaluate RC-AEA on
them. This needs a GPU and installs `transformers`, `datasets` and
`accelerate`. It was not run for the paper.

## Reproducibility

- All seeds are fixed, so the output is deterministic.
- Verified with Python 3.13, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0 and
  Matplotlib 3.11. Every number in Tables 1–9 and Section 6.8 matches the
  paper.

## Repository contents

| File | Description |
|---|---|
| `rcaea_v3_colab.py` | The script |
| `expected_output.txt` | Console output of the verified run |
| `figures/` | Figures 1–6 of the paper, as produced by the script |
| `requirements.txt` | Python dependencies |
| `CITATION.cff` | Citation metadata |
| `LICENSE` | MIT licence |

## Citation

```bibtex
@article{rahaman2026rcaea,
  author = {Rahaman, Asifur},
  title  = {Distribution-Free Risk-Controlled Adaptive Evidence Acquisition for Hallucination-Resistant Small Language Models},
  year   = {2026}
}
```

## Licence

MIT — see [`LICENSE`](LICENSE).
