# -*- coding: utf-8 -*-
"""rcaea_v3_colab.py

Code for the paper

    "Distribution-Free Risk-Controlled Adaptive Evidence Acquisition for
    Hallucination-Resistant Small Language Models" (RC-AEA)

Reproduces every table and figure of the paper with fixed seeds:

    p-value unit checks                                  Section 5.2
    simulator diagnostics                                Table 1
    validity and efficiency across risk levels (E1/E2)   Tables 2-3, Figures 1-2
    paired comparison against best fixed-k               Table 4
    effect of the calibration size (E3)                  Table 5, Figure 3
    non-monotone risk (E4)                               Table 9, Figures 4-5
    confidence quality (E5)                              Table 6, Figure 6
    distribution shift and re-calibration (E6)           Table 7
    calibration-size lower bound (E7)                    Table 8
    held-out evaluation on logged rollouts               Section 6.8
    protocol for real small language models              Appendix B (off by default)

Usage:
    python rcaea_v3_colab.py

Figures are saved to the folder FIG_DIR (default "figures"); set FIG_DIR to an
empty string to show them interactively instead. In a notebook they are shown
inline. To run the real-SLM protocol of Appendix B, set RUN_REAL_SLM = True
(needs a GPU and downloads Qwen2.5-0.5B-Instruct and HotpotQA).

Console labels: the program's TABLE 0, 1, 2, 2b, 3, 4, 5, 6, 7 are Tables 1,
2-3, 2-3, 4, 5, 9, 6, 7, 8 of the paper.
"""

import os

import matplotlib

FIG_DIR = os.environ.get("FIG_DIR", "figures")
_IN_NOTEBOOK = False
try:                                         # inline figures in notebooks
    get_ipython().run_line_magic("matplotlib", "inline")  # noqa: F821
    _IN_NOTEBOOK = True
except NameError:
    if FIG_DIR:
        matplotlib.use("Agg")

import time
from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import binom, rankdata

try:
    from IPython.display import display
except ImportError:
    display = print

#  experimental settings (fixed before looking at any result)
TRIALS = 500          # independent calibration draws per setting
TRIALS_SWEEP = 200    # draws per point in the confidence-quality sweep
N_CAL = 2000          # default calibration size
POP_N = 1_000_000     # Monte Carlo queries for population ("true") metrics
POP_N_AUX = 400_000   # population size for auxiliary simulators
DELTA = 0.10          # guarantee: P( R(lambda_hat) > alpha ) <= DELTA
NU = 0.25             # objective J = abstention + NU * normalised retrieval cost
SPLIT_FRAC = 0.30     # Pareto testing: share of calibration data used only for ordering
WSR_C = 0.5           # WSR betting fraction cap (wealth factor never below 1 - WSR_C)

ALPHAS_J = [0.05, 0.10, 0.15, 0.20]         # joint-risk targets
ALPHAS_S = [0.10, 0.15, 0.20, 0.25]         # selective-risk targets
CAL_SIZES = [300, 500, 1000, 2000, 5000]
HEURISTIC = (0.90, 0.90)                    # hand-set (threshold, lambda_a), not certified
N_RECAL = 500                               # fresh labelled queries after a shift

pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda x: f"{x:.3f}")

COLOR = {"RC-AEA+ (adaptive U fixed-k, Pareto-WSR)": "#c0392b", "RC-AEA (Pareto-HB)": "#2a78d6", "RC-AEA (Pareto-WSR)": "#0b3f8a", "RC-AEA (Holm-HB)": "#8bb8ec",
         "Naive ERM": "#eb6834", "Best fixed-k (Pareto-HB)": "#7a4fc9", "Best fixed-k (Pareto-WSR)": "#4b2a8a",
         "Static-K (Pareto-HB)": "#1baf7a", "Closed-book (Pareto-HB)": "#eda100",
         "Uncertified heuristic": "#e87ba4"}
MARKER = {k: m for k, m in zip(COLOR, ["*", "o", "o", "o", "s", "P", "P", "^", "D", "v"])}
INK, MUTED, GRIDC = "#2b2b2b", "#6b6b66", "#e4e3de"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 120,
})
_T0 = time.time()


def log(msg):
    print(f"[{time.time() - _T0:6.0f}s] {msg}", flush=True)


def show_figure(fig, name):
    """Show the figure inline in a notebook; otherwise save it to FIG_DIR."""
    if FIG_DIR and not _IN_NOTEBOOK:
        os.makedirs(FIG_DIR, exist_ok=True)
        path = os.path.join(FIG_DIR, name + ".png")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"[figure] saved {path}")
    plt.show()
    plt.close(fig)


def section(title):
    print("\n" + "=" * 112 + f"\n{title}\n" + "=" * 112)

"""## SIMULATOR: A SMALL LM READING K RANKED PASSAGES ONE AT A TIME (Section 5.1)"""

@dataclass(frozen=True)
class Sim:
    """Query difficulty d ~ Beta(a_d, b_d); latent log-odds z_0 = w0 - w1 d + N(0, s0^2).
    Passage k is gold w.p. g0 (1-d) rho^(k-1) (z += gamma_g), a distractor w.p.
    q0 (0.5+d) (z -= gamma_d), otherwise irrelevant (z += N(0, s_irr^2)).
    Correct after k passages iff U < sigmoid(z_k), one U per query.
    Confidence S_k = sigmoid(kappa1 z_k + kappa2 |z_k| + b + N(0, s_eps^2)):
    kappa2, b > 0 -> over-confident; larger s_eps -> less informative (lower AUROC)."""
    K: int = 6
    a_d: float = 2.0
    b_d: float = 2.0
    w0: float = 1.5
    w1: float = 3.0
    s0: float = 1.0
    g0: float = 0.75
    rho: float = 0.85
    q0: float = 0.12
    gamma_g: float = 2.5
    gamma_d: float = 2.5
    s_irr: float = 0.3
    kappa1: float = 0.6
    kappa2: float = 0.3
    b: float = 0.3
    s_eps: float = 1.5


SIM_REAL = Sim()                                                  # main study
SIM_OPT = replace(SIM_REAL, kappa1=1.0, kappa2=0.5, s_eps=0.5)    # v1 settings, comparison only


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, cfg, rng):
    """n full rollouts: corr (n, K+1) in {0,1}, score (n, K+1) in (0,1); column k = after k passages."""
    K = cfg.K
    d = rng.beta(cfg.a_d, cfg.b_d, n)
    z = np.empty((n, K + 1))
    z[:, 0] = cfg.w0 - cfg.w1 * d + rng.normal(0.0, cfg.s0, n)
    q = np.clip(cfg.q0 * (0.5 + d), 0.0, 1.0)
    for k in range(1, K + 1):
        g = np.clip(cfg.g0 * (1.0 - d) * cfg.rho ** (k - 1), 0.0, 1.0)
        u = rng.random(n)
        gold = u < g
        distractor = (~gold) & (u < g + q)
        step = np.where(gold, cfg.gamma_g, np.where(distractor, -cfg.gamma_d, rng.normal(0.0, cfg.s_irr, n)))
        z[:, k] = z[:, k - 1] + step
    corr = (rng.random(n)[:, None] < sigmoid(z)).astype(float)
    score = sigmoid(cfg.kappa1 * z + cfg.kappa2 * np.abs(z) + cfg.b + rng.normal(0.0, cfg.s_eps, z.shape))
    return corr, score


def auroc(y, s):
    """Area under the ROC curve (Mann-Whitney, ties averaged)."""
    y = np.asarray(y, bool)
    r = rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ece(y, s, bins=15):
    """Expected calibration error, equal-width bins."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    idx = np.minimum((s * bins).astype(int), bins - 1)
    return sum((idx == b_).mean() * abs(y[idx == b_].mean() - s[idx == b_].mean())
               for b_ in range(bins) if (idx == b_).any())

"""## Policy grid: stopping rules × answer thresholds (Section 3; Section 4.4, Variants)"""

LA = np.linspace(0.0, 1.0, 21)
THR_VALUES = np.linspace(0.50, 0.98, 13)


def make_rows(K):
    return [("fix", 0)] + [("thr", float(v)) for v in THR_VALUES] + [("fix", K)] + [("fix", k) for k in range(1, K)]


def row_label(r, K):
    kind, v = r
    if kind == "thr":
        return f"thr {v:.2f}"
    return "closed-book" if v == 0 else ("always K" if v == K else f"fixed k={v}")


def family_masks(rows, K, n_cols=len(LA)):
    """Boolean masks over the (rows x columns) grid for each policy family."""
    R = len(rows)
    adaptive = np.array([kind == "thr" or v in (0, K) for kind, v in rows])   # RC-AEA family (thr + 2 degenerate)
    fixed = np.array([kind == "fix" for kind, v in rows])                     # read exactly k, k = 0..K
    static = np.array([kind == "fix" and v == K for kind, v in rows])
    closed = np.array([kind == "fix" and v == 0 for kind, v in rows])
    full = lambda m: np.repeat(m[:, None], n_cols, axis=1)
    return {"adaptive": full(adaptive), "fixed": full(fixed), "union": full(adaptive | fixed),
            "static": full(static), "closed": full(closed)}


K_SIM = SIM_REAL.K
ROWS = make_rows(K_SIM)
ROWLAB = [row_label(r, K_SIM) for r in ROWS]
MASK = family_masks(ROWS, K_SIM)
THR_IDX = np.flatnonzero(MASK["adaptive"][:, 0])        # rows plotted as the adaptive surface
GRID_ADAPTIVE = int(MASK["adaptive"].sum())
HEUR_IDX = (ROWS.index(("thr", float(THR_VALUES[np.argmin(abs(THR_VALUES - HEURISTIC[0]))]))),
            int(np.argmin(abs(LA - HEURISTIC[1]))))
print(f"RC-AEA v3 | trials={TRIALS}, n_cal={N_CAL}, delta={DELTA}, nu={NU}, "
      f"adaptive grid={GRID_ADAPTIVE} configs, all rows={len(ROWS)}x{len(LA)}")

"""## Prefix replay: EVALUATE EVERY POLICY FROM ONE ROLLOUT (Lemma 1, Section 4.1)"""

def stopping_times(score, rows):
    """Stopping time T (n, R) of every stopping rule.  Exact because the ranked
    passage list is fixed in advance: stopping never changes what comes next."""
    n, K = score.shape[0], score.shape[1] - 1
    T = np.empty((n, len(rows)), dtype=int)
    for i, (kind, v) in enumerate(rows):
        if kind == "fix":
            T[:, i] = min(int(v), K)
        else:
            hit = score >= v
            T[:, i] = np.where(hit.any(1), hit.argmax(1), K)
    return T


def replay_stats(corr, score, rows, lam_a=LA, cost_steps=None, per_sample=False):
    """Sample means for every policy, shape (R, C):
       aw = mean 1{ans}1{wrong} (empirical joint risk), a = answer rate, c = normalised cost.
    per_sample=True also returns ANS (n, R, C) bool and W (n, R) wrong-indicator,
    needed by the WSR p-value."""
    corr, score = np.asarray(corr, float), np.asarray(score, float)
    n, K = score.shape[0], score.shape[1] - 1
    steps = np.ones(K) if cost_steps is None else np.asarray(cost_steps, float)
    cum = np.r_[0.0, np.cumsum(steps)]
    cum = cum / cum[-1] if cum[-1] > 0 else cum
    T = stopping_times(score, rows)
    idx = np.arange(n)
    R, C = len(rows), len(lam_a)
    aw, a, c = np.empty((R, C)), np.empty((R, C)), np.empty((R, C))
    if per_sample:
        ANS, W = np.empty((n, R, C), bool), np.empty((n, R))
    for i in range(R):
        sT, wT = score[idx, T[:, i]], 1.0 - corr[idx, T[:, i]]
        ans = sT[:, None] >= lam_a[None, :]
        a[i], aw[i], c[i] = ans.mean(0), (ans * wT[:, None]).mean(0), cum[T[:, i]].mean()
        if per_sample:
            ANS[:, i], W[:, i] = ans, wT
    return (aw, a, c, ANS, W) if per_sample else (aw, a, c)

"""## Bounded losses (Proposition 1) and valid $p$-values: Hoeffding–Bentkus and WSR betting (Sections 4.2–4.3)"""

def test_loss(aw_or_ans, w_or_a, alpha, risk, per_sample=False):
    """[0,1]-bounded loss whose mean exceeds alpha iff the null 'risk > alpha' holds.
    means      : test_loss(aw, a, ...)          -> mean loss
    per sample : test_loss(ans, wrong, ..., True) -> loss of each query."""
    if per_sample:
        ans, wrong = aw_or_ans, w_or_a
        return ans * wrong if risk == "joint" else ans * (wrong - alpha) + alpha
    aw, a = aw_or_ans, w_or_a
    return aw if risk == "joint" else aw - alpha * a + alpha


def _kl_bernoulli(x, y):
    x = np.clip(x, 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.where(x > 0, x * np.log(x / y), 0.0) + np.where(x < 1, (1 - x) * np.log((1 - x) / (1 - y)), 0.0))


def hb_pvalue(lbar, n, alpha):
    """Hoeffding-Bentkus p-value for H: E[L] > alpha, L in [0,1] (Bates et al. 2021)."""
    lbar = np.asarray(lbar, float)
    p_h = np.exp(-n * _kl_bernoulli(np.minimum(lbar, alpha), alpha))
    p_b = np.e * binom.cdf(np.ceil(n * lbar - 1e-9), n, alpha)
    return np.minimum(np.minimum(p_h, p_b), 1.0)


def wsr_pvalue(L, alpha, delta=DELTA, c=WSR_C):
    """Waudby-Smith-Ramdas betting p-value for H: E[L] >= alpha, L in [0,1].
    Wealth K_t = prod_{i<=t} (1 + lam_i (alpha - L_i)) is a nonnegative supermartingale
    under H for predictable lam_i in [0, c/(1-alpha)], so p = 1 / max_t K_t is valid
    (Ville's inequality).  lam_i uses the WSR predictable plug-in variance.
    L : (n,) or (n, m) array of per-query losses (columns tested separately)."""
    L = np.asarray(L, float)
    if L.ndim == 1:
        L = L[:, None]
    n = L.shape[0]
    t = np.arange(1, n + 1)[:, None]
    mu = (0.5 + np.cumsum(L, 0)) / (t + 1)
    sig2_prev = (0.25 + np.vstack([np.zeros((1, L.shape[1])), np.cumsum((L - mu) ** 2, 0)[:-1]])) / t
    lam = np.minimum(np.sqrt(2 * np.log(1 / delta) / (n * sig2_prev)), c / (1 - alpha))
    logK = np.cumsum(np.log1p(lam * (alpha - L)), 0)
    return np.minimum(1.0, np.exp(-np.maximum(logK.max(0), 0.0)))

"""## Holm, Pareto testing and selection (Section 4.4, Algorithm 1); compared methods (Section 5.2)"""

def holm(p, delta):
    """Holm step-down; FWER <= delta.  p: 1-D array."""
    m = p.size
    order = np.argsort(p, kind="stable")
    ok = p[order] <= delta / (m - np.arange(m))
    k = m if ok.all() else int(np.argmin(ok))
    rej = np.zeros(m, bool)
    rej[order[:k]] = True
    return rej


def pareto_sequence(p1, J1, a1, mask):
    """Testing order learned on split 1 (Pareto testing, Laufer-Goldshtein et al. 2023):
    walk configurations from most to least certain (ascending split-1 p-value) and keep
    each one that improves the best split-1 objective so far.  Returns flat indices."""
    p1, J1, a1, m = p1.ravel(), J1.ravel(), a1.ravel(), mask.ravel()
    cand = np.flatnonzero(m & (a1 > 0) & (J1 < 1.0))
    cand = cand[np.lexsort((J1[cand], p1[cand]))]
    front, best = [], np.inf
    for f in cand:
        if J1[f] < best:
            front.append(f); best = J1[f]
    return np.array(front, dtype=int)


def make_stats(aw, a, c, n, alpha, risk, ANS=None, W=None):
    """Bundle the statistics `select` needs for one (risk, alpha) target."""
    emp = aw if risk == "joint" else np.where(a > 0, aw / np.maximum(a, 1e-12), 0.0)
    return {"l": test_loss(aw, a, alpha, risk), "a": a, "c": c, "emp": emp, "n": n,
            "risk": risk, "ANS": ANS, "W": W}


def select(full, alpha, procedure, bound, mask, split=None, delta=DELTA, nu=NU):
    """Certify, then deploy the certified policy with the smallest estimated
    J = (1 - answer rate) + nu * cost.  Returns (row, col) or None (= always abstain, J = 1).
      'pareto' : order on split 1 (HB p-values), fixed-sequence tests at level delta on split 2
                 with the chosen bound ('hb' or 'wsr')                         -> valid
      'holm'   : HB p-values on all n points, Holm over the masked grid         -> valid
      'naive'  : empirical risk <= alpha                                        -> NOT valid"""
    J = (1.0 - full["a"]) + nu * full["c"]
    certified = np.zeros(J.shape, bool)
    if procedure == "naive":
        certified = (full["emp"] <= alpha) & mask
    elif procedure == "holm":
        p = hb_pvalue(full["l"], full["n"], alpha)
        certified[mask] = holm(p[mask], delta)
    elif procedure == "pareto":
        s1, s2 = split
        p1 = hb_pvalue(s1["l"], s1["n"], alpha)
        order = pareto_sequence(p1, (1.0 - s1["a"]) + nu * s1["c"], s1["a"], mask)
        if order.size:
            if bound == "hb":
                p2 = hb_pvalue(s2["l"].ravel()[order], s2["n"], alpha)
            else:
                r, cidx = np.unravel_index(order, J.shape)
                L2 = test_loss(s2["ANS"][:, r, cidx], s2["W"][:, r], alpha, s2["risk"], per_sample=True)
                p2 = wsr_pvalue(L2, alpha, delta)
            k = order.size if (p2 <= delta).all() else int(np.argmin(p2 <= delta))
            certified.flat[order[:k]] = True              # stop at the first non-rejection
    else:
        raise ValueError(procedure)
    if not certified.any():
        return None
    Jc = np.where(certified, J, np.inf)
    best = np.unravel_index(np.argmin(Jc), J.shape)
    return None if Jc[best] >= 1.0 else (int(best[0]), int(best[1]))


# name: (procedure, bound, family mask)
METHODS = {
    "RC-AEA (Pareto-HB)": ("pareto", "hb", MASK["adaptive"]),
    "RC-AEA (Pareto-WSR)": ("pareto", "wsr", MASK["adaptive"]),
    "RC-AEA (Holm-HB)": ("holm", "hb", MASK["adaptive"]),
    "RC-AEA+ (adaptive U fixed-k, Pareto-WSR)": ("pareto", "wsr", MASK["union"]),
    "Naive ERM": ("naive", None, MASK["adaptive"]),
    "Best fixed-k (Pareto-HB)": ("pareto", "hb", MASK["fixed"]),
    "Best fixed-k (Pareto-WSR)": ("pareto", "wsr", MASK["fixed"]),
    "Static-K (Pareto-HB)": ("pareto", "hb", MASK["static"]),
    "Closed-book (Pareto-HB)": ("pareto", "hb", MASK["closed"]),
}

"""## Population truth, oracles, repeated calibration and summaries (Section 5.2)"""

def population(cfg, N=POP_N, seed=12345, chunk=100_000):
    """Monte Carlo estimate of the true joint risk, selective risk, answer rate and
    cost of every policy, with Monte Carlo standard errors."""
    rng = np.random.default_rng(seed)
    reps = max(N // chunk, 1)
    AW, A, C = (np.zeros((len(ROWS), len(LA))) for _ in range(3))
    for _ in range(reps):
        aw, a, c = replay_stats(*simulate(chunk, cfg, rng), ROWS)
        AW += aw; A += a; C += c
    AW, A, C = AW / reps, A / reps, C / reps
    total = reps * chunk
    with np.errstate(divide="ignore", invalid="ignore"):
        RS = np.where(A > 0, AW / A, 0.0)
        se_s = np.where(A > 0, np.sqrt(RS * (1 - RS) / np.maximum(A * total, 1)), 0.0)
    return {"RJ": AW, "RS": RS, "A": A, "C": C, "N": total,
            "se_J": np.sqrt(AW * (1 - AW) / total), "se_S": se_s}


def evaluate(pop, sel):
    """True metrics of the deployed policy (None = always abstain)."""
    if sel is None:
        return dict(RJ=0.0, RS=0.0, abst=1.0, cost=0.0)
    i, j = sel
    return dict(RJ=pop["RJ"][i, j], RS=pop["RS"][i, j], abst=1 - pop["A"][i, j], cost=pop["C"][i, j])


def oracle(pop, alpha, risk, mask):
    """Best objective among policies in `mask` whose TRUE risk is <= alpha."""
    R = pop["RJ"] if risk == "joint" else pop["RS"]
    J = np.where(mask & (R <= alpha), (1 - pop["A"]) + NU * pop["C"], np.inf)
    i = np.unravel_index(np.argmin(J), J.shape)
    if not np.isfinite(J[i]) or J[i] >= 1.0:
        return dict(RJ=0.0, RS=0.0, abst=1.0, cost=0.0)
    return evaluate(pop, i)


def run_trials(cfg_cal, pop_eval, n, targets, trials, seed, methods=METHODS):
    """Repeat `trials` times: draw n calibration rollouts from cfg_cal, calibrate every
    method for every (risk, alpha) target, record the TRUE metrics under pop_eval.
    All methods share each draw (common random numbers)."""
    rng = np.random.default_rng(seed)
    out = {t: {m: [] for m in list(methods) + ["Uncertified heuristic"]} for t in targets}
    n1 = int(round(SPLIT_FRAC * n)); n2 = n - n1
    for _ in range(trials):
        corr, score = simulate(n, cfg_cal, rng)
        r1 = replay_stats(corr[:n1], score[:n1], ROWS)                     # i.i.d.: first n1 = split 1
        aw2, a2, c2, ANS2, W2 = replay_stats(corr[n1:], score[n1:], ROWS, per_sample=True)
        rf = tuple((n1 * x1 + n2 * x2) / n for x1, x2 in zip(r1, (aw2, a2, c2)))
        for (risk, alpha) in targets:
            full = make_stats(*rf, n, alpha, risk)
            s1 = make_stats(*r1, n1, alpha, risk)
            s2 = make_stats(aw2, a2, c2, n2, alpha, risk, ANS2, W2)
            for name, (proc, bound, mask) in methods.items():
                out[(risk, alpha)][name].append(evaluate(pop_eval, select(full, alpha, proc, bound, mask, (s1, s2))))
            out[(risk, alpha)]["Uncertified heuristic"].append(evaluate(pop_eval, HEUR_IDX))
    return {t: {m: pd.DataFrame(v) for m, v in d.items()} for t, d in out.items()}


def clopper_pearson(k, n, level=0.95):
    """Exact two-sided binomial interval, in %."""
    lo = 0.0 if k == 0 else beta_dist.ppf((1 - level) / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta_dist.ppf(1 - (1 - level) / 2, k + 1, n - k)
    return 100 * lo, 100 * hi


def summarise(res, risk, alpha):
    """Per method: violation frequency with exact 95% CI, risk distribution, size of
    violations, the other risk, abstention, cost and objective J."""
    key, other = ("RJ", "RS") if risk == "joint" else ("RS", "RJ")
    rows = {}
    for name, df in res.items():
        R = df[key].to_numpy()
        k = int((R > alpha).sum())
        lo, hi = clopper_pearson(k, len(R))
        rows[name] = {"viol %": 100 * k / len(R), "CI lo": lo, "CI hi": hi, "mean R": R.mean(),
                      "R q90": np.quantile(R, 0.9), "mean excess": np.maximum(R - alpha, 0).mean(),
                      f"mean {other}": df[other].mean(), "abstention": df["abst"].mean(),
                      "cost": df["cost"].mean(), "J": (df["abst"] + NU * df["cost"]).mean()}
    return pd.DataFrame(rows).T


def add_oracles(tab, pop, alpha, risk):
    key, other = ("RJ", "RS") if risk == "joint" else ("RS", "RJ")
    for nm, fam in (("Oracle (adaptive U fixed-k)", "union"), ("Oracle (adaptive)", "adaptive"),
                    ("Oracle (best fixed-k)", "fixed"), ("Oracle (static-K)", "static")):
        o = oracle(pop, alpha, risk, MASK[fam])
        tab.loc[nm, ["mean R", f"mean {other}", "abstention", "cost", "J"]] = \
            [o[key], o[other], o["abst"], o["cost"], o["abst"] + NU * o["cost"]]
    return tab

"""## Validation of the $p$-values (Section 5.2)"""

section("UNIT CHECKS: p-values are valid (type-I error <= nominal) on Bernoulli data at the null boundary")
_rng = np.random.default_rng(7)
for _al in (0.05, 0.10):
    _L = (_rng.random((400, 4000)) < _al).astype(float)          # 4000 datasets of n=400, mean exactly alpha
    _hb = (hb_pvalue(_L.mean(0), 400, _al) <= DELTA).mean()
    _ws = (wsr_pvalue(_L, _al) <= DELTA).mean()
    print(f"alpha={_al:.2f}: P(p_HB <= {DELTA}) = {_hb:.4f}   P(p_WSR <= {DELTA}) = {_ws:.4f}   (must be <= {DELTA})")
_y = np.r_[np.ones(50), np.zeros(50)]
assert abs(auroc(_y, np.r_[np.ones(50), np.zeros(50)]) - 1.0) < 1e-12
assert abs(auroc(_y, np.ones(100)) - 0.5) < 1e-12
print("AUROC checks passed.")

"""## Simulator diagnostics (Table 1)"""

section("TABLE 0: simulator diagnostics -- accuracy, confidence AUROC and ECE after k passages")
diag = {}
for name, cfg in (("realistic (main)", SIM_REAL), ("optimistic (v1)", SIM_OPT)):
    c0, s0 = simulate(200_000, cfg, np.random.default_rng(0))
    diag[name] = pd.DataFrame({"accuracy": c0.mean(0),
                               "AUROC(score)": [auroc(c0[:, k], s0[:, k]) for k in range(cfg.K + 1)],
                               "ECE(score)": [ece(c0[:, k], s0[:, k]) for k in range(cfg.K + 1)],
                               "mean score": s0.mean(0)},
                              index=pd.Index(range(cfg.K + 1), name="k")).T
display(pd.concat(diag).round(3))
print("Accuracy saturates near k=4, so reading fewer passages can be as good as reading all K;\n"
      "this is why the best fixed-k baseline (not only always-K) is needed for an honest comparison.")

"""## Population metrics and Monte Carlo error (Section 5.2, Ground truth)"""

log("population metrics, realistic simulator")
POP = population(SIM_REAL)
print(f"Monte Carlo size {POP['N']:,}: max s.e. of true joint risk = {POP['se_J'].max():.5f}; "
      f"max s.e. of true selective risk (answer rate >= 5%) = {POP['se_S'][POP['A'] >= 0.05].max():.5f}")

"""## Validity and efficiency across risk levels (Section 6.1; Tables 2 and 3)"""

TARGETS = [("joint", a) for a in ALPHAS_J] + [("selective", a) for a in ALPHAS_S]
log(f"E1/E2  {TRIALS} calibration draws x {len(TARGETS)} targets")
RES = run_trials(SIM_REAL, POP, N_CAL, TARGETS, TRIALS, seed=101)

for risk, alphas, tag in (("joint", ALPHAS_J, "TABLE 1 (E1): JOINT risk  R_J = P(answer & wrong)"),
                          ("selective", ALPHAS_S, "TABLE 2 (E2): SELECTIVE risk  R_S = P(wrong | answer)")):
    section(f"{tag} | trials={TRIALS}, n={N_CAL}, delta={DELTA}, realistic simulator\n"
            "viol % = P(true risk > alpha) with exact 95% CI; mean excess = E[(R - alpha)+]; J = abstention + nu*cost")
    display(pd.concat({f"alpha={al:.2f}": add_oracles(summarise(RES[(risk, al)], risk, al), POP, al, risk)
                       for al in alphas}).round(3))

"""## Paired comparison against best fixed-$k$ (Section 6.2; Table 4)"""

#  Table 2b: head-to-head, adaptive vs best fixed-k under the same bound
section("TABLE 2b: value of adaptivity -- method minus best fixed-k (same bound), paired over calibration draws\n"
        "negative = RC-AEA better; 'P(RC-AEA better)' counts draws with strictly lower J")
rows2b = []
for risk, alphas in (("joint", ALPHAS_J), ("selective", ALPHAS_S)):
    for al in alphas:
        for bnd, a_name in (("HB", "RC-AEA (Pareto-HB)"), ("WSR", "RC-AEA (Pareto-WSR)"),
                            ("WSR", "RC-AEA+ (adaptive U fixed-k, Pareto-WSR)")):
            A_ = RES[(risk, al)][a_name]
            B_ = RES[(risk, al)][f"Best fixed-k (Pareto-{bnd})"]
            dJ = (A_["abst"] + NU * A_["cost"]) - (B_["abst"] + NU * B_["cost"])
            rows2b.append({"risk": risk, "alpha": f"{al:.2f}", "method": a_name.split(" (")[0], "bound": bnd,
                           "d abstention": (A_["abst"] - B_["abst"]).mean(), "d cost": (A_["cost"] - B_["cost"]).mean(),
                           "d J": dJ.mean(), "d J s.e.": dJ.std(ddof=1) / np.sqrt(len(dJ)),
                           "P(RC-AEA better)": (dJ < 0).mean()})
display(pd.DataFrame(rows2b).set_index(["risk", "alpha", "method", "bound"]).round(4))

r"""## Deployed risk at $\alpha=0.10$ (Figure 1)"""

#  Figure 1: deployed risk at alpha = 0.10
FIG_METHODS = ["RC-AEA+ (adaptive U fixed-k, Pareto-WSR)", "RC-AEA (Pareto-HB)", "RC-AEA (Pareto-WSR)", "RC-AEA (Holm-HB)", "Naive ERM",
               "Best fixed-k (Pareto-HB)", "Static-K (Pareto-HB)"]
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), sharey=True)
for ax, (risk, key) in zip(axes, (("joint", "RJ"), ("selective", "RS"))):
    data = [RES[(risk, 0.10)][m][key].to_numpy() for m in FIG_METHODS]
    kw = dict(widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1.2))
    try:
        bp = ax.boxplot(data, orientation="horizontal", **kw)
    except TypeError:                                    # matplotlib < 3.10
        bp = ax.boxplot(data, vert=False, **kw)
    for patch, m in zip(bp["boxes"], FIG_METHODS):
        patch.set_facecolor(COLOR[m]); patch.set_alpha(0.85); patch.set_edgecolor("white")
    ax.axvline(0.10, color=INK, ls="--", lw=1)
    ax.set_xlabel(f"true {risk} risk of deployed policy"); ax.set_title(f"{risk} risk, alpha = 0.10", fontsize=9)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(1, len(FIG_METHODS) + 1)); axes[0].set_yticklabels(FIG_METHODS); axes[0].invert_yaxis()
#fig.suptitle(f"Figure 1. Deployed risk over {TRIALS} calibration draws (dashed: target)", fontsize=9, x=0.01, ha="left")

fig.suptitle(f"Deployed risk over {TRIALS} calibration draws (dashed: target)", fontsize=9)

plt.tight_layout(); show_figure(fig, "figure1_deployed_risk")

"""## Efficiency against the risk level (Figure 2)"""

# Figure 2: efficiency vs alpha (both risks)
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.1))
for ax, (risk, alphas) in zip(axes, (("joint", ALPHAS_J), ("selective", ALPHAS_S))):
    for m in ["RC-AEA+ (adaptive U fixed-k, Pareto-WSR)", "RC-AEA (Pareto-WSR)", "Best fixed-k (Pareto-WSR)",
              "Static-K (Pareto-HB)"]:
        ax.plot(alphas, [summarise(RES[(risk, al)], risk, al).loc[m, "J"] for al in alphas],
                color=COLOR[m], marker=MARKER[m], ms=5, label=m)
    for fam, ls in (("union", ":"), ("fixed", "-.")):
        ax.plot(alphas, [(lambda o: o["abst"] + NU * o["cost"])(oracle(POP, al, risk, MASK[fam])) for al in alphas],
                color=MUTED, ls=ls, lw=1.3, label=f"Oracle ({'adaptive U fixed-k' if fam == 'union' else 'best fixed-k'})")
    ax.set_xlabel(f"{risk} risk level alpha"); ax.set_ylabel("objective J (lower is better)"); ax.set_xticks(alphas)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.13))
#fig.suptitle("Figure 2. Efficiency vs risk level", fontsize=9, x=0.01, y=1.2, ha="left")

fig.suptitle("Efficiency vs risk level", fontsize=9, y=1.2)

plt.tight_layout(); show_figure(fig, "figure2_efficiency_vs_alpha")

"""## Effect of the calibration size (Section 6.3; Table 5, Figure 3)"""

E3 = {}
for j, n in enumerate(CAL_SIZES):
    log(f"E3  n = {n}")
    r = run_trials(SIM_REAL, POP, n, [("joint", 0.10), ("selective", 0.10)], TRIALS, seed=300 + j)
    E3[n] = {risk: summarise(r[(risk, 0.10)], risk, 0.10) for risk in ("joint", "selective")}

section("TABLE 3 (E3): effect of calibration size n (alpha = 0.10)")
keep = ["RC-AEA+ (adaptive U fixed-k, Pareto-WSR)", "RC-AEA (Pareto-HB)", "RC-AEA (Pareto-WSR)", "RC-AEA (Holm-HB)",
        "Best fixed-k (Pareto-WSR)", "Naive ERM"]
cols = ["viol %", "CI hi", "mean R", "mean excess", "abstention", "cost", "J"]
display(pd.concat({(risk, n): E3[n][risk].loc[keep, cols] for risk in ("joint", "selective") for n in CAL_SIZES},
                  names=["risk", "n", "method"]).round(3))
for risk in ("joint", "selective"):
    o = oracle(POP, 0.10, risk, MASK["union"])
    print(f"oracle adaptive U fixed-k ({risk}, alpha=0.10): abstention={o['abst']:.3f}, cost={o['cost']:.3f}, "
          f"J={o['abst'] + NU * o['cost']:.3f}")

fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.0))
for m in ["RC-AEA+ (adaptive U fixed-k, Pareto-WSR)", "RC-AEA (Pareto-HB)", "RC-AEA (Pareto-WSR)",
          "RC-AEA (Holm-HB)", "Naive ERM"]:
    for ax, risk in zip(axes[:2], ("joint", "selective")):
        ax.plot(CAL_SIZES, [E3[n][risk].loc[m, "viol %"] / 100 for n in CAL_SIZES],
                color=COLOR[m], marker=MARKER[m], ms=5, label=m)
    axes[2].plot(CAL_SIZES, [E3[n]["selective"].loc[m, "J"] for n in CAL_SIZES],
                 color=COLOR[m], marker=MARKER[m], ms=5, label=m)
for ax, risk in zip(axes[:2], ("joint", "selective")):
    ax.axhline(DELTA, color=INK, ls="--", lw=1); ax.set_ylabel("P(R > alpha)")
    ax.set_title(f"{risk} risk: violation frequency", fontsize=9)
o = oracle(POP, 0.10, "selective", MASK["union"])
axes[2].axhline(o["abst"] + NU * o["cost"], color=MUTED, ls=":", lw=1.5)
axes[2].set_ylabel("objective J (selective risk)"); axes[2].set_title("efficiency (dotted: oracle)", fontsize=9)
for ax in axes:
    ax.set_xscale("log"); ax.set_xticks(CAL_SIZES); ax.set_xticklabels(CAL_SIZES)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter()); ax.set_xlabel("calibration size n")
axes[0].legend(fontsize=7)

#fig.suptitle("Figure 3. Validity and efficiency vs calibration size (alpha = 0.10, dashed: delta)",
             #fontsize=9, x=0.01, y=1.04, ha="left")


fig.suptitle("Validity and efficiency vs calibration size (alpha = 0.10, dashed: delta)",
             fontsize=9, y=1.04)

plt.tight_layout(); show_figure(fig, "figure3_calibration_size")

"""## Non-monotone risk (Section 6.4; Table 9, Figures 4 and 5)"""

log("E4  risk surfaces")
POP_HI = population(replace(SIM_REAL, q0=0.30), N=POP_N_AUX, seed=777)
ia = [int(np.argmin(abs(LA - v))) for v in (0.0, 0.5, 0.8)]
section("TABLE 4 (E4): TRUE joint and selective risk of every stopping rule (rows) at three answer thresholds")
t4 = pd.concat({(sim, rk): pd.DataFrame(P[key][:, ia], index=ROWLAB, columns=[f"lam_a={LA[i]:.1f}" for i in ia])
                for sim, P in (("base", POP), ("high distractor q0=0.30", POP_HI))
                for rk, key in (("joint", "RJ"), ("selective", "RS"))}, axis=1)
t4.index.name = "stopping rule"
display(t4.round(3))


def count_monotonicity_breaks(R, tol=0.002):
    """Answer-threshold columns where risk along the threshold rows both rises and falls
    by more than tol (about 4 Monte Carlo standard errors)."""
    d = np.diff(R[THR_IDX[1:]], axis=0)          # confidence thresholds 0.50..0.98, then always K
    return int((((d > tol).any(0)) & ((d < -tol).any(0))).sum())


print("columns (of 21) with non-monotone risk along the stopping threshold (0.50 ... 0.98, always K):",
      {f"{s}/{rk}": count_monotonicity_breaks(P[key]) for s, P in (("base", POP), ("high-distractor", POP_HI))
       for rk, key in (("joint", "RJ"), ("selective", "RS"))})

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
for ax, P, title in zip(axes, (POP, POP_HI), ("base simulator", "high distractors (q0 = 0.30)")):
    for i, c, mk in zip(ia, ["#2a78d6", "#eb6834", "#1baf7a"], ["o", "s", "^"]):
        ax.plot(THR_VALUES, P["RJ"][THR_IDX[1:-1], i], color=c, marker=mk, ms=4, label=f"lam_a={LA[i]:.1f}")
        ax.axhline(P["RJ"][ROWS.index(("fix", K_SIM)), i], color=c, ls=":", lw=1)
    ax.set_title(title + " (dotted: always K)", fontsize=9); ax.set_xlabel("confidence stopping threshold")
axes[0].set_ylabel("true joint risk"); axes[0].legend(fontsize=8)


#fig.suptitle("Figure 4. Risk is not monotone in the stopping threshold", fontsize=9, x=0.01, y=1.03, ha="left")

fig.suptitle("Risk is not monotone in the stopping threshold", fontsize=9, y=1.03)

plt.tight_layout(); show_figure(fig, "figure4_nonmonotone_risk")

fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
dx = LA[1] - LA[0]
for ax, key, title in zip(axes, ("RJ", "RS"), ("joint risk", "selective risk")):
    S = POP[key][THR_IDX]
    im = ax.imshow(S, aspect="auto", origin="lower", cmap="viridis_r",
                   extent=[LA[0] - dx / 2, LA[-1] + dx / 2, -0.5, len(THR_IDX) - 0.5])
    ax.contour(LA, np.arange(len(THR_IDX)), S, levels=[0.10], colors="white", linewidths=1.5)
    ax.set_yticks(np.arange(len(THR_IDX))); ax.set_yticklabels([ROWLAB[i] for i in THR_IDX], fontsize=6)
    ax.set_xlabel("answer threshold lambda_a"); ax.grid(False)
    ax.set_title(title + " (white contour: 0.10)", fontsize=9); fig.colorbar(im, ax=ax)
axes[0].set_ylabel("stopping rule")

#fig.suptitle("Figure 5. True risk surfaces of the adaptive family, realistic simulator", fontsize=9, x=0.01, y=1.02, ha="left")

fig.suptitle("True risk surfaces of the adaptive family, realistic simulator", fontsize=9, y=1.02)

plt.tight_layout(); show_figure(fig, "figure5_risk_surfaces")

"""## Confidence quality (Section 6.5; Table 6, Figure 6)"""

SWEEP = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
SWEEP_METHODS = {k: METHODS[k] for k in ("RC-AEA+ (adaptive U fixed-k, Pareto-WSR)", "RC-AEA (Pareto-WSR)",
                                         "Best fixed-k (Pareto-WSR)", "Static-K (Pareto-HB)")}
rows5 = []
for j, se in enumerate(SWEEP):
    log(f"E5  s_eps = {se}")
    cfg = replace(SIM_REAL, s_eps=se)
    c0, s0 = simulate(100_000, cfg, np.random.default_rng(50 + j))
    P = population(cfg, N=POP_N_AUX, seed=600 + j)
    s = summarise(run_trials(cfg, P, N_CAL, [("joint", 0.10)], TRIALS_SWEEP, seed=700 + j, methods=SWEEP_METHODS)
                  [("joint", 0.10)], "joint", 0.10)
    oJ = {f: (lambda o: o["abst"] + NU * o["cost"])(oracle(P, 0.10, "joint", MASK[f])) for f in ("union", "adaptive", "fixed")}
    rows5.append({"s_eps": se, "AUROC k=0": auroc(c0[:, 0], s0[:, 0]), "AUROC k=K": auroc(c0[:, -1], s0[:, -1]),
                  "RC-AEA+ viol %": s.loc["RC-AEA+ (adaptive U fixed-k, Pareto-WSR)", "viol %"],
                  "RC-AEA viol %": s.loc["RC-AEA (Pareto-WSR)", "viol %"],
                  "J RC-AEA+": s.loc["RC-AEA+ (adaptive U fixed-k, Pareto-WSR)", "J"],
                  "J RC-AEA": s.loc["RC-AEA (Pareto-WSR)", "J"], "J best fixed-k": s.loc["Best fixed-k (Pareto-WSR)", "J"],
                  "J static-K": s.loc["Static-K (Pareto-HB)", "J"], "J oracle union": oJ["union"],
                  "J oracle adaptive": oJ["adaptive"], "J oracle fixed-k": oJ["fixed"]})
E5 = pd.DataFrame(rows5).set_index("s_eps")
E5["RC-AEA gain vs fixed-k"] = E5["J best fixed-k"] - E5["J RC-AEA"]
E5["RC-AEA+ gain vs fixed-k"] = E5["J best fixed-k"] - E5["J RC-AEA+"]
E5["oracle gain adaptive vs fixed-k"] = E5["J oracle fixed-k"] - E5["J oracle adaptive"]
section(f"TABLE 5 (E5): value of adaptivity vs confidence quality (joint risk, alpha=0.10, n={N_CAL}, "
        f"trials={TRIALS_SWEEP}, WSR bound)\ngains > 0 favour the adaptive method; the oracle gain is what adaptivity could give with the true risks known")
display(E5.round(3))

fig, ax = plt.subplots(figsize=(5.8, 3.1))
for col, m in (("J static-K", "Static-K (Pareto-HB)"), ("J best fixed-k", "Best fixed-k (Pareto-WSR)"),
               ("J RC-AEA", "RC-AEA (Pareto-WSR)"), ("J RC-AEA+", "RC-AEA+ (adaptive U fixed-k, Pareto-WSR)")):
    ax.plot(E5["AUROC k=K"], E5[col], color=COLOR[m], marker=MARKER[m], label=m)
ax.plot(E5["AUROC k=K"], E5["J oracle union"], color=MUTED, ls=":", label="Oracle (adaptive U fixed-k)")
ax.set_xlabel("confidence AUROC after K passages"); ax.set_ylabel("objective J (lower is better)"); ax.legend(fontsize=7)

#ax.set_title("Figure 6. Value of adaptivity vs confidence quality", fontsize=9, loc="left")

ax.set_title("Value of adaptivity vs confidence quality", fontsize=9)

plt.tight_layout(); show_figure(fig, "figure6_confidence_quality")

"""## Distribution shift and re-calibration (Section 6.6; Table 7)"""

SHIFTS = {"none": SIM_REAL,
          "distractors x2 (q0=0.24)": replace(SIM_REAL, q0=0.24),
          "harder queries Beta(3,1.5)": replace(SIM_REAL, a_d=3.0, b_d=1.5),
          "score inflation (b=1.1)": replace(SIM_REAL, b=1.1)}
SHIFT_METHODS = {k: METHODS[k] for k in ("RC-AEA+ (adaptive U fixed-k, Pareto-WSR)", "RC-AEA (Pareto-WSR)",
                                         "Best fixed-k (Pareto-WSR)")}
E6 = {}
for j, (name, cfg) in enumerate(SHIFTS.items()):
    log(f"E6  shift: {name}")
    P = POP if name == "none" else population(cfg, N=POP_N_AUX, seed=900 + j)
    old = summarise(run_trials(SIM_REAL, P, N_CAL, [("joint", 0.10)], TRIALS, 1000, SHIFT_METHODS)[("joint", 0.10)],
                    "joint", 0.10)
    new = summarise(run_trials(cfg, P, N_RECAL, [("joint", 0.10)], TRIALS, 1100 + j, SHIFT_METHODS)[("joint", 0.10)],
                    "joint", 0.10)
    for m in SHIFT_METHODS:
        E6[(name, m, f"base cal n={N_CAL}")] = old.loc[m]
        E6[(name, m, f"re-cal n={N_RECAL}")] = new.loc[m]
section("TABLE 6 (E6): deployment shift (joint risk, alpha=0.10).  The guarantee assumes calibration and\n"
        "deployment queries are exchangeable; under shift it can fail, and re-calibration on fresh data restores it.")
t6 = pd.DataFrame(E6).T
t6.index.names = ["shift", "method", "calibration"]
display(t6[["viol %", "CI hi", "mean R", "mean excess", "abstention", "cost", "J"]].round(3))

"""## Calibration-size lower bound (Proposition 2, Section 6.7; Table 8)"""

def n_lower(alpha, delta, beta, risk, power=0.5):
    return np.log(power / delta) / (-np.log(1.0 - (alpha if risk == "joint" else alpha * beta)))


def n_needed(alpha, delta, beta, risk, bound, rng=np.random.default_rng(3), reps=200):
    """Smallest n at which the bound certifies a zero-error policy with answer rate beta.
    HB: deterministic.  WSR: median over random orderings of the (fixed-composition) data."""
    for n in range(1, 5000):
        if bound == "hb":
            lbar = 0.0 if risk == "joint" else alpha * (1.0 - beta)
            if hb_pvalue(lbar, n, alpha) <= delta:
                return n
        else:
            n_ans = int(round(beta * n))
            base = np.r_[np.zeros(n_ans), np.full(n - n_ans, 0.0 if risk == "joint" else alpha)]
            L = np.stack([rng.permutation(base) for _ in range(reps)], 1)
            if np.median(wsr_pvalue(L, alpha, delta)) <= delta:
                return n
    return np.nan


rows7 = []
for risk in ("joint", "selective"):
    for al in (0.05, 0.10, 0.20):
        for be in (1.0, 0.5):
            hb_n = n_needed(al, DELTA, be, risk, "hb")
            rows7.append({"risk": risk, "alpha": f"{al:.2f}", "beta": f"{be:.1f}",
                          "lower bound (any valid method)": n_lower(al, DELTA, be, risk),
                          "HB (single policy)": hb_n, "WSR (single policy, median)": n_needed(al, DELTA, be, risk, "wsr"),
                          "HB Pareto, first in sequence": int(np.ceil(hb_n / (1 - SPLIT_FRAC)))})
section(f"TABLE 7 (E7): minimum n to certify a zero-error policy (delta={DELTA}, power=0.5)")
with pd.option_context("display.float_format", lambda x: f"{x:.1f}"):
    display(pd.DataFrame(rows7).set_index(["risk", "alpha", "beta"]))
print("Joint risk: HB at zero errors is the exact binomial test, a constant factor log(1/delta)/log(power/delta)\n"
      "above the lower bound.  Selective risk with beta < 1: HB treats the shifted loss as worst-case\n"
      "Bernoulli and is far from the bound; WSR adapts to the low variance and narrows (not closes) the gap.")

"""## Held-out evaluation on logged rollouts (Section 6.8)"""

def rcaea_on_logs(corr, score, cost=None, alpha=0.10, risk="joint", family="union", bound="wsr",
                  delta=DELTA, nu=NU, cal_frac=0.5, seed=0):
    """Calibrate on a random cal_frac of the queries, report held-out metrics on the rest.
    corr  (N, K+1) in {0,1} : correctness after k = 0..K passages
    score (N, K+1) in [0,1] : confidence after k = 0..K passages
    cost  (K,) optional     : per-step retrieval cost
    family: 'union' (RC-AEA+), 'adaptive' (RC-AEA), 'fixed' (best fixed-k), 'static' (always K).
    The grid is fixed before seeing the data."""
    corr, score = np.asarray(corr, float), np.asarray(score, float)
    K = score.shape[1] - 1
    rows = make_rows(K)
    mask = family_masks(rows, K)[family]
    perm = np.random.default_rng(seed).permutation(len(corr))
    k = int(round(cal_frac * len(corr)))
    cal, test = perm[:k], perm[k:]
    n1 = int(round(SPLIT_FRAC * k))
    r1 = replay_stats(corr[cal[:n1]], score[cal[:n1]], rows, LA, cost)
    aw2, a2, c2, ANS2, W2 = replay_stats(corr[cal[n1:]], score[cal[n1:]], rows, LA, cost, per_sample=True)
    rf = tuple((n1 * x1 + (k - n1) * x2) / k for x1, x2 in zip(r1, (aw2, a2, c2)))
    sel = select(make_stats(*rf, k, alpha, risk), alpha, "pareto", bound, mask,
                 (make_stats(*r1, n1, alpha, risk), make_stats(aw2, a2, c2, k - n1, alpha, risk, ANS2, W2)), delta, nu)
    out = {"n_cal": k, "n_test": len(test), "policy": None}
    if sel is not None:
        out["policy"] = {"stopping rule": row_label(rows[sel[0]], K), "lambda_a": float(LA[sel[1]])}
    if len(test):
        if sel is None:
            out["held-out"] = {"joint risk": 0.0, "selective risk": 0.0, "abstention": 1.0, "cost": 0.0}
        else:
            awt, at, ct = replay_stats(corr[test], score[test], rows, LA, cost)
            i, j = sel
            out["held-out"] = {"joint risk": round(float(awt[i, j]), 4),
                               "selective risk": round(float(awt[i, j] / at[i, j]), 4) if at[i, j] > 0 else 0.0,
                               "abstention": round(float(1 - at[i, j]), 4), "cost": round(float(ct[i, j]), 4)}
    return out


def rcaea_repeated_splits(corr, score, alpha=0.10, risk="joint", family="union", bound="wsr", reps=200, **kw):
    """Repeat rcaea_on_logs over `reps` random calibration/test splits (the standard
    empirical validity check for real data).  Note: the held-out risk is itself an
    estimate from a finite test set, so 'held-out > alpha %' slightly over-states
    true violations; compare it with delta, and report the test-set size."""
    key = "joint risk" if risk == "joint" else "selective risk"
    nu = kw.get("nu", NU)
    H = pd.DataFrame([rcaea_on_logs(corr, score, alpha=alpha, risk=risk, family=family, bound=bound, seed=s, **kw)
                      ["held-out"] for s in range(reps)])
    return {"family": family, "risk": risk, "alpha": alpha, "reps": reps,
            "mean held-out risk": round(H[key].mean(), 4), "held-out > alpha %": round(100 * (H[key] > alpha).mean(), 2),
            "abstention": round(H["abstention"].mean(), 4), "cost": round(H["cost"].mean(), 4),
            "J": round((H["abstention"] + nu * H["cost"]).mean(), 4)}


section("SANITY CHECK: repeated-split evaluation on 4,000 simulated 'logs' (realistic simulator, 100 splits)")
_c, _s = simulate(4000, SIM_REAL, np.random.default_rng(2024))
display(pd.DataFrame([rcaea_repeated_splits(_c, _s, 0.10, "joint", fam, reps=100) for fam in ("union", "adaptive", "fixed", "static")]
                     + [rcaea_repeated_splits(_c, _s, 0.20, "selective", fam, reps=100)
                        for fam in ("union", "adaptive", "fixed", "static")]))

"""## Optional: real small-language-model rollouts (Appendix B)"""

RUN_REAL_SLM = False
SLM_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
N_QUESTIONS = 1000
K_REAL = 5
MATCH = "em"              # "em" (strict) or "contains" (lenient)

if RUN_REAL_SLM:
    import re
    import string
    import subprocess
    import sys
    from collections import Counter

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "datasets", "accelerate"], check=True)
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    def normalize(s):
        """SQuAD-style answer normalisation."""
        s = s.lower()
        s = "".join(ch for ch in s if ch not in set(string.punctuation))
        s = re.sub(r"\b(a|an|the)\b", " ", s)
        return " ".join(s.split())

    def bm25_rank(question, docs, k1=1.5, b=0.75):
        """BM25 ranking of a question's own paragraph pool."""
        tok = lambda t: normalize(t).split()
        q, D = tok(question), [tok(d) for d in docs]
        avg = np.mean([len(d) for d in D]) or 1.0
        df = Counter(w for d in D for w in set(d))
        N = len(D)
        sc = []
        for d in D:
            tf = Counter(d)
            sc.append(sum(np.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5)) * tf[w] * (k1 + 1)
                          / (tf[w] + k1 * (1 - b + b * len(d) / avg)) for w in q if w in tf))
        return np.argsort(-np.asarray(sc), kind="stable")

    tokzr = AutoTokenizer.from_pretrained(SLM_NAME)
    model = AutoModelForCausalLM.from_pretrained(SLM_NAME, torch_dtype=torch.float16, device_map="auto").eval()

    @torch.no_grad()
    def answer(question, passages):
        """Greedy short answer and its geometric-mean token probability."""
        ctx = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages)) if passages else "(no passages)"
        msgs = [{"role": "system", "content": "Answer with a short phrase only. No explanation."},
                {"role": "user", "content": f"Passages:\n{ctx}\n\nQuestion: {question}\nAnswer:"}]
        ids = tokzr.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
        out = model.generate(ids, max_new_tokens=16, do_sample=False, output_scores=True,
                             return_dict_in_generate=True, pad_token_id=tokzr.eos_token_id)
        gen = out.sequences[0, ids.shape[1]:]
        lps = [torch.log_softmax(s[0].float(), -1)[t].item() for s, t in zip(out.scores, gen)
               if t.item() != tokzr.eos_token_id]
        return tokzr.decode(gen, skip_special_tokens=True).strip(), (float(np.exp(np.mean(lps))) if lps else 0.0)

    def is_correct(pred, gold):
        p, g = normalize(pred), normalize(gold)
        return float(p == g) if MATCH == "em" else float(len(g) > 0 and g in p)

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation").shuffle(seed=0).select(range(N_QUESTIONS))
    corr_r, score_r = np.zeros((N_QUESTIONS, K_REAL + 1)), np.zeros((N_QUESTIONS, K_REAL + 1))
    for qi, ex in enumerate(ds):
        docs = [t + ": " + "".join(s) for t, s in zip(ex["context"]["title"], ex["context"]["sentences"])]
        ranked = [docs[i] for i in bm25_rank(ex["question"], docs)]
        for k in range(K_REAL + 1):
            pred, conf = answer(ex["question"], ranked[:k])
            corr_r[qi, k], score_r[qi, k] = is_correct(pred, ex["answer"]), conf
        if (qi + 1) % 100 == 0:
            log(f"real SLM: {qi + 1}/{N_QUESTIONS} questions")

    section(f"REAL SLM ({SLM_NAME}, HotpotQA distractor, {N_QUESTIONS} questions, match={MATCH})")
    display(pd.DataFrame({"accuracy": corr_r.mean(0),
                          "AUROC": [auroc(corr_r[:, k], score_r[:, k]) for k in range(K_REAL + 1)],
                          "ECE": [ece(corr_r[:, k], score_r[:, k]) for k in range(K_REAL + 1)]},
                         index=pd.Index(range(K_REAL + 1), name="k")).T.round(3))
    acc_k = corr_r.mean(0)
    real_alphas = {"joint": [0.10, 0.15], "selective": [0.20, 0.30]}
    print("Pick alphas a model can meet: joint alpha must be reachable by abstaining; "
          f"best single-k accuracy here is {acc_k.max():.3f}.")
    display(pd.DataFrame([rcaea_repeated_splits(corr_r, score_r, al, risk, fam, reps=200)
                          for risk, als in real_alphas.items() for al in als
                          for fam in ("union", "adaptive", "fixed", "static")]))

log("all sections finished")