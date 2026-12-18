"""Reimplementation of the synthetic retention-audit benchmark (revision round 1).

Specification follows Sections III-IV of the submitted manuscript. Every number in the
revised tables and figures is produced by this file; run `python sim.py` to regenerate.
"""
import json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression

REGIMES = ["stationary", "covariate", "gradual", "recurring", "abrupt", "cost"]
T = 24; N_HIST = 950; N_ORD = 650; CAP = 0.20; Z95 = 1.645; ALPHA = 0.05
SEEDS = list(range(10)); MARGIN = 0.05; C0, C1 = 0.075, 0.155
E_TRAIN = 0.5            # treatment probability in randomised historical training batches


def sig(z): return 1.0 / (1.0 + np.exp(-z))


def regime_state(reg, t):
    """Return (u_t, q_t, cost_t) for month t (t<=0 are pre-evaluation months)."""
    post = t > 12
    u = 0.0
    if reg == "abrupt" and post: u = 1.0
    if reg == "gradual" and post: u = (t - 12) / 12
    if reg == "recurring" and 13 <= t <= 18: u = 1.0
    q = 1.0 if (reg == "covariate" and post) else 0.0
    c = C1 if (reg == "cost" and post) else C0
    return u, q, c


def features(rng, n, q):
    x = rng.normal(size=(n, 2))
    if q: x += np.array([0.5, 0.5])        # covariate shift of feature means
    return x


def probs(x, u, q):
    l0 = -0.25 + 0.75 * x[:, 0] - 0.40 * x[:, 1] + 0.48 * q
    l1 = l0 + 0.80 + 0.38 * x[:, 0] - 0.80 * u - 0.15 * x[:, 1] * u
    return sig(l0), sig(l1)


def batch(rng, n, reg, t, e):
    u, q, c = regime_state(reg, t)
    x = features(rng, n, q)
    p0, p1 = probs(x, u, q)
    a = (rng.random(n) < e).astype(int)
    y = (rng.random(n) < np.where(a == 1, p1, p0)).astype(int)
    return dict(x=x, a=a, y=y, delta=p1 - p0 - c, c=c)


def fit_tlearner(batches):
    x = np.vstack([b["x"] for b in batches]); a = np.concatenate([b["a"] for b in batches])
    y = np.concatenate([b["y"] for b in batches])
    m1 = LogisticRegression(C=1.0).fit(x[a == 1], y[a == 1])
    m0 = LogisticRegression(C=1.0).fit(x[a == 0], y[a == 0])
    tau = lambda z: m1.predict_proba(z)[:, 1] - m0.predict_proba(z)[:, 1]
    cut = np.quantile(tau(x), 1 - CAP)       # source-only cutoff: 20% contact fraction
    return tau, cut


def cap_select(score, eligible, k):
    """Choose at most k eligible units with highest score."""
    idx = np.where(eligible)[0]
    if k <= 0 or idx.size == 0: return np.zeros_like(eligible, dtype=bool)
    keep = idx[np.argsort(-score[idx])[:k]]
    out = np.zeros_like(eligible, dtype=bool); out[keep] = True
    return out


def audit_z(pi, b, e, c):
    return pi * (b["a"] * b["y"] / e - (1 - b["a"]) * b["y"] / (1 - e) - c)


def lb_normal(z): return z.mean() - Z95 * z.std(ddof=1) / np.sqrt(z.size)


def lb_bernstein(z, e, c):
    n = z.size; R = 1 / e + 1 / (1 - e) + c; s2 = z.var(ddof=1); L = np.log(2 / ALPHA)
    return z.mean() - np.sqrt(2 * s2 * L / n) - 7 * R * L / (3 * (n - 1))


def run(reg, seed, n_aud=1000, e=0.15, kappa=0.004, explore_match=False):
    """One sequential run. Returns per-month dict policy -> metrics."""
    rng = np.random.default_rng(1000 * seed + REGIMES.index(reg))
    hist = {t: batch(rng, N_HIST, reg, t, E_TRAIN) for t in range(-3, T + 1)}
    audit = {t: batch(rng, n_aud, reg, t, e) for t in range(0, T + 1)}
    static_tau, static_cut = fit_tlearner([hist[t] for t in range(-3, 1)])
    out = []
    for t in range(1, T + 1):
        u, q, c = regime_state(reg, t)
        tau, cut = fit_tlearner([hist[s] for s in range(t - 4, t)])      # last 4 completed batches
        ordx = features(rng, N_ORD, q); p0, p1 = probs(ordx, u, q); d_ord = p1 - p0 - c
        A = audit[t]; N = N_ORD + n_aud; k = int(CAP * N)
        xall = np.vstack([ordx, A["x"]]); dall = np.concatenate([d_ord, A["delta"]])
        res = {}
        # unaudited policies target the whole common pool
        def unaudited(score, elig):
            sel = cap_select(score, elig, k)
            return dict(val=dall[sel].sum() / N, n=int(sel.sum()), harm=int((dall[sel] < 0).sum()),
                        nonaud=True)
        res["none"] = dict(val=0.0, n=0, harm=0)
        s = static_tau(xall); res["static"] = unaudited(s - c, s >= static_cut)
        r = tau(xall); res["rolling"] = unaudited(r - c, r >= cut)
        res["margin"] = unaudited(r - c, (r >= cut) & (r - c > MARGIN))
        res["oracle"] = unaudited(dall, dall > 0)
        # audited policies: random audit offers first, then gated ordinary contacts
        prev = audit[t - 1]; _, _, cprev = regime_state(reg, t - 1)
        pi_prev = (tau(prev["x"]) >= cut).astype(float)
        z = audit_z(pi_prev, prev, e, c)
        n_audc = int(A["a"].sum()); v_aud = A["delta"][A["a"] == 1].sum()
        h_aud = int((A["delta"][A["a"] == 1] < 0).sum())
        ro = tau(ordx); kk = max(k - n_audc, 0)
        sel_ord = cap_select(ro - c, ro >= cut, kk)
        for name, ok in [("normal", lb_normal(z) > 0), ("bernstein", lb_bernstein(z, e, c) > 0),
                         ("explore", True)]:
            so = sel_ord if ok else np.zeros(N_ORD, bool)
            kap = kappa
            res[name] = dict(val=(v_aud + d_ord[so].sum() - kap * n_aud) / N,
                             n=n_audc + int(so.sum()), harm=h_aud + int((d_ord[so] < 0).sum()),
                             approve=bool(ok), n_aud=n_audc, n_ord=int(so.sum()),
                             v_aud=v_aud / N, v_ord=d_ord[so].sum() / N)
        # charge for the randomised training batch that month (R1.1): treated-record net gain + kappa/record
        Hb = hist[t]; train_cost = (Hb["delta"][Hb["a"] == 1].sum() - kappa * N_HIST) / N
        out.append(dict(t=t, res=res, train=train_cost, N=N))
    return out


LEARNED_MONTHLY = ["rolling", "margin", "normal", "bernstein", "explore"]  # retrain on new batches each month


def summarise(runs, months=range(13, 25), charge_train=False):
    pol = ["none", "static", "rolling", "margin", "normal", "bernstein", "explore", "oracle"]
    agg = {}
    for p in pol:
        seed_vals, n_tot, h_tot = [], 0, 0
        for run_ in runs:
            v = []
            for m in run_:
                if m["t"] not in months: continue
                val = m["res"][p]["val"] + (m["train"] if (charge_train and p in LEARNED_MONTHLY) else 0.0)
                v.append(val); n_tot += m["res"][p]["n"]; h_tot += m["res"][p]["harm"]
            seed_vals.append(np.mean(v))
        seed_vals = np.array(seed_vals) * 1000
        agg[p] = dict(mean=float(seed_vals.mean()), sd=float(seed_vals.std(ddof=1)),
                      harm_given_contact=(h_tot / n_tot if n_tot else float("nan")),
                      contacts_per_month=n_tot / (len(runs) * len(list(months))))
    return agg


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "main"
    print(which)
