#!/usr/bin/env python3
"""analysis/post_review/devmix_robust.py -- DevMix robustness (amendment A3; post-review second round, exploratory).

Plan: analysis_plans/post_review_amendment_2026-12-14.md, Section A3 (registered on OSF before it was run).

For every configuration (3 horizons x 4 contexts), fitted on retained Weinstock and CGMacros participants
only, on each participant's scored rows. With E_i = F_i - y_i on those rows and A_i = E_i'E_i / n_i,
participant i's MSE under weights w is w'A_i w, so every objective needs only the 7 x 7 matrices A_i:

  DevMix           sum_i w'A_i w                                (the registered DevMix; checked against
                                                                  devmix_weights.csv)
  DevMix-balanced  sum_c (1/2)(1/N_c) sum_{i in c} w'A_i w      (each development cohort weighs one half)
  DevMix-RMSE      (1/N) sum_i sqrt(w'A_i w)                    (mean participant RMSE), projected gradient
                   from the DevMix solution, step 1/L with backtracking, <= 20,000 iterations, tol 1e-10

The weights are applied unchanged to every participant of every cohort on the rows the locked analysis
scores. Development rows are in-sample. Reported for all three: difference from HBML
(D = RMSE(variant) - RMSE(HBML), positive = HBML better) with BCa 95% CI and bootstrap TOST per cohort
(comparisons.single) and for the pooled replication (comparisons.pooled_row, within-cohort bootstrap,
as in Table S32); maximum weight; effective number of experts 1/sum(w^2); participant-bootstrap SD of
each weight (1,000 resamples of development participants within cohort, seed 2027). None is chosen
as the comparator after seeing results.

Outputs (external_results/post_review/): a3_devmix_weights.csv, a3_devmix_participant.csv,
a3_devmix_comparison.csv
Usage: python -m analysis.post_review devmix_robust [--n-boot-weights 1000]
"""
import argparse
import os
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)
from analysis.post_review import amend_common as ac  # noqa: E402

VARIANTS = ["DevMix", "DevMix-balanced", "DevMix-RMSE"]
TARGETS = ac.DEV + ac.EXTERNAL + [ac.STRATUM_15]


# ----------------------------------------------------------------------------- optimisation
def proj_simplex(v):
    K = len(v)
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    rho = np.nonzero(u - css / np.arange(1, K + 1) > 0)[0][-1]
    return np.maximum(v - css[rho] / (rho + 1.0), 0.0)


def gram(F, y, mask):
    E = F[mask] - y[mask, None]
    return E.T @ E / max(int(mask.sum()), 1)


def fit_quadratic(A, n_iter=20000, tol=1e-12):
    """argmin_{w in simplex} w'Aw: the same projected gradient as analyze_pool_mechanism.simplex_ls."""
    K = A.shape[0]
    w = np.ones(K) / K
    step = 1.0 / max(np.linalg.eigvalsh(A).max(), 1e-12)
    for _ in range(n_iter):
        w_new = proj_simplex(w - step * (A @ w))
        if np.abs(w_new - w).max() < tol:
            return w_new
        w = w_new
    return w


def rmse_objective(As, w):
    q = np.einsum("j,ijk,k->i", w, As, w)
    return float(np.mean(np.sqrt(np.maximum(q, 0.0))))


def rmse_gradient(As, w):
    Aw = As @ w                                         # N x K
    q = np.maximum(Aw @ w, 1e-300)
    return (Aw / np.sqrt(q)[:, None]).mean(axis=0)


def fit_rmse(As, w0, n_iter=20000, tol=1e-10):
    """argmin_{w in simplex} mean_i sqrt(w'A_i w): projected gradient with backtracking from w0."""
    w = proj_simplex(np.asarray(w0, float))
    f = rmse_objective(As, w)
    L = 1.0
    for _ in range(n_iter):
        g = rmse_gradient(As, w)
        while True:
            w_new = proj_simplex(w - g / L)
            f_new = rmse_objective(As, w_new)
            d = w_new - w
            if f_new <= f + g @ d + 0.5 * L * (d @ d) + 1e-15 or L > 1e12:
                break
            L *= 2.0
        if np.abs(d).max() < tol:
            return w_new
        w, f = w_new, f_new
        L = max(L / 2.0, 1e-6)
    return w


def fit_all(As, cohort):
    """Weights of the three variants from participant matrices As (N x K x K) and cohort codes."""
    w_dm = fit_quadratic(As.sum(axis=0))
    cs = np.unique(cohort)
    A_bal = sum(As[cohort == c].sum(axis=0) / (len(cs) * (cohort == c).sum()) for c in cs)
    w_bal = fit_quadratic(A_bal)
    w_rmse = fit_rmse(As, w_dm)
    return {"DevMix": w_dm, "DevMix-balanced": w_bal, "DevMix-RMSE": w_rmse}


def bootstrap_weights(As, cohort, n_boot, rng):
    """SD of each weight over resamples of development participants within cohort."""
    idx_c = [np.flatnonzero(cohort == c) for c in np.unique(cohort)]
    draws = {v: [] for v in VARIANTS}
    for _ in range(n_boot):
        idx = np.concatenate([ix[rng.integers(0, len(ix), len(ix))] for ix in idx_c])
        for v, w in fit_all(As[idx], cohort[idx]).items():
            draws[v].append(w)
    return {v: np.std(np.array(d), axis=0, ddof=1) for v, d in draws.items()}


# ----------------------------------------------------------------------------- pipeline
def run(source, out_dir, n_boot_weights=1000, devmix_csv=None, n_boot_ci=10000):
    import pandas as pd
    from analysis.post_review import comparisons as prc
    prc.N_BOOT = n_boot_ci
    registered = {}
    if devmix_csv and os.path.exists(devmix_csv):
        df = pd.read_csv(devmix_csv, dtype={"horizon": str, "context": str})
        for _, r in df.iterrows():
            registered[(prc._h(r["horizon"]), str(r["context"]))] = r
    rng = np.random.default_rng(ac.SEED)
    w_rows, p_rows, c_rows = [], [], []
    for h_str, h_disp, h in ac.HORIZONS:
        for ctx in ac.CONTEXTS:
            As, co, cols = [], [], None
            for k, ds in enumerate(ac.DEV):
                for p in source.parts(ds, h_str, h_disp, ctx):
                    cols = cols or p["cols"]
                    if p["cols"] != cols:
                        raise SystemExit("Expert columns differ in development data")
                    As.append(gram(p["F"], p["y"], p["mask"]))
                    co.append(k)
            As, co = np.array(As), np.array(co)
            W = fit_all(As, co)
            sd = bootstrap_weights(As, co, n_boot_weights, rng)
            check = np.nan
            if (h_disp, ctx) in registered:
                reg = np.array([float(registered[(h_disp, ctx)][c]) for c in cols])
                check = float(np.abs(reg - W["DevMix"]).max())
            for v in VARIANTS:
                w = W[v]
                row = dict(variant=v, horizon=h_disp, context=ctx, n_weinstock=int((co == 0).sum()),
                           n_cgmacros=int((co == 1).sum()), max_weight=float(w.max()),
                           effective_n=float(1.0 / np.sum(w ** 2)), mean_dev_rmse=rmse_objective(As, w),
                           devmix_check_max_abs_diff=check if v == "DevMix" else np.nan)
                row.update({c: float(x) for c, x in zip(cols, w)})
                row.update({f"sd_{c}": float(x) for c, x in zip(cols, sd[v])})
                w_rows.append(row)
            # apply to every cohort
            res = {}
            for ds in TARGETS:
                parts = source.parts(ds, h_str, h_disp, ctx)
                tab = source.hbml_table(ds, h_disp, ctx)
                ac.check_n_scored(ds, h_disp, ctx, parts, tab)
                rows = {}
                for p in parts:
                    if p["cols"] != cols:
                        raise SystemExit(f"{ds} {p['pid']}: expert columns differ from development data")
                    r = {v: ac.rmse((p["F"] @ W[v] - p["y"]) ** 2, p["mask"]) for v in VARIANTS}
                    rows[p["pid"]] = r
                    p_rows.append(dict(dataset=ds, horizon=h_disp, context=ctx, id=p["pid"],
                                       n_scored=int(p["mask"].sum()), **r))
                if tab is None or not rows:
                    continue
                ids = [i for i in tab.index if i in rows]
                res[ds] = (ids, {v: np.array([rows[i][v] for i in ids]) for v in VARIANTS},
                           tab.loc[ids, "HBML"].to_numpy(float))
            for v in VARIANTS:
                for ds in TARGETS:
                    if ds not in res:
                        continue
                    ids, comp, hb = res[ds]
                    c_rows.append(dict(variant=v, cohort=ds, horizon=h_disp, context=ctx,
                                       role="in-sample" if ds in ac.DEV else
                                       ("descriptive" if ds == ac.STRATUM_15 else "external"),
                                       **prc.single(comp[v], hb)))
                if all(ds in res for ds in ac.REPLICATION):
                    c_rows.append(dict(variant=v, cohort="pooled", horizon=h_disp, context=ctx, role="external",
                                       **prc.pooled_row([res[ds][1][v] for ds in ac.REPLICATION],
                                                        [res[ds][2] for ds in ac.REPLICATION])))
            print(f"A3 h={h_disp} ctx={ctx}: done", flush=True)
    ac.write_csv(os.path.join(out_dir, "a3_devmix_weights.csv"), w_rows)
    ac.write_csv(os.path.join(out_dir, "a3_devmix_participant.csv"), p_rows)
    ac.write_csv(os.path.join(out_dir, "a3_devmix_comparison.csv"), c_rows)
    return w_rows, c_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "external_results", "post_review"))
    ap.add_argument("--n-boot-weights", type=int, default=1000)
    a = ap.parse_args()
    w_rows, _ = run(ac.CachedForecasts(), a.out, a.n_boot_weights,
                    devmix_csv=os.path.join(a.out, "devmix_weights.csv"))
    worst = max((r["devmix_check_max_abs_diff"] for r in w_rows if r["variant"] == "DevMix"), default=np.nan)
    print(f"DevMix refit vs registered devmix_weights.csv: max |diff| = {worst:.2e}")
    if np.isfinite(worst) and worst > 1e-4:
        raise SystemExit("DevMix refit does not reproduce devmix_weights.csv (> 1e-4): stop and check.")


if __name__ == "__main__":
    main()
