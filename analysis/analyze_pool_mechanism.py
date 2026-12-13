#!/usr/bin/env python3
"""analysis/analyze_pool_mechanism.py -- why does HBML win or lose? (response to review, point 7)

Runs on the cached engine forecasts only (no re-simulation). For every dataset x horizon x context
and every retained participant it computes the RMSE, on the shared scored rows, of:

  HBML                  primary aggregator (globals.primary_hbml) on the full seven-expert pool
  HBML-minus-<expert>   the same aggregator with one expert removed (leave-one-expert-out)
  HBML-no-reference     the same aggregator without Persistence and RunningMean (pool fixed a priori)
  Uniform               equal weights on the full pool
  FixedConvex-CV        fixed simplex weights fitted by least squares on the *other* participants'
                        scored rows (5-fold participant-level cross-validation), then applied unchanged

Outputs (overleaf/tables/):
  pool_mechanism_participant.csv   one row per participant x configuration x variant
  pool_mechanism_summary.csv       cohort means, paired difference vs HBML with bootstrap 95% CI

Usage:  python -m analysis.analyze_pool_mechanism [--full-only] [--n_boot 5000]
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from ExpMethods import aggregators as agg  # noqa: E402
from ExpMethods import evaluation as ev  # noqa: E402
from ExpMethods.globals import GlobalValues as G, Seeds  # noqa: E402
from analysis import evaluate_clinical_and_weights as ecw  # noqa: E402

from ExpMethods import paths  # noqa: E402
TABLES_DIR = paths.TABLES_DIR
OUTPUTS_DIR = os.path.join(BASE_DIR, "Outputs")
PRIMARY = G.primary_hbml
START = int(G.burn_in_steps)
REFERENCE_EXPERTS = ("Persistence", "RunningMean")


def simplex_ls(F, y, n_iter=20000, tol=1e-12):
    """argmin_w ||F w - y||^2 subject to w >= 0, sum w = 1.

    On the simplex F w - y = E w with E = F - y (the expert errors), so we minimise w' (E'E / n) w by
    projected gradient with an exact simplex projection (E is well conditioned, unlike F).
    """
    E = F - y[:, None]
    A = E.T @ E / len(y)
    K = A.shape[0]
    w = np.ones(K) / K
    step = 1.0 / max(np.linalg.eigvalsh(A).max(), 1e-12)
    for _ in range(n_iter):
        v = w - step * (A @ w)
        u = np.sort(v)[::-1]
        css = np.cumsum(u) - 1.0
        rho = np.nonzero(u - css / np.arange(1, K + 1) > 0)[0][-1]
        w_new = np.maximum(v - css[rho] / (rho + 1.0), 0.0)
        if np.abs(w_new - w).max() < tol:
            return w_new
        w = w_new
    return w


SHORTCTX_EXPERTS = ("ARIMA", "ETS", "NHITS")
NO_XGB_NODE_EXCLUDE = ("XGBoost", "NODE")


def hbml_rmse(F, y, mask, h):
    L = agg.online_losses(F, y, START, h)
    _, loss = agg.run_named(PRIMARY, F, L, y, start=START, horizon=h)
    return ev.rmse(loss, mask)


def hbml_interleaved_rmse(F, y, mask, h):
    """Run (h+1) independent interleaved non-delayed learners matching HBML's spec."""
    L = agg.online_losses(F, y, START, h)
    _, loss = agg.run_interleaved_hedge(PRIMARY, F, L, y, start=START, horizon=h)
    return ev.rmse(loss, mask)


def participant_variants(F, y, cols, mask, h, w_cv=None):
    """Compute mechanism ablation variants for one participant forecast matrix."""
    L_full = agg.online_losses(F, y, START, h)
    # Reuse sliced L_full whenever every column shares identical issued/zero/NaN support (always true for Engine v2.3)
    nz_mat = np.isfinite(F) & (F != 0)
    shared_support = bool(np.all(nz_mat == nz_mat[:, :1]))

    def _sub_rmse(idx):
        Fs = F[:, idx]
        Ls = L_full[:, idx] if shared_support else agg.online_losses(Fs, y, START, h)
        _, loss = agg.run_named(PRIMARY, Fs, Ls, y, start=START, horizon=h)
        return ev.rmse(loss, mask)

    _, loss_hb = agg.run_named(PRIMARY, F, L_full, y, start=START, horizon=h)
    _, loss_int = agg.run_interleaved_hedge(PRIMARY, F, L_full, y, start=START, horizon=h)
    res = {
        "HBML": ev.rmse(loss_hb, mask),
        "HBML-interleaved": ev.rmse(loss_int, mask),
        "Uniform": ev.rmse((F.mean(axis=1) - y) ** 2, mask),
    }
    if w_cv is not None:
        res["FixedConvex-CV"] = ev.rmse((F @ w_cv - y) ** 2, mask)
    for j, c in enumerate(cols):
        keep = [i for i in range(len(cols)) if i != j]
        res[f"HBML-minus-{c}"] = _sub_rmse(keep)
    keep_noref = [i for i, c in enumerate(cols) if c not in ("Persistence", "RunningMean")]
    res["HBML-no-reference"] = _sub_rmse(keep_noref)
    no_xgb_node_idx = [i for i, c in enumerate(cols) if c not in NO_XGB_NODE_EXCLUDE]
    if len(no_xgb_node_idx) >= 2:
        res["HBML-no-XGB-NODE"] = _sub_rmse(no_xgb_node_idx)
    short_idx = [i for i, c in enumerate(cols) if c in SHORTCTX_EXPERTS]
    if len(short_idx) >= 2:
        res["HBML-shortctx-pool"] = _sub_rmse(short_idx)
    for c in SHORTCTX_EXPERTS:
        if c in cols:
            res[f"Expert-{c}"] = ev.rmse(L_full[:, cols.index(c)], mask)
    return res


def load_config(ds, h_str, h_disp, ctx, keep):
    fc_dir = os.path.join(OUTPUTS_DIR, ds, f"h-{h_str}hr", f"context-{ctx}hr", "forecasts")
    out = []
    for f_path in sorted(glob.glob(os.path.join(fc_dir, "*_forecasts.csv"))):
        pid = os.path.basename(f_path)[:3]
        if os.path.basename(f_path)[3:] != "_forecasts.csv" or (keep and pid not in keep):
            continue
        meta = ev.read_meta(f_path)
        if not meta or meta.get("settings", {}).get("engine_version") != ecw.ENGINE_VERSION:
            continue
        y = ev.load_targets(ds, pid, root=BASE_DIR)
        if y is None:
            continue
        cols, F = ecw.load_forecasts_matrix(f_path)
        n = min(len(y), len(F))
        y, F = y[:n], F[:n]
        mask = ev.scored_mask(F, y)
        if mask.sum() < int(getattr(G, "min_scored_points", 288)):
            continue
        out.append(dict(pid=pid, y=y, F=F, cols=cols, mask=mask))
    return out


def boot_ci(d, n_boot, seed=Seeds.POOL_MECH_BOOT):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 5:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-only", action="store_true")
    ap.add_argument("--datasets", default="weinstock,cgmacros", help="Comma-separated dataset list.")
    ap.add_argument("--n-boot", "--n_boot", dest="n_boot", type=int, default=5000)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    datasets = [d.strip() for d in a.datasets.split(",") if d.strip()]
    retained = ecw.load_retained_ids()
    rows = []
    for ds in datasets:
        for h_str, h_disp, h in ecw.HORIZONS:
            for ctx in (["full"] if a.full_only else ecw.CONTEXTS):
                parts = load_config(ds, h_str, h_disp, ctx, retained.get((ds, h_disp, ctx)))
                if not parts:
                    continue
                cols = parts[0]["cols"]
                print(f"{ds} h={h_disp} ctx={ctx}: {len(parts)} participants", flush=True)
                # fixed convex weights, participant-level CV
                rng = np.random.default_rng(Seeds.POOL_MECH_FOLDS)
                fold = rng.permutation(len(parts)) % a.folds
                w_cv = {}
                for k in range(a.folds):
                    tr = [p for p, f in zip(parts, fold) if f != k]
                    Ftr = np.vstack([p["F"][p["mask"]] for p in tr])
                    ytr = np.concatenate([p["y"][p["mask"]] for p in tr])
                    wk = simplex_ls(Ftr, ytr)
                    for p, f in zip(parts, fold):
                        if f == k:
                            w_cv[p["pid"]] = wk
                for p in parts:
                    res = participant_variants(p["F"], p["y"], cols, p["mask"], h, w_cv[p["pid"]])
                    for v, r in res.items():
                        rows.append(dict(dataset=ds, horizon=h_disp, context=ctx, id=p["pid"], variant=v, rmse=r))
    if not rows:
        raise SystemExit("No engine-%s forecasts found under Outputs/." % ecw.ENGINE_VERSION)
    os.makedirs(TABLES_DIR, exist_ok=True)
    with open(os.path.join(TABLES_DIR, "pool_mechanism_participant.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = []
    keys = sorted({(r["dataset"], r["horizon"], r["context"]) for r in rows})
    for key in keys:
        sub = [r for r in rows if (r["dataset"], r["horizon"], r["context"]) == key]
        by = {}
        for r in sub:
            by.setdefault(r["variant"], {})[r["id"]] = r["rmse"]
        base = by["HBML"]
        for v, d in by.items():
            ids = sorted(set(d) & set(base))
            diff = np.array([d[i] - base[i] for i in ids])   # positive = variant worse than HBML
            lo, hi = boot_ci(diff, a.n_boot)
            summ.append(dict(dataset=key[0], horizon=key[1], context=key[2], variant=v, n=len(ids),
                             mean_rmse=float(np.mean([d[i] for i in ids])),
                             diff_vs_hbml=float(diff.mean()), diff_ci95_low=lo, diff_ci95_high=hi))
    with open(os.path.join(TABLES_DIR, "pool_mechanism_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    print(f"Wrote pool_mechanism_participant.csv ({len(rows)} rows) and pool_mechanism_summary.csv")


if __name__ == "__main__":
    main()
