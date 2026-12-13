#!/usr/bin/env python3
"""analysis/post_review/windows_gaps.py -- elapsed-time windows, short-record truncation, long gaps and a
weight-reset variant (post-review plan Sections 8 and 9; exploratory).

Plan: analysis_plans/post_review_analysis_plan_2026-11-28.md (OSF preregistration
doi:10.17605/OSF.IO/E4FQM). Runs on cached Engine v2.3 forecasts, full-history context, all three
horizons. All analyses here are exploratory.

Conventions
  * Row t of a forecast matrix is the forecast for target slot t. Scored rows: scored_mask (as for
    every RMSE in the paper). Elapsed time since the end of burn-in for target t:
    (t - burn_in_steps) / 288 days (5-min grid).
  * D = RMSE(comparator) - RMSE(HBML) on the same rows; positive = HBML better.
  * Intervals: calculate_statistics.boot_ci (BCa, 10,000 resamples, seed 42); truncation also uses
    calculate_statistics.paired_stats (bootstrap TOST +/-1 mg/dL).
  * Whole-record hindsight-best expert: lowest cohort-mean whole-record RMSE in the configuration.

Section 8 (windows). For every cohort, scored targets are split into [0,3), [3,7), [7,14) and >= 14 days
after burn-in. In each window: mean RMSE and D for the whole-record hindsight-best expert, Uniform,
DevMix (weights from devmix_weights.csv, full history) and frozen personal weights (simplex least
squares on the participant's first 288 scored targets, then frozen; evaluated only on later targets,
with HBML compared on the same targets). A participant enters a window (per comparator) with >= 72
scored targets there.

Section 8 (truncation). Every record except Dubosson is restricted to scored targets in [0, 3) days
after burn-in. Each cohort's best expert is re-selected on the truncated data and HBML is compared
with it (BCa CI, TOST). HBML and the experts are causal, so these forecasts equal those of a truncated
run. A participant is included with >= 288 scored targets in the truncated window (the unchanged
inclusion rule).

Section 9 (gaps). Weinstock and BrisT1D. A long gap is > 24 h (288 slots) between consecutive real
readings; it ends at the first reading after it (row g). Post-gap targets: scored targets in
[g, g + 288). Per participant with >= 1 long gap (and >= 1 scored post-gap target): RMSE in post-gap
targets vs all other scored targets, for HBML, the best expert and Uniform (difference post - other).
Reset variant: HBML-SFH-Sqrt rerun with weights and cumulative losses reset to uniform at every gap end
(state reset before the update at step g; forecasts for targets >= g + h use the new state). D(reset)
= RMSE(reset) - RMSE(standard HBML) on post-gap targets and on the whole record.

Outputs (external_results/post_review/): s8_windows.csv, s8_truncation.csv, s9_gap_rmse.csv,
s9_reset_variant.csv, s9_gap_counts.csv
Usage: python3 -m analysis.post_review windows_gaps
"""
import argparse
import csv
import os
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)

COHORTS = ["weinstock", "cgmacros", "hall", "dubosson", "azt1d", "ohiot1dm", "brist1d"]
DEV = ("weinstock", "cgmacros")
GAP_COHORTS = ("weinstock", "brist1d")
WINDOWS = [("0-3d", 0, 3), ("3-7d", 3, 7), ("7-14d", 7, 14), (">=14d", 14, np.inf)]
MIN_WINDOW = 72
MIN_SCORED = 288
TRUNC_DAYS = 3
GAP_SLOTS = 288
POST_GAP_SLOTS = 288
FIT_TARGETS = 288
SLOTS_PER_DAY = 288


# ----------------------------------------------------------------------------- pure helpers
def elapsed_days(n_rows, start):
    return (np.arange(n_rows) - start) / SLOTS_PER_DAY


def sq_rmse(sq, mask):
    v = sq[mask]
    v = v[np.isfinite(v)]
    return float(np.sqrt(v.mean())) if len(v) else float("nan")


def first_n_mask(mask, n):
    idx = np.flatnonzero(mask)
    fit = np.zeros_like(mask)
    post = np.zeros_like(mask)
    fit[idx[:n]] = True
    post[idx[n:]] = True
    return fit, post


def gap_ends(y, gap_slots=GAP_SLOTS):
    """Rows of the first real reading after each run of > gap_slots slots without readings."""
    obs = np.flatnonzero(np.isfinite(y))
    if len(obs) < 2:
        return []
    d = np.diff(obs)
    return [int(obs[i + 1]) for i in np.flatnonzero(d > gap_slots)]


def post_gap_mask(n_rows, ends, mask, length=POST_GAP_SLOTS):
    m = np.zeros(n_rows, dtype=bool)
    for g in ends:
        m[g:min(n_rows, g + length)] = True
    return m & mask


def reset_predictions(run_fn, F, L, y, start, h, ends):
    """HBML predictions with the aggregator state reset before step g for every g in `ends`.

    Each reset segment runs only up to `min(T, next_reset + h)` (O(T) total instead of O(G*T)),
    matching the exact uninterrupted run from the largest r_k <= t - h.
    """
    T = len(F)
    resets = sorted({int(e) for e in ends if int(e) >= start})
    if not resets:
        return np.array(run_fn(F, L, y, start, h), dtype=float)
    pred = np.zeros(T, dtype=float)
    first_end = min(T, resets[0] + h)
    init_seg = np.array(run_fn(F[:first_end], L[:first_end], y[:first_end], start, h), dtype=float)
    pred[:first_end] = init_seg
    for i, r in enumerate(resets):
        seg_end = min(T, resets[i + 1] + h) if i + 1 < len(resets) else T
        if r + h >= seg_end:
            continue
        seg = np.array(run_fn(F[r:seg_end], L[r:seg_end], y[r:seg_end], 0, h), dtype=float)
        pred[r + h:seg_end] = seg[h:]
    return pred


# ----------------------------------------------------------------------------- statistics
def ci_mean(d, n_boot):
    from analysis import calculate_statistics as cstat
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return dict(n=len(d), mean=float(d.mean()) if len(d) else np.nan, ci95_low=np.nan, ci95_high=np.nan)
    lo, hi, _ = cstat.boot_ci(d, np.mean, n_boot)
    return dict(n=len(d), mean=float(d.mean()), ci95_low=lo, ci95_high=hi)


def write(path, rows):
    from ExpMethods.common import write_csv
    write_csv(path, rows)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "external_results", "post_review"))
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()

    from analysis import calculate_statistics as cstat
    from ExpMethods import aggregators as agg
    from ExpMethods.globals import GlobalValues as G
    from analysis import evaluate_clinical_and_weights as ecw
    from analysis.analyze_pool_mechanism import load_config, simplex_ls

    start = int(G.burn_in_steps)
    retained = ecw.load_retained_ids()

    def run_fn(F, L, y, st, h):
        pred, _ = agg.run_named(G.primary_hbml, F, L, y, start=st, horizon=h)
        return pred

    devmix_w = {}
    with open(os.path.join(a.out, "devmix_weights.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if r["context"] == "full":
                devmix_w[r["horizon"]] = r
    win_rows, trunc_rows, gap_rows, reset_rows, gap_count_rows = [], [], [], [], []

    for h_str, h_disp, h in ecw.HORIZONS:
        for ds in COHORTS:
            keep = retained.get((ds, h_disp, "full")) if ds in DEV else None
            parts = load_config(ds, h_str, h_disp, "full", keep)
            if not parts:
                raise SystemExit(f"No forecasts for {ds} h={h_disp}")
            cols = parts[0]["cols"]
            w_dm = np.array([float(devmix_w[h_disp][c]) for c in cols])
            # per-participant squared-error series
            P = []
            for p in parts:
                F, y, mask = p["F"], p["y"], p["mask"]
                L = agg.online_losses(F, y, start, h)
                hb = run_fn(F, L, y, start, h)
                fit, post_fit = first_n_mask(mask, FIT_TARGETS)
                w_own = simplex_ls(F[fit], y[fit])
                sq = {"HBML": (hb - y) ** 2, "Uniform": (F.mean(axis=1) - y) ** 2,
                      "DevMix": (F @ w_dm - y) ** 2, "Personal": (F @ w_own - y) ** 2}
                for k, c in enumerate(cols):
                    sq[c] = (F[:, k] - y) ** 2
                P.append(dict(pid=p["pid"], F=F, y=y, L=L, mask=mask, post_fit=post_fit, sq=sq, hb=hb,
                              days=elapsed_days(len(y), start)))
            exp_cols = list(cols)
            best = min(exp_cols, key=lambda c: np.mean([sq_rmse(q["sq"][c], q["mask"]) for q in P]))

            # ---- Section 8: windows
            for wname, lo, hi in WINDOWS:
                for comp in [best, "Uniform", "DevMix", "Personal"]:
                    d, rc, rh = [], [], []
                    for q in P:
                        m = q["mask"] & (q["days"] >= lo) & (q["days"] < hi)
                        if comp == "Personal":
                            m = m & q["post_fit"]
                        if m.sum() < MIN_WINDOW:
                            continue
                        c_r, h_r = sq_rmse(q["sq"][comp], m), sq_rmse(q["sq"]["HBML"], m)
                        rc.append(c_r)
                        rh.append(h_r)
                        d.append(c_r - h_r)
                    st = ci_mean(d, a.n_boot)
                    win_rows.append(dict(cohort=ds, horizon=h_disp, window=wname,
                                         comparator="best:" + comp if comp == best else comp,
                                         n=st["n"], comparator_mean_rmse=float(np.mean(rc)) if rc else np.nan,
                                         hbml_mean_rmse=float(np.mean(rh)) if rh else np.nan,
                                         mean_diff=st["mean"], ci95_low=st["ci95_low"], ci95_high=st["ci95_high"]))

            # ---- Section 8: truncation
            if ds != "dubosson":
                Q = []
                for q in P:
                    m = q["mask"] & (q["days"] >= 0) & (q["days"] < TRUNC_DAYS)
                    if m.sum() >= MIN_SCORED:
                        Q.append((q, m))
                if len(Q) >= 2:
                    tbest = min(exp_cols, key=lambda c: np.mean([sq_rmse(q["sq"][c], m) for q, m in Q]))
                    ex = np.array([sq_rmse(q["sq"][tbest], m) for q, m in Q])
                    hbv = np.array([sq_rmse(q["sq"]["HBML"], m) for q, m in Q])
                    st = cstat.paired_stats(ex, hbv, n_boot=a.n_boot)
                    trunc_rows.append(dict(cohort=ds, horizon=h_disp, n=len(Q), n_excluded=len(P) - len(Q),
                                           truncated_best=tbest, whole_record_best=best,
                                           best_mean_rmse=st["expert_mean"], hbml_mean_rmse=st["hbml_mean"],
                                           mean_diff=st["paired_diff_mean"], ci95_low=st["ci95_mean_low"],
                                           ci95_high=st["ci95_mean_high"], tost_p=st["tost_boot_p"],
                                           tost_ci90_low=st["tost_boot_ci90_low"],
                                           tost_ci90_high=st["tost_boot_ci90_high"],
                                           equivalent=st["equiv_boot"], n_hbml_better=st["n_improved"],
                                           n_hbml_worse=st["n_worse"]))

            # ---- Section 9: gaps and reset
            if ds in GAP_COHORTS:
                diffs = {m: [] for m in ("HBML", best, "Uniform")}
                post_vs_hbml = {m: [] for m in (best, "Uniform")}
                d_reset_post, d_reset_all = [], []
                n_with_gap = n_gaps = 0
                for q in P:
                    ends = [g for g in gap_ends(q["y"]) if g >= start]
                    if not ends:
                        continue
                    pg = post_gap_mask(len(q["y"]), ends, q["mask"])
                    other = q["mask"] & ~pg
                    if pg.sum() == 0 or other.sum() == 0:
                        continue
                    n_with_gap += 1
                    n_gaps += len(ends)
                    for m in diffs:
                        diffs[m].append(sq_rmse(q["sq"][m], pg) - sq_rmse(q["sq"][m], other))
                    for m in post_vs_hbml:
                        post_vs_hbml[m].append(sq_rmse(q["sq"][m], pg) - sq_rmse(q["sq"]["HBML"], pg))
                    pr = reset_predictions(run_fn, q["F"], q["L"], q["y"], start, h, ends)
                    sq_r = (pr - q["y"]) ** 2
                    d_reset_post.append(sq_rmse(sq_r, pg) - sq_rmse(q["sq"]["HBML"], pg))
                    d_reset_all.append(sq_rmse(sq_r, q["mask"]) - sq_rmse(q["sq"]["HBML"], q["mask"]))
                gap_count_rows.append(dict(cohort=ds, horizon=h_disp, n_participants=len(P),
                                           n_with_long_gap=n_with_gap, n_long_gaps=n_gaps))
                for m, d in diffs.items():
                    st = ci_mean(d, a.n_boot)
                    gap_rows.append(dict(cohort=ds, horizon=h_disp, method=("best:" + m) if m == best else m,
                                         contrast="post-gap minus other", n=st["n"], mean_diff=st["mean"],
                                         ci95_low=st["ci95_low"], ci95_high=st["ci95_high"]))
                for m, d in post_vs_hbml.items():
                    st = ci_mean(d, a.n_boot)
                    gap_rows.append(dict(cohort=ds, horizon=h_disp, method=("best:" + m) if m == best else m,
                                         contrast="comparator minus HBML, post-gap targets", n=st["n"],
                                         mean_diff=st["mean"], ci95_low=st["ci95_low"], ci95_high=st["ci95_high"]))
                for scope, d in (("post-gap targets", d_reset_post), ("whole record", d_reset_all)):
                    st = ci_mean(d, a.n_boot)
                    reset_rows.append(dict(cohort=ds, horizon=h_disp, scope=scope,
                                           contrast="reset minus standard HBML", n=st["n"], mean_diff=st["mean"],
                                           ci95_low=st["ci95_low"], ci95_high=st["ci95_high"]))
            print(f"h={h_disp} {ds}: {len(P)} participants done", flush=True)

    for name, rows in (("s8_windows.csv", win_rows), ("s8_truncation.csv", trunc_rows),
                       ("s9_gap_rmse.csv", gap_rows), ("s9_reset_variant.csv", reset_rows),
                       ("s9_gap_counts.csv", gap_count_rows)):
        write(os.path.join(a.out, name), rows)
        print(f"Wrote {name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
