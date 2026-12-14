#!/usr/bin/env python3
"""analysis/post_review/windows_anchored.py -- re-anchored elapsed-time windows and matched-exposure truncation
(amendment A4; post-review second round, exploratory).

Plan: analysis_plans/post_review_amendment_2026-12-14.md, Section A4 (registered on OSF before it was run).
Full-history context, all horizons, all seven cohorts. Comparators and conventions as in
windows_gaps.py (28 November plan, Section 8): D = RMSE(comparator) - RMSE(HBML) on the same rows,
positive = HBML better; BCa 95% CI (10,000 resamples, seed 42) through calculate_statistics.

Anchor. Day 0 of each participant is the first forecast origin fo = slot of the 288th real reading
(timegrid first_origin), not grid row 288. Row t of a forecast matrix is the target slot; its origin is
t - h.

Clocks. Windows [0,3), [3,7), [7,14), >= 14 days, indexed (a) by origin time (t - h - fo)/288 and
(b) by target time (t - fo)/288. A participant enters a window (per comparator) with >= 72 scored
targets there. For each window: elapsed-day bounds, participants, scored targets, and revealed losses
= scored targets whose feedback (at target time) arrived before the window's end (median and total
over participants). Common-participant sensitivity: only participants with >= 72 scored targets in
every window of that clock and comparator.

Truncation. (i) targets whose origin lies in the first 3 days from fo; (ii) each participant's first R
scored targets, R = Dubosson's median number of scored targets (its revealed losses over the whole
record) at that horizon. Every cohort except Dubosson; best expert re-selected on the truncated data;
calculate_statistics.paired_stats (BCa CI, bootstrap TOST +/-1 mg/dL); inclusion >= 288 scored
targets in the truncated set.

Outputs (external_results/post_review/): a4_windows.csv, a4_truncation.csv
Usage: python -m analysis.post_review windows_anchored
"""
import argparse
import csv
import os
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)
from analysis.post_review import amend_common as ac  # noqa: E402

COHORTS = ["dubosson", "weinstock", "cgmacros", "hall", "azt1d", "ohiot1dm", "brist1d"]
WINDOWS = [("0-3d", 0, 3), ("3-7d", 3, 7), ("7-14d", 7, 14), (">=14d", 14, np.inf)]
CLOCKS = ("origin", "target")
MIN_WINDOW = 72
MIN_SCORED = 288
TRUNC_DAYS = 3
FIT_TARGETS = 288
SPD = 288


def clock_days(n_rows, fo, h, clock):
    t = np.arange(n_rows)
    return ((t - h if clock == "origin" else t) - fo) / SPD


def first_n(mask, n):
    out = np.zeros_like(mask)
    out[np.flatnonzero(mask)[:n]] = True
    return out


def revealed_by(mask, fo, end_days):
    """Scored targets whose feedback arrived before fo + end_days (target time)."""
    if not np.isfinite(end_days):
        return int(mask.sum())
    end = fo + end_days * SPD
    return int(mask[: max(0, int(np.ceil(end)))].sum())


def participant(p, h, w_dm, run_hbml, simplex_ls):
    F, y, mask = p["F"], p["y"], p["mask"]
    hb = run_hbml(F, y, h)
    fit = first_n(mask, FIT_TARGETS)
    w_own = simplex_ls(F[fit], y[fit])
    sq = {"HBML": (hb - y) ** 2, "Uniform": (F.mean(axis=1) - y) ** 2, "Personal": (F @ w_own - y) ** 2}
    if w_dm is not None:
        sq["DevMix"] = (F @ w_dm - y) ** 2
    for k, c in enumerate(p["cols"]):
        sq[c] = (F[:, k] - y) ** 2
    fo = ac.first_origin(y)
    return dict(pid=p["pid"], mask=mask, post_fit=mask & ~fit, sq=sq, fo=fo,
                days={c: clock_days(len(y), fo, h, c) for c in CLOCKS})


def window_rows(P, ds, h_disp, comps, best, ci_mean):
    rows = []
    for clock in CLOCKS:
        for comp in comps:
            # window masks per participant
            wm = []
            for q in P:
                base = q["mask"] & (q["post_fit"] if comp == "Personal" else True)
                wm.append([base & (q["days"][clock] >= lo) & (q["days"][clock] < hi) for _, lo, hi in WINDOWS])
            common = [all(m.sum() >= MIN_WINDOW for m in ms) for ms in wm]
            for sample in ("all", "common"):
                for k, (wname, lo, hi) in enumerate(WINDOWS):
                    d, rc, rh, nt, rev = [], [], [], [], []
                    for q, ms, cm_ in zip(P, wm, common):
                        m = ms[k]
                        if m.sum() < MIN_WINDOW or (sample == "common" and not cm_):
                            continue
                        c_r, h_r = ac.rmse(q["sq"][comp], m), ac.rmse(q["sq"]["HBML"], m)
                        rc.append(c_r)
                        rh.append(h_r)
                        d.append(c_r - h_r)
                        nt.append(int(m.sum()))
                        base = q["mask"] & (q["post_fit"] if comp == "Personal" else True)
                        rev.append(revealed_by(base, q["fo"], hi))
                    st = ci_mean(d)
                    rows.append(dict(cohort=ds, horizon=h_disp, clock=clock, sample=sample, window=wname,
                                     day_start=lo, day_end=hi,
                                     comparator="best:" + comp if comp == best else comp,
                                     n=st["n"], n_scored_targets=int(sum(nt)),
                                     revealed_losses_median=float(np.median(rev)) if rev else np.nan,
                                     revealed_losses_total=int(sum(rev)),
                                     comparator_mean_rmse=float(np.mean(rc)) if rc else np.nan,
                                     hbml_mean_rmse=float(np.mean(rh)) if rh else np.nan,
                                     mean_diff=st["mean"], ci95_low=st["ci95_low"], ci95_high=st["ci95_high"]))
    return rows


def truncation_row(P, ds, h_disp, version, masks, experts, best, paired_stats):
    Q = [(q, m) for q, m in zip(P, masks) if m.sum() >= MIN_SCORED]
    if len(Q) < 2:
        return dict(cohort=ds, horizon=h_disp, version=version, n=len(Q), n_excluded=len(P) - len(Q))
    tbest = min(experts, key=lambda c: np.mean([ac.rmse(q["sq"][c], m) for q, m in Q]))
    ex = np.array([ac.rmse(q["sq"][tbest], m) for q, m in Q])
    hb = np.array([ac.rmse(q["sq"]["HBML"], m) for q, m in Q])
    st = paired_stats(ex, hb)
    return dict(cohort=ds, horizon=h_disp, version=version, n=len(Q), n_excluded=len(P) - len(Q),
                median_scored_targets=float(np.median([m.sum() for _, m in Q])),
                truncated_best=tbest, whole_record_best=best,
                best_mean_rmse=st["expert_mean"], hbml_mean_rmse=st["hbml_mean"],
                mean_diff=st["paired_diff_mean"], ci95_low=st["ci95_mean_low"], ci95_high=st["ci95_mean_high"],
                tost_p=st["tost_boot_p"], tost_ci90_low=st["tost_boot_ci90_low"],
                tost_ci90_high=st["tost_boot_ci90_high"], equivalent=st["equiv_boot"],
                n_hbml_better=st["n_improved"], n_hbml_worse=st["n_worse"])


def run(source, out_dir, devmix_w, n_boot=10000, run_hbml=ac.run_hbml, simplex_ls=None):
    from analysis import calculate_statistics as cstat
    if simplex_ls is None:
        from analysis.analyze_pool_mechanism import simplex_ls

    def ci_mean(d):
        d = np.asarray(d, float)
        d = d[np.isfinite(d)]
        if len(d) < 2:
            return dict(n=len(d), mean=float(d.mean()) if len(d) else np.nan, ci95_low=np.nan, ci95_high=np.nan)
        lo, hi, _ = cstat.boot_ci(d, np.mean, n_boot)
        return dict(n=len(d), mean=float(d.mean()), ci95_low=lo, ci95_high=hi)

    def paired_stats(ex, hb):
        return cstat.paired_stats(ex, hb, n_boot=n_boot)

    win_rows, trunc_rows = [], []
    for h_str, h_disp, h in ac.HORIZONS:
        R = None
        for ds in COHORTS:
            parts = source.parts(ds, h_str, h_disp, "full")
            if not parts:
                raise SystemExit(f"No forecasts for {ds} h={h_disp}")
            cols = parts[0]["cols"]
            w_dm = np.array([float(devmix_w[h_disp][c]) for c in cols]) if h_disp in devmix_w else None
            P = [participant(p, h, w_dm, run_hbml, simplex_ls) for p in parts]
            best = min(cols, key=lambda c: np.mean([ac.rmse(q["sq"][c], q["mask"]) for q in P]))
            comps = [best, "Uniform"] + (["DevMix"] if w_dm is not None else []) + ["Personal"]
            win_rows += window_rows(P, ds, h_disp, comps, best, ci_mean)
            if ds == "dubosson":
                R = int(np.median([q["mask"].sum() for q in P]))
                trunc_rows.append(dict(cohort=ds, horizon=h_disp, version="reference", n=len(P),
                                       dubosson_median_revealed=R))
                continue
            m3 = [q["mask"] & (q["days"]["origin"] >= 0) & (q["days"]["origin"] < TRUNC_DAYS) for q in P]
            trunc_rows.append(truncation_row(P, ds, h_disp, "first 3 days from first origin", m3, cols, best,
                                             paired_stats))
            mR = [first_n(q["mask"], R) for q in P]
            row = truncation_row(P, ds, h_disp, "first R revealed losses (R = Dubosson median)", mR, cols, best,
                                 paired_stats)
            row["R"] = R
            trunc_rows.append(row)
            print(f"A4 h={h_disp} {ds}: {len(P)} participants", flush=True)
    ac.write_csv(os.path.join(out_dir, "a4_windows.csv"), win_rows)
    ac.write_csv(os.path.join(out_dir, "a4_truncation.csv"), trunc_rows)
    return win_rows, trunc_rows


def read_devmix(out_dir):
    w = {}
    p = os.path.join(out_dir, "devmix_weights.csv")
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            if r["context"] == "full":
                w[r["horizon"]] = r
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "external_results", "post_review"))
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    run(ac.CachedForecasts(), a.out, read_devmix(a.out), a.n_boot)


if __name__ == "__main__":
    main()
