#!/usr/bin/env python3
"""analysis/post_review/errors_cost.py -- reference clipping, glucose-range errors and compute cost
(post-review plan Sections 10.3, 10.4 and 11).

Plan: analysis_plans/post_review_analysis_plan_2026-11-28.md (OSF preregistration
doi:10.17605/OSF.IO/E4FQM). Sections 10.1-10.2 (reconciliation with the original source files and
horizon alignment) need the original AZT1D, BrisT1D-Open and OhioT1DM files and are run separately.

Section 10.3 (BrisT1D only). The BrisT1D release is re-converted with data_prep/prepare_parquet_cohorts.py
unchanged except that clipping to [40, 400] mg/dL is switched off, into a temporary directory. Its
grid must match the clipped grid exactly (same rows, same missing slots), which is checked. Targets
are then the unclipped values; forecasts (experts and HBML) are those of the engine run, i.e. computed
from clipped data. For all 12 configurations: D = RMSE(best) - RMSE(HBML) against clipped and against
unclipped targets (the cohort's best expert re-selected on the unclipped scores), per cohort and
pooled with AZT1D and OhioT1DM (their locked rmse_participant.csv values), through
calculate_statistics.paired_stats and the P2 verdict rule. Reported beside the clipped analysis.

Section 10.4. For every cohort, full history, three horizons, for HBML and the whole-record
hindsight-best expert:
  * RMSE in reference ranges < 70, 70-180 and > 180 mg/dL: pooled over all scored targets of the
    cohort, and the participant mean over participants with >= 12 scored targets in the range;
  * the 95th percentile and the maximum of absolute error (pooled over targets; also participant mean
    of the 95th percentile);
  * forecast availability = scored targets / grid slots after burn-in (participant mean, min, max).

Section 11. From the engine metadata (Outputs/*/.../*_forecasts.meta.json, as in
analysis/summarize_engine_timings.py): per-forecast inference time and per-refit training time (one refit per
day) for HBML (seven experts + Hedge update), DevMix (seven experts + one dot product, no update) and
each single expert alone; the hardware is recorded.

Outputs (external_results/post_review/): s10_bristol_unclipped.csv, s10_range_errors.csv,
s10_availability.csv, s11_compute_cost.csv, s11_hardware.txt
Usage: python3 -m analysis.post_review errors_cost
"""
import argparse
import csv
import glob
import json
import os
import platform
import sys
import tempfile
import time

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)
from ExpMethods.globals import Seeds  # noqa: E402

COHORTS = ["weinstock", "cgmacros", "hall", "dubosson", "azt1d", "ohiot1dm", "brist1d"]
DEV = ("weinstock", "cgmacros")
RANGES = [("<70", -np.inf, 70.0), ("70-180", 70.0, 180.0), (">180", 180.0, np.inf)]
MIN_RANGE_TARGETS = 12
CONTEXTS = ["6", "12", "24", "full"]


def range_mask(y, lo, hi):
    with np.errstate(invalid="ignore"):
        return (y >= lo) & (y < hi) if np.isfinite(lo) else (y < hi)


def rmse_sq(sq):
    sq = sq[np.isfinite(sq)]
    return float(np.sqrt(sq.mean())) if len(sq) else float("nan")


def write(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def unclipped_brist1d_root(tmp_root):
    """Re-convert BrisT1D.parquet without clipping into tmp_root (prepare_parquet_cohorts otherwise unchanged)."""
    from data_prep import prepare_parquet_cohorts as ppc
    ppc.CLIP = (-np.inf, np.inf)
    reader = "pandas"
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        reader = "pure"
    ppc.prepare("brist1d", reader, BASE_DIR, tmp_root)
    return tmp_root


def section_10_3(a, out_rows):
    from analysis import calculate_statistics as cstat
    from analysis import pool_external_cohorts as pec
    from analysis.post_review import comparisons as prc
    from ExpMethods import aggregators as agg
    from ExpMethods import evaluation as ev
    from ExpMethods.globals import GlobalValues as G
    from analysis import evaluate_clinical_and_weights as ecw
    from analysis.analyze_pool_mechanism import load_config

    start = int(G.burn_in_steps)
    ext = {ds: prc.load_external(os.path.join(BASE_DIR, "external_results"), ds) for ds in ("azt1d", "ohiot1dm")}
    with tempfile.TemporaryDirectory() as tmp:
        unclipped_brist1d_root(tmp)
        for h_str, h_disp, h in ecw.HORIZONS:
            for ctx in CONTEXTS:
                parts = load_config("brist1d", h_str, h_disp, ctx, None)
                rec = {"clipped": {}, "unclipped": {}}
                n_changed = 0
                for p in parts:
                    F, y, mask, cols = p["F"], p["y"], p["mask"], p["cols"]
                    yu = ev.load_targets("brist1d", p["pid"], root=tmp)
                    if yu is None or len(yu) < len(y) or not np.array_equal(np.isfinite(yu[:len(y)]), np.isfinite(y)):
                        raise SystemExit(f"Unclipped BrisT1D grid differs from the engine grid for {p['pid']}")
                    yu = yu[:len(y)]
                    n_changed += int(np.sum(mask & (yu != y)))
                    L = agg.online_losses(F, y, start, h)
                    pred, _ = agg.run_named(G.primary_hbml, F, L, y, start=start, horizon=h)
                    for kind, tgt in (("clipped", y), ("unclipped", yu)):
                        r = {"HBML": rmse_sq(((pred - tgt) ** 2)[mask])}
                        for k, c in enumerate(cols):
                            r[c] = rmse_sq(((F[:, k] - tgt) ** 2)[mask])
                        rec[kind][p["pid"]] = r
                for kind in ("clipped", "unclipped"):
                    ids = sorted(rec[kind])
                    best = min(prc.EXPERTS, key=lambda c: np.mean([rec[kind][i][c] for i in ids]))
                    ex = np.array([rec[kind][i][best] for i in ids])
                    hb = np.array([rec[kind][i]["HBML"] for i in ids])
                    st = cstat.paired_stats(ex, hb, n_boot=a.n_boot)
                    out_rows.append(dict(scope="brist1d", targets=kind, horizon=h_disp, context=ctx, n=len(ids),
                                         n_scored_targets_changed=n_changed, best_expert=best,
                                         mean_diff=st["paired_diff_mean"], ci95_low=st["ci95_mean_low"],
                                         ci95_high=st["ci95_mean_high"], tost_p=st["tost_boot_p"],
                                         verdict=pec.classify(st)))
                    # pooled P2 with BrisT1D replaced
                    ex_all, hb_all = list(ex), list(hb)
                    for ds in ("azt1d", "ohiot1dm"):
                        df = ext[ds][(h_disp, ctx)]
                        b = prc.best_expert(df)
                        ex_all += list(df[b].astype(float))
                        hb_all += list(df["HBML"].astype(float))
                    st = cstat.paired_stats(np.array(ex_all), np.array(hb_all), n_boot=a.n_boot)
                    out_rows.append(dict(scope="pooled", targets=kind, horizon=h_disp, context=ctx, n=len(ex_all),
                                         n_scored_targets_changed=n_changed, best_expert=best,
                                         mean_diff=st["paired_diff_mean"], ci95_low=st["ci95_mean_low"],
                                         ci95_high=st["ci95_mean_high"], tost_p=st["tost_boot_p"],
                                         verdict=pec.classify(st)))
                print(f"10.3 BrisT1D h={h_disp} ctx={ctx}: {n_changed} scored targets differ when unclipped", flush=True)


def section_10_4(range_rows, avail_rows):
    from ExpMethods import aggregators as agg
    from ExpMethods.globals import GlobalValues as G
    from analysis import evaluate_clinical_and_weights as ecw
    from analysis.analyze_pool_mechanism import load_config

    start = int(G.burn_in_steps)
    retained = ecw.load_retained_ids()
    for h_str, h_disp, h in ecw.HORIZONS:
        for ds in COHORTS:
            keep = retained.get((ds, h_disp, "full")) if ds in DEV else None
            parts = load_config(ds, h_str, h_disp, "full", keep)
            if not parts:
                raise SystemExit(f"No forecasts for {ds} h={h_disp}")
            cols = parts[0]["cols"]
            per = []
            for p in parts:
                F, y, mask = p["F"], p["y"], p["mask"]
                L = agg.online_losses(F, y, start, h)
                pred, _ = agg.run_named(G.primary_hbml, F, L, y, start=start, horizon=h)
                err = {"HBML": pred - y}
                for k, c in enumerate(cols):
                    err[c] = F[:, k] - y
                per.append(dict(y=y, mask=mask, err=err, avail=mask.sum() / max(len(y) - start, 1)))
            best = min(cols, key=lambda c: np.mean([rmse_sq(q["err"][c][q["mask"]] ** 2) for q in per]))
            for method in ("HBML", best):
                label = method if method == "HBML" else "best:" + method
                for rname, lo, hi in RANGES:
                    pooled_sq, part_r, n_t = [], [], 0
                    for q in per:
                        m = q["mask"] & range_mask(q["y"], lo, hi)
                        e2 = q["err"][method][m] ** 2
                        pooled_sq.append(e2)
                        n_t += int(m.sum())
                        if m.sum() >= MIN_RANGE_TARGETS:
                            part_r.append(rmse_sq(e2))
                    range_rows.append(dict(cohort=ds, horizon=h_disp, method=label, range=rname, n_targets=n_t,
                                           rmse_pooled_targets=rmse_sq(np.concatenate(pooled_sq)),
                                           n_participants=len(part_r),
                                           rmse_participant_mean=float(np.mean(part_r)) if part_r else np.nan))
                ae = np.concatenate([np.abs(q["err"][method][q["mask"]]) for q in per])
                ae = ae[np.isfinite(ae)]
                p95_part = [float(np.nanpercentile(np.abs(q["err"][method][q["mask"]]), 95)) for q in per]
                range_rows.append(dict(cohort=ds, horizon=h_disp, method=label, range="all", n_targets=len(ae),
                                       rmse_pooled_targets=float(np.sqrt(np.mean(ae ** 2))),
                                       n_participants=len(per), abs_err_p95_pooled=float(np.percentile(ae, 95)),
                                       abs_err_max=float(ae.max()), abs_err_p95_participant_mean=float(np.mean(p95_part))))
            av = np.array([q["avail"] for q in per])
            avail_rows.append(dict(cohort=ds, horizon=h_disp, n=len(per), availability_mean=float(av.mean()),
                                   availability_min=float(av.min()), availability_max=float(av.max())))
            print(f"10.4 {ds} h={h_disp}: done", flush=True)


def section_11(cost_rows, hw_path):
    from ExpMethods.globals import GlobalValues as G
    from fast_engine.simulation import ENGINE_VERSION
    from analysis import summarize_engine_timings as setm

    recs = []
    for mp in glob.glob(os.path.join(BASE_DIR, "Outputs", "*", "h-*", "context-*", "forecasts", "*_forecasts.meta.json")):
        try:
            meta = json.load(open(mp))
        except (OSError, ValueError):
            continue
        if meta.get("settings", {}).get("engine_version") != ENGINE_VERSION:
            continue
        for name, t in meta["timings"].items():
            recs.append((name, t["forecast_s_mean"], t["fit_s_mean"] if t.get("n_fits") else np.nan))
    if not recs:
        raise SystemExit("No engine metadata found under Outputs/.")
    experts = [e for e in G.experts if any(r[0] == e for r in recs)]
    fc = {e: float(np.mean([r[1] for r in recs if r[0] == e])) for e in experts}
    fit = {e: float(np.nanmean([r[2] for r in recs if r[0] == e])) if any(np.isfinite(r[2]) for r in recs if r[0] == e)
           else 0.0 for e in experts}
    hedge_s, _ = setm.hedge_update_seconds(len(experts))
    rng = np.random.default_rng(Seeds.TIMING)
    w = rng.dirichlet(np.ones(len(experts)))
    f = rng.normal(140, 30, len(experts))
    t0 = time.perf_counter()
    for _ in range(100000):
        float(f @ w)
    dot_s = (time.perf_counter() - t0) / 100000
    all_fc, all_fit = sum(fc.values()), sum(fit.values())
    cost_rows.append(dict(approach="HBML", inference_s_per_forecast=all_fc + hedge_s, refit_s_per_day=all_fit,
                          note="seven experts + Hedge update"))
    cost_rows.append(dict(approach="DevMix", inference_s_per_forecast=all_fc + dot_s, refit_s_per_day=all_fit,
                          note="seven experts + fixed weighted sum, no update"))
    for e in experts:
        cost_rows.append(dict(approach=f"single expert: {e}", inference_s_per_forecast=fc[e], refit_s_per_day=fit[e],
                              note="that expert only"))
    with open(hw_path, "w") as fh:
        fh.write(f"platform: {platform.platform()}\npython: {platform.python_version()}\n"
                 f"processor: {platform.processor()}\ncpu_count: {os.cpu_count()}\n")
        try:
            models = {ln.split(':', 1)[1].strip() for ln in open('/proc/cpuinfo') if ln.startswith('model name')}
            fh.write("cpu_model: " + "; ".join(sorted(models)) + "\n")
        except OSError:
            pass
        fh.write(f"engine_version: {ENGINE_VERSION}\nmetadata_records: {len(recs)}\n"
                 "Expert timings are means over participant-configuration records written by the engine; the Hedge update "
                 "and the DevMix weighted sum are timed on this machine.\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "external_results", "post_review"))
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--sections", default="10.3,10.4,11")
    a = ap.parse_args()
    secs = set(a.sections.split(","))
    os.makedirs(a.out, exist_ok=True)
    if "10.3" in secs:
        rows = []
        section_10_3(a, rows)
        write(os.path.join(a.out, "s10_bristol_unclipped.csv"), rows)
    if "10.4" in secs:
        rr, av = [], []
        section_10_4(rr, av)
        write(os.path.join(a.out, "s10_range_errors.csv"), rr)
        write(os.path.join(a.out, "s10_availability.csv"), av)
    if "11" in secs:
        cr = []
        section_11(cr, os.path.join(a.out, "s11_hardware.txt"))
        write(os.path.join(a.out, "s11_compute_cost.csv"), cr)
    print("Done:", sorted(secs))


if __name__ == "__main__":
    main()
