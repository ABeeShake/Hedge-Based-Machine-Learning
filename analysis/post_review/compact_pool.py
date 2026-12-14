#!/usr/bin/env python3
"""analysis/post_review/compact_pool.py -- compact expert pool (amendment A6; post-review second round,
exploratory).

Plan: analysis_plans/post_review_amendment_2026-12-14.md, Section A6 (registered on OSF before it was run).

Pool rule (development data only, fixed in the amendment): remove every expert whose leave-one-out
removal lowered the development cohort-mean RMSE at every horizon in both development cohorts
(full history, overleaf/tables/pool_mechanism_summary.csv = Supplementary Table S18; on that table this
removes Persistence only). HBML-SFH-Sqrt is rerun on the cached forecasts with the remaining experts for
all cohorts and the 12 configurations, scored on the same rows as the locked analysis.

Reported: participant RMSE of the compact pool; D = RMSE(comparator) - RMSE(compact), positive = compact
better, against the seven-expert HBML and against the hindsight-best expert, with BCa 95% CI and bootstrap
TOST per cohort (comparisons.single) and for the pooled replication (comparisons.pooled_row); cost per
forecast and per daily refit from s11_compute_cost.csv with the removed experts' costs subtracted (no new
timing). The seven-expert pool remains primary.

Outputs (external_results/post_review/): a6_pool.csv, a6_participant.csv, a6_comparison.csv, a6_cost.csv
Usage: python -m analysis.post_review compact_pool
"""
import argparse
import os
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)
from analysis.post_review import amend_common as ac  # noqa: E402

COHORTS = ac.DEV + ac.EXTERNAL + [ac.STRATUM_15]


def pool_rule(summary_rows):
    """Experts whose removal lowered dev cohort-mean RMSE at every horizon in both dev cohorts (full history)."""
    removed = []
    for e in ac.EXPERTS:
        ok = True
        for ds in ac.DEV:
            for _, h_disp, _ in ac.HORIZONS:
                r = [x for x in summary_rows if x["dataset"] == ds and str(x["horizon"]) == h_disp
                     and str(x["context"]) == "full" and x["variant"] == f"HBML-minus-{e}"]
                if len(r) != 1:
                    raise SystemExit(f"pool_mechanism_summary.csv: no unique row for {ds} h={h_disp} minus {e}")
                ok &= float(r[0]["diff_vs_hbml"]) < 0
        if ok:
            removed.append(e)
    return removed


def run(source, out_dir, removed, cost_rows=None, run_hbml=ac.run_hbml, n_boot_ci=10000):
    from analysis.post_review import comparisons as prc
    prc.N_BOOT = n_boot_ci
    p_rows, c_rows = [], []
    for h_str, h_disp, h in ac.HORIZONS:
        for ctx in ac.CONTEXTS:
            res = {}
            for ds in COHORTS:
                parts = source.parts(ds, h_str, h_disp, ctx)
                tab = source.hbml_table(ds, h_disp, ctx)
                if not parts:
                    continue
                ac.check_n_scored(ds, h_disp, ctx, parts, tab)
                keep = [i for i, c in enumerate(parts[0]["cols"]) if c not in removed]
                rows = {}
                for p in parts:
                    pred = run_hbml(p["F"][:, keep], p["y"], h)
                    r = ac.rmse((pred - p["y"]) ** 2, p["mask"])
                    rows[p["pid"]] = r
                    p_rows.append(dict(dataset=ds, horizon=h_disp, context=ctx, id=p["pid"],
                                       n_scored=int(p["mask"].sum()), HBML_compact=r))
                if tab is None:
                    continue
                ids = [i for i in tab.index if i in rows]
                sub = tab.loc[ids]
                best = min(ac.EXPERTS, key=lambda e: sub[e].mean())
                res[ds] = dict(compact=np.array([rows[i] for i in ids]), HBML=sub["HBML"].to_numpy(float),
                               best=sub[best].to_numpy(float), best_name=best)
            for comp in ("HBML", "best"):
                for ds, r in res.items():
                    c_rows.append(dict(comparator="seven-expert HBML" if comp == "HBML" else "hindsight-best expert",
                                       best_expert=r["best_name"] if comp == "best" else "", cohort=ds,
                                       horizon=h_disp, context=ctx,
                                       role="in-sample" if ds in ac.DEV else
                                       ("descriptive" if ds == ac.STRATUM_15 else "external"),
                                       **prc.single(r[comp], r["compact"])))
                if all(ds in res for ds in ac.REPLICATION):
                    c_rows.append(dict(comparator="seven-expert HBML" if comp == "HBML" else "hindsight-best expert",
                                       best_expert="per cohort" if comp == "best" else "", cohort="pooled",
                                       horizon=h_disp, context=ctx, role="external",
                                       **prc.pooled_row([res[ds][comp] for ds in ac.REPLICATION],
                                                        [res[ds]["compact"] for ds in ac.REPLICATION])))
            print(f"A6 h={h_disp} ctx={ctx}: done", flush=True)
    ac.write_csv(os.path.join(out_dir, "a6_pool.csv"),
                 [dict(expert=e, in_compact_pool=e not in removed) for e in ac.EXPERTS])
    ac.write_csv(os.path.join(out_dir, "a6_participant.csv"), p_rows)
    ac.write_csv(os.path.join(out_dir, "a6_comparison.csv"), c_rows)
    if cost_rows:
        cost = {r["approach"]: r for r in cost_rows}
        inf = float(cost["HBML"]["inference_s_per_forecast"]) - sum(
            float(cost[f"single expert: {e}"]["inference_s_per_forecast"]) for e in removed)
        ref = float(cost["HBML"]["refit_s_per_day"]) - sum(
            float(cost[f"single expert: {e}"]["refit_s_per_day"]) for e in removed)
        ac.write_csv(os.path.join(out_dir, "a6_cost.csv"), [
            dict(approach="HBML (seven experts)", inference_s_per_forecast=float(cost["HBML"]["inference_s_per_forecast"]),
                 refit_s_per_day=float(cost["HBML"]["refit_s_per_day"])),
            dict(approach="HBML (compact pool)", inference_s_per_forecast=inf, refit_s_per_day=ref,
                 note="s11_compute_cost.csv minus the removed experts' single-expert costs")])
    return c_rows


def main():
    import csv
    from ExpMethods import paths
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "external_results", "post_review"))
    a = ap.parse_args()
    with open(os.path.join(paths.TABLES_DIR, "pool_mechanism_summary.csv"), newline="") as f:
        removed = pool_rule(list(csv.DictReader(f)))
    print(f"A6 pool rule removes: {removed}", flush=True)
    if not removed:
        raise SystemExit("The pool rule removes no expert; A6 is reported as not applicable.")
    cost = None
    cp = os.path.join(a.out, "s11_compute_cost.csv")
    if os.path.exists(cp):
        with open(cp, newline="") as f:
            cost = list(csv.DictReader(f))
    run(ac.CachedForecasts(), a.out, removed, cost)


if __name__ == "__main__":
    main()
