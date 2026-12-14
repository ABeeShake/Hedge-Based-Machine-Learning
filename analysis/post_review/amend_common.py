"""analysis/post_review/amend_common.py -- shared helpers for the amendment of 14 December 2026 (A3-A6).

Plan: analysis_plans/post_review_amendment_2026-12-14.md (registered on OSF as an update to
doi:10.17605/OSF.IO/E4FQM before any A2-A6 analysis was run).

Every A3-A6 module reads cached Engine v2.3 forecasts through a *source*: an object with

    parts(ds, h_str, h_disp, ctx)  -> list of dict(pid, F, y, cols, mask)   (retained ids for dev cohorts)
    hbml_table(ds, h_disp, ctx)    -> pandas DataFrame indexed by id with HBML, expert and n_scored columns
                                      (the locked participant RMSE tables), or None

`CachedForecasts` is the real source (VM / workstation with Outputs/). Tests pass a synthetic source,
so the full pipeline of each module can be exercised without study data.
"""
import os
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)
from ExpMethods.globals import Seeds  # noqa: E402

EXPERTS = ["ARIMA", "ETS", "NHITS", "NODE", "XGBoost", "Persistence", "RunningMean"]
HORIZONS = [("half", "0.5", 6), ("2", "2", 24), ("5", "5", 60)]
CONTEXTS = ["6", "12", "24", "full"]
DEV = ["weinstock", "cgmacros"]
GLUCOBENCH = ["hall", "dubosson"]
REPLICATION = ["azt1d", "ohiot1dm", "brist1d"]
EXTERNAL = GLUCOBENCH + REPLICATION
STRATUM_15 = "brist1d_15min"
BURN_IN = 288                  # GlobalValues.burn_in_steps
SEED = Seeds.CALIBRATION       # 2027: the one seed of the amendment (A2 and A3)


class CachedForecasts:
    """Real data: Outputs/<ds>/h-<h>hr/context-<ctx>hr/forecasts and the locked RMSE tables."""

    def __init__(self, results_root=None, dev_table=None):
        from analysis import evaluate_clinical_and_weights as ecw
        from analysis.post_review import comparisons as prc
        from ExpMethods import paths
        self._retained = ecw.load_retained_ids()
        root = results_root or os.path.join(BASE_DIR, "external_results")
        self._tables = {ds: prc.load_external(root, ds) for ds in EXTERNAL + [STRATUM_15]}
        self._tables.update(prc.load_dev(dev_table or os.path.join(paths.TABLES_DIR, "rmse_participant.csv")))

    def parts(self, ds, h_str, h_disp, ctx):
        from analysis.analyze_pool_mechanism import load_config
        keep = self._retained.get((ds, h_disp, ctx)) if ds in DEV else None
        if ds in DEV and not keep:
            raise SystemExit(f"No retained {ds} ids for h={h_disp} ctx={ctx}")
        out = load_config(ds, h_str, h_disp, ctx, keep)
        if ds in DEV and len(out) != len(keep):
            raise SystemExit(f"{ds} h={h_disp} ctx={ctx}: {len(out)} forecast files, {len(keep)} retained ids")
        return out

    def hbml_table(self, ds, h_disp, ctx):
        return self._tables.get(ds, {}).get((h_disp, ctx))


def run_hbml(F, y, h, start=BURN_IN):
    """Primary aggregator predictions (GlobalValues.primary_hbml) on forecast matrix F."""
    from ExpMethods import aggregators as agg
    from ExpMethods.globals import GlobalValues as G
    L = agg.online_losses(F, y, start, h)
    pred, _ = agg.run_named(G.primary_hbml, F, L, y, start=start, horizon=h)
    return np.asarray(pred, float)


def rmse(sq, mask):
    v = np.asarray(sq, float)[mask]
    v = v[np.isfinite(v)]
    return float(np.sqrt(v.mean())) if len(v) else float("nan")


def first_origin(y, burn_in=BURN_IN):
    """Slot of the burn_in-th real reading (timegrid.TimeGrid.first_origin on the target series)."""
    obs = np.flatnonzero(np.isfinite(np.asarray(y, float)))
    return int(obs[min(burn_in, len(obs)) - 1]) if len(obs) else len(y)


def check_n_scored(ds, h, ctx, parts, table):
    """The amendment scores on exactly the rows of the locked analysis: n_scored must agree."""
    if table is None or "n_scored" not in table.columns:
        return
    for p in parts:
        if p["pid"] in table.index and int(table.loc[p["pid"], "n_scored"]) != int(p["mask"].sum()):
            raise SystemExit(f"{ds} {p['pid']} h={h} ctx={ctx}: scored rows differ from the locked table")


def write_csv(path, rows):
    import csv
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)", flush=True)
