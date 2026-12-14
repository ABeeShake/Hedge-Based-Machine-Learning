#!/usr/bin/env python3
"""analysis/post_review/detector.py -- chronological hypoglycaemia detector with thresholds locked on Weinstock.

Post-review analysis plan (analysis_plans/post_review_analysis_plan_2026-11-28.md, OSF
preregistration submitted 29 Nov 2026), Section 7. This is the only alarm comparison the manuscript
interprets. Runs on cached Engine v2.3 forecasts, 30-minute horizon (h = 6 slots), full history.

Index convention (as in the engine): row t of a forecast matrix is the forecast FOR target slot t,
issued at s = t - h. A forecast is issued at s when every expert forecast in row s + h is finite and
non-zero (ExpMethods.aggregators.scorable without the target-reading condition), and s + h lies in
the evaluation window (GlobalValues.eval_slice). Whether a reading later arrives at the target does
not matter to the detector.

Detectors (each with its own threshold theta):
  HBML         primary aggregator forecast (globals.primary_hbml, run on the cached expert forecasts)
  DevRef       the development-selected expert for 30 min, full history (plan Section 3: lowest
               participant-averaged RMSE over Weinstock + CGMacros, each participant weighted equally)
  Persistence  the Persistence expert, i.e. the current reading at issue time

Notification at issue time s: forecast < theta, detector armed, and no notification in (s - 6, s).
The detector starts armed, disarms at each notification and re-arms at the first later issue time
whose forecast is >= theta. Prediction window: (s, s + h + 6].

Each notification is, in this order:
  early true    an evaluable episode has onset t_start in the window (so s < t_start); warning time
                (t_start - s) x 5 min. Matching is one-to-one: an episode is detected by its earliest
                early-true notification; later ones for the same episode are "duplicate true"
                (reported; counted neither as false nor in PPV). If several onsets fall in one window,
                the earliest is used.
  late          t_start <= s <= t_end for some episode
  unassessable  otherwise, if fewer than 50% of the window's slots hold real readings
  false         otherwise

Episodes: evaluate_clinical_and_weights.find_hypo_episodes (unchanged; left-censored excluded).
An episode is evaluable if at least one forecast was issued in (t_start - h - 6, t_start).

Metrics (pooled over a cohort's participants): sensitivity = detected / evaluable episodes, for warning
>= 5 min and >= 15 min; event PPV = early true / (early true + false); false notifications per day of
follow-up with forecasts available (issue times / 288).

Threshold locking: for each detector, theta in {70, ..., 90} mg/dL; choose the largest theta whose
pooled Weinstock false-notification rate is <= 0.65 per day. Thresholds are then fixed and applied
unchanged to Hall, Dubosson, AZT1D, OhioT1DM and BrisT1D (CGMacros: descriptive only).

External test: paired differences from HBML (DevRef - HBML, Persistence - HBML) in sensitivity, PPV and
false-notification rate, with participant-clustered bootstrap 95% percentile intervals (2,000
resamples, seed 7, the same resamples for all detectors within a cohort). Resamples in which a metric
is undefined (no evaluable episode, or no early-true or false notification) are excluded from that
metric's interval and counted.

Outputs (default external_results/post_review/):
  s7_participant.csv          participant x detector at the locked thresholds (+ episode flow)
  s7_threshold_curve.csv      Weinstock pooled false-notification rate (and other metrics) by theta
  s7_locked_thresholds.csv    the three locked thresholds
  s7_cohort_metrics.csv       cohort x detector metrics at the locked thresholds
  s7_paired_differences.csv   cohort x detector x metric differences from HBML with bootstrap CI
  s7_episode_flow.csv         cohort episode flow: low runs -> merged -> duration-qualified ->
                              left-censored -> not evaluable -> evaluable

Deviation (30 Nov 2026, plan Section 12): on Weinstock no theta in 70-90 met the limit for DevRef.
HBML and Persistence are locked under the registered rule; DevRef is run at the fixed fallback
theta = 70 mg/dL (--descriptive-fallback DevRef=70), reported descriptively only, with no paired
differences and no interpretation.

Usage: python3 -m analysis.post_review detector --descriptive-fallback DevRef=70
"""
import argparse
import os
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)
from ExpMethods.globals import Seeds  # noqa: E402

H = 6                       # 30-min horizon, slots
REFRACTORY = 6              # 30 min
WINDOW = H + 6              # prediction window (s, s + h + 6]
THETAS = list(range(70, 91))
FAR_LIMIT = 0.65
LOCK_COHORT = "weinstock"
EXTERNAL = ["hall", "dubosson", "azt1d", "ohiot1dm", "brist1d"]
DESCRIPTIVE = ["cgmacros"]
DETECTORS = ["HBML", "DevRef", "Persistence"]
N_BOOT = 2000
BOOT_SEED = Seeds.HYPO_BOOT
EXPERTS = ["ARIMA", "ETS", "NHITS", "NODE", "XGBoost", "Persistence", "RunningMean"]


# ----------------------------------------------------------------------------- episodes
def episode_flow(y, true_thresh=70.0, min_ep_slots=3, min_gap_slots=6, join_slots=2, onset_lookback_slots=6):
    """Same episode definition as ExpMethods.common.find_hypo_episodes, with stage counts."""
    from ExpMethods.common import find_hypo_episodes
    return find_hypo_episodes(
        y, true_thresh=true_thresh, min_ep_slots=min_ep_slots,
        min_gap_slots=min_gap_slots, join_slots=join_slots,
        onset_lookback_slots=onset_lookback_slots, return_flow=True,
    )


# ----------------------------------------------------------------------------- detector
def issued_mask(F, n_rows, eval_slice):
    """issued[s] for issue times s: row s + H issued and inside the evaluation window."""
    row_ok = np.all(np.isfinite(F) & (F != 0), axis=1)
    win = np.zeros(n_rows, dtype=bool)
    win[eval_slice] = True
    row_ok &= win
    issued = np.zeros(n_rows, dtype=bool)
    issued[:n_rows - H] = row_ok[H:]
    return issued


def notifications(fc_issue, issue_times, theta):
    """fc_issue[s]: forecast issued at s (for s + H). Returns notification times."""
    if len(issue_times) == 0:
        return []
    below = np.asarray(fc_issue, dtype=float)[issue_times] < theta
    if not below.any():
        return []
    out = []
    armed = True
    last = -10 ** 9
    for s, is_low in zip(issue_times.tolist(), below.tolist()):
        if is_low:
            if armed and s - last >= REFRACTORY:
                out.append(s)
                last = s
                armed = False
        else:
            armed = True
    return out


def classify(notes, episodes, evaluable, y):
    import bisect
    n = len(y)
    obs = np.isfinite(y).astype(np.int32)
    obs_cs = np.empty(n + 1, dtype=np.int32)
    obs_cs[0] = 0
    np.cumsum(obs, out=obs_cs[1:])

    eval_eps = sorted((st, en) for (st, en), e in zip(episodes, evaluable) if e)
    eval_starts = [st for st, _ in eval_eps]
    all_eps = sorted(episodes)
    all_starts = [st for st, _ in all_eps]

    detected = {}
    c = dict(early_true=0, duplicate_true=0, late=0, unassessable=0, false=0)
    for s in notes:
        i = bisect.bisect_right(eval_starts, s)
        if i < len(eval_eps) and eval_starts[i] <= s + WINDOW:
            ep = eval_eps[i]
            if ep in detected:
                c["duplicate_true"] += 1
            else:
                detected[ep] = (ep[0] - s) * 5.0
                c["early_true"] += 1
            continue
        j = bisect.bisect_right(all_starts, s) - 1
        if j >= 0 and all_eps[j][0] <= s <= all_eps[j][1]:
            c["late"] += 1
            continue
        lo = min(s + 1, n)
        hi = min(s + WINDOW + 1, n)
        frac = (int(obs_cs[hi] - obs_cs[lo])) / float(WINDOW)
        if frac < 0.5:
            c["unassessable"] += 1
        else:
            c["false"] += 1
    c["n_evaluable"] = len(eval_eps)
    c["detected_w5"] = sum(1 for w in detected.values() if w >= 5)
    c["detected_w15"] = sum(1 for w in detected.values() if w >= 15)
    c["n_notifications"] = len(notes)
    return c


def participant_inputs(F, y, cols, pred_hbml, devref, eval_slice):
    n = len(y)
    issued = issued_mask(F, n, eval_slice)
    issue_times = np.flatnonzero(issued)
    fc = {}
    for d, col in (("HBML", pred_hbml), ("DevRef", F[:, cols.index(devref)]), ("Persistence", F[:, cols.index("Persistence")])):
        v = np.full(n, np.nan)
        v[:n - H] = np.asarray(col, float)[H:]
        fc[d] = v
    episodes, flow = episode_flow(y)
    issued_set = issued
    evaluable = []
    for st, _ in episodes:
        lo, hi = max(0, st - H - 5), st              # open interval (st - H - 6, st)
        evaluable.append(bool(issued_set[lo:hi].any()))
    flow["not_evaluable"] = sum(1 for e in evaluable if not e)
    flow["evaluable"] = sum(evaluable)
    return dict(issue_times=issue_times, fc=fc, episodes=episodes, evaluable=evaluable, flow=flow,
                days=len(issue_times) / 288.0)


def run_detector(inp, det, theta, y):
    notes = notifications(inp["fc"][det], inp["issue_times"], theta)
    c = classify(notes, inp["episodes"], inp["evaluable"], y)
    c["days"] = inp["days"]
    return c


# ----------------------------------------------------------------------------- pooled metrics
SUM_KEYS = ["early_true", "duplicate_true", "late", "unassessable", "false", "n_evaluable",
            "detected_w5", "detected_w15", "n_notifications", "days"]


def pooled(rows):
    s = {k: float(sum(r[k] for r in rows)) for k in SUM_KEYS}
    return metrics_from_sums(s)


def metrics_from_sums(s):
    nan = float("nan")
    return dict(sens_w5=s["detected_w5"] / s["n_evaluable"] if s["n_evaluable"] else nan,
                sens_w15=s["detected_w15"] / s["n_evaluable"] if s["n_evaluable"] else nan,
                ppv=s["early_true"] / (s["early_true"] + s["false"]) if (s["early_true"] + s["false"]) else nan,
                false_per_day=s["false"] / s["days"] if s["days"] else nan,
                **{k: s[k] for k in SUM_KEYS})


def lock_threshold(curve_rows):
    ok = [r["theta"] for r in curve_rows if np.isfinite(r["false_per_day"]) and r["false_per_day"] <= FAR_LIMIT]
    return max(ok) if ok else None


def bootstrap_diffs(per_det, n_boot=N_BOOT, seed=BOOT_SEED):
    """per_det: {det: list of participant count dicts (same participant order)}."""
    dets = list(per_det)
    n = len(per_det[dets[0]])
    arr = {d: np.array([[r[k] for k in SUM_KEYS] for r in per_det[d]], float) for d in dets}
    k_idx = {k: i for i, k in enumerate(SUM_KEYS)}
    rng = np.random.default_rng(seed)
    idx_2d = rng.integers(0, n, size=(n_boot, n))

    def _vec_metrics(A):
        sums = A[idx_2d].sum(axis=1)  # (n_boot, len(SUM_KEYS))
        ne = sums[:, k_idx["n_evaluable"]]
        et = sums[:, k_idx["early_true"]]
        fa = sums[:, k_idx["false"]]
        dy = sums[:, k_idx["days"]]
        with np.errstate(divide="ignore", invalid="ignore"):
            return {
                "sens_w5": np.where(ne != 0, sums[:, k_idx["detected_w5"]] / ne, np.nan),
                "sens_w15": np.where(ne != 0, sums[:, k_idx["detected_w15"]] / ne, np.nan),
                "ppv": np.where((et + fa) != 0, et / (et + fa), np.nan),
                "false_per_day": np.where(dy != 0, fa / dy, np.nan),
            }

    mets = {d: _vec_metrics(arr[d]) for d in dets}
    res = {}
    for d in dets:
        if d == "HBML":
            continue
        res[d] = {m: (mets[d][m] - mets["HBML"][m]).tolist() for m in ("sens_w5", "sens_w15", "ppv", "false_per_day")}
    return res


# ----------------------------------------------------------------------------- main
def write(path, rows):
    from ExpMethods.common import write_csv
    write_csv(path, rows)


def select_devref(dev_table):
    import pandas as pd
    df = pd.read_csv(dev_table, dtype={"id": str, "context": str, "horizon": str})
    df["horizon"] = df["horizon"].map(lambda v: "0.5" if str(v).strip() in ("half", "0.5", ".5") else str(v))
    sub = df[df["dataset"].str.lower().isin(["weinstock", "cgmacros"]) & (df["horizon"] == "0.5")
             & (df["context"] == "full") & df["model"].isin(EXPERTS)]
    piv = sub.pivot_table(index=["dataset", "id"], columns="model", values="rmse")
    return piv.mean().idxmin()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "external_results", "post_review"))
    from ExpMethods import paths  # noqa: E402
    ap.add_argument("--dev-table", default=os.path.join(paths.TABLES_DIR, "rmse_participant.csv"))
    ap.add_argument("--descriptive-fallback", action="append", default=[], metavar="DETECTOR=THETA",
                    help="Deviation of 30 Nov 2026: run DETECTOR at THETA, descriptively, if it has no admissible "
                         "threshold (e.g. DevRef=70). Not used for HBML or Persistence.")
    a = ap.parse_args()
    for spec in a.descriptive_fallback:
        if spec.split("=")[0] not in ("DevRef",):
            raise SystemExit("A descriptive fallback is allowed only for DevRef (plan Section 12).")
    os.makedirs(a.out, exist_ok=True)

    from ExpMethods import aggregators as agg
    from ExpMethods.globals import GlobalValues as G
    from analysis import evaluate_clinical_and_weights as ecw
    from analysis.analyze_pool_mechanism import load_config

    devref = select_devref(a.dev_table)
    print(f"DevRef (30 min, full history): {devref}", flush=True)
    retained = ecw.load_retained_ids()
    start = int(G.burn_in_steps)
    eval_slice = G.eval_slice()

    inputs = {}
    for ds in [LOCK_COHORT] + DESCRIPTIVE + EXTERNAL:
        keep = retained.get((ds, "0.5", "full")) if ds in ("weinstock", "cgmacros") else None
        parts = load_config(ds, "half", "0.5", "full", keep)
        if not parts:
            raise SystemExit(f"No 30-min full-history forecasts for {ds}")
        inputs[ds] = []
        for p in parts:
            F, y, cols = p["F"], p["y"], p["cols"]
            L = agg.online_losses(F, y, start, H)
            pred, _ = agg.run_named(G.primary_hbml, F, L, y, start=start, horizon=H)
            eps_ref, n_cens_ref = ecw.find_hypo_episodes(y)
            inp = participant_inputs(F, y, cols, pred, devref, eval_slice)
            if inp["episodes"] != eps_ref or inp["flow"]["left_censored"] != n_cens_ref:
                raise SystemExit(f"Episode definition mismatch for {ds} {p['pid']}")
            inp["pid"], inp["y"] = p["pid"], y
            inputs[ds].append(inp)
        print(f"{ds}: {len(inputs[ds])} participants loaded", flush=True)

    # ---- threshold locking on Weinstock
    curve, locked = [], {}
    for det in DETECTORS:
        rows_det = []
        for theta in THETAS:
            m = pooled([run_detector(inp, det, theta, inp["y"]) for inp in inputs[LOCK_COHORT]])
            r = dict(detector=det, theta=theta, **m)
            rows_det.append(r)
        fp = [r["false_per_day"] for r in rows_det]
        mono = bool(np.all(np.diff(fp) >= 0))
        for r in rows_det:
            r["false_rate_monotone_in_theta"] = mono
        curve += rows_det
        locked[det] = lock_threshold(rows_det)
        print(f"{det}: locked theta = {locked[det]} (false-rate monotone in theta: {mono})", flush=True)
    write(os.path.join(a.out, "s7_threshold_curve.csv"), curve)
    write(os.path.join(a.out, "s7_locked_thresholds.csv"),
          [dict(detector=d, theta=locked[d], far_limit_per_day=FAR_LIMIT, lock_cohort=LOCK_COHORT,
                devref_expert=devref if d == "DevRef" else "") for d in DETECTORS])
    # Deviation of 30 Nov 2026 (plan Section 12): a detector with no admissible threshold may be run at
    # a fixed fallback theta, descriptively only (no paired differences, never interpreted). HBML and
    # Persistence must still lock under the registered rule.
    fallback = {}
    for spec in a.descriptive_fallback:
        d, t = spec.split("=")
        fallback[d] = float(t)
    descriptive_dets = set()
    for d in DETECTORS:
        if locked[d] is None:
            if d in fallback:
                locked[d] = fallback[d]
                descriptive_dets.add(d)
                print(f"{d}: no admissible threshold; descriptive fallback theta = {fallback[d]}", flush=True)
            else:
                raise SystemExit(f"No threshold in 70-90 meets the false-notification limit for {d}; "
                                 "recorded in s7_locked_thresholds.csv. Stop and report as a deviation.")
    write(os.path.join(a.out, "s7_locked_thresholds.csv"),
          [dict(detector=d, theta=locked[d], far_limit_per_day=FAR_LIMIT, lock_cohort=LOCK_COHORT,
                devref_expert=devref if d == "DevRef" else "",
                status="descriptive fallback (no admissible threshold)" if d in descriptive_dets else "locked")
           for d in DETECTORS])

    # ---- apply locked thresholds
    part_rows, cohort_rows, diff_rows, flow_rows = [], [], [], []
    for ds in [LOCK_COHORT] + DESCRIPTIVE + EXTERNAL:
        role = "threshold-locking" if ds == LOCK_COHORT else ("descriptive" if ds in DESCRIPTIVE else "external test")
        per_det = {}
        for det in DETECTORS:
            per_det[det] = [run_detector(inp, det, locked[det], inp["y"]) for inp in inputs[ds]]
            for inp, c in zip(inputs[ds], per_det[det]):
                part_rows.append(dict(cohort=ds, id=inp["pid"], detector=det, theta=locked[det], **c))
            cohort_rows.append(dict(cohort=ds, role="descriptive (fallback threshold)" if det in descriptive_dets else role,
                                    detector=det, theta=locked[det],
                                    n_participants=len(inputs[ds]), **pooled(per_det[det])))
        fl = {k: sum(inp["flow"][k] for inp in inputs[ds]) for k in inputs[ds][0]["flow"]}
        flow_rows.append(dict(cohort=ds, **fl))
        if ds in EXTERNAL:
            boots = bootstrap_diffs({d: v for d, v in per_det.items() if d not in descriptive_dets})
            point = {d: pooled(per_det[d]) for d in DETECTORS}
            for det, mets in boots.items():
                for m, vals in mets.items():
                    v = np.asarray(vals, float)
                    ok = v[np.isfinite(v)]
                    lo, hi = (np.percentile(ok, [2.5, 97.5]) if len(ok) else (np.nan, np.nan))
                    diff_rows.append(dict(cohort=ds, detector=det, metric=m,
                                          detector_value=point[det][m], hbml_value=point["HBML"][m],
                                          diff_vs_hbml=point[det][m] - point["HBML"][m],
                                          ci95_low=float(lo), ci95_high=float(hi),
                                          n_boot=N_BOOT, n_boot_defined=int(len(ok)), seed=BOOT_SEED))
        print(f"{ds}: done", flush=True)
    write(os.path.join(a.out, "s7_participant.csv"), part_rows)
    write(os.path.join(a.out, "s7_cohort_metrics.csv"), cohort_rows)
    write(os.path.join(a.out, "s7_paired_differences.csv"), diff_rows)
    write(os.path.join(a.out, "s7_episode_flow.csv"), flow_rows)
    print("Wrote s7_*.csv to", a.out)


if __name__ == "__main__":
    main()
