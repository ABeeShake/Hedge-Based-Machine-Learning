#!/usr/bin/env python3
"""analysis/post_review/detector_variants.py -- detector endpoint sensitivity (amendment A5; post-review second
round, exploratory, descriptive).

Plan: analysis_plans/post_review_amendment_2026-12-14.md, Section A5 (registered on OSF before it was run).
Same chronological 30-minute detector, cohorts, locked thresholds (HBML 74, Persistence 77 mg/dL, read
from s7_locked_thresholds.csv; not re-locked) and participant-clustered bootstrap (2,000 resamples,
seed 7) as detector.py (28 November plan, Section 7). DevRef had no admissible threshold and is not
part of A5.

Clinical anchors (fixed in the amendment): the intended action is a glucose check and fast-acting
carbohydrate (ADA 15-15 rule), so the minimum useful warning is 15 minutes (30 minutes as sensitivity);
episodes follow the international CGM consensus (Battelino et al. 2023).

Variants (one change at a time, then all together):
  registered  as Section 7: window (s, s+h+30 min], merged-run episodes (reproduces s7_participant.csv)
  window30    early true only if onset in (s, s+h]
  consensus   episodes: onset = first of >= 3 consecutive real readings < 70 mg/dL; end = the slot before
              the first of >= 3 consecutive real readings >= 70 mg/dL (shorter recoveries stay inside the
              episode). A missing slot interrupts a run: a low run broken by a missing slot is not joined,
              and an episode whose recovery is broken by a missing slot ends at its last real reading and
              is flagged end-unassessable. Left-censoring (no real reading >= 70 in the 30 min before
              onset) and evaluability (a forecast issued in (onset - h - 30 min, onset)) are unchanged.
  combined    window30 + consensus
For every variant, an early-true notification is actionable if its warning (onset - s) is >= 15 min and
short-warning otherwise; the same with 30 min. Reported: sensitivity for warning >= 5 / 15 / 30 min,
event PPV = early true / (early true + false), actionable PPV = actionable / (early true + false), the
share of all notifications that are late or short-warning, false notifications per day, and
Persistence - HBML differences with bootstrap 95% intervals.

Outputs (external_results/post_review/): a5_participant.csv, a5_cohort_metrics.csv,
a5_paired_differences.csv, a5_episode_flow.csv
Usage: python -m analysis.post_review detector_variants
"""
import argparse
import bisect
import os
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)
from analysis.post_review import amend_common as ac  # noqa: E402
from analysis.post_review import detector as s7  # noqa: E402

H = s7.H
VARIANTS = {"registered": (H + 6, "registered"), "window30": (H, "registered"),
            "consensus": (H + 6, "consensus"), "combined": (H, "consensus")}
DETECTORS = ["HBML", "Persistence"]
COHORTS = [s7.LOCK_COHORT] + s7.DESCRIPTIVE + s7.EXTERNAL
CUTS = (15, 30)
SUM_KEYS = ["early_true", "duplicate_true", "late", "unassessable", "false", "n_evaluable", "detected_w5",
            "detected_w15", "detected_w30", "actionable15", "actionable30", "short15", "short30",
            "n_notifications", "days"]


# ----------------------------------------------------------------------------- episodes
def consensus_episodes(y, thr=70.0, k=3, lookback=6):
    """Consensus episodes [(start, end)] and flow counts. See module docstring."""
    y = np.asarray(y, float)
    n = len(y)
    fin = np.isfinite(y)
    low = fin & (y < thr)
    eps, n_cens, n_unass, n_onsets = [], 0, 0, 0
    t = 0
    while t <= n - k:
        if not low[t:t + k].all():
            t += 1
            continue
        st, u = t, t + k
        n_onsets += 1
        end = unass = None
        while end is None:
            if u >= n:                                   # record ends inside the episode
                end, unass, nxt = n - 1, True, n
            elif not fin[u]:                             # missing slot before recovery
                end, unass, nxt = u - 1, True, u
            elif low[u]:
                u += 1
            else:                                        # a reading >= thr: is it a sustained recovery?
                for j in range(u, u + k):
                    if j >= n or not fin[j]:
                        end, unass, nxt = j - 1, True, j  # recovery broken by a missing slot / record end
                        break
                    if low[j]:
                        u = j                            # recovery shorter than 15 min: still in episode
                        break
                else:
                    end, unass, nxt = u - 1, False, u
        pre = y[max(0, st - lookback):st]
        if not np.any(pre[np.isfinite(pre)] >= thr):
            n_cens += 1
        else:
            eps.append((st, end))
            n_unass += int(unass)
        t = max(nxt, st + 1)
    return eps, dict(onsets=n_onsets, left_censored=n_cens, end_unassessable=n_unass)


# ----------------------------------------------------------------------------- classification
def classify(notes, episodes, evaluable, y, window):
    """detector.classify with a variable window and warning-time cut-offs."""
    n = len(y)
    obs_cs = np.concatenate([[0], np.cumsum(np.isfinite(y).astype(np.int64))])
    eval_eps = sorted((st, en) for (st, en), e in zip(episodes, evaluable) if e)
    eval_starts = [st for st, _ in eval_eps]
    all_eps = sorted(episodes)
    all_starts = [st for st, _ in all_eps]
    detected = {}
    c = dict.fromkeys(["early_true", "duplicate_true", "late", "unassessable", "false",
                       "actionable15", "actionable30", "short15", "short30"], 0)
    for s in notes:
        i = bisect.bisect_right(eval_starts, s)
        if i < len(eval_eps) and eval_starts[i] <= s + window:
            ep = eval_eps[i]
            if ep in detected:
                c["duplicate_true"] += 1
            else:
                warn = (ep[0] - s) * 5.0
                detected[ep] = warn
                c["early_true"] += 1
                for cut in CUTS:
                    c[f"actionable{cut}" if warn >= cut else f"short{cut}"] += 1
            continue
        j = bisect.bisect_right(all_starts, s) - 1
        if j >= 0 and all_eps[j][0] <= s <= all_eps[j][1]:
            c["late"] += 1
            continue
        lo, hi = min(s + 1, n), min(s + window + 1, n)
        if (obs_cs[hi] - obs_cs[lo]) / float(window) < 0.5:
            c["unassessable"] += 1
        else:
            c["false"] += 1
    c["n_evaluable"] = len(eval_eps)
    for w in (5, 15, 30):
        c[f"detected_w{w}"] = sum(1 for v in detected.values() if v >= w)
    c["n_notifications"] = len(notes)
    return c


def metrics(s):
    nan = float("nan")
    et_f = s["early_true"] + s["false"]
    ne, nn = s["n_evaluable"], s["n_notifications"]
    out = {f"sens_w{w}": s[f"detected_w{w}"] / ne if ne else nan for w in (5, 15, 30)}
    out["ppv"] = s["early_true"] / et_f if et_f else nan
    for cut in CUTS:
        out[f"actionable_ppv{cut}"] = s[f"actionable{cut}"] / et_f if et_f else nan
        out[f"late_or_short{cut}_share"] = (s["late"] + s[f"short{cut}"]) / nn if nn else nan
    out["false_per_day"] = s["false"] / s["days"] if s["days"] else nan
    return out


METRICS = ["sens_w5", "sens_w15", "sens_w30", "ppv", "actionable_ppv15", "actionable_ppv30",
           "late_or_short15_share", "late_or_short30_share", "false_per_day"]


def pooled(rows):
    s = {k: float(sum(r[k] for r in rows)) for k in SUM_KEYS}
    return dict(**metrics(s), **s)


def boot_diff(per_det, n_boot, seed):
    n = len(per_det["HBML"])
    arr = {d: np.array([[r[k] for k in SUM_KEYS] for r in per_det[d]], float) for d in per_det}
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    out = {m: [] for m in METRICS}
    sums = {d: arr[d][idx].sum(axis=1) for d in arr}
    for b in range(n_boot):
        mh = metrics(dict(zip(SUM_KEYS, sums["HBML"][b])))
        mp = metrics(dict(zip(SUM_KEYS, sums["Persistence"][b])))
        for m in METRICS:
            out[m].append(mp[m] - mh[m])
    return out


# ----------------------------------------------------------------------------- pipeline
def participant_inputs(p, pred_hbml, eval_slice):
    F, y, cols = p["F"], p["y"], p["cols"]
    n = len(y)
    issued = s7.issued_mask(F, n, eval_slice)
    fc = {}
    for d, col in (("HBML", pred_hbml), ("Persistence", F[:, cols.index("Persistence")])):
        v = np.full(n, np.nan)
        v[:n - H] = np.asarray(col, float)[H:]
        fc[d] = v
    eps = {"registered": s7.episode_flow(y), "consensus": consensus_episodes(y)}
    evaluable = {k: [bool(issued[max(0, st - H - 5):st].any()) for st, _ in e[0]] for k, e in eps.items()}
    return dict(pid=p["pid"], y=y, issue_times=np.flatnonzero(issued), fc=fc, eps=eps, evaluable=evaluable,
                days=int(issued.sum()) / 288.0)


def run(source, out_dir, thetas, eval_slice, run_hbml=ac.run_hbml, n_boot=s7.N_BOOT, seed=s7.BOOT_SEED):
    part_rows, coh_rows, diff_rows, flow_rows = [], [], [], []
    for ds in COHORTS:
        parts = source.parts(ds, "half", "0.5", "full")
        if not parts:
            raise SystemExit(f"No 30-min full-history forecasts for {ds}")
        inputs = [participant_inputs(p, run_hbml(p["F"], p["y"], H), eval_slice) for p in parts]
        for kind in ("registered", "consensus"):
            fl = {}
            for inp in inputs:
                for k, v in inp["eps"][kind][1].items():
                    fl[k] = fl.get(k, 0) + v
            flow_rows.append(dict(cohort=ds, episodes=kind, n_episodes=sum(len(i["eps"][kind][0]) for i in inputs),
                                  n_evaluable=sum(sum(i["evaluable"][kind]) for i in inputs), **fl))
        role = "threshold-locking" if ds == s7.LOCK_COHORT else ("descriptive" if ds in s7.DESCRIPTIVE else "external")
        for var, (window, kind) in VARIANTS.items():
            per_det = {}
            for det in DETECTORS:
                per_det[det] = []
                for inp in inputs:
                    notes = s7.notifications(inp["fc"][det], inp["issue_times"], thetas[det])
                    c = classify(notes, inp["eps"][kind][0], inp["evaluable"][kind], inp["y"], window)
                    c["days"] = inp["days"]
                    per_det[det].append(c)
                    part_rows.append(dict(cohort=ds, id=inp["pid"], variant=var, detector=det, theta=thetas[det], **c))
                coh_rows.append(dict(cohort=ds, role=role, variant=var, detector=det, theta=thetas[det],
                                     n_participants=len(inputs), **pooled(per_det[det])))
            if ds in s7.EXTERNAL:
                pt = {d: pooled(per_det[d]) for d in DETECTORS}
                bd = boot_diff(per_det, n_boot, seed)
                for m in METRICS:
                    v = np.asarray(bd[m], float)
                    ok = v[np.isfinite(v)]
                    lo, hi = np.percentile(ok, [2.5, 97.5]) if len(ok) else (np.nan, np.nan)
                    diff_rows.append(dict(cohort=ds, variant=var, metric=m, persistence=pt["Persistence"][m],
                                          hbml=pt["HBML"][m], diff_persistence_minus_hbml=pt["Persistence"][m] - pt["HBML"][m],
                                          ci95_low=float(lo), ci95_high=float(hi), n_boot=n_boot,
                                          n_boot_defined=int(len(ok)), seed=seed))
        print(f"A5 {ds}: {len(inputs)} participants", flush=True)
    ac.write_csv(os.path.join(out_dir, "a5_participant.csv"), part_rows)
    ac.write_csv(os.path.join(out_dir, "a5_cohort_metrics.csv"), coh_rows)
    ac.write_csv(os.path.join(out_dir, "a5_paired_differences.csv"), diff_rows)
    ac.write_csv(os.path.join(out_dir, "a5_episode_flow.csv"), flow_rows)
    return part_rows


def check_registered(part_rows, s7_csv):
    """The 'registered' variant must reproduce s7_participant.csv exactly (same counts)."""
    import pandas as pd
    if not os.path.exists(s7_csv):
        return None
    ref = pd.read_csv(s7_csv, dtype={"id": str})
    ref = ref[ref["detector"].isin(DETECTORS)].set_index(["cohort", "id", "detector"])
    bad = 0
    for r in part_rows:
        if r["variant"] != "registered":
            continue
        k = (r["cohort"], r["id"], r["detector"])
        if k not in ref.index:
            bad += 1
            continue
        for col in ("early_true", "duplicate_true", "late", "unassessable", "false", "n_evaluable",
                    "detected_w5", "detected_w15", "n_notifications"):
            if int(ref.loc[k, col]) != int(r[col]):
                bad += 1
                break
    return bad


def main():
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "external_results", "post_review"))
    a = ap.parse_args()
    from ExpMethods.globals import GlobalValues as G
    lt = pd.read_csv(os.path.join(a.out, "s7_locked_thresholds.csv")).set_index("detector")
    thetas = {d: float(lt.loc[d, "theta"]) for d in DETECTORS}
    rows = run(ac.CachedForecasts(), a.out, thetas, G.eval_slice())
    bad = check_registered(rows, os.path.join(a.out, "s7_participant.csv"))
    print(f"'registered' variant vs s7_participant.csv: {bad} participant-detector rows differ")
    if bad:
        raise SystemExit("The registered variant does not reproduce Section 7: stop and check.")


if __name__ == "__main__":
    main()
