#!/usr/bin/env python3
"""analysis/post_review/provenance.py -- reconcile the MetaboNet releases with the original source files and
check horizon alignment (post-review plan Sections 10.1-10.2).

Plan: analysis_plans/post_review_analysis_plan_2026-11-28.md (OSF preregistration
doi:10.17605/OSF.IO/E4FQM); implementation details in plan Section 12 (1 Dec 2026 and 5 Dec 2026
entries).

Sources (as downloaded, unmodified):
  AZT1D     Mendeley Data zip (doi:10.17632/gk9m674wcx.1): "CGM Records/Subject N/Subject N.csv",
            columns EventDateTime, ..., CGM (or "Readings (CGM / BGM)" in Subject 14; mg/dL, local
            Arizona time). Source ID = N.
  BrisT1D   BrisT1D-Open zip (doi:10.5523/bris.33z5jc8fa6tob21ptrugzqog08):
            "device_data/processed_state/PXX.csv", columns timestamp, bg (mmol/L), ... Source ID = PXX.
  OhioT1DM  XML files under the data use agreement (directory or zip), parsed with
            prepare_ohiot1dm.parse_ohio_xml (training + testing). Source ID = the 3-digit subject.

Per participant (matched to MetaboNet by source ID):
  * every MetaboNet CGM reading (from the .parquet release, before the engine's clipping) is matched
    to an original reading in its 5-min bin window (default --window-mode auto: (t - 300 s, t] for
    AZT1D right-labelled/right-closed bins, [t, t + 300 s) for BrisT1D left-labelled/left-closed bins,
    and [t - 300 s, t) for OhioT1DM right-labelled/left-closed bins; pass --window-mode symmetric to
    reproduce the initial +/-150 s run) with
    |difference| <= 1 mg/dL (<= 0.1 mmol/L for BrisT1D, comparing MetaboNet/18.0182 with the original
    mmol/L value);
  * unmatched readings are classified, in this order, as
      bin_average  the mean of >= 2 originals in the bin (or consecutive originals spanning <= 300 s
                   within +/-300 s under symmetric mode) is within the same tolerance;
      shift_1h     a matching original exists after shifting by exactly +/-1 h (clock-change check);
      no_original  no original reading in the bin window;
      value_diff   an original exists in the bin window but differs by more than the tolerance;
  * duplicate timestamps and non-monotone time (in file order) are counted in both sources.

Evaluation targets: the engine's scored targets (scored_mask) are mapped to MetaboNet readings
through the engine's own grid (Grid.reading_slots / reading_times). For every one of the 12
configurations: share of scored targets matched; P1 re-scored on matched targets only (best expert
re-selected on those targets; participants need >= 288 matched scored targets), through
calculate_statistics.paired_stats and the P2 verdict rule; and P2 pooled over AZT1D, OhioT1DM and
BrisT1D with each reconciled cohort restricted to matched targets. While a cohort is not yet
reconciled it enters P2 unrestricted (from its locked rmse_participant.csv), and the row is labelled
provisional. Forecasts (including HBML's feedback) are unchanged.

Horizon alignment (full history, three horizons): for each scored target t the origin reading is the
latest kept reading in slot <= t - h. Elapsed time = original timestamp of the target reading minus
original timestamp of the origin reading (both must be matched); deviation = elapsed - h x 5 min.
Reported: share within +/-2.5 min, deviation percentiles, for all targets and for targets whose
origin slot itself holds a reading.

Rule from the plan: if more than 5% of scored targets in any cohort (any configuration) are unmatched,
the full pipeline must also be rerun from the original files; the flag is written to the summary.

Outputs (external_results/post_review/):
  s10_prov_readings_<cohort>.csv    per participant reading-level reconciliation
  s10_prov_targets_<cohort>.csv     per configuration, share of scored targets matched
  s10_prov_rescore.csv              P1 (per reconciled cohort) and P2 re-scored on matched targets
  s10_prov_alignment_<cohort>.csv   horizon alignment
  s10_prov_summary.csv              one row per reconciled cohort, with the 5% flag
Usage:
  python3 -m analysis.post_review provenance --cohort azt1d --source azt1d/AZT1D.zip
  python3 -m analysis.post_review provenance --cohort brist1d --source brist1d/BrisT1D.zip
  python3 -m analysis.post_review provenance --cohort ohiot1dm --source ohiot1dm/OhioT1DM.zip
  # For password-protected OhioT1DM zip archives, set OHIOT1DM_ZIP_PASSWORD (or pass --zip-password / --zip-password-file).
"""
import argparse
import csv
import io
import os
import re
import sys
import tempfile
import zipfile

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)

WINDOW_S = 150
BIN_S = 300
SHIFT_S = 3600
TOL = {"azt1d": 1.0, "ohiot1dm": 1.0, "brist1d": 0.1}   # in the original unit
SCALE = {"azt1d": 1.0, "ohiot1dm": 1.0, "brist1d": 1.0 / 18.0182}
WINDOW_MODE = {"azt1d": "right", "brist1d": "left", "ohiot1dm": "right_left_closed"}
PARQUET = {"azt1d": "AZT1D.parquet", "ohiot1dm": "OhioT1DM.parquet", "brist1d": "BrisT1D.parquet"}
STRATA = {"azt1d": ["azt1d"], "ohiot1dm": ["ohiot1dm"], "brist1d": ["brist1d", "brist1d_15min"]}
REPLICATION = ["azt1d", "ohiot1dm", "brist1d"]
MIN_SCORED = 288
HORIZONS = [("half", "0.5", 6), ("2", "2", 24), ("5", "5", 60)]
CONTEXTS = ["6", "12", "24", "full"]
NS = 1_000_000_000


# ----------------------------------------------------------------------------- loaders
def _to_ns(strings):
    import pandas as pd
    return pd.to_datetime(pd.Series(strings), errors="coerce").to_numpy(dtype="datetime64[ns]").astype("int64")


def _series_from_rows(times, values):
    t = _to_ns(times)
    g = np.array([float(v) if v not in ("", None) else np.nan for v in values])
    ok = (t != np.iinfo("int64").min) & np.isfinite(g)
    return t[ok], g[ok]


def _extract_zip(path, dest_dir, password=None):
    """Extract a zip archive (plain or encrypted) to dest_dir without logging secrets."""
    pwd = password.encode("utf-8") if isinstance(password, str) and password != "" else (
        password if isinstance(password, bytes) and password else None
    )
    try:
        with zipfile.ZipFile(path) as zf:
            zf.extractall(dest_dir, pwd=pwd)
        return
    except NotImplementedError:
        try:
            import pyzipper
        except ImportError as exc:
            raise RuntimeError(
                f"{path} uses an unsupported zip compression/encryption method (e.g. AES). "
                "Install `pyzipper` or extract the archive to a directory first."
            ) from exc
        with pyzipper.AESZipFile(path) as zf:
            zf.extractall(dest_dir, pwd=pwd)
    except RuntimeError as exc:
        msg = str(exc).lower()
        if "password" in msg or "encrypted" in msg:
            raise RuntimeError(
                f"Failed to decrypt {path}. Provide the archive password via OHIOT1DM_ZIP_PASSWORD, "
                "--zip-password-file, or --zip-password."
            ) from exc
        raise


def load_azt1d(path, password=None):
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            m = re.search(r"CGM Records/Subject (\d+)/Subject \d+\.csv$", name)
            if not m or "__MACOSX" in name:
                continue
            reader = csv.DictReader(io.TextIOWrapper(zf.open(name), encoding="utf-8-sig"))
            col = "CGM" if reader.fieldnames and "CGM" in reader.fieldnames else "Readings (CGM / BGM)"
            rows = list(reader)
            out[m.group(1)] = _series_from_rows([r["EventDateTime"] for r in rows], [r.get(col, "") for r in rows])
    return out


def load_brist1d(path, password=None):
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            m = re.search(r"device_data/processed_state/(P\d+)\.csv$", name)
            if not m:
                continue
            rows = list(csv.DictReader(io.TextIOWrapper(zf.open(name), encoding="utf-8-sig")))
            out[m.group(1)] = _series_from_rows([r["timestamp"] for r in rows], [r.get("bg", "") for r in rows])
    return out


def load_ohiot1dm(path, password=None):
    from data_prep import prepare_ohiot1dm as po
    tmp = None
    try:
        if path.lower().endswith(".zip"):
            tmp = tempfile.TemporaryDirectory()
            _extract_zip(path, tmp.name, password=password)
            path = tmp.name
        kind, groups = po.discover_ohio_sources(path)
        out = {}
        for sid, roles in groups.items():
            rows = []
            # Always load training chronologically before testing (alphabetical sorted() puts testing first)
            role_order = [r for r in ("training", "testing") if r in roles] + sorted(r for r in roles if r not in ("training", "testing"))
            for role in role_order:
                f = roles[role]
                rows += po.parse_ohio_xml(f) if kind == "xml" else po.parse_ohio_csv(f)
            t = np.array([np.datetime64(r[0], "ns").astype("int64") for r in rows], dtype="int64")
            g = np.array([r[1] for r in rows], dtype=float)
            out[str(sid)] = (t, g)
        return out
    finally:
        if tmp is not None:
            tmp.cleanup()


LOADERS = {"azt1d": load_azt1d, "brist1d": load_brist1d, "ohiot1dm": load_ohiot1dm}


def load_metabonet(cohort):
    """{source_id: (ns times, glucose)} in file order, before dropping duplicates or NaN rows."""
    from data_prep import prepare_parquet_cohorts as ppc
    reader = "pandas"
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        reader = "pure"
    cols = ppc.read_columns(os.path.join(BASE_DIR, PARQUET[cohort]), reader)
    ids = np.array([str(i) for i in cols["id"]], dtype=object)
    t = np.array(cols["date"], dtype="int64")
    g = np.array([np.nan if v is None else v for v in cols["CGM"]], dtype=float)
    out = {}
    for sid in dict.fromkeys(ids.tolist()):
        m = ids == sid
        out[sid] = (t[m], g[m])
    return out


# ----------------------------------------------------------------------------- matching (pure)
def time_checks(t):
    """(duplicate timestamps, non-monotone steps) in file order."""
    t = np.asarray(t, dtype="int64")
    if len(t) < 2:
        return 0, 0
    d = np.diff(t)
    return int(len(t) - len(np.unique(t))), int((d < 0).sum())


def _bin_bounds(to, t, window_mode):
    """Return (lo, hi) slice bounds in sorted `to` (ns) for MetaboNet timestamp `t` (ns)."""
    if window_mode == "symmetric":
        w = WINDOW_S * NS
        return np.searchsorted(to, t - w, "left"), np.searchsorted(to, t + w, "right")
    b = BIN_S * NS
    if window_mode == "right":              # (t - 300 s, t]: right-labelled, right-closed 5-min bin
        return np.searchsorted(to, t - b, "right"), np.searchsorted(to, t, "right")
    if window_mode == "right_left_closed":  # [t - 300 s, t): right-labelled, left-closed 5-min bin
        return np.searchsorted(to, t - b, "left"), np.searchsorted(to, t, "left")
    if window_mode == "left":               # [t, t + 300 s): left-labelled, left-closed 5-min bin
        return np.searchsorted(to, t, "left"), np.searchsorted(to, t + b, "left")
    raise ValueError(f"Unknown window_mode: {window_mode!r}")


def match_readings(tm, gm, to, go, tol, scale=1.0, window_mode="symmetric"):
    """Match MetaboNet readings (tm ns, gm) to originals (to ns, go). scale converts MetaboNet to the
    original unit (1/18.0182 for BrisT1D). window_mode is 'symmetric' ([t-150s, t+150s]), 'right'
    ((t-300s, t]), 'right_left_closed' ([t-300s, t)), or 'left' ([t, t+300s)).
    Returns (category array, matched original time array (ns, -1))."""
    tm = np.asarray(tm, dtype="int64")
    order = np.argsort(to, kind="stable")
    to, go = np.asarray(to, dtype="int64")[order], np.asarray(go, dtype=float)[order]
    vm = np.asarray(gm, float) * scale
    n_m = len(tm)
    cat = np.empty(n_m, dtype=object)
    mt = np.full(n_m, -1, dtype="int64")
    if n_m == 0:
        return cat, mt

    b, s = BIN_S * NS, SHIFT_S * NS
    tol_eps = tol + 1e-9

    # Vectorized bin bounds across all MetaboNet readings at once
    lo_all, hi_all = _bin_bounds(to, tm, window_mode)
    cnt_all = hi_all - lo_all

    # Fast path (>99% of readings): exactly 1 candidate in bin within tolerance
    one = cnt_all == 1
    one_idx = np.flatnonzero(one)
    if len(one_idx):
        lo_1 = lo_all[one_idx]
        ok_1 = np.abs(go[lo_1] - vm[one_idx]) <= tol_eps
        matched_1 = one_idx[ok_1]
        cat[matched_1] = "matched"
        mt[matched_1] = to[lo_1[ok_1]]
        done = np.zeros(n_m, dtype=bool)
        done[matched_1] = True
        rem_idx = np.flatnonzero(~done)
    else:
        rem_idx = np.arange(n_m)

    # Handle multi-candidate & unmatched readings (<1% of total) with exact fallback logic
    for i in rem_idx.tolist():
        t = int(tm[i])
        v = float(vm[i])
        lo = int(lo_all[i])
        hi = int(hi_all[i])
        if hi > lo:
            go_slice = go[lo:hi]
            ok_rel = np.flatnonzero(np.abs(go_slice - v) <= tol_eps)
            if len(ok_rel):
                j = lo + int(ok_rel[np.argmin(np.abs(to[lo + ok_rel] - t))])
                cat[i], mt[i] = "matched", to[j]
                continue
        found = False
        if window_mode in ("right", "right_left_closed", "left"):
            if hi - lo >= 2 and abs(float(go[lo:hi].mean()) - v) <= tol_eps:
                found = True
        else:
            lo2, hi2 = int(np.searchsorted(to, t - b, "left")), int(np.searchsorted(to, t + b, "right"))
            for a in range(lo2, hi2):
                for z in range(a + 1, hi2):
                    if to[z] - to[a] > b:
                        break
                    if abs(float(go[a:z + 1].mean()) - v) <= tol_eps:
                        found = True
                        break
                if found:
                    break
        if found:
            cat[i] = "bin_average"
            continue
        shifted = False
        for sh in (s, -s):
            l3, h3 = _bin_bounds(to, t + sh, window_mode)
            if h3 > l3 and np.any(np.abs(go[l3:h3] - v) <= tol_eps):
                shifted = True
                break
        if shifted:
            cat[i] = "shift_1h"
        elif hi == lo:
            cat[i] = "no_original"
        else:
            cat[i] = "value_diff"
    return cat, mt


def alignment(reading_slots, slot_orig_ns, targets, h):
    """For scored target slots `targets`: (deviation minutes, origin_observed) for pairs where both the
    target reading and the origin reading have an original timestamp."""
    rs = np.asarray(reading_slots, dtype="int64")
    t_arr = np.asarray(targets, dtype="int64")
    if len(t_arr) == 0 or len(rs) == 0:
        return np.array([], float), np.array([], bool)

    if isinstance(slot_orig_ns, dict):
        t_orig = np.array([slot_orig_ns.get(int(t), -1) for t in t_arr.tolist()], dtype="int64")
        valid_t = t_orig >= 0
        if not valid_t.any():
            return np.array([], float), np.array([], bool)
        t_v = t_arr[valid_t]
        t_orig_v = t_orig[valid_t]
        k = np.searchsorted(rs, t_v - h, "right") - 1
        valid_k = k >= 0
        if not valid_k.any():
            return np.array([], float), np.array([], bool)
        t_v, t_orig_v, k = t_v[valid_k], t_orig_v[valid_k], k[valid_k]
        o_v = rs[k]
        o_orig = np.array([slot_orig_ns.get(int(o), -1) for o in o_v.tolist()], dtype="int64")
    else:
        arr = np.asarray(slot_orig_ns, dtype="int64")
        t_orig = np.where((t_arr >= 0) & (t_arr < len(arr)), arr[np.clip(t_arr, 0, len(arr) - 1)], -1)
        valid_t = t_orig >= 0
        if not valid_t.any():
            return np.array([], float), np.array([], bool)
        t_v = t_arr[valid_t]
        t_orig_v = t_orig[valid_t]
        k = np.searchsorted(rs, t_v - h, "right") - 1
        valid_k = k >= 0
        if not valid_k.any():
            return np.array([], float), np.array([], bool)
        t_v, t_orig_v, k = t_v[valid_k], t_orig_v[valid_k], k[valid_k]
        o_v = rs[k]
        o_orig = np.where((o_v >= 0) & (o_v < len(arr)), arr[np.clip(o_v, 0, len(arr) - 1)], -1)

    valid_o = o_orig >= 0
    if not valid_o.any():
        return np.array([], float), np.array([], bool)
    dev = (t_orig_v[valid_o] - o_orig[valid_o]) / NS / 60.0 - 5.0 * h
    obs = (o_v[valid_o] == (t_v[valid_o] - h))
    return dev.astype(float), obs.astype(bool)


# ----------------------------------------------------------------------------- pooled P2
def pooled_rows(out_dir, n_boot):
    """P2 on matched targets: reconciled cohorts restricted (from s10_prov_participant_<cohort>.csv),
    the others unrestricted from their locked rmse_participant.csv. Provisional unless all three
    replication cohorts are reconciled."""
    from analysis import calculate_statistics as cstat
    from analysis import pool_external_cohorts as pec
    from analysis.post_review import comparisons as prc
    import pandas as pd
    done = {ds: pd.read_csv(os.path.join(out_dir, f"s10_prov_participant_{ds}.csv"), dtype={"horizon": str, "context": str, "id": str})
            for ds in REPLICATION if os.path.exists(os.path.join(out_dir, f"s10_prov_participant_{ds}.csv"))}
    ext = {ds: prc.load_external(os.path.join(BASE_DIR, "external_results"), ds) for ds in REPLICATION if ds not in done}
    rows = []
    for _, h_disp, _ in HORIZONS:
        for ctx in CONTEXTS:
            ex, hb = [], []
            for ds in REPLICATION:
                if ds in done:
                    d = done[ds]
                    d = d[(d.horizon == h_disp) & (d.context == ctx) & (d.targets == "matched")]
                    ex += list(d.best_rmse.astype(float))
                    hb += list(d.hbml_rmse.astype(float))
                else:
                    df = ext[ds][(h_disp, ctx)]
                    b = prc.best_expert(df)
                    ex += list(df[b].astype(float))
                    hb += list(df["HBML"].astype(float))
            st = cstat.paired_stats(np.array(ex), np.array(hb), n_boot=n_boot)
            rows.append(dict(scope="pooled", targets="matched: " + ",".join(sorted(done)) + " restricted",
                             horizon=h_disp, context=ctx, n=len(ex), best_expert="own cohort",
                             mean_diff=st["paired_diff_mean"], ci95_low=st["ci95_mean_low"],
                             ci95_high=st["ci95_mean_high"], tost_p=st["tost_boot_p"], verdict=pec.classify(st),
                             provisional=len(done) < len(REPLICATION)))
    return rows


# ----------------------------------------------------------------------------- main
def write(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def read_manifest(ds):
    p = os.path.join(BASE_DIR, ds, f"{ds}_manifest.csv")
    with open(p, newline="") as f:
        return {r["pid"]: str(r["source_id"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cohort", required=True, choices=REPLICATION)
    ap.add_argument("--source", required=True, help="Original download (zip, or directory for OhioT1DM).")
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "external_results", "post_review"))
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--window-mode", default="auto", choices=["auto", "symmetric", "left", "right", "right_left_closed"],
                    help="5-min bin matching window ('auto' uses cohort convention: right for azt1d, left for brist1d, right_left_closed for ohiot1dm).")
    ap.add_argument("--zip-password", default=None,
                    help="Password for encrypted source zip (default: OHIOT1DM_ZIP_PASSWORD or PROVENANCE_ZIP_PASSWORD env var).")
    ap.add_argument("--zip-password-file", default=None,
                    help="Path to file containing the encrypted zip password (avoids exposing password in shell history/process list).")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    zip_password = a.zip_password
    if zip_password is None and a.zip_password_file:
        with open(a.zip_password_file, "r", encoding="utf-8") as pf:
            zip_password = pf.read().rstrip("\r\n")
    if zip_password is None:
        zip_password = os.environ.get("OHIOT1DM_ZIP_PASSWORD") or os.environ.get("PROVENANCE_ZIP_PASSWORD")

    from analysis import calculate_statistics as cstat
    from analysis import pool_external_cohorts as pec
    from analysis.post_review import comparisons as prc
    from ExpMethods import aggregators as agg
    from ExpMethods import evaluation as ev
    from ExpMethods.globals import GlobalValues as G
    from analysis.analyze_pool_mechanism import load_config

    c = a.cohort
    tol = TOL[c]
    scale = SCALE[c]
    wmode = WINDOW_MODE[c] if a.window_mode == "auto" else a.window_mode
    orig = LOADERS[c](a.source, password=zip_password)
    meta = load_metabonet(c)
    print(f"{c}: {len(orig)} original participants, {len(meta)} MetaboNet participants (window_mode={wmode})", flush=True)

    # ---- reading-level reconciliation
    read_rows, match_by_sid = [], {}
    pid_of = {}
    for ds in STRATA[c]:
        if os.path.exists(os.path.join(BASE_DIR, ds, f"{ds}_manifest.csv")):
            for pid, sid in read_manifest(ds).items():
                pid_of[sid] = (ds, pid)
    for sid, (tm_all, gm_all) in meta.items():
        dup_m, nonmono_m = time_checks(tm_all[np.isfinite(gm_all)])
        ok = np.isfinite(gm_all)
        tm, gm = tm_all[ok], gm_all[ok]
        order = np.argsort(tm, kind="stable")
        tm, gm = tm[order], gm[order]
        last = np.r_[tm[1:] != tm[:-1], True]           # same duplicate rule as prepare_parquet_cohorts
        tm, gm = tm[last], gm[last]
        ds, pid = pid_of.get(sid, ("not converted", ""))
        if sid not in orig:
            read_rows.append(dict(source_id=sid, dataset=ds, pid=pid, n_metabonet=len(tm), original_found=False))
            continue
        to, go = orig[sid]
        dup_o, nonmono_o = time_checks(to)
        cat, mt = match_readings(tm, gm, to, go, tol, scale, window_mode=wmode)
        match_by_sid[sid] = dict(zip((tm // NS).tolist(), mt.tolist()))   # MetaboNet second -> original ns
        counts = {k: int((cat == k).sum()) for k in ("matched", "bin_average", "shift_1h", "no_original", "value_diff")}
        read_rows.append(dict(source_id=sid, dataset=ds, pid=pid, original_found=True, n_metabonet=len(tm),
                              n_original=len(to), share_matched=counts["matched"] / max(len(tm), 1), **counts,
                              metabonet_duplicates=dup_m, metabonet_nonmonotone=nonmono_m,
                              original_duplicates=dup_o, original_nonmonotone=nonmono_o))
        print(f"  {sid} ({ds} {pid}): {counts['matched']}/{len(tm)} matched", flush=True)
    extra = sorted(set(orig) - set(meta))
    for sid in extra:
        read_rows.append(dict(source_id=sid, dataset="not in MetaboNet", pid="", original_found=True,
                              n_original=len(orig[sid][0])))
    write(os.path.join(a.out, f"s10_prov_readings_{c}.csv"), read_rows)

    # ---- targets, re-score and alignment
    start = int(G.burn_in_steps)
    target_rows, rescore_rows, align_rows, part_rows = [], [], [], []
    max_unmatched = 0.0
    for h_str, h_disp, h in HORIZONS:
        for ctx in CONTEXTS:
            for ds in STRATA[c]:
                parts = load_config(ds, h_str, h_disp, ctx, None)
                if not parts:
                    continue
                manifest = read_manifest(ds)
                n_sc = n_m = 0
                rec = {"all": {}, "matched": {}}
                dev_all, obs_all = [], []
                for p in parts:
                    grid = ev.load_grid(ds, p["pid"])
                    sid = manifest[p["pid"]]
                    mm = match_by_sid.get(sid, {})
                    F, y, mask, cols = p["F"], p["y"], p["mask"], p["cols"]
                    slot_orig_arr = np.full(len(y), -1, dtype="int64")
                    if mm:
                        rs_arr = np.asarray(grid.reading_slots, dtype="int64")
                        rt_sec = grid.reading_times.astype("datetime64[s]").astype("int64")
                        in_b = rs_arr < len(y)
                        for s_i, ts_i in zip(rs_arr[in_b].tolist(), rt_sec[in_b].tolist()):
                            slot_orig_arr[s_i] = mm.get(ts_i, -1)
                    mask_m = mask & (slot_orig_arr >= 0)
                    n_sc += int(mask.sum())
                    n_m += int(mask_m.sum())
                    L = agg.online_losses(F, y, start, h)
                    pred, _ = agg.run_named(G.primary_hbml, F, L, y, start=start, horizon=h)
                    for kind, mk in (("all", mask), ("matched", mask_m)):
                        if mk.sum() < MIN_SCORED:
                            continue
                        r = {"HBML": float(np.sqrt(np.mean(((pred - y) ** 2)[mk])))}
                        for k, col in enumerate(cols):
                            r[col] = float(np.sqrt(np.mean(((F[:, k] - y) ** 2)[mk])))
                        rec[kind][p["pid"]] = r
                    if ctx == "full":
                        d, o = alignment(grid.reading_slots, slot_orig_arr, np.flatnonzero(mask), h)
                        dev_all.append(d)
                        obs_all.append(o)
                share = n_m / max(n_sc, 1)
                if ds in REPLICATION:
                    max_unmatched = max(max_unmatched, 1 - share)
                target_rows.append(dict(dataset=ds, horizon=h_disp, context=ctx, n_participants=len(parts),
                                        n_scored=n_sc, n_scored_matched=n_m, share_matched=share,
                                        n_participants_ge288_matched=len(rec["matched"])))
                for kind in ("all", "matched"):
                    ids = sorted(rec[kind])
                    if len(ids) < 2:
                        continue
                    best = min(prc.EXPERTS, key=lambda e: np.mean([rec[kind][i][e] for i in ids]))
                    ex = np.array([rec[kind][i][best] for i in ids])
                    hb = np.array([rec[kind][i]["HBML"] for i in ids])
                    if ds in REPLICATION:
                        for i, e_, h_ in zip(ids, ex, hb):
                            part_rows.append(dict(dataset=ds, horizon=h_disp, context=ctx, id=i, targets=kind,
                                                  best_expert=best, best_rmse=e_, hbml_rmse=h_))
                    st = cstat.paired_stats(ex, hb, n_boot=a.n_boot)
                    rescore_rows.append(dict(scope=ds, targets=kind, horizon=h_disp, context=ctx, n=len(ids),
                                             best_expert=best, mean_diff=st["paired_diff_mean"],
                                             ci95_low=st["ci95_mean_low"], ci95_high=st["ci95_mean_high"],
                                             tost_p=st["tost_boot_p"], verdict=pec.classify(st)))
                if ctx == "full" and dev_all:
                    d = np.concatenate(dev_all)
                    o = np.concatenate(obs_all)
                    for subset, sel in (("all scored targets", np.ones(len(d), bool)), ("origin slot observed", o)):
                        dd = d[sel]
                        q = np.percentile(dd, [1, 5, 50, 95, 99]) if len(dd) else [np.nan] * 5
                        align_rows.append(dict(dataset=ds, horizon=h_disp, subset=subset, n_pairs=len(dd),
                                               share_within_2p5min=float(np.mean(np.abs(dd) <= 2.5)) if len(dd) else np.nan,
                                               dev_p01=q[0], dev_p05=q[1], dev_p50=q[2], dev_p95=q[3], dev_p99=q[4],
                                               dev_max_abs=float(np.max(np.abs(dd))) if len(dd) else np.nan))
            print(f"h={h_disp} ctx={ctx}: done", flush=True)

    write(os.path.join(a.out, f"s10_prov_participant_{c}.csv"), part_rows)
    rescore_rows += pooled_rows(a.out, a.n_boot)

    write(os.path.join(a.out, f"s10_prov_targets_{c}.csv"), target_rows)
    write(os.path.join(a.out, f"s10_prov_alignment_{c}.csv"), align_rows)
    resc_path = os.path.join(a.out, "s10_prov_rescore.csv")
    old = []
    if os.path.exists(resc_path):
        with open(resc_path, newline="") as f:
            old = [r for r in csv.DictReader(f) if r["scope"] not in STRATA[c] and r["scope"] != "pooled"]
    write(resc_path, old + rescore_rows)
    summ_path = os.path.join(a.out, "s10_prov_summary.csv")
    summ = []
    if os.path.exists(summ_path):
        with open(summ_path, newline="") as f:
            summ = [r for r in csv.DictReader(f) if r["cohort"] != c]
    rr = [r for r in read_rows if r.get("original_found") and r.get("n_metabonet")]
    summ.append(dict(cohort=c, window_mode=wmode, n_participants=len(rr), n_metabonet_readings=sum(r["n_metabonet"] for r in rr),
                     share_readings_matched=sum(r.get("matched", 0) for r in rr) / max(sum(r["n_metabonet"] for r in rr), 1),
                     max_share_scored_targets_unmatched=max_unmatched,
                     full_rerun_required=bool(max_unmatched > 0.05),
                     n_metabonet_without_original=sum(1 for r in read_rows if r.get("original_found") is False),
                     n_original_not_in_metabonet=len(extra)))
    write(summ_path, summ)
    print(f"{c}: max share of scored targets unmatched = {max_unmatched:.4f}; "
          f"full rerun required: {max_unmatched > 0.05}")


if __name__ == "__main__":
    main()
