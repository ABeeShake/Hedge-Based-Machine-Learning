#!/usr/bin/env python3
"""analysis/post_review/comparisons.py -- post-review RMSE comparisons (plan Sections 1-6.1).

Implements analysis_plans/post_review_analysis_plan_2026-11-28.md (OSF preregistration submitted
29 Nov 2026):

  Section 1   Uniform, FTL and each of the seven experts against HBML in AZT1D, OhioT1DM, BrisT1D
              and pooled (12 configurations each).
  Section 2   DevMix against HBML in the external cohorts, plus the prespecified abstract wording
              rule (needs devmix_participant.csv from analysis/post_review/devmix.py).
  Section 3   DevRef (development-selected expert) against HBML, with BCa CI and bootstrap TOST.
  Section 4a  Re-selection bootstrap for the hindsight-best comparison.
  Section 4b  Simultaneous (max-|t| bootstrap) intervals against all seven experts.
  Section 5   Pooled-estimand sensitivity: stratified bootstrap and equal cohort weighting.
  Section 6.1 Participant-level distributions of the hindsight-best difference.

Difference sign (all sections): D_i(c) = RMSE_i(c) - RMSE_i(HBML); positive = HBML better.

Intervals:
  single cohort  calculate_statistics.paired_stats (BCa 95% CI via scipy, 10,000 resamples, seed 42;
                 bootstrap TOST within +/-1 mg/dL; Wilcoxon and Hodges-Lehmann secondary).
  pooled         participants resampled WITHIN cohort with cohort sizes fixed (seed 42). The BCa
                 interval uses the stratified bootstrap distribution, the bias correction z0 from it,
                 and the acceleration from the leave-one-participant-out jackknife of the estimator.
                 TOST p = max of the two one-sided tail fractions with the (k+1)/(B+1) correction
                 (equivalent <=> 90% percentile interval inside the margin), as in the locked
                 calculate_statistics.bootstrap_tost.

Inputs (only the HBML, Uniform, FTL and seven expert columns are read; the HBML_* variant columns
stay unread, as both plans require):
  external_results/<cohort>/rmse_participant.csv
  overleaf/tables/rmse_participant.csv               (development cohorts, long format)
  external_results/post_review/devmix_participant.csv (optional; Sections 2 and 5)
  external_results/pooled_t1d/pooled_statistical_tests.csv (original P2, shown beside Section 5)

Outputs (default external_results/post_review/): s1_..., s2_..., s3_..., s4a_..., s4b_..., s5_...,
s6_... CSV files, one per section.

Usage:
  python3 -m analysis.post_review comparisons [--n-boot 10000] [--out DIR]
"""
import argparse
import csv
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)
from analysis import calculate_statistics as cstat  # noqa: E402
from ExpMethods.globals import Seeds  # noqa: E402

EXPERTS = ["ARIMA", "ETS", "NHITS", "NODE", "XGBoost", "Persistence", "RunningMean"]
DEV = ["weinstock", "cgmacros"]
GLUCOBENCH = ["hall", "dubosson"]
REPLICATION = ["azt1d", "ohiot1dm", "brist1d"]
STRATUM_15 = "brist1d_15min"
HORIZONS = ["0.5", "2", "5"]
CONTEXTS = ["6", "12", "24", "full"]
SEED = Seeds.BOOTSTRAP
MARGIN = float(cstat.EQUIV_MARGIN_MGDL)
COLS_READ = ["HBML", "Uniform", "FTL"] + EXPERTS


# ----------------------------------------------------------------------------- loading
def _h(v):
    s = str(v).strip()
    if s in ("half", "0.5", ".5", "0.50"):
        return "0.5"
    return s[:-2] if s.endswith(".0") else s


def load_external(root, ds):
    """{(h, ctx): DataFrame indexed by id with columns HBML, Uniform, FTL, experts, n_scored}."""
    p = os.path.join(root, ds, "rmse_participant.csv")
    if not os.path.exists(p):
        return {}
    df = pd.read_csv(p, dtype={"id": str, "context": str, "horizon": str},
                     usecols=lambda c: c in ["horizon", "context", "id", "n_scored"] + COLS_READ)
    df["horizon"] = df["horizon"].map(_h)
    df["id"] = df["id"].str.strip().str.zfill(3)
    out = {}
    for (h, ctx), g in df.groupby(["horizon", "context"]):
        out[(h, str(ctx))] = g.set_index("id").drop(columns=["horizon", "context"])
    return out


def load_dev(path):
    df = pd.read_csv(path, dtype={"id": str, "context": str, "horizon": str})
    df["horizon"] = df["horizon"].map(_h)
    df["id"] = df["id"].str.strip().str.zfill(3)
    df["dataset"] = df["dataset"].str.strip().str.lower()
    df = df[df["model"].isin(["HBML"] + EXPERTS)]
    out = {}
    for ds in DEV:
        sub = df[df["dataset"] == ds]
        out[ds] = {}
        for (h, ctx), g in sub.groupby(["horizon", "context"]):
            out[ds][(h, str(ctx))] = g.pivot_table(index="id", columns="model", values="rmse")
    return out


def attach_devmix(data, path):
    if not os.path.exists(path):
        return False
    dm = pd.read_csv(path, dtype={"id": str, "context": str, "horizon": str})
    dm["horizon"] = dm["horizon"].map(_h)
    dm["id"] = dm["id"].str.strip().str.zfill(3)
    for (ds, h, ctx), g in dm.groupby(["dataset", "horizon", "context"]):
        key = (h, str(ctx))
        if ds not in data or key not in data[ds]:
            continue
        df = data[ds][key]
        g = g.set_index("id")
        missing = sorted(set(df.index) - set(g.index))
        if missing:
            raise SystemExit(f"DevMix missing for {ds} h={h} ctx={ctx}: {missing[:5]}")
        if "n_scored" in df.columns:
            bad = [i for i in df.index if int(g.loc[i, "n_scored"]) != int(df.loc[i, "n_scored"])]
            if bad:
                raise SystemExit(f"DevMix scored on different targets from HBML in {ds} h={h} ctx={ctx}: {bad[:5]}")
        df["DevMix"] = g.loc[df.index, "DevMix"].astype(float)
    return True


# ----------------------------------------------------------------------------- statistics
def ci_verdict(lo, hi):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "not computed"
    if lo > 0:
        return "HBML better"
    if hi < 0:
        return "comparator better"
    return "not distinguishable"


def single(comp, hb):
    """Single-cohort paired comparison through the locked calculate_statistics.paired_stats."""
    comp, hb = np.asarray(comp, float), np.asarray(hb, float)
    ok = np.isfinite(comp) & np.isfinite(hb)
    st = cstat.paired_stats(comp[ok], hb[ok], n_boot=N_BOOT, compute_extras=False)
    d = comp[ok] - hb[ok]
    return dict(n=int(ok.sum()), comparator_mean_rmse=st["expert_mean"], hbml_mean_rmse=st["hbml_mean"],
                mean_diff=st["paired_diff_mean"], ci95_low=st["ci95_mean_low"], ci95_high=st["ci95_mean_high"],
                ci_method=st["ci_method_mean"], ci_verdict=ci_verdict(st["ci95_mean_low"], st["ci95_mean_high"]),
                n_hbml_better=int((d > 0).sum()), n_hbml_worse=int((d < 0).sum()),
                tost_p=st["tost_boot_p"], tost_ci90_low=st["tost_boot_ci90_low"],
                tost_ci90_high=st["tost_boot_ci90_high"], equivalent=bool(st["equiv_boot"]),
                wilcoxon_p=st["wilcoxon_p"], hodges_lehmann=st["hodges_lehmann"],
                hl_ci95_low=st["hl_ci95_low"], hl_ci95_high=st["hl_ci95_high"])


def strat_resample_means(groups, n_boot, seed):
    """B x C matrix of within-cohort resample means (cohort sizes fixed)."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, len(groups)))
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        for j, g in enumerate(groups):
            out[s:s + k, j] = g[rng.integers(0, len(g), size=(k, len(g)))].mean(axis=1)
    return out


def cohort_weights(groups, weighting):
    n = np.array([len(g) for g in groups], float)
    return n / n.sum() if weighting == "participant" else np.full(len(groups), 1.0 / len(groups))


def bca_interval(theta_hat, thetas, jack, level=0.95):
    B = len(thetas)
    prop = (np.sum(thetas < theta_hat) + 0.5 * np.sum(thetas == theta_hat)) / B
    prop = min(max(prop, 1.0 / (B + 1)), B / (B + 1.0))
    z0 = norm.ppf(prop)
    dj = jack.mean() - jack
    den = 6.0 * np.sum(dj ** 2) ** 1.5
    a = float(np.sum(dj ** 3) / den) if den > 0 else 0.0
    alpha = (1.0 - level) / 2.0
    zs = norm.ppf([alpha, 1.0 - alpha])
    adj = norm.cdf(z0 + (z0 + zs) / (1.0 - a * (z0 + zs)))
    lo, hi = np.percentile(thetas, 100.0 * adj)
    if np.isfinite(lo) and np.isfinite(hi):
        return float(lo), float(hi), "BCa-stratified"
    lo, hi = np.percentile(thetas, [100 * alpha, 100 * (1 - alpha)])
    return float(lo), float(hi), "percentile-stratified"


def stratified(groups, weighting="participant", n_boot=None, seed=SEED):
    """Pooled mean difference with the within-cohort bootstrap: BCa 95% CI, 90% interval and TOST."""
    n_boot = n_boot or N_BOOT
    groups = [np.asarray(g, float)[np.isfinite(g)] for g in groups]
    if any(len(g) < 2 for g in groups):
        return dict(estimate=np.nan, ci95_low=np.nan, ci95_high=np.nan, ci_method="none",
                    tost_p=np.nan, tost_ci90_low=np.nan, tost_ci90_high=np.nan)
    w = cohort_weights(groups, weighting)
    means = np.array([g.mean() for g in groups])
    theta = float(w @ means)
    thetas = strat_resample_means(groups, n_boot, seed) @ w
    jack = np.concatenate([theta + w[j] * ((g.sum() - g) / (len(g) - 1) - g.mean())
                           for j, g in enumerate(groups)])
    lo, hi, meth = bca_interval(theta, thetas, jack)
    p1 = (np.sum(thetas <= -MARGIN) + 1) / (n_boot + 1)
    p2 = (np.sum(thetas >= MARGIN) + 1) / (n_boot + 1)
    l90, h90 = np.percentile(thetas, [5, 95])
    return dict(estimate=theta, ci95_low=lo, ci95_high=hi, ci_method=meth,
                tost_p=float(max(p1, p2)), tost_ci90_low=float(l90), tost_ci90_high=float(h90))


def pooled_row(comp_groups, hb_groups, weighting="participant"):
    d_groups = [np.asarray(c, float) - np.asarray(h, float) for c, h in zip(comp_groups, hb_groups)]
    d_groups = [d[np.isfinite(d)] for d in d_groups]
    st = stratified(d_groups, weighting)
    allc = np.concatenate([np.asarray(c, float) for c in comp_groups])
    allh = np.concatenate([np.asarray(h, float) for h in hb_groups])
    alld = np.concatenate(d_groups)
    return dict(n=int(len(alld)), comparator_mean_rmse=float(np.nanmean(allc)), hbml_mean_rmse=float(np.nanmean(allh)),
                mean_diff=st["estimate"], ci95_low=st["ci95_low"], ci95_high=st["ci95_high"],
                ci_method=st["ci_method"], ci_verdict=ci_verdict(st["ci95_low"], st["ci95_high"]),
                n_hbml_better=int((alld > 0).sum()), n_hbml_worse=int((alld < 0).sum()),
                tost_p=st["tost_p"], tost_ci90_low=st["tost_ci90_low"], tost_ci90_high=st["tost_ci90_high"],
                equivalent=bool(np.isfinite(st["tost_p"]) and st["tost_p"] < cstat.ALPHA))


def best_expert(df):
    return min(EXPERTS, key=lambda e: df[e].mean())


def reselection(groups, weighting="participant", n_boot=None, seed=SEED):
    """Section 4a. groups: list of (R: n x 7 expert RMSE, hb: n). Each cohort re-chooses its best."""
    n_boot = n_boot or N_BOOT
    rng = np.random.default_rng(seed)
    w = cohort_weights([hb for _, hb in groups], weighting)
    out = np.empty((n_boot, len(groups)))
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        for j, (R, hb) in enumerate(groups):
            idx = rng.integers(0, len(hb), size=(k, len(hb)))
            m = R[idx].mean(axis=1)
            b = m.argmin(axis=1)
            out[s:s + k, j] = m[np.arange(k), b] - hb[idx].mean(axis=1)
    thetas = out @ w
    est = float(w @ np.array([R.mean(axis=0).min() - hb.mean() for R, hb in groups]))
    p1 = (np.sum(thetas <= -MARGIN) + 1) / (n_boot + 1)
    p2 = (np.sum(thetas >= MARGIN) + 1) / (n_boot + 1)
    l90, h90, l95, h95 = np.percentile(thetas, [5, 95, 2.5, 97.5])
    return dict(estimate=est, pct90_low=float(l90), pct90_high=float(h90), pct95_low=float(l95),
                pct95_high=float(h95), tost_p=float(max(p1, p2)),
                equivalent=bool(max(p1, p2) < cstat.ALPHA), ci95_verdict=ci_verdict(l95, h95))


def simultaneous(groups, weighting="participant", n_boot=None, seed=SEED, level=0.95):
    """Section 4b. groups: list of n_c x K matrices of D_i(k). max-|t| bootstrap simultaneous intervals."""
    n_boot = n_boot or N_BOOT
    w = cohort_weights(groups, weighting)
    w2 = w ** 2
    K = groups[0].shape[1]

    m0 = np.array([M.mean(axis=0) for M in groups])
    v0 = np.array([M.var(axis=0, ddof=1) / M.shape[0] for M in groups])
    est = w @ m0
    se = np.sqrt(w2 @ v0)

    # Pre-draw indices in the exact interleaved order (b, j) to preserve bit-identical RNG stream
    rng = np.random.default_rng(seed)
    T = np.empty(n_boot, dtype=float)
    chunk = 1000
    for s0 in range(0, n_boot, chunk):
        k = min(chunk, n_boot - s0)
        idx_per_group = [np.empty((k, M.shape[0]), dtype=np.intp) for M in groups]
        for bi in range(k):
            for j, M in enumerate(groups):
                idx_per_group[j][bi] = rng.integers(0, M.shape[0], M.shape[0])
        e_blk = np.zeros((k, K), dtype=float)
        v_blk = np.zeros((k, K), dtype=float)
        for j, M in enumerate(groups):
            sub = M[idx_per_group[j]]  # (k, n_j, K)
            e_blk += w[j] * sub.mean(axis=1)
            v_blk += (w2[j] / M.shape[0]) * sub.var(axis=1, ddof=1)
        s_blk = np.sqrt(v_blk)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_blk = np.abs(e_blk - est[None, :]) / s_blk
        fin = np.isfinite(t_blk)
        has_fin = fin.any(axis=1)
        t_max = np.where(fin, t_blk, -np.inf).max(axis=1)
        T[s0:s0 + k] = np.where(has_fin, t_max, np.nan)
    crit = float(np.nanpercentile(T, 100 * level))
    return est, se, crit, est - crit * se, est + crit * se


# ----------------------------------------------------------------------------- main
N_BOOT = 10000


def main():
    global N_BOOT
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-root", default=os.path.join(BASE_DIR, "external_results"))
    from ExpMethods import paths  # noqa: E402
    ap.add_argument("--dev-table", default=os.path.join(paths.TABLES_DIR, "rmse_participant.csv"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    N_BOOT = a.n_boot
    out_dir = a.out or os.path.join(a.results_root, "post_review")
    os.makedirs(out_dir, exist_ok=True)

    data = {ds: load_external(a.results_root, ds) for ds in GLUCOBENCH + REPLICATION + [STRATUM_15]}
    data.update(load_dev(a.dev_table))
    for ds in REPLICATION:
        if not data.get(ds):
            raise SystemExit(f"Missing {ds}/rmse_participant.csv under {a.results_root}")
    has_devmix = attach_devmix(data, os.path.join(out_dir, "devmix_participant.csv"))
    if not has_devmix:
        print("NOTE: devmix_participant.csv not found; Section 2 and the DevMix rows of Section 5 are skipped.")

    # DevRef selection (Section 3): development cohorts pooled, each participant weighted equally.
    devref = {}
    sel_rows = []
    for h in HORIZONS:
        for ctx in CONTEXTS:
            frames = [data[ds][(h, ctx)][EXPERTS] for ds in DEV if (h, ctx) in data[ds]]
            pooled = pd.concat(frames)
            m = pooled.mean()
            devref[(h, ctx)] = m.idxmin()
            sel_rows.append(dict(horizon=h, context=ctx, devref=m.idxmin(), n_dev=len(pooled),
                                 **{f"dev_mean_{e}": float(m[e]) for e in EXPERTS}))

    def cfg(ds, h, ctx):
        return data.get(ds, {}).get((h, ctx))

    s1, s2, s3, s4a, s4b, s4b_sum, s5, s6 = [], [], [], [], [], [], [], []

    # original P2 intervals, for display beside Section 5
    p2_path = os.path.join(a.results_root, "pooled_t1d", "pooled_statistical_tests.csv")
    p2 = {}
    if os.path.exists(p2_path):
        for r in csv.DictReader(open(p2_path)):
            p2[(_h(r["horizon"]), r["context"])] = r

    for h in HORIZONS:
        for ctx in CONTEXTS:
            key = dict(horizon=h, context=ctx)
            rep = [cfg(ds, h, ctx) for ds in REPLICATION]
            if any(d is None for d in rep):
                raise SystemExit(f"Replication configuration h={h} ctx={ctx} missing")
            best = {ds: best_expert(cfg(ds, h, ctx)) for ds in DEV + GLUCOBENCH + REPLICATION + [STRATUM_15]
                    if cfg(ds, h, ctx) is not None}

            # ---- Section 1
            for comp in ["Uniform", "FTL"] + EXPERTS:
                for ds, df in zip(REPLICATION, rep):
                    s1.append(dict(cohort=ds, **key, comparator=comp, **single(df[comp], df["HBML"])))
                s1.append(dict(cohort="pooled", **key, comparator=comp,
                               **pooled_row([d[comp] for d in rep], [d["HBML"] for d in rep])))

            # ---- Section 2
            if has_devmix:
                for ds in GLUCOBENCH + REPLICATION + [STRATUM_15]:
                    df = cfg(ds, h, ctx)
                    if df is None or "DevMix" not in df:
                        continue
                    s2.append(dict(cohort=ds, **key, comparator="DevMix",
                                   role="descriptive" if ds == STRATUM_15 else "primary",
                                   **single(df["DevMix"], df["HBML"])))
                s2.append(dict(cohort="pooled", **key, comparator="DevMix", role="primary",
                               **pooled_row([d["DevMix"] for d in rep], [d["HBML"] for d in rep])))

            # ---- Section 3
            dr = devref[(h, ctx)]
            for ds in GLUCOBENCH + REPLICATION:
                df = cfg(ds, h, ctx)
                if df is None:
                    continue
                s3.append(dict(cohort=ds, **key, comparator="DevRef", devref=dr, **single(df[dr], df["HBML"])))
            s3.append(dict(cohort="pooled", **key, comparator="DevRef", devref=dr,
                           **pooled_row([d[dr] for d in rep], [d["HBML"] for d in rep])))

            # ---- Section 4a (each cohort, then pooled replication)
            for ds in DEV + GLUCOBENCH + REPLICATION:
                df = cfg(ds, h, ctx)
                if df is None:
                    continue
                df = df.dropna(subset=["HBML"] + EXPERTS)
                r = reselection([(df[EXPERTS].to_numpy(float), df["HBML"].to_numpy(float))])
                s4a.append(dict(cohort=ds, **key, n=len(df), hindsight_best=best[ds], **r))
            reps = [d.dropna(subset=["HBML"] + EXPERTS) for d in rep]
            r = reselection([(d[EXPERTS].to_numpy(float), d["HBML"].to_numpy(float)) for d in reps])
            s4a.append(dict(cohort="pooled", **key, n=sum(len(d) for d in reps),
                            hindsight_best="/".join(best[ds] for ds in REPLICATION), **r))

            # ---- Section 4b
            def add_4b(label, frames):
                mats = [(f[EXPERTS].to_numpy(float) - f["HBML"].to_numpy(float)[:, None]) for f in frames]
                est, se, crit, lo, hi = simultaneous(mats)
                for k, e in enumerate(EXPERTS):
                    s4b.append(dict(cohort=label, **key, expert=e, n=sum(m.shape[0] for m in mats),
                                    mean_diff=float(est[k]), se=float(se[k]), crit=crit,
                                    sim95_low=float(lo[k]), sim95_high=float(hi[k]),
                                    verdict=ci_verdict(lo[k], hi[k])))
                s4b_sum.append(dict(cohort=label, **key, crit=crit,
                                    n_experts_hbml_better=int(np.sum(lo > 0)),
                                    n_experts_hbml_worse=int(np.sum(hi < 0)),
                                    n_experts_not_distinguishable=int(np.sum((lo <= 0) & (hi >= 0)))))

            for ds in DEV + GLUCOBENCH + REPLICATION:
                df = cfg(ds, h, ctx)
                if df is not None:
                    add_4b(ds, [df.dropna(subset=["HBML"] + EXPERTS)])
            add_4b("pooled", reps)

            # ---- Section 5 (pooled replication only)
            comps = {"best": [d[best[ds]] for d, ds in zip(rep, REPLICATION)],
                     "Uniform": [d["Uniform"] for d in rep], "FTL": [d["FTL"] for d in rep],
                     "DevRef": [d[dr] for d in rep]}
            if has_devmix:
                comps["DevMix"] = [d["DevMix"] for d in rep]
            for comp, groups in comps.items():
                for weighting in ("participant", "equal_cohort"):
                    r = pooled_row(groups, [d["HBML"] for d in rep], weighting)
                    row = dict(**key, comparator=comp, weighting=weighting, **r)
                    if comp == "best" and weighting == "participant" and (h, ctx) in p2:
                        o = p2[(h, ctx)]
                        row.update(original_unstratified_ci95_low=float(o["ci95_mean_low"]),
                                   original_unstratified_ci95_high=float(o["ci95_mean_high"]),
                                   original_tost_p=float(o["tost_boot_p"]), original_verdict=o["verdict"])
                    s5.append(row)

            # ---- Section 6.1
            for ds in DEV + GLUCOBENCH + REPLICATION:
                df = cfg(ds, h, ctx)
                if df is None:
                    continue
                b = best[ds]
                d = (df[b] - df["HBML"]).dropna().to_numpy(float)
                rel = d / df.loc[(df[b] - df["HBML"]).dropna().index, b].to_numpy(float)
                q = np.percentile(d, [5, 25, 50, 75, 95])
                s6.append(dict(cohort=ds, **key, best_expert=b, n=len(d),
                               p05=q[0], p25=q[1], p50=q[2], p75=q[3], p95=q[4],
                               share_below_minus1=float(np.mean(d < -1)), share_below_minus2=float(np.mean(d < -2)),
                               share_rel_below_minus5pct=float(np.mean(rel < -0.05))))
            print(f"h={h} ctx={ctx} done", flush=True)

    # ---- Section 2 abstract wording rule (pooled, full history)
    rule = []
    for r in s2:
        if r["cohort"] == "pooled" and r["context"] == "full":
            v = r["ci_verdict"]
            text = {"HBML better": "HBML outperformed the development-trained fixed mixture",
                    "comparator better": "a development-trained fixed mixture outperformed HBML",
                    "not distinguishable": "HBML and the development-trained fixed mixture were not distinguishable"}.get(v, "not computed")
            rule.append(dict(horizon=r["horizon"], mean_diff=r["mean_diff"], ci95_low=r["ci95_low"],
                             ci95_high=r["ci95_high"], verdict=v, abstract_statement=text))

    outputs = {"s1_replication_comparators.csv": s1, "s2_devmix_comparison.csv": s2,
               "s2_devmix_abstract_rule.csv": rule, "s3_devref_selection.csv": sel_rows,
               "s3_devref_comparison.csv": s3, "s4a_reselection_bootstrap.csv": s4a,
               "s4b_simultaneous_experts.csv": s4b, "s4b_simultaneous_summary.csv": s4b_sum,
               "s5_pooled_sensitivity.csv": s5, "s6_participant_distributions.csv": s6}
    for name, rows in outputs.items():
        if not rows:
            continue
        with open(os.path.join(out_dir, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
