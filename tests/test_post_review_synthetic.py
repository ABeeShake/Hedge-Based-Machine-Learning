#!/usr/bin/env python3
"""Synthetic-data checks for analysis/post_review/devmix.py fit_devmix and analysis/post_review/comparisons.py.

Uses only simulated numbers (no study data), as the OSF-registered starting rule requires for
testing before the post-review analyses are run. Run from the repository root:

    python3 tests/test_post_review_synthetic.py
"""
import csv
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

EXPERTS = ["ARIMA", "ETS", "NHITS", "NODE", "XGBoost", "Persistence", "RunningMean"]
HORIZONS = ["0.5", "2", "5"]
CONTEXTS = ["6", "12", "24", "full"]
SIZES = {"weinstock": 40, "cgmacros": 12, "hall": 15, "dubosson": 7,
         "azt1d": 23, "ohiot1dm": 12, "brist1d": 14, "brist1d_15min": 5}


def simplex_ls(F, y, n_iter=20000, tol=1e-12):
    # same algorithm as analyze_pool_mechanism.simplex_ls (copied so the test needs no engine imports)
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


def test_fit_devmix():
    from analysis.post_review.devmix import fit_devmix
    rng = np.random.default_rng(0)
    parts = []
    for n in (300, 3000, 800):                       # unequal lengths
        y = rng.normal(140, 40, n)
        F = y[:, None] + rng.normal(0, 1, (n, 7)) * np.array([5, 6, 7, 30, 30, 30, 30])
        # make the first three experts' errors combine well
        mask = np.ones(n, bool)
        mask[:10] = False
        F[:10] = np.nan                                 # unscored rows must be ignored
        parts.append(dict(F=F, y=y, mask=mask))
    w, obj = fit_devmix(parts, simplex_ls)
    assert abs(w.sum() - 1) < 1e-9 and np.all(w >= 0), w
    assert w[3:].sum() < 0.05, w                       # noisy experts get ~no weight
    # participant-equal weighting: duplicating one participant's rows must not change the fit
    p0 = parts[0]
    dup = dict(F=np.vstack([p0["F"], p0["F"]]), y=np.concatenate([p0["y"], p0["y"]]),
               mask=np.concatenate([p0["mask"], p0["mask"]]))
    w2, _ = fit_devmix([dup] + parts[1:], simplex_ls)
    assert np.abs(w - w2).max() < 1e-6, (w, w2)
    print("fit_devmix: OK", np.round(w, 3))


def make_tree(tmp):
    rng = np.random.default_rng(123)
    ext_root = os.path.join(tmp, "external_results")
    dev_rows, devmix_rows, p2_rows = [], [], []
    for ds, n in SIZES.items():
        rows = []
        for h in HORIZONS:
            for ctx in CONTEXTS:
                hb = rng.normal(20 + 5 * float(h), 3, n)
                for i in range(n):
                    pid = f"{i + 1:03d}"
                    r = dict(dataset=ds, horizon=h, context=ctx, id=pid, n_scored=1000 + i, HBML=hb[i],
                             HBML_SFHDF=-999, HBML_Interleaved=-999, HBML_ShortCtx=-999,
                             HBML_NoXGBNODE=-999, HBML_MaxAE=-999)
                    for k, e in enumerate(EXPERTS):
                        r[e] = hb[i] + 0.3 * k + rng.normal(0, 0.5)   # ARIMA best by ~0.0
                    r["Uniform"] = hb[i] + 0.4 + rng.normal(0, 0.5)
                    r["FTL"] = hb[i] + 0.1 + rng.normal(0, 0.5)
                    if ds in ("weinstock", "cgmacros"):
                        for m in ["HBML"] + EXPERTS:
                            dev_rows.append(dict(dataset=ds, horizon=h, context=ctx, id=pid, model=m,
                                                 rmse=r[m], n_scored=r["n_scored"]))
                    else:
                        rows.append(r)
                        devmix_rows.append(dict(dataset=ds, horizon=h, context=ctx, id=pid,
                                                n_scored=r["n_scored"], DevMix=hb[i] - 0.5 + rng.normal(0, 0.3)))
        if rows:
            os.makedirs(os.path.join(ext_root, ds), exist_ok=True)
            write(os.path.join(ext_root, ds, "rmse_participant.csv"), rows)
    for h in HORIZONS:
        for ctx in CONTEXTS:
            p2_rows.append(dict(horizon=h, context=ctx, ci95_mean_low=0.0, ci95_mean_high=0.1,
                                tost_boot_p=0.001, verdict="equivalent"))
    os.makedirs(os.path.join(ext_root, "pooled_t1d"), exist_ok=True)
    write(os.path.join(ext_root, "pooled_t1d", "pooled_statistical_tests.csv"), p2_rows)
    os.makedirs(os.path.join(ext_root, "post_review"), exist_ok=True)
    write(os.path.join(ext_root, "post_review", "devmix_participant.csv"), devmix_rows)
    dev_path = os.path.join(tmp, "dev_rmse_participant.csv")
    write(dev_path, dev_rows)
    return ext_root, dev_path


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_stratified_matches_scipy_single_group():
    from analysis.post_review import comparisons as prc
    from scipy.stats import bootstrap
    prc.N_BOOT = 4000
    rng = np.random.default_rng(1)
    d = rng.gamma(2, 1, 30) - 1.5
    st = prc.stratified([d], n_boot=4000)
    ref = bootstrap((d,), np.mean, n_resamples=4000, method="BCa", random_state=1).confidence_interval
    assert abs(st["ci95_low"] - ref.low) < 0.08 and abs(st["ci95_high"] - ref.high) < 0.08, (st, ref)
    # equal vs participant weighting differ when cohort means differ
    a, b = rng.normal(0, 1, 40), rng.normal(3, 1, 5)
    pw = prc.stratified([a, b], "participant", n_boot=2000)["estimate"]
    ew = prc.stratified([a, b], "equal_cohort", n_boot=2000)["estimate"]
    assert abs(pw - (a.sum() + b.sum()) / 45) < 1e-12 and abs(ew - (a.mean() + b.mean()) / 2) < 1e-12
    print("stratified BCa vs scipy (single group): OK")


def test_simultaneous_wider_than_marginal():
    from analysis.post_review import comparisons as prc
    rng = np.random.default_rng(2)
    M = rng.normal(0, 1, (40, 7))
    est, se, crit, lo, hi = prc.simultaneous([M], n_boot=2000)
    assert 2.0 < crit < 3.6, crit
    print(f"max-|t| critical value {crit:.2f} (> 1.96): OK")


def test_reselection_counts():
    from analysis.post_review import comparisons as prc
    rng = np.random.default_rng(3)
    R = rng.normal(20, 1, (30, 7))
    hb = R.mean(axis=1)
    r = prc.reselection([(R, hb)], n_boot=2000)
    assert abs(r["estimate"] - (R.mean(axis=0).min() - hb.mean())) < 1e-12
    assert r["pct95_low"] < r["pct95_high"] and r["pct90_low"] >= r["pct95_low"]
    print("re-selection bootstrap: OK")


def test_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        ext_root, dev_path = make_tree(tmp)
        cmd = [sys.executable, "-m", "analysis.post_review.comparisons", "--results-root", ext_root,
               "--dev-table", dev_path, "--n-boot", "300"]
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        print(res.stdout[-1500:])
        assert res.returncode == 0, res.stderr
        out = os.path.join(ext_root, "post_review")
        s1 = read(os.path.join(out, "s1_replication_comparators.csv"))
        assert len(s1) == 12 * 9 * 4, len(s1)
        assert all(float(r["comparator_mean_rmse"]) > 0 for r in s1)      # -999 variant columns never read
        assert {r["n"] for r in s1 if r["cohort"] == "pooled"} == {"49"}
        s2 = read(os.path.join(out, "s2_devmix_comparison.csv"))
        assert len(s2) == 12 * 7, len(s2)
        pooled_dm = [r for r in s2 if r["cohort"] == "pooled"]
        assert all(float(r["mean_diff"]) < 0 for r in pooled_dm)           # DevMix built 0.5 better
        rule = read(os.path.join(out, "s2_devmix_abstract_rule.csv"))
        assert len(rule) == 3 and all(r["verdict"] == "comparator better" for r in rule), rule
        sel = read(os.path.join(out, "s3_devref_selection.csv"))
        assert all(r["devref"] == "ARIMA" for r in sel)
        s3 = read(os.path.join(out, "s3_devref_comparison.csv"))
        assert len(s3) == 12 * 6
        s4a = read(os.path.join(out, "s4a_reselection_bootstrap.csv"))
        assert len(s4a) == 12 * 8
        s4b = read(os.path.join(out, "s4b_simultaneous_summary.csv"))
        assert len(s4b) == 12 * 8
        s5 = read(os.path.join(out, "s5_pooled_sensitivity.csv"))
        assert len(s5) == 12 * 5 * 2
        assert all("original_verdict" in r for r in s5)
        s6 = read(os.path.join(out, "s6_participant_distributions.csv"))
        assert len(s6) == 12 * 7
        for r in s6:
            assert float(r["p05"]) <= float(r["p50"]) <= float(r["p95"])
        # BrisT1D 15-min stratum never enters pooled rows
        assert not any(r["cohort"] == "brist1d_15min" for r in s1 + s3)
        assert any(r["cohort"] == "brist1d_15min" and r["role"] == "descriptive" for r in s2)
    print("end-to-end on synthetic tree: OK")


# ----------------------------------------------------------------------------- Sections 8-10.4
def test_windows_gaps_helpers():
    from analysis.post_review import windows_gaps as wg
    y = np.full(3000, 100.0)
    y[1000:1400] = np.nan            # 400-slot gap (> 288) -> ends at 1400
    y[2000:2200] = np.nan            # 200-slot gap (< 288) -> not long
    assert wg.gap_ends(y) == [1400]
    mask = np.isfinite(y)
    pg = wg.post_gap_mask(len(y), [1400], mask)
    assert pg.sum() == 288 and pg[1400] and pg[1687] and not pg[1688]
    fit, post = wg.first_n_mask(mask, 288)
    assert fit.sum() == 288 and not (fit & post).any() and (fit | post).sum() == mask.sum()
    d = wg.elapsed_days(3000, 288)
    assert d[288] == 0 and abs(d[288 + 288 * 3] - 3) < 1e-12

    # reset_predictions == a direct implementation that resets the state before step r
    rng = np.random.default_rng(10)
    T, h, start = 2000, 6, 288
    yy = rng.normal(120, 20, T)
    yy[rng.random(T) < 0.1] = np.nan
    F = np.zeros((T, 2))

    def run_fn(F_, L_, y_, st, hz):           # online mean of revealed y, forecast for g + h
        out = np.zeros(len(y_))
        s_, n_ = 0.0, 0
        for g in range(st, len(y_)):
            if np.isfinite(y_[g]):
                s_ += y_[g]
                n_ += 1
            if g + hz < len(y_):
                out[g + hz] = s_ / n_ if n_ else 0.0
        return out

    ends = [700, 1500]
    got = wg.reset_predictions(run_fn, F, F, yy, start, h, ends)
    ref = np.zeros(T)
    s_, n_ = 0.0, 0
    for g in range(start, T):
        if g in ends:
            s_, n_ = 0.0, 0
        if np.isfinite(yy[g]):
            s_ += yy[g]
            n_ += 1
        if g + h < T:
            ref[g + h] = s_ / n_ if n_ else 0.0
    assert np.allclose(got, ref), np.flatnonzero(~np.isclose(got, ref))[:10]
    print("windows/gaps helpers and weight-reset equivalence: OK")


def test_range_mask():
    from analysis.post_review import errors_cost as pec
    y = np.array([60, 70, 179.9, 180, 250, np.nan])
    assert list(pec.range_mask(y, -np.inf, 70)) == [True, False, False, False, False, False]
    assert list(pec.range_mask(y, 70, 180)) == [False, True, True, False, False, False]
    assert list(pec.range_mask(y, 180, np.inf)) == [False, False, False, True, True, False]
    print("glucose range masks: OK")


# ----------------------------------------------------------------------------- Section 10.1-10.2
def test_provenance_matching():
    import zipfile as _zf
    from analysis.post_review import provenance as pv
    NS = pv.NS
    base = np.datetime64("2023-06-01T00:00:00", "ns").astype("int64")
    # originals every 5 min at +1 min offset; one pair of readings 2 min apart (to be bin-averaged)
    to = base + (np.arange(20) * 300 + 60) * NS
    go = 100.0 + np.arange(20)
    to = np.r_[to, base + (20 * 300 + 60) * NS, base + (20 * 300 + 180) * NS]
    go = np.r_[go, 130.0, 134.0]
    # MetaboNet: on the 5-min grid, one value averaged, one off by 5 mg/dL, one 1 h shifted, one with no original
    tm = base + np.arange(21) * 300 * NS
    gm = np.r_[100.0 + np.arange(20), 132.0]
    gm[3] += 5                                   # value_diff
    tm = np.r_[tm, base + 3600 * NS + 60 * NS, base + 9999 * 300 * NS]
    gm = np.r_[gm, 100.0, 50.0]                  # shift_1h (matches the first original 1 h earlier), no_original
    cat, mt = pv.match_readings(tm, gm, to, go, 1.0)
    assert list(cat[:3]) == ["matched"] * 3 and cat[3] == "value_diff", cat[:5]
    assert cat[20] == "bin_average" and cat[21] == "shift_1h" and cat[22] == "no_original", cat[19:]
    assert mt[0] == to[0] and mt[3] == -1
    # BrisT1D: compare MetaboNet/18.0182 with mmol/L within 0.1, plus asymmetric bin windows
    c2, _ = pv.match_readings(np.array([base]), np.array([9.3 * 18.0182]), np.array([base + 60 * NS]), np.array([9.3]), 0.1, 1 / 18.0182)
    assert c2[0] == "matched"
    # Right-labelled (t - 300 s, t] (AZT1D): +240 s before t matches; exact -300 s excluded; 2 readings in bin average
    cr, mtr = pv.match_readings(
        np.array([base + 300 * NS, base + 600 * NS, base + 900 * NS]),
        np.array([110.0, 110.0, 125.0]),
        np.array([base + 60 * NS, base + 300 * NS, base + 650 * NS, base + 800 * NS]),
        np.array([110.0, 200.0, 120.0, 130.0]),
        1.0, window_mode="right",
    )
    assert list(cr) == ["matched", "no_original", "bin_average"], cr
    assert mtr[0] == base + 60 * NS
    # Left-labelled [t, t + 300 s) (BrisT1D): +240 s after t matches; exact +300 s excluded; 2 readings in bin average
    cl, mtl = pv.match_readings(
        np.array([base, base + 300 * NS, base + 600 * NS]),
        np.array([110.0, 110.0, 125.0]),
        np.array([base + 240 * NS, base + 600 * NS, base + 650 * NS, base + 800 * NS]),
        np.array([110.0, 120.0, 130.0, 125.0]),
        1.0, window_mode="left",
    )
    assert list(cl) == ["matched", "no_original", "matched"], cl
    assert mtl[0] == base + 240 * NS
    cl_avg, _ = pv.match_readings(
        np.array([base]), np.array([125.0]),
        np.array([base + 50 * NS, base + 250 * NS]), np.array([120.0, 130.0]),
        1.0, window_mode="left",
    )
    assert cl_avg[0] == "bin_average"
    # Right-labelled, left-closed [t - 300 s, t) (OhioT1DM): exact -300 s included; exact 0 excluded; 2 readings average
    crl, mtrl = pv.match_readings(
        np.array([base + 300 * NS, base + 600 * NS, base + 900 * NS]),
        np.array([110.0, 120.0, 125.0]),
        np.array([base, base + 300 * NS, base + 650 * NS, base + 800 * NS]),
        np.array([110.0, 120.0, 120.0, 130.0]),
        1.0, window_mode="right_left_closed",
    )
    assert list(crl) == ["matched", "matched", "bin_average"], crl
    assert mtrl[0] == base and mtrl[1] == base + 300 * NS
    assert pv.time_checks(np.array([3, 1, 2, 2])) == (1, 1)
    # alignment: target slot 10 and origin slot 4 (h = 6) with original times 6*5 min + 1 min apart
    slots = np.arange(0, 12)
    orig = {int(k): int(base + (k * 300 + (60 if k == 10 else 0)) * NS) for k in slots}
    dev, obs = pv.alignment(slots, orig, [10], 6)
    assert np.allclose(dev, [1.0]) and obs.all()
    orig[4] = -1                                   # origin unmatched -> pair dropped
    dev, _ = pv.alignment(slots, orig, [10], 6)
    assert len(dev) == 0
    # loaders on synthetic zips in the published layouts
    tmp = tempfile.mkdtemp()
    az = os.path.join(tmp, "AZT1D.zip")
    with _zf.ZipFile(az, "w") as z:
        z.writestr("AZT1D 2025/CGM Records/Subject 1/Subject 1.csv",
                   "EventDateTime,DeviceMode,BolusType,Basal,CorrectionDelivered,TotalBolusInsulinDelivered,FoodDelivered,CarbSize,CGM\n"
                   "2023-12-08 00:04:00,,,,,,,,151\n2023-12-08 00:06:00,,,0.5,,,,,\n2023-12-08 00:09:00,,,,,,,,152\n")
        z.writestr("AZT1D 2025/CGM Records/Subject 14/Subject 14.csv",
                   "EventDateTime,Basal,Readings (CGM / BGM)\n"
                   "2024-01-13 00:03:00,,128\n2024-01-13 00:08:00,,135\n")
        z.writestr("__MACOSX/AZT1D 2025/CGM Records/Subject 1/._Subject 1.csv", "junk")
    az_out = pv.load_azt1d(az)
    t, g = az_out["1"]
    assert list(g) == [151.0, 152.0] and len(t) == 2
    t14, g14 = az_out["14"]
    assert list(g14) == [128.0, 135.0] and len(t14) == 2
    br = os.path.join(tmp, "BrisT1D.zip")
    with _zf.ZipFile(br, "w") as z:
        z.writestr("x/device_data/processed_state/P02.csv",
                   "timestamp,bg,insulin,carbs,hr,dist,steps,cals,activity,device\n"
                   "2023-06-01 00:01:00,9.3,,,,,,,,Dexcom G6\n2023-06-01 00:05:00,,0.12,,,,,,,Tandem t:slim X2\n")
    t, g = pv.load_brist1d(br)["P02"]
    assert list(g) == [9.3]
    print("provenance matching, alignment and source loaders: OK")


def _main():
    test_fit_devmix()
    test_stratified_matches_scipy_single_group()
    test_simultaneous_wider_than_marginal()
    test_reselection_counts()
    test_end_to_end()
    test_coverage_routine()
    test_episode_flow_matches_locked_definition()
    test_detector_logic()
    test_detector_bootstrap_same_resamples()
    test_windows_gaps_helpers()
    test_range_mask()
    test_provenance_matching()
    print("All synthetic checks passed.")


# ----------------------------------------------------------------------------- Section 6.2 and 7
def test_coverage_routine():
    from analysis.post_review import coverage as cov
    pop = np.random.default_rng(5).normal(0, 1, 49)
    r = cov.coverage(pop, 300, 1000, np.random.default_rng(6))
    assert 0.8 < r["coverage_pct90"] < 0.97 and 0.85 < r["coverage_bca95"] <= 1.0, r
    print("coverage simulation routine (normal population, N=49): OK", r)


def _find_hypo_episodes_reference(y, true_thresh=70.0, min_ep_slots=3, min_gap_slots=6, join_slots=2,
                                  onset_lookback_slots=6):
    # verbatim logic of evaluate_clinical_and_weights.find_hypo_episodes
    y = np.asarray(y, dtype=float)
    obs = np.flatnonzero(~np.isnan(y))
    low = obs[y[obs] < true_thresh]
    runs = []
    for t in low:
        t = int(t)
        if runs and t - runs[-1][1] <= join_slots:
            runs[-1][1] = t
            runs[-1][2] += 1
        else:
            runs.append([t, t, 1])
    merged = []
    for st, en, k in runs:
        if merged and st - merged[-1][1] < min_gap_slots:
            merged[-1][1] = en
            merged[-1][2] += k
        else:
            merged.append([st, en, k])
    episodes, n_cens = [], 0
    for st, en, k in merged:
        if k < min_ep_slots:
            continue
        pre = y[max(0, st - onset_lookback_slots):st]
        if not np.any(pre[~np.isnan(pre)] >= true_thresh):
            n_cens += 1
            continue
        episodes.append((st, en))
    return episodes, n_cens


def test_episode_flow_matches_locked_definition():
    from analysis.post_review import detector as det
    rng = np.random.default_rng(8)
    for _ in range(200):
        y = 110 + np.cumsum(rng.normal(0, 4, 3000))
        y = np.clip(y, 40, 400)
        y[rng.random(3000) < 0.05] = np.nan
        y[:rng.integers(0, 20)] = np.nan
        eps, flow = det.episode_flow(y)
        ref, nc = _find_hypo_episodes_reference(y)
        assert eps == ref and flow["left_censored"] == nc
    print("episode_flow == find_hypo_episodes on 200 random trajectories: OK")


def test_detector_logic():
    from analysis.post_review import detector as det
    H = det.H
    # notifications: arm/disarm and 30-min refractory
    fc = np.full(100, 100.0)
    fc[[10, 11, 12]] = 60            # one crossing -> one notification at 10
    fc[13] = 100                     # re-arm
    fc[14] = 60                      # within refractory of 10 -> blocked
    fc[15] = 60                      # still within refractory (15 - 10 = 5) -> blocked
    fc[16] = 60                      # 16 - 10 = 6 -> allowed (armed since 13)
    fc[40] = 60                      # new crossing
    notes = det.notifications(fc, np.arange(100), 70)
    assert notes == [10, 16, 40], notes

    # classification
    n = 400
    y = np.full(n, 120.0)
    y[200:210] = 60                  # episode onset 200
    y[300:330] = np.nan              # gap for an unassessable window
    episodes, _ = det.episode_flow(y)
    assert episodes == [(200, 209)]
    notes = [188, 190, 195, 205, 150, 300]   # 188: onset in (188, 200] -> early (12 slots = 60 min)
    c = det.classify(notes, episodes, [True], y)
    # 188 early (warning 60 min), 190 and 195 duplicate, 205 late, 150 false, 300 unassessable
    assert c["early_true"] == 1 and c["duplicate_true"] == 2 and c["late"] == 1, c
    assert c["false"] == 1 and c["unassessable"] == 1 and c["detected_w15"] == 1, c
    c2 = det.classify([198], episodes, [True], y)              # warning 10 min: counts at >=5, not >=15
    assert c2["detected_w5"] == 1 and c2["detected_w15"] == 0
    c3 = det.classify([188], episodes, [False], y)             # non-evaluable episode never early true
    assert c3["early_true"] == 0

    # issued mask and evaluability
    F = np.full((n, 7), 120.0)
    F[:50] = 0                                                # unissued rows
    F[180:200] = np.nan                                       # nothing issued for targets 180-199
    inp = det.participant_inputs(F, y, ["ARIMA", "ETS", "NHITS", "NODE", "XGBoost", "Persistence", "RunningMean"],
                                 F[:, 0], "ETS", slice(20, -10))
    issued = np.zeros(n, bool)
    issued[inp["issue_times"]] = True
    assert not issued[50 - H - 1] and issued[50 - H] and not issued[180 - H]
    # issue times (st-H-6, st) = 189..199 need rows 195..205; rows 195..199 are NaN, rows 200..205 issued
    assert inp["evaluable"] == [True]
    F[180:206] = np.nan
    inp = det.participant_inputs(F, y, ["ARIMA", "ETS", "NHITS", "NODE", "XGBoost", "Persistence", "RunningMean"],
                                 F[:, 0], "ETS", slice(20, -10))
    assert inp["evaluable"] == [False] and inp["flow"]["not_evaluable"] == 1

    # threshold locking picks the largest theta under the limit
    curve = [dict(theta=t, false_per_day=0.1 * (t - 70)) for t in range(70, 91)]
    assert det.lock_threshold(curve) == 76
    print("detector notification, classification, evaluability, locking: OK")


def test_detector_bootstrap_same_resamples():
    from analysis.post_review import detector as det
    rng = np.random.default_rng(9)

    def rows():
        return [dict(early_true=int(rng.integers(0, 5)), duplicate_true=0, late=0, unassessable=0,
                     false=int(rng.integers(0, 10)), n_evaluable=5, detected_w5=int(rng.integers(0, 5)),
                     detected_w15=int(rng.integers(0, 4)), n_notifications=10, days=10.0) for _ in range(20)]
    hb = rows()
    res = det.bootstrap_diffs({"HBML": hb, "DevRef": [dict(r) for r in hb]}, n_boot=200)
    assert all(np.allclose(v, 0) for v in res["DevRef"].values())   # identical detector -> zero diffs
    print("detector bootstrap uses the same resamples for all detectors: OK")


if __name__ == "__main__":
    _main()
