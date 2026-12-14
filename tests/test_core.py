#!/usr/bin/env python3
"""tests/test_core.py -- focused unit tests for the shared analysis code (losses, aggregators,
evaluation helpers, formatting, paths, seeds). Synthetic data only; NumPy/SciPy/pandas needed.

Run:   python3 tests/test_core.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ExpMethods import aggregators as agg  # noqa: E402
from ExpMethods import evaluation as ev  # noqa: E402
from ExpMethods import paths  # noqa: E402
from ExpMethods.common import fmt_p_floor, fmt_p_sci, tex_p  # noqa: E402
from ExpMethods.globals import Seeds  # noqa: E402


def _data(T=400, K=4, seed=1):
    rng = np.random.default_rng(seed)
    y = 140 + 30 * np.sin(np.arange(T) / 20) + rng.normal(0, 2, T)
    F = np.column_stack([y + rng.normal(0, 5 + 3 * k, T) for k in range(K)])
    return F, y


def test_point_loss_values():
    p, t = np.array([100.0]), np.array([90.0])
    assert agg.compute_point_loss(p, t, "squared")[0] == 100.0
    assert agg.compute_point_loss(p, t, "mae")[0] == 10.0
    assert agg.compute_point_loss(p, t, "huber15")[0] == 50.0           # quadratic zone
    assert agg.compute_point_loss(np.array([130.0]), t, "huber15")[0] == 15 * (40 - 7.5)
    assert abs(agg.compute_point_loss(p, t, "pinball20")[0] - 0.8 * 10) < 1e-12  # over-forecast
    # hypo penalty: target < 80 and over-forecast is 4x
    assert agg.compute_point_loss(np.array([80.0]), np.array([70.0]), "asym_hypo")[0] == 400.0
    try:
        agg.compute_point_loss(p, t, "nope")
        raise AssertionError("unknown loss accepted")
    except ValueError:
        pass


def test_loss_derivative_matches_finite_difference():
    t = np.array([120.0, 70.0, 150.0])
    p = np.array([131.0, 95.0, 100.0])
    for name in ("squared", "huber15", "huber25", "pinball20", "asym_hypo"):
        h = 1e-6
        num = (agg.compute_point_loss(p + h, t, name) - agg.compute_point_loss(p - h, t, name)) / (2 * h)
        assert np.allclose(num, agg._point_loss_deriv(p, t, name), atol=1e-4), name


def test_scorable_and_online_losses():
    F, y = _data()
    F[:50] = 0.0                     # unissued rows
    y[60] = np.nan                   # missing reading
    ok = agg.scorable(F, y)
    assert not ok[:50].any() and not ok[60] and ok[61]
    L = agg.online_losses(F, y, start=10, horizon=6)
    assert (L[~ok] == 0).all() and (L[:16] == 0).all() and (L[ok][16:] >= 0).all()


def test_alpha_value():
    assert agg.alpha_value(None, 3) == 0.0
    assert agg.alpha_value("fd", 3) == 1 / 16
    assert agg.alpha_value("d", 3) == 1 / 4
    assert agg.alpha_value("0.25", 3) == 0.25
    assert agg.alpha_value(lambda n: 2.0 * n, 3) == 6.0


def test_hedge_weights_are_distributions_and_deterministic():
    F, y = _data()
    start, h = 20, 6
    L = agg.online_losses(F, y, start, h)
    for name in agg.SPECS:
        f1, l1, W = agg.run_named(name, F, L, y, start=start, horizon=h, return_weights=True)
        f2, l2 = agg.run_named(name, F, L, y, start=start, horizon=h)
        assert np.array_equal(f1, f2) and np.array_equal(l1, l2), f"{name} not deterministic"
        assert np.allclose(W.sum(axis=1), 1.0) and (W >= -1e-12).all(), name
        lo, hi = F.min(axis=1), F.max(axis=1)
        done = f1 != 0
        assert (f1[done] >= lo[done] - 1e-9).all() and (f1[done] <= hi[done] + 1e-9).all(), \
            f"{name}: forecast outside the expert range"


def test_hedge_concentrates_on_best_expert():
    rng = np.random.default_rng(3)
    T = 600
    y = 140 + 20 * np.sin(np.arange(T) / 15)
    F = np.column_stack([y + rng.normal(0, s, T) for s in (1.0, 15.0, 30.0)])
    L = agg.online_losses(F, y, 10, 6)
    _, _, W = agg.run_named("HBML-SFH-Sqrt", F, L, y, start=10, horizon=6, return_weights=True)
    assert W[-1].argmax() == 0 and W[-1, 0] > 0.5


def test_run_hedge_validates_arguments():
    F, y = _data()
    L = agg.online_losses(F, y, 10, 6)
    for bad in (dict(update="x"), dict(scale="x")):
        try:
            agg.run_hedge(F, L, y, start=10, horizon=6, **bad)
            raise AssertionError("bad option accepted")
        except ValueError:
            pass


def test_rmse_and_scored_mask():
    F, y = _data(T=1200)
    F[:300] = 0.0
    mask = ev.scored_mask(F, y)
    assert mask.dtype == bool and not mask[:300].any()
    e = np.full(len(y), 4.0)
    assert ev.rmse(e, mask) == 2.0
    assert np.isnan(ev.rmse(np.full(5, np.nan)))


def test_wilcoxon_and_paired_summary():
    assert np.isnan(ev.wilcoxon_p([1, 2, 3]))             # fewer than 6 non-zero differences
    d = np.arange(1, 21, dtype=float)
    assert ev.wilcoxon_p(d) < 1e-3
    rng = np.random.default_rng(0)
    assert ev.wilcoxon_p(rng.normal(0, 1, 200)) > 0.001
    a, b = np.array([10.0, 12.0, 14.0, 16.0, 18.0, 20.0]), np.array([9.0, 11.0, 13.0, 15.0, 17.0, 19.0])
    s = ev.paired_summary(a, b)
    assert s["delta_mean"] == 1.0 and s["pct_improved"] == 100.0 and s["rel_pct"] > 0


def test_tex_p_format():
    assert tex_p(0.0456) == "0.046"
    assert tex_p(float("nan")) == "---" and tex_p(None, nan_str="n/a") == "n/a"
    assert tex_p(2.5e-5).startswith("$2.5\\times10^{-5}")
    assert tex_p(2.5e-5, ensuremath=True) == "\\ensuremath{2.5\\times10^{-5}}"   # safe inside math mode
    assert tex_p(0.00118) == "0.001"


def test_other_p_formats():
    assert fmt_p_floor(0.0456) == "0.046" and fmt_p_floor(5e-5) == "$<10^{-4}$" and fmt_p_floor(None) == "---"
    assert fmt_p_sci(0.0456) == "0.046" and fmt_p_sci(float("nan")) == "---"
    assert fmt_p_sci(2.5e-5) == "\\ensuremath{2.5\\times 10^{-5}}"


def test_paths_and_seeds():
    assert os.path.isdir(paths.ROOT) and paths.TABLES_DIR.startswith(paths.OVERLEAF_DIR)
    assert paths.OUTPUTS_DIR.startswith(paths.ROOT)
    assert Seeds.BOOTSTRAP == 42 and Seeds.ENGINE == 0 and Seeds.SECONDARY_SEEDS == (0, 1, 2)




def test_calibration_intervals_equivariant_and_calibrated():
    """A2 intervals: location equivariance (used for the shifted populations) and near-nominal t coverage."""
    import numpy as np
    from analysis.post_review import calibration as cal

    rng = np.random.default_rng(0)
    d = rng.normal(0.3, 1.0, 30)
    strata = [np.arange(30)]
    a = cal.intervals(d, strata, 400, np.random.default_rng(1))
    b = cal.intervals(d + 2.5, strata, 400, np.random.default_rng(1))
    for k in cal.INTERVALS90 + cal.INTERVALS95:
        assert np.allclose(np.array(b[k]) - np.array(a[k]), 2.5)
    assert cal.intervals(np.ones(10), [np.arange(10)], 100, rng) is None
    # stratified with one stratum equals unstratified; with two strata the estimate is the weighted mean
    two = [np.arange(12), np.arange(12, 30)]
    c = cal.intervals(d, two, 400, np.random.default_rng(1))
    assert np.isclose(c["est"], d.mean())
    cover = sum(lo <= 0 <= hi for lo, hi in
                (cal.intervals(rng.normal(0, 1, 25), [np.arange(25)], 50, rng, want_bca=False)["t90"] for _ in range(2000)))
    assert 0.87 < cover / 2000 < 0.93


def test_calibration_reselection_and_near_tie():
    import numpy as np
    from analysis.post_review import calibration as cal

    rng = np.random.default_rng(0)
    hb = rng.normal(20, 2, 20)
    E = hb[:, None] + np.array([0.5, 1.0, 3, 3, 3, 3, 3]) + rng.normal(0, 0.1, (20, 7))
    pop = cal.Population(E, hb, np.zeros(20, int))
    assert pop.best[0] == 0
    nt = pop.near_tie()
    m = nt.E.mean(axis=0)
    assert np.isclose(m[0], m[1]) and np.isclose(nt.mu, pop.mu)
    idx = np.arange(20)
    assert np.allclose(cal.sample_d(pop, idx, True), cal.sample_d(pop, idx, False))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
