#!/usr/bin/env python3
"""Synthetic-data checks for the amendment of 14 December 2026 (A3-A6).

Simulated numbers only (no study data): runs the full pipeline of each amendment module on a synthetic
source, plus unit checks of the pure helpers. Run from the repository root:

    python3 tests/test_amendment_synthetic.py
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.post_review import amend_common as ac  # noqa: E402
from analysis.post_review import compact_pool as a6  # noqa: E402
from analysis.post_review import detector_variants as a5  # noqa: E402
from analysis.post_review import devmix_robust as a3  # noqa: E402
from analysis.post_review import windows_anchored as a4  # noqa: E402

SIZES = {"weinstock": 6, "cgmacros": 4, "hall": 4, "dubosson": 3, "azt1d": 4, "ohiot1dm": 3, "brist1d": 3,
         "brist1d_15min": 2}
H_SLOTS = {"0.5": 6, "2": 24, "5": 60}


class SyntheticSource:
    """Glucose-like series with gaps and lows; experts = truth + bias + noise."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self._parts, self._tables = {}, {}

    def _make(self, ds, h_disp, ctx):
        rng = np.random.default_rng(abs(hash((ds, h_disp, ctx))) % 2 ** 32)
        out = []
        for i in range(SIZES[ds]):
            T = int(rng.integers(2000, 5200)) if ds != "dubosson" else int(rng.integers(1500, 2500))
            t = np.arange(T)
            y = 120 + 45 * np.sin(t / 40.0 + i) + rng.normal(0, 8, T)
            y[rng.integers(500, T - 50, 6)[:, None] + np.arange(8)] = 58.0       # hypoglycaemic dips
            gap = int(rng.integers(600, T - 200))
            y[gap:gap + 30] = np.nan
            y[rng.random(T) < 0.02] = np.nan
            F = y[:, None] + rng.normal(np.linspace(-2, 4, 7), np.linspace(4, 12, 7), (T, 7))
            F[:, 5] = np.r_[np.full(H_SLOTS[h_disp], 120.0), np.nan_to_num(y, nan=120.0)[:-H_SLOTS[h_disp]]]
            F = np.where(np.isfinite(F), F, 120.0)
            mask = np.isfinite(y) & (t >= 348) & (t < T - 10)
            out.append(dict(pid=f"{i + 1:03d}", F=F, y=y, cols=list(ac.EXPERTS), mask=mask))
        return out

    def parts(self, ds, h_str, h_disp, ctx):
        k = (ds, h_disp, ctx)
        if k not in self._parts:
            self._parts[k] = self._make(ds, h_disp, ctx)
        return self._parts[k]

    def hbml_table(self, ds, h_disp, ctx):
        k = (ds, h_disp, ctx)
        if k not in self._tables:
            rows = {}
            for p in self.parts(ds, None, h_disp, ctx):
                pred = ac.run_hbml(p["F"], p["y"], H_SLOTS[h_disp])
                r = {"HBML": ac.rmse((pred - p["y"]) ** 2, p["mask"]), "n_scored": int(p["mask"].sum())}
                for j, e in enumerate(ac.EXPERTS):
                    r[e] = ac.rmse((p["F"][:, j] - p["y"]) ** 2, p["mask"])
                rows[p["pid"]] = r
            self._tables[k] = pd.DataFrame.from_dict(rows, orient="index")
        return self._tables[k]


def test_a3_helpers():
    from analysis.analyze_pool_mechanism import simplex_ls
    rng = np.random.default_rng(1)
    F = rng.normal(0, 1, (400, 7)) + np.linspace(0, 1, 7)
    y = rng.normal(0, 0.3, 400)
    mask = np.ones(400, bool)
    A = a3.gram(F, y, mask)
    assert np.allclose(a3.fit_quadratic(A), simplex_ls(F, y), atol=1e-10)
    As = np.array([a3.gram(F[i::5], y[i::5], mask[i::5]) * (1 + i) for i in range(5)])
    W = a3.fit_all(As, np.array([0, 0, 0, 1, 1]))
    for w in W.values():
        assert abs(w.sum() - 1) < 1e-9 and (w >= -1e-12).all()
    assert a3.rmse_objective(As, W["DevMix-RMSE"]) <= a3.rmse_objective(As, W["DevMix"]) + 1e-12


def test_a5_episodes_and_classify():
    n = np.nan
    y = np.array([100] * 8 + [60, 60, 60, 65, 80, 60, 60, 90, 90, 90, 100] + [100] * 3, float)
    assert a5.consensus_episodes(y)[0] == [(8, 14)]
    y2 = np.array([100] * 8 + [60, 60, n, 60, 60, 60, 90, 90, 90], float)
    assert a5.consensus_episodes(y2)[0] == [(11, 13)]
    y3 = np.array([100] * 8 + [60, 60, 60, 90, n, 90, 90, 90], float)
    eps, fl = a5.consensus_episodes(y3)
    assert eps == [(8, 11)] and fl["end_unassessable"] == 1
    assert a5.consensus_episodes(np.array([60, 60, 60, 90, 90, 90], float))[0] == []
    yy = np.full(100, 100.0)
    c = a5.classify([10, 34], [(14, 20), (36, 40)], [True, True], yy, window=6)
    assert c["early_true"] == 2 and c["actionable15"] == 1 and c["short15"] == 1 and c["actionable30"] == 0


def test_a6_pool_rule():
    rows = []
    for ds in ac.DEV:
        for _, h, _ in ac.HORIZONS:
            for e in ac.EXPERTS:
                d = -0.1 if e == "Persistence" else (0.2 if e != "ETS" or ds == "weinstock" else -0.1)
                rows.append(dict(dataset=ds, horizon=h, context="full", variant=f"HBML-minus-{e}", diff_vs_hbml=d))
    assert a6.pool_rule(rows) == ["Persistence"]


def test_pipelines_end_to_end():
    src = SyntheticSource()
    with tempfile.TemporaryDirectory() as out:
        w_rows, c_rows = a3.run(src, out, n_boot_weights=5, n_boot_ci=200)
        assert len(w_rows) == 36 and any(r["cohort"] == "pooled" for r in c_rows)
        dm = {r["horizon"]: {c: r[c] for c in ac.EXPERTS} for r in w_rows
              if r["variant"] == "DevMix" and r["context"] == "full"}
        win, tr = a4.run(src, out, dm, n_boot=200)
        assert {r["clock"] for r in win} == {"origin", "target"} and any("R" in r for r in tr)
        from ExpMethods.globals import GlobalValues as G
        rows = a5.run(src, out, {"HBML": 74.0, "Persistence": 77.0}, G.eval_slice(), n_boot=50)
        assert {r["variant"] for r in rows} == set(a5.VARIANTS)
        c6 = a6.run(src, out, ["Persistence"], n_boot_ci=200)
        assert any(r["cohort"] == "pooled" for r in c6)
        for f in ("a3_devmix_weights", "a4_windows", "a4_truncation", "a5_cohort_metrics",
                  "a5_paired_differences", "a6_comparison"):
            assert os.path.getsize(os.path.join(out, f + ".csv")) > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
