#!/usr/bin/env python3
"""
analysis/analyze_regimes.py
==================
Assess HBML forecasting effectiveness broken down by dynamic-state regime.

Requires
--------
1. Per-patient regime files produced by analysis/compute_regimes.py
   (e.g. Outputs/regimes/<dataset>/<patient_id>_regimes.csv)
   Columns: Timestamp, glucose, slope, rolling_var, regime

2. Per-patient full-forecast files produced by analysis/process_results.py
   (e.g. <dataset_dir>/h-<horizon>/context-<context>/forecasts/<id>_fullforecasts_advanced.csv)
   Columns: one per model (ARIMA, ETS, NHITS, NODE, XGBoost, HBML-SFHDF, …)
   Row order aligns chronologically with the trimmed glucose series.

3. Per-patient raw glucose CSV files
   (e.g. weinstock/001.csv)
   Columns include Timestamp, Libre.GL or Dexcom.GL

Outputs (saved to --out_dir)
-------------------------------
  regime_rmse_<dataset>_h<h>_c<c>.csv      — per-patient + aggregate RMSE by regime
  regime_ceg_<dataset>_h<h>_c<c>.csv       — per-patient + aggregate CEG zones by regime
  regime_best_expert_<dataset>_h<h>_c<c>.csv — best-expert frequency by regime

Usage
-----
    python -m analysis.analyze_regimes \\
        --dataset weinstock \\
        --data_dir ./weinstock \\
        --regimes_dir ./Outputs/regimes/weinstock \\
        --forecast_root ./weinstock \\
        --horizon 0.5 \\
        --context 6 \\
        --out_dir ./Outputs/regime_analysis
"""

import os
import sys
import argparse
import warnings
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ExpMethods.common as cm  # noqa: E402
import ExpMethods.evaluation as ev  # noqa: E402
from ExpMethods.globals import GlobalValues
from ExpMethods.timegrid import Grid

warnings.filterwarnings("ignore", category=FutureWarning)

CEG_ZONES = list(cm.CEG_ZONE_NAMES)
REGIME_CODES = ["HYPO_TRANS", "RECOVERY", "HIGHVAR", "RISING", "FALLING", "STABLE_OOR", "STABLE"]
_ZONE_RANK_LUT = np.array([1, 2, 3, 4, 4, 5, 5], dtype=np.int8)  # A=1, B=2, C=3, D1/D2=4, E1/E2=5


def classify_ceg_zone(r: float, p: float) -> str:
    """Classify a single (reference, prediction) pair into a Clarke Error Grid zone."""
    if np.isnan(r) or np.isnan(p):
        return "unknown"
    codes, _ = cm.clarke_zones(np.array([r], dtype=float), np.array([p], dtype=float))
    return CEG_ZONES[int(codes[0])]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_glucose(data_dir: str, patient_id: str) -> pd.Series:
    """Return a chronologically sorted glucose Series indexed by Timestamp."""
    path = os.path.join(data_dir, f"{patient_id}.csv")
    df   = pd.read_csv(path, parse_dates=["Timestamp"]).sort_values("Timestamp")
    col  = next(
        (c for c in ("Dexcom.GL", "Libre.GL", "CGM", "Glucose") if c in df.columns),
        None,
    )
    if col is None:
        raise ValueError(f"No glucose column found in {path}")
    return df.set_index("Timestamp")[col].astype(float)


def _load_regimes(regimes_dir: str, patient_id: str) -> pd.DataFrame:
    """Load the per-timestep regime file for a patient."""
    path = os.path.join(regimes_dir, f"{patient_id}_regimes.csv")
    df   = pd.read_csv(path, parse_dates=["Timestamp"]).set_index("Timestamp")
    return df[["regime"]]


def _load_forecasts(forecast_root: str, patient_id: str,
                    horizon: str, context: str) -> pd.DataFrame:
    """
    Load full-forecasts CSV.  Tries several naming conventions used
    by analysis/process_results.py in order of preference.
    """
    h_raw = str(horizon).strip()
    horizon_str = "half" if h_raw in ("0.5", "0p5", "half") else h_raw.replace(".", "p")
    horizon_full = f"h-{horizon_str}hr"
    context_full = f"context-{context}hr"

    candidates = [
        # advanced (AdaHedge) variant – preferred
        os.path.join(forecast_root, horizon_full, context_full,
                     "forecasts", f"{patient_id}_fullforecasts_advanced.csv"),
        # adaptive eta variant
        os.path.join(forecast_root, horizon_full, context_full,
                     "forecasts", f"{patient_id}_fullforecasts_adaptive_eta.csv"),
        # fixed-eta variant (fallback)
        os.path.join(forecast_root, horizon_full, context_full,
                     "forecasts", f"{patient_id}_fullforecasts_eta10.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return pd.read_csv(path)
    raise FileNotFoundError(
        f"No forecast file found for patient {patient_id} "
        f"(horizon={horizon}, context={context}) in {forecast_root}"
    )


def _hbml_col(df: pd.DataFrame) -> str:
    """Return the name of the primary HBML column (GlobalValues.primary_hbml) and rename it to HBML."""
    primary = GlobalValues.primary_hbml
    if primary in df.columns:
        df.rename(columns={primary: "HBML"}, inplace=True)
        return "HBML"
    elif "HBML" in df.columns:
        return "HBML"
    elif "HBML-SFHDF" in df.columns:
        df.rename(columns={"HBML-SFHDF": "HBML"}, inplace=True)
        return "HBML"
    raise ValueError(f"No primary HBML column ({primary}) found. Columns: {list(df.columns)}")


def _expert_cols(df: pd.DataFrame, hbml_col: str) -> list:
    """Return the list of non-HBML model columns."""
    skip = set(GlobalValues.hbml_variants) | {
        "HBML", "FTL", "FS (Start)", "FS (Uniform)", "FS (Decay)", "LSTM", "Autoformer"
    }
    return [c for c in df.columns if c not in skip and not c.startswith("HBML")]


# ---------------------------------------------------------------------------
# Per-patient analysis
# ---------------------------------------------------------------------------

def analyze_patient(
    patient_id: str,
    glucose: pd.Series,
    regimes: pd.DataFrame,
    forecasts: pd.DataFrame,
) -> dict:
    """
    Align glucose, regimes, and forecasts; compute per-regime metrics.

    Returns a dict with keys:
      rmse   : DataFrame — regime × model RMSE values
      ceg    : DataFrame — regime × (model × zone) CEG fractions
      best_rmse  : DataFrame — regime × model best-RMSE frequency
      best_ab    : DataFrame — regime × model best-A+B% frequency
    """
    hbml = _hbml_col(forecasts)
    experts = _expert_cols(forecasts, hbml)
    present_models = [m for m in (experts + [hbml]) if m in forecasts.columns]
    if not present_models:
        return {"rmse": pd.DataFrame(), "ceg": pd.DataFrame(),
                "best_rmse": pd.DataFrame(), "best_ab": pd.DataFrame()}

    # ----- Align to forecast length (vectorized NumPy pipeline) -----
    n = len(forecasts)
    ref_arr = np.asarray(glucose.values[-n:], dtype=float)
    raw_reg = regimes["regime"].iloc[-n:].to_numpy(dtype=object)
    reg_arr = np.array([
        raw_reg[t] if (t < len(raw_reg) and isinstance(raw_reg[t], str)) else "STABLE"
        for t in range(n)
    ], dtype=object)
    F = forecasts[present_models].to_numpy(dtype=float)  # (n, M)
    M = len(present_models)

    valid_ref = np.isfinite(ref_arr)
    valid_mat = valid_ref[:, None] & np.isfinite(F)  # (n, M)
    if not valid_mat.any():
        return {"rmse": pd.DataFrame(), "ceg": pd.DataFrame(),
                "best_rmse": pd.DataFrame(), "best_ab": pd.DataFrame()}

    se_mat = np.where(valid_mat, (F - ref_arr[:, None]) ** 2, np.nan)
    zone_mat = np.full((n, M), -1, dtype=np.int8)
    for j in range(M):
        vj = valid_mat[:, j]
        if vj.any():
            zc, _ = cm.clarke_zones(ref_arr[vj], F[vj, j])
            zone_mat[vj, j] = zc

    any_valid_row = valid_mat.any(axis=1)
    unique_regimes = sorted(set(reg_arr[any_valid_row].tolist()))

    # ---- 1 & 2. RMSE and CEG zone percentages per regime (+ OVERALL) ----
    rmse_rows = []
    ceg_rows = []
    for rg in unique_regimes + ["OVERALL"]:
        rmask = any_valid_row if rg == "OVERALL" else (reg_arr == rg)
        for j, m_name in enumerate(present_models):
            vm = rmask & valid_mat[:, j]
            cnt = int(vm.sum())
            if cnt == 0:
                continue
            rmse_rows.append({"regime": rg, "model": m_name, "rmse": float(np.sqrt(se_mat[vm, j].mean()))})
            bc = np.bincount(zone_mat[vm, j], minlength=7)
            row_c = {"regime": rg, "model": m_name}
            for zi, zn in enumerate(CEG_ZONES):
                row_c[zn] = float(bc[zi]) / cnt
            row_c["AB"] = row_c["A"] + row_c["B"]
            ceg_rows.append(row_c)

    rmse_df = pd.DataFrame(rmse_rows)
    ceg_wide = pd.DataFrame(ceg_rows)

    # ---- 3. Best-expert frequencies per regime (fair 1/k tie-breaking) ----
    se_for_min = np.where(valid_mat, se_mat, np.inf)
    min_se = se_for_min.min(axis=1, keepdims=True)
    tied_rmse = valid_mat & np.isclose(se_mat, min_se, atol=1e-5)
    w_rmse = np.where(tied_rmse, 1.0 / np.maximum(tied_rmse.sum(axis=1, keepdims=True), 1), 0.0)

    rank_mat = np.where(valid_mat, _ZONE_RANK_LUT[np.maximum(zone_mat, 0)], 99)
    min_rank = rank_mat.min(axis=1, keepdims=True)
    cand_ab = valid_mat & (rank_mat == min_rank)
    se_cand = np.where(cand_ab, se_mat, np.inf)
    min_se_cand = se_cand.min(axis=1, keepdims=True)
    tied_ab = cand_ab & np.isclose(se_mat, min_se_cand, atol=1e-5)
    w_ab = np.where(tied_ab, 1.0 / np.maximum(tied_ab.sum(axis=1, keepdims=True), 1), 0.0)

    def _freq_df(w_mat):
        rows_f = []
        for rg in unique_regimes:
            rmask = (reg_arr == rg) & any_valid_row
            if not rmask.any():
                continue
            sums = w_mat[rmask].sum(axis=0)
            tot = float(sums.sum())
            if tot <= 0.0:
                continue
            for j, m_name in enumerate(present_models):
                rows_f.append({"regime": rg, "model": m_name, "count": float(sums[j]),
                               "total": tot, "freq": float(sums[j]) / tot})
        return pd.DataFrame(rows_f)

    return dict(
        rmse=rmse_df,
        ceg=ceg_wide,
        best_rmse=_freq_df(w_rmse),
        best_ab=_freq_df(w_ab),
    )


# ---------------------------------------------------------------------------
# Dataset-level aggregation
# ---------------------------------------------------------------------------

def aggregate(per_patient: list, key: str) -> pd.DataFrame:
    """
    Concatenate per-patient DataFrames and compute mean ± std across patients
    for each (regime, model) group.
    """
    frames = [d[key] for d in per_patient if d and not d[key].empty]
    if not frames:
        return pd.DataFrame()

    cat = pd.concat(frames, keys=range(len(frames)), names=["patient_idx"])
    cat = cat.reset_index(level="patient_idx")

    # numeric columns to aggregate
    num_cols = [c for c in cat.columns
                if c not in ("patient_idx", "regime", "model", "best_rmse_model",
                             "best_ab_model", "zone", "count", "total")]

    group_cols = [c for c in ("regime", "model") if c in cat.columns]
    agg = cat.groupby(group_cols)[num_cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join(c).strip("_") for c in agg.columns]
    return agg


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Regime-stratified analysis of HBML forecasting performance."
    )
    p.add_argument("--dataset",       required=True,
                   help="Dataset label, e.g. 'weinstock' or 'cgmacros'.")
    p.add_argument("--data_dir",      required=True,
                   help="Directory containing raw patient glucose CSVs.")
    p.add_argument("--regimes_dir",   required=True,
                   help="Directory of per-patient regime CSVs from analysis/compute_regimes.py.")
    p.add_argument("--forecast_root", required=True,
                   help="Root directory for forecast outputs (contains h-* subdirs).")
    p.add_argument("--horizon",       default="0.5",
                   help="Forecast horizon string, e.g. '0.5', '2', '5'.")
    p.add_argument("--context",       default="6",
                   help="Context window, e.g. '6', '12', '24', 'full'.")
    p.add_argument("--out_dir",       default="./Outputs/regime_analysis",
                   help="Output directory for results CSVs.")
    p.add_argument("--patient_ids",   nargs="*", default=None,
                   help="Subset of patient IDs to analyze (default: all).")
    return p


def main():
    args = build_parser().parse_args()
    out  = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tag = f"{args.dataset}_h{args.horizon}_c{args.context}"

    # Discover patients from regime files, intersected with retained RMSE participants when available
    regime_files = sorted(glob(os.path.join(args.regimes_dir, "*_regimes.csv")))
    patient_ids  = [Path(f).stem.replace("_regimes", "") for f in regime_files]
    from ExpMethods import paths  # noqa: E402
    ret_path = os.path.join(paths.TABLES_DIR, "rmse_participant.csv")
    if os.path.exists(ret_path):
        _rdf = pd.read_csv(ret_path, dtype={"id": str, "context": str, "horizon": str})
        _hz = "0.5" if str(args.horizon).strip() in ("half", "0.5", "0p5") else str(args.horizon).strip().replace(".0", "")
        _keep = set(_rdf[(_rdf["dataset"] == args.dataset) & (_rdf["horizon"] == _hz) & (_rdf["context"] == str(args.context))]["id"].str.zfill(3))
        if _keep:
            patient_ids = [p for p in patient_ids if str(p).zfill(3) in _keep]
    if args.patient_ids:
        patient_ids = [p for p in patient_ids if p in args.patient_ids]

    print(f"\nAnalyzing {len(patient_ids)} patients "
          f"[dataset={args.dataset}, h={args.horizon}, ctx={args.context}]")

    per_patient_results = []
    per_patient_rmse    = []
    per_patient_ceg     = []
    per_patient_best_r  = []
    per_patient_best_ab = []

    for pid in patient_ids:
        print(f"  Processing {pid}...", end=" ", flush=True)
        try:
            regimes   = _load_regimes(args.regimes_dir, pid)
            forecasts = _load_forecasts(args.forecast_root, pid,
                                        args.horizon, args.context)
            grid = Grid.from_csv(os.path.join(args.data_dir, f"{pid}.csv"),
                                 max_gap_min=GlobalValues.max_gap_min,
                                 step_min=GlobalValues.grid_step_min)
        except FileNotFoundError as e:
            print(f"SKIP ({e})")
            continue
        except Exception as e:
            print(f"ERROR ({e})")
            continue

        # 5-minute grid: forecast rows are grid slots, so put glucose and regime labels on the same
        # rows and keep only scored rows (real reading + issued forecast, inside the eval window)
        n = min(len(grid), len(forecasts))
        forecasts = forecasts.iloc[:n].reset_index(drop=True)
        exp_cols = [c for c in GlobalValues.experts if c in forecasts.columns]
        mask = ev.scored_mask(forecasts[exp_cols].to_numpy(float), grid.raw[:n])
        g_arr = np.where(mask, grid.raw[:n], np.nan)
        glucose = pd.Series(g_arr)
        regimes = pd.DataFrame({"regime": grid.to_grid(regimes["regime"].astype(object))[:n]})

        result = analyze_patient(pid, glucose, regimes, forecasts)
        print(f"OK — regimes: {sorted(result['rmse']['regime'].unique()) if not result['rmse'].empty else 'none'}")

        # Tag with patient id for per-patient CSVs
        for key, df in result.items():
            if not df.empty:
                df.insert(0, "patient_id", pid)

        per_patient_results.append(result)

        # Accumulate per-patient frames
        if not result["rmse"].empty:
            per_patient_rmse.append(result["rmse"])
        if not result["ceg"].empty:
            per_patient_ceg.append(result["ceg"])
        if not result["best_rmse"].empty:
            per_patient_best_r.append(result["best_rmse"])
        if not result["best_ab"].empty:
            per_patient_best_ab.append(result["best_ab"])

    # ---- Save per-patient detail ----
    def _save_detail(frames, name):
        if frames:
            df = pd.concat(frames, ignore_index=True)
            path = out / f"detail_{name}_{tag}.csv"
            df.to_csv(path, index=False)
            print(f"  Saved per-patient {name} → {path}")
            return df
        return pd.DataFrame()

    detail_rmse    = _save_detail(per_patient_rmse,    "rmse")
    detail_ceg     = _save_detail(per_patient_ceg,     "ceg")
    detail_best_r  = _save_detail(per_patient_best_r,  "best_rmse")
    detail_best_ab = _save_detail(per_patient_best_ab, "best_ab")

    # ---- Aggregate across patients ----
    def _agg_and_save(detail_df, value_cols, group_cols, name):
        if detail_df.empty:
            return
        agg = (
            detail_df.groupby(group_cols)[value_cols]
            .agg(["mean", "median", "std"])
            .reset_index()
        )
        agg.columns = ["_".join(c).strip("_") if isinstance(c, tuple) else c
                       for c in agg.columns]
        path = out / f"aggregate_{name}_{tag}.csv"
        agg.to_csv(path, index=False)
        print(f"  Saved aggregate {name} → {path}")

    print("\nAggregating across patients...")

    if not detail_rmse.empty:
        _agg_and_save(detail_rmse, ["rmse"], ["regime", "model"], "rmse")

    if not detail_ceg.empty:
        ceg_val_cols = [c for c in detail_ceg.columns
                        if c in CEG_ZONES + ["AB"]]
        _agg_and_save(detail_ceg, ceg_val_cols, ["regime", "model"], "ceg")

    if not detail_best_r.empty:
        _agg_and_save(detail_best_r, ["freq"], ["regime", "model"], "best_rmse_freq")

    if not detail_best_ab.empty:
        _agg_and_save(detail_best_ab, ["freq"], ["regime", "model"], "best_ab_freq")

    print(f"\nDone. All outputs in {out}/")


if __name__ == "__main__":
    main()
