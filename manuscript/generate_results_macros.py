#!/usr/bin/env python3
"""manuscript/generate_results_macros.py -- the ONLY writer of overleaf/sections/generated_macros.tex.

Every number quoted in the manuscript text comes from a macro defined here, and every
macro is read from a table in overleaf/tables/. No other script writes macros.

Run it last, after the tables exist:
    manuscript/generate_figures.py --rmse_only [--median]  ->  rmse_pivot_*.csv, rmse_dev_*.csv, rmse_participant.csv
    analysis/calculate_statistics.py                     ->  statistical_tests_*.csv, statistical_summary.csv
    analysis/calculate_baselines.py                      ->  baselines_comparison.csv
    manuscript/generate_figures.py                         ->  max_ceg.csv, ceg_cgmacros_*.csv, subgroup tables
    manuscript/generate_results_macros.py [--strict]

Macro families (DS = Weinstock | Cgmacros, H = ThirtyMin | TwoHour | FiveHour,
C = SixHr | TwelveHr | TwentyFourHr | Full, M = ARIMA | ETS | NHITS | NODE | XGBoost | HBML,
G = NoDiabetes | Prediabetes | TypeTwo):
    \\RMSEMean{DS}{H}{M}{C}  \\RMSEsd...  \\RMSEMedian...  \\RMSEiqr...
    \\RMSEReduction{DS}{H}{C}            (best expert - HBML) / best expert * 100; negative = HBML worse
    \\RMSEBestExpert{DS}{H}{C}  \\RMSEBestExpertMean{DS}{H}{C}  \\RMSEBestExpertSd{DS}{H}{C}
    \\RMSEHBMLMin{DS}{H}  \\RMSEHBMLMinContext{DS}{H}  \\RMSEHBMLMax{DS}{H}  \\RMSEHBMLMaxContext{DS}{H}
    \\RMSEMeanCgmacros{G}{H}{M}{C}  \\RMSEsdCgmacros{G}...  \\RMSEBestExpertCgmacros{G}{H}{C} ...
    \\CEG{DS}{H}{C}{A|B|AB|C|DOne|DTwo|EOne|ETwo|CD|E}   \\CEG{DS}{H}{zone} (= Full context)
    \\CEGABMin{DS}{H}  \\CEGABMax{DS}{H}  \\CEGCgmacros{G}{H}{C}{zone}
    \\WilcoxonP  \\WilcoxonPBH  \\TtestP  \\PctImproved  \\NImproved  \\NWorse  \\NTotal  \\BestExpert
    \\PairedDiffMean  \\PairedDiffMeanLow/High  \\PairedDiffMedian  \\PairedDiffMedianLow/High   (all + {DS}{H}{C})
    \\Stat{All|Weinstock|Cgmacros}{NConfigs|NHBMLLowestMean|NSigBHBetter|NSigBHWorse|NNotSigBH|...}
    \\Baseline{Persistence|Climatology|Uniform}{DS}{H}{C}  \\BaselineReduction...  \\BaselinePctImproved...
    \\BaselineReduction{B}{DS}{H}Min / Max
    \\Vol{SD|CoV|TIR|MAGE|MODD}{DS}{Mean|Sd}
    \\Timing{Forecast|Train}{Model}{Mean|Sd}  \\TimingHedgeUpdate...  \\TimingStepTotal...  \\TimingStepPctOfInterval
    \\N{DS}  \\NCgmacros{G}  \\NConfigs

A macro that the manuscript uses but that could not be computed is defined as
\\MacroMissing (a bold red "??") so the gap is visible instead of silently stale.
"""
import argparse
import csv
import glob
import datetime
import math
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
from ExpMethods import paths  # noqa: E402
from ExpMethods.common import referenced_macros  # noqa: E402
from ExpMethods.common import tex_p as common_tex_p  # noqa: E402
TABLES_DIR = paths.TABLES_DIR
SECTIONS_DIR = paths.SECTIONS_DIR
OUTPUT_FILE = os.path.join(SECTIONS_DIR, "generated_macros.tex")

CONTEXTS = [("6", "SixHr"), ("12", "TwelveHr"), ("24", "TwentyFourHr"), ("full", "Full")]
CTX_NAME = dict(CONTEXTS)
CTX_TEXT = {"6": "6-hour", "12": "12-hour", "24": "24-hour", "full": "full-history"}
STATUS_NAME = {"non-T2D": "NoDiabetes", "pre-T2D": "Prediabetes", "T2D": "TypeTwo"}
MACRO_PREFIXES = ("RMSE", "MaxAE", "AbsRMSE", "Oracle", "CEG", "Wilcoxon", "Ttest", "PctImproved", "PctWorse", "NImproved", "NWorse", "NTotal",
                  "PairedDiff", "BestExpert", "StatAll", "StatWeinstock", "StatCGMacros", "StatCgmacros",
                  "Baseline", "Vol[A-Z]", "Timing", "NWeinstock", "NCgmacros", "NCGMacros", "NConfigs", "NTotalParticipants",
                  "NParticipantConfigs", "NSecondarySubset", "NMinScored", "NExcluded", "Ablation", "GammaSens", "NExpertsWinning",
                  "TopWinner", "SecondWinner", "Pop[A-Z]", "Cadence", "Grid", "Weight", "PoolSeven", "PoolMech", "Clipped", "Hypo",
                  "Regime", "Seed", "HodgesLehmann", "TOST", "Equiv", "Cmp", "TW", "WeightedRMSE", "PooledRMSE", "Env", "Ext", "Val", "LossVar", "Rep")


def clean_name(name):
    return re.sub(r"[^A-Za-z]", "", str(name))


def strip_latex(val):
    return str(val).replace("*", "").replace("\\textbf{", "").replace("}", "").strip()


def to_float(val):
    try:
        x = float(strip_latex(val))
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def horizon_label(h_raw):
    h = str(h_raw).strip()
    if h in ("0.5", "half", "ThirtyMin"):
        return "ThirtyMin"
    if h in ("2", "2.0", "TwoHour"):
        return "TwoHour"
    if h in ("5", "5.0", "FiveHour"):
        return "FiveHour"
    return clean_name(h)


def dataset_label(raw):
    r = str(raw).strip().lower()
    if "weinstock" in r:
        return "Weinstock"
    if "cgm" in r:
        return "Cgmacros"
    return clean_name(raw).capitalize()


def tex_p(p):
    """p-value for macros and tables (ExpMethods.common.tex_p, math-mode safe); None stays None."""
    return common_tex_p(p, nan_str=None, ensuremath=True)


def read_rows(name):
    path = os.path.join(TABLES_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class Macros:
    def __init__(self):
        self.defs = {}      # name -> value (insertion ordered)
        self.sections = []  # (comment, [names])
        self._cur = None

    def section(self, title):
        self._cur = []
        self.sections.append((title, self._cur))

    def add(self, name, value):
        if value is None or value == "":
            return
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"Illegal macro name: {name}")
        if name not in self.defs:
            self._cur.append(name)
        self.defs[name] = str(value)

    def num(self, name, value, nd=2):
        if value is None or value != value:
            return
        self.add(name, f"{value:.{nd}f}")


def rmse_block(M, rows, stat, disp, name_stat, name_disp, group_fn, prefix="RMSE"):
    """Per-model macros from a pivot table. group_fn(row) -> macro fragment before the horizon."""
    by_cfg = {}
    for row in rows:
        frag = group_fn(row)
        if frag is None:
            continue
        hz = horizon_label(row["horizon"])
        model = clean_name(row["model"])
        for c, cname in CONTEXTS:
            v, d = row.get(f"{stat}.{c}", ""), row.get(f"{disp}.{c}", "")
            if v not in ("", None):
                M.add(f"{prefix}{name_stat}{frag}{hz}{model}{cname}", strip_latex(v))
                fv = to_float(v)
                if fv is not None:
                    by_cfg.setdefault((frag, hz, c), {})[model] = (fv, strip_latex(d))
            if d not in ("", None):
                M.add(f"{prefix}{name_disp}{frag}{hz}{model}{cname}", strip_latex(d))
    return by_cfg


def best_expert_block(M, by_cfg, count_scope=None):
    lowest = total = 0
    for (frag, hz, c), models in by_cfg.items():
        if "HBML" not in models:
            continue
        experts = {m: v for m, v in models.items() if m != "HBML"}
        if not experts:
            continue
        best = min(experts, key=lambda m: experts[m][0])
        bv, bsd = experts[best]
        hv = models["HBML"][0]
        cname = CTX_NAME[c]
        M.add(f"RMSEBestExpert{frag}{hz}{cname}", best)
        M.num(f"RMSEBestExpertMean{frag}{hz}{cname}", bv)
        M.add(f"RMSEBestExpertSd{frag}{hz}{cname}", bsd)
        rel_val = (bv - hv) / bv * 100.0
        M.num(f"RMSEReduction{frag}{hz}{cname}", rel_val, 1)
        M.num(f"AbsRMSEReduction{frag}{hz}{cname}", abs(rel_val), 1)
        M.num(f"RMSEDiff{frag}{hz}{cname}", bv - hv)
        M.num(f"AbsRMSEDiff{frag}{hz}{cname}", abs(bv - hv))
        if hv < bv - 0.005:
            M.add(f"CmpVerbBest{frag}{hz}{cname}", "outperformed")
            M.add(f"CmpAdjBest{frag}{hz}{cname}", "lower")
        elif abs(hv - bv) <= 0.005:
            M.add(f"CmpVerbBest{frag}{hz}{cname}", "matched")
            M.add(f"CmpAdjBest{frag}{hz}{cname}", "equal")
        else:
            M.add(f"CmpVerbBest{frag}{hz}{cname}", "trailed")
            M.add(f"CmpAdjBest{frag}{hz}{cname}", "higher")
        total += 1
        lowest += int(hv < bv)
    for frag, hz in sorted({(k[0], k[1]) for k in by_cfg}):
        vals = [(by_cfg[(frag, hz, c)]["HBML"][0], c) for c, _ in CONTEXTS
                if (frag, hz, c) in by_cfg and "HBML" in by_cfg[(frag, hz, c)]]
        if vals:
            lo, hi = min(vals), max(vals)
            M.num(f"RMSEHBMLMin{frag}{hz}", lo[0])
            M.add(f"RMSEHBMLMinContext{frag}{hz}", CTX_TEXT[lo[1]])
            M.num(f"RMSEHBMLMax{frag}{hz}", hi[0])
            M.add(f"RMSEHBMLMaxContext{frag}{hz}", CTX_TEXT[hi[1]])
    if count_scope:
        M.add(f"RMSE{count_scope}NConfigs", total)
        M.add(f"RMSE{count_scope}NHBMLLowest", lowest)


def ceg_block(M, rows, frag_fn):
    zone_map = [("A+Bpct", "AB"), ("Apct", "A"), ("Bpct", "B"), ("Cpct", "C"), ("D1pct", "DOne"),
                ("D2pct", "DTwo"), ("E1pct", "EOne"), ("E2pct", "ETwo")]
    ab = {}
    for row in rows:
        frag = frag_fn(row)
        if frag is None or not row.get("horizon"):
            continue
        hz = horizon_label(row["horizon"])
        c = str(row.get("context", "full")).strip()
        cname = CTX_NAME.get(c, "Full")
        z = {}
        for col, suf in zone_map:
            v = to_float(row.get(col, ""))
            if v is not None:
                z[suf] = v
                M.num(f"CEG{frag}{hz}{cname}{suf}", v)
        if {"C", "DOne", "DTwo"} <= set(z):
            z["CD"] = z["C"] + z["DOne"] + z["DTwo"]
            M.num(f"CEG{frag}{hz}{cname}CD", z["CD"])
            M.num(f"CEG{frag}{hz}{cname}D", z["DOne"] + z["DTwo"])
        if {"EOne", "ETwo"} <= set(z):
            z["E"] = z["EOne"] + z["ETwo"]
            M.num(f"CEG{frag}{hz}{cname}E", z["E"])
        if "AB" in z:
            M.num(f"CEG{frag}{hz}{cname}NotAB", 100.0 - z["AB"])
            ab.setdefault((frag, hz), []).append(z["AB"])
        if cname == "Full":
            for suf in z:
                M.add(f"CEG{frag}{hz}{suf}", f"\\CEG{frag}{hz}Full{suf}")
    for (frag, hz), vals in ab.items():
        M.num(f"CEGABMin{frag}{hz}", min(vals))
        M.num(f"CEGABMax{frag}{hz}", max(vals))


def generate_macros(strict=False, quiet=False):
    M = Macros()
    warnings_ = []
    sources = []

    def need(name):
        rows = read_rows(name)
        if rows is None:
            warnings_.append(f"missing table: {name}")
        else:
            sources.append(name)
        return rows

    # 1. RMSE (mean / SD and median / IQR)
    M.section("RMSE by model: mean (SD) across participants")
    rows = need("rmse_pivot_mean.csv")
    if rows:
        by_cfg = rmse_block(M, rows, "mean", "sd", "Mean", "sd", lambda r: dataset_label(r["dataset"]))
        M.section("RMSE: best expert, relative difference, range across context windows")
        best_expert_block(M, by_cfg, count_scope="All")
    M.section("RMSE by model: median (IQR) across participants")
    rows = need("rmse_pivot_median.csv")
    if rows:
        rmse_block(M, rows, "median", "iqr", "Median", "iqr", lambda r: dataset_label(r["dataset"]))

    rows = read_rows("maxae_pivot_mean.csv")
    if rows:
        sources.append("maxae_pivot_mean.csv")
        rmse_block(M, rows, "mean", "sd", "Mean", "sd", lambda r: dataset_label(r["dataset"]), prefix="MaxAE")

    # 2. CGMacros subgroups
    M.section("CGMacros glycemic-status subgroups: RMSE")
    sub_cfg = {}
    for status, sname in STATUS_NAME.items():
        rows = need(f"rmse_mean_cgmacros_{status}.csv")
        if rows:
            sub_cfg.update(rmse_block(M, rows, "mean", "sd", "Mean", "sd", lambda r, s=sname: "Cgmacros" + s))
    if sub_cfg:
        best_expert_block(M, sub_cfg, count_scope="Subgroup")

    # 3. Clarke error grid
    M.section("Clarke error grid (HBML)")
    rows = need("max_ceg.csv")
    if rows:
        ceg_block(M, rows, lambda r: dataset_label(r["dataset"]) if r.get("dataset") else None)
    M.section("Clarke error grid: CGMacros subgroups")
    for status, sname in STATUS_NAME.items():
        rows = need(f"ceg_cgmacros_{status}.csv")
        if rows:
            ceg_block(M, rows, lambda r, s=sname: "Cgmacros" + s)

    # 4. Paired statistics
    M.section("Paired participant-level tests: HBML vs best expert")
    rows = need("statistical_tests_best_expert.csv")
    n_by_ds = {}
    n_by_ds_h = {}
    if rows:
        ns_cfg_labels = []
        st_best_rows_for_bca = list(rows)
        better_cfg_labels = []
        better30_labels = []
        for r in rows:
            ds_l = dataset_label(r["dataset"])
            hz_l = horizon_label(r["horizon"])
            ctx_raw = str(r["context"]).strip().lower()
            cname = CTX_NAME.get(ctx_raw, "Full")
            key = f"{ds_l}{hz_l}{cname}"
            f = lambda k: to_float(r.get(k, ""))
            M.add(f"WilcoxonP{key}", tex_p(f("wilcoxon_p")))
            M.add(f"WilcoxonPBH{key}", tex_p(f("wilcoxon_p_bh_best_family")))
            M.add(f"TtestP{key}", tex_p(f("ttest_p")))
            M.num(f"PctImproved{key}", f("pct_improved"), 1)
            M.num(f"PctWorse{key}", f("pct_worse"), 1)
            M.add(f"NImproved{key}", r.get("n_improved", ""))
            M.add(f"NWorse{key}", r.get("n_worse", ""))
            M.add(f"NTotal{key}", r.get("n_participants", ""))
            M.add(f"BestExpert{key}", r.get("expert", ""))
            for stem, col in [("PairedDiffMean", "paired_diff_mean"), ("PairedDiffMeanLow", "ci95_mean_low"),
                              ("PairedDiffMeanHigh", "ci95_mean_high"), ("PairedDiffMedian", "paired_diff_median"),
                              ("PairedDiffMedianLow", "ci95_med_low"), ("PairedDiffMedianHigh", "ci95_med_high"),
                              ("HodgesLehmann", "hodges_lehmann"), ("HodgesLehmannLow", "hl_ci95_low"),
                              ("HodgesLehmannHigh", "hl_ci95_high"), ("TOSTBootLow", "tost_boot_ci90_low"),
                              ("TOSTBootHigh", "tost_boot_ci90_high")]:
                v = f(col)
                if v is not None:
                    M.add(f"{stem}{key}", f"{v:+.2f}")
            for pstem, pcol in [("TOSTWilcoxonP", "tost_wilcoxon_p"), ("TOSTTtestP", "tost_ttest_p"),
                                ("TOSTBootP", "tost_boot_p"), ("TOSTRelFiveP", "tost_rel5_p")]:
                pv = f(pcol)
                if pv is not None:
                    # bootstrap p-values bottom out at 1/(B+1): report them as a bound
                    boot_floor = pstem in ("TOSTBootP", "TOSTRelFiveP") and pv <= 1.0001e-4
                    M.add(f"{pstem}{key}", r"\ensuremath{<10^{-4}}" if boot_floor else tex_p(pv))
            dm = f("paired_diff_mean")
            if dm is not None:
                M.add(f"CmpSignDir{key}", "positive" if dm > 0 else ("zero" if abs(dm) < 5e-3 else "negative"))
                M.add(f"CmpAdjDiff{key}", "reduction" if dm > 0 else "difference")
            dir_bh = str(r.get("direction_bh", "")).strip()
            ds_disp = "Weinstock 2016" if ds_l == "Weinstock" else "CGMacros"
            hz_disp = "30-minute" if hz_l == "ThirtyMin" else ("2-hour" if hz_l == "TwoHour" else "5-hour")
            ctx_disp = CTX_TEXT.get(ctx_raw, ctx_raw)
            cfg_txt = f"{ds_disp} {hz_disp} ({ctx_disp})"
            if dir_bh == "ns":
                ns_cfg_labels.append(cfg_txt)
            elif dir_bh == "hbml_better":
                better_cfg_labels.append(cfg_txt)
                if hz_l == "ThirtyMin":
                    better30_labels.append(cfg_txt)
            n = to_float(r.get("n_participants", ""))
            if n is not None:
                n_by_ds.setdefault(ds_l, []).append(int(n))
                n_by_ds_h.setdefault((ds_l, hz_l), []).append(int(n))
        M.add("StatAllNSList", "; ".join(ns_cfg_labels) if ns_cfg_labels else "none")
        bca_b = bca_w = 0
        for r in st_best_rows_for_bca:
            lo_, hi_ = to_float(r.get("ci95_mean_low", "")), to_float(r.get("ci95_mean_high", ""))
            if lo_ is not None and lo_ > 0:
                bca_b += 1
            elif hi_ is not None and hi_ < 0:
                bca_w += 1
        M.add("StatAllNBCaBetter", bca_b)
        M.add("StatAllNBCaWorse", bca_w)
        M.add("StatAllNBCaNS", len(st_best_rows_for_bca) - bca_b - bca_w)
        M.add("StatAllBetterList", "; ".join(better_cfg_labels) if better_cfg_labels else "none")
        M.add("StatAllBetterThirtyMinList", "; ".join(better30_labels) if better30_labels else "none")
    for (ds_l, hz_l), ns in n_by_ds_h.items():
        M.add(f"N{ds_l}{hz_l}", max(ns))
    rows = need("statistical_summary.csv")
    if rows:
        key_name = {"n_configs": "NConfigs", "n_hbml_lowest_mean": "NHBMLLowestMean",
                    "n_mean_diff_positive": "NMeanDiffPositive", "n_sig_raw_hbml_better": "NSigRawBetter",
                    "n_sig_raw_hbml_worse": "NSigRawWorse", "n_sig_bh_hbml_better": "NSigBHBetter",
                    "n_sig_bh_hbml_worse": "NSigBHWorse", "n_not_sig_bh": "NNotSigBH",
                    "pct_improved_min": "PctImprovedMin", "pct_improved_max": "PctImprovedMax",
                    "n_participants_min": "NParticipantsMin", "n_participants_max": "NParticipantsMax",
                    "n_shapiro_reject": "NShapiroReject", "n_boot": "NBoot", "fdr_q": "FDRq",
                    "n_equiv_boot": "NEquivBoot", "n_equiv_boot_30min": "NEquivBootThirtyMin",
                    "n_equiv_wilcoxon": "NEquivWilcoxon", "n_equiv_ttest": "NEquivTtest",
                    "n_equiv_rel5": "NEquivRelFive", "n_configs_30min": "NConfigsThirtyMin",
                    "n_equiv_wilcoxon_30min": "NEquivWilcoxonThirtyMin",
                    "n_equiv_ttest_30min": "NEquivTtestThirtyMin",
                    "n_equiv_rel5_30min": "NEquivRelFiveThirtyMin",
                    "equiv_margin_mgdl": "EquivMarginMgdl"}
        scope_name = {"all": "All", "weinstock": "Weinstock", "cgmacros": "Cgmacros"}
        for r in rows:
            if r["key"] == "source":
                if r["value"] != "raw":
                    warnings_.append("statistics were computed from reconstructed (rounded) participant RMSE; "
                                     "run manuscript/generate_figures.py --rmse_only and analysis/calculate_statistics.py again")
                continue
            if r["key"] in key_name and r["scope"] in scope_name:
                v = r["value"]
                if r["key"] == "n_boot":
                    v = f"{int(float(v)):,}".replace(",", "{,}")
                M.add(f"Stat{scope_name[r['scope']]}{key_name[r['key']]}", v)

    # 5. Cohort sizes
    M.section("Cohort sizes")
    for ds, ns in n_by_ds.items():
        M.add(f"N{ds}", max(ns))
        M.add(f"N{ds}Min", min(ns))
    try:
        from ExpMethods.globals import GlobalValues
        ids = None
        for h in ("0p5", "2", "5"):
            dev = read_rows(f"rmse_dev_cgmacros_h{h}_cfull.csv")
            if dev:
                ids = {str(r["id"]).zfill(3) for r in dev}
                break
        if ids:
            for key, sname in [("nondiabetic_ids", "NoDiabetes"), ("prediabetic_ids", "Prediabetes"), ("diabetic_ids", "TypeTwo")]:
                M.add(f"NCgmacros{sname}", len(ids & set(GlobalValues.CGMacros[key])))
    except Exception as e:  # pragma: no cover
        warnings_.append(f"could not derive subgroup sizes: {e}")
    if n_by_ds:
        tot_p = sum(max(v) for v in n_by_ds.values())
        M.add("NTotalParticipants", tot_p)
        M.add("NParticipantConfigs", f"{tot_p * 12:,}".replace(",", "{,}"))
    M.add("NConfigs", "24")
    M.add("NSecondarySubset", "20")
    try:
        from ExpMethods.globals import GlobalValues as _GV_N
        M.add("NMinScored", int(getattr(_GV_N, "min_scored_points", 288)))
        M.num("EquivMarginMgdl", float(getattr(_GV_N, "equiv_margin_mgdl", 1.0)), 1)
    except Exception:
        M.add("NMinScored", "288")
        M.add("EquivMarginMgdl", "1.0")

    ex_sum = read_rows("rmse_exclusions_summary.csv")
    if ex_sum:
        sources.append("rmse_exclusions_summary.csv")
        by_ds_h_ex = {}
        for r in ex_sum:
            ds_k = dataset_label(r["dataset"])
            hz_k = horizon_label(r["horizon"])
            M.add(f"NExcluded{ds_k}{hz_k}", r.get("n_excluded", "0"))
            by_ds_h_ex[(ds_k, hz_k)] = int(float(r.get("n_excluded", 0) or 0))
    else:
        for ds_k in ("Weinstock", "Cgmacros"):
            for hz_k in ("ThirtyMin", "TwoHour", "FiveHour"):
                M.add(f"NExcluded{ds_k}{hz_k}", "0")

    w_sens = read_rows("rmse_weighted_sensitivity.csv")
    if w_sens:
        sources.append("rmse_weighted_sensitivity.csv")
        for r in w_sens:
            frag = dataset_label(r["dataset"])
            hz = horizon_label(r["horizon"])
            mod = clean_name(r["model"])
            cname = CTX_NAME.get(str(r["context"]).strip().lower(), "Full")
            M.num(f"WeightedRMSE{frag}{hz}{mod}{cname}", to_float(r.get("weighted_mean_rmse", "")))
            M.num(f"PooledRMSE{frag}{hz}{mod}{cname}", to_float(r.get("pooled_point_rmse", "")))

    # 6. Baselines
    M.section("Naive baselines (persistence, running mean, uniform ensemble)")
    rows = need("baselines_comparison.csv")
    if rows:
        if "climatology_rmse" not in rows[0]:
            warnings_.append("baselines_comparison.csv is from the old script; re-run analysis/calculate_baselines.py")
        rng = {}
        n_empty = 0
        for r in rows:
            ds, hz = dataset_label(r["dataset"]), horizon_label(r["horizon"])
            cname = CTX_NAME.get(str(r["context"]).strip().lower(), "Full")
            if r.get("status", "ok") != "ok":
                n_empty += 1
                continue
            hb_v = to_float(r.get("hbml_rmse", ""))
            for b, bname in [("persistence", "Persistence"), ("climatology", "Climatology"), ("uniform", "Uniform")]:
                bv = to_float(r.get(f"{b}_rmse", ""))
                M.num(f"Baseline{bname}{ds}{hz}{cname}", bv)
                red = to_float(r.get(f"hbml_reduction_vs_{b}_pct", ""))
                M.num(f"BaselineReduction{bname}{ds}{hz}{cname}", red, 1)
                if red is not None:
                    M.num(f"BaselineAbsReduction{bname}{ds}{hz}{cname}", abs(red), 1)
                if bv is not None and hb_v is not None:
                    M.add(f"BaselineCmpVerb{bname}{ds}{hz}{cname}",
                          "outperformed" if hb_v < bv - 0.005 else ("matched" if abs(hb_v - bv) <= 0.005 else "trailed"))
                M.num(f"BaselinePctImproved{bname}{ds}{hz}{cname}", to_float(r.get(f"pct_improved_vs_{b}", "")), 1)
                M.add(f"BaselineP{bname}{ds}{hz}{cname}", tex_p(to_float(r.get(f"wilcoxon_p_vs_{b}", ""))))
                if red is not None and red == red:
                    rng.setdefault((bname, ds, hz), []).append(red)
        for (bname, ds, hz), v in rng.items():
            M.num(f"BaselineReduction{bname}{ds}{hz}Min", min(v), 1)
            M.num(f"BaselineReduction{bname}{ds}{hz}Max", max(v), 1)
            av = [abs(x) for x in v]
            M.num(f"BaselineAbsReduction{bname}{ds}{hz}Min", min(av), 1)
            M.num(f"BaselineAbsReduction{bname}{ds}{hz}Max", max(av), 1)
        if n_empty:
            warnings_.append(f"{n_empty} baseline configuration(s) are empty (run analysis/calculate_baselines.py where the forecasts are)")

    # 7. Glucose variability
    M.section("Glucose variability of the cohorts")
    rows = need("volatility_summary.csv")
    if rows:
        metric = None
        for r in rows:
            m = re.search(r"\{([A-Za-z]+)\}\s*$", r.get("Metric", "") or "")
            if m:
                metric = m.group(1)
            elif r.get("Metric"):
                metric = clean_name(r["Metric"])
            mm = re.match(r"\s*([\-0-9.]+)\s*\(([\-0-9.]+)\)", r.get("Value", "") or "")
            if metric and mm:
                ds = dataset_label(r.get("Dataset", ""))
                M.add(f"Vol{metric}{ds}Mean", mm.group(1))
                M.add(f"Vol{metric}{ds}Sd", mm.group(2))

    # 8. Timings
    M.section("Wall-clock timings (seconds)")
    rows = need("timings_summary.csv")
    if rows:
        model = None
        cat_name = {"Forecasting": "Forecast", "Training": "Train", "Hedge Update": "HedgeUpdate",
                    "5-Expert Forecasting": "ForecastAll", "5-Expert Training": "TrainAll",
                    "All-Expert Forecasting": "ForecastAll", "All-Expert Training": "TrainAll",
                    "End-to-End Step (w/ Train)": "StepTotal"}
        for r in rows:
            raw = r.get("Model", "") or ""
            m = re.search(r"\{(?:\\textbf\{)?([A-Za-z ()]+?)\}?\}\s*$", raw)
            if m:
                model = clean_name(m.group(1))
            elif raw.strip():
                model = clean_name(raw)
            mm = re.match(r"\s*([0-9.]+)\s*\$\\pm\$\s*([0-9.]+)", r.get("Time (s)", "") or "")
            cat = cat_name.get((r.get("Category") or "").strip())
            if not (mm and cat and model):
                continue
            stem = f"Timing{cat}" if model.startswith("HBML") else f"Timing{cat}{model}"
            M.add(f"{stem}Mean", mm.group(1))
            M.add(f"{stem}Sd", mm.group(2))
            if stem == "TimingStepTotal":
                M.num("TimingStepPctOfInterval", float(mm.group(1)) / 300.0 * 100.0, 1)
            if stem == "TimingHedgeUpdate":
                M.num("TimingHedgeUpdateMicroseconds", float(mm.group(1)) * 1e6, 1)

    # 9. Per-participant hindsight oracle and winner heterogeneity
    M.section("Per-participant hindsight oracle and winner heterogeneity")
    rows = need("rmse_participant.csv")
    if rows:
        from collections import Counter, defaultdict
        import math
        by_cfg_p = defaultdict(lambda: defaultdict(dict))
        for r in rows:
            ds_k = dataset_label(r["dataset"])
            hz_k = horizon_label(r["horizon"])
            c_k = str(r["context"]).strip().lower()
            cname = CTX_NAME.get(c_k, "Full")
            v = to_float(r.get("rmse", ""))
            if v is not None:
                by_cfg_p[(ds_k, hz_k, cname)][str(r["id"]).zfill(3)][clean_name(r["model"])] = v
        from ExpMethods.globals import GlobalValues as _G
        _present = {clean_name(r["model"]) for r in rows}
        exps_list = [e for e in _G.experts if e in _present]   # v1 tables have 5 experts, v2 tables 7
        n_win_all = []
        rel_diff_30m = []
        for (ds_k, hz_k, cname), pmap in sorted(by_cfg_p.items()):
            key = f"{ds_k}{hz_k}{cname}"
            valid_p = [m for m in pmap.values() if "HBML" in m and all(e in m for e in exps_list)]
            if not valid_p:
                continue
            n_p = len(valid_p)
            hb_vals = [m["HBML"] for m in valid_p]
            or_vals = [min(m[e] for e in exps_list) for m in valid_p]
            wo_vals = [max(m[e] for e in exps_list) for m in valid_p]
            hb_m = sum(hb_vals) / n_p
            or_m = sum(or_vals) / n_p
            wo_m = sum(wo_vals) / n_p
            or_sd = math.sqrt(sum((x - or_m) ** 2 for x in or_vals) / max(n_p - 1, 1))
            wo_sd = math.sqrt(sum((x - wo_m) ** 2 for x in wo_vals) / max(n_p - 1, 1))
            M.num(f"RMSEOracleMean{key}", or_m)
            M.num(f"RMSEOracleSd{key}", or_sd)
            M.num(f"RMSEWorstExpertMean{key}", wo_m)
            M.num(f"RMSEWorstExpertSd{key}", wo_sd)
            M.num(f"RMSEOracleDiff{key}", hb_m - or_m)
            M.num(f"AbsRMSEOracleDiff{key}", abs(hb_m - or_m))
            M.add(f"OracleCmpVerb{key}", "outperformed" if hb_m < or_m - 0.005 else ("matched" if abs(hb_m - or_m) <= 0.005 else "trailed"))
            rel_d = (hb_m - or_m) / or_m * 100.0
            M.num(f"RMSEOracleRelDiff{key}", rel_d, 1)
            M.num(f"AbsRMSEOracleRelDiff{key}", abs(rel_d), 1)
            if hz_k == "ThirtyMin":
                rel_diff_30m.append(rel_d)
            winners = Counter(min(exps_list, key=lambda e: m[e]) for m in valid_p)
            n_win_all.append(len(winners))
            M.add(f"NExpertsWinning{key}", len(winners))
            most = winners.most_common()
            if len(most) >= 1:
                M.add(f"TopWinnerExpert{key}", most[0][0])
                M.add(f"TopWinnerCount{key}", most[0][1])
                M.num(f"TopWinnerPct{key}", most[0][1] / n_p * 100.0, 1)
            if len(most) >= 2:
                M.add(f"SecondWinnerExpert{key}", most[1][0])
                M.add(f"SecondWinnerCount{key}", most[1][1])
                M.num(f"SecondWinnerPct{key}", most[1][1] / n_p * 100.0, 1)
        if n_win_all:
            M.add("NExpertsWinningMin", min(n_win_all))
            M.add("NExpertsWinningMax", max(n_win_all))
        if rel_diff_30m:
            M.num("RMSEOracleRelDiffThirtyMinMin", min(rel_diff_30m), 1)
            M.num("RMSEOracleRelDiffThirtyMinMax", max(rel_diff_30m), 1)
            abs_rel_30m = [abs(x) for x in rel_diff_30m]
            M.num("AbsRMSEOracleRelDiffThirtyMinMin", min(abs_rel_30m), 1)
            M.num("AbsRMSEOracleRelDiffThirtyMinMax", max(abs_rel_30m), 1)

    # 10. Aggregator and Fixed-Share ablation + gamma sensitivity
    M.section("Aggregator and Fixed-Share ablation")
    fs_path = os.path.join(BASE_DIR, "fs_comparison", "summary.csv")
    if os.path.exists(fs_path):
        with open(fs_path, newline="") as f:
            fs_rows = list(csv.DictReader(f))
        prim_var = (fs_rows[0].get("primary_variant") or "current").strip() if fs_rows else "current"
        prim_code = "SFHSqrt" if prim_var == "sfh_sqrt" else "SFHDF"
        prim_label_name = "HBML-SFH-Sqrt" if prim_var == "sfh_sqrt" else "HBML-SFHDF"
        var_map = {
            "current": "SFHDF",
            "cum_decaymax": "CumDecayMax",
            "sfh_sqrt": "SFHSqrt",
            "ftl": "FTL",
            "alg1_noshare": "RecNoShare",
            "alg1_fs_fd": "FSFastDecay",
            "alg1_fs_d": "FSDecay",
            "alg1_fs_c0.001": "FSConstLow",
            "alg1_fs_c0.01": "FSConstMid",
            "alg1_fs_c0.05": "FSConstHigh",
            "uniform": "Uniform",
        }
        from collections import defaultdict
        by_ds_v = defaultdict(list)
        wins_ds_v = defaultdict(int)
        n_conds_ds_v = defaultdict(int)
        table_cells = defaultdict(dict)
        for r in fs_rows:
            vcode = var_map.get(r["variant"])
            if not vcode:
                continue
            ds_k = dataset_label(r["dataset"])
            hz_k = horizon_label(r["horizon"])
            cname = CTX_NAME.get(str(r["context"]).strip().lower(), "Full")
            key = f"{vcode}{ds_k}{hz_k}{cname}"
            m_rmse = to_float(r.get("mean_rmse", ""))
            pct_ch = to_float(r.get("pct_change_vs_current", ""))
            delta_c = to_float(r.get("delta_vs_current", ""))
            M.num(f"AblationRMSE{key}", m_rmse)
            if pct_ch is not None:
                M.add(f"AblationRelChange{key}", f"{pct_ch:+.2f}")
                by_ds_v[(ds_k, vcode)].append(pct_ch)
                n_conds_ds_v[(ds_k, vcode)] += 1
            if delta_c is not None and delta_c > 0:
                wins_ds_v[(ds_k, vcode)] += 1
            if cname == "Full" and m_rmse is not None:
                table_cells[(ds_k, vcode)][hz_k] = m_rmse
            if vcode == prim_code:
                M.num(f"AblationRMSEPrimary{ds_k}{hz_k}{cname}", m_rmse)
                if pct_ch is not None:
                    M.add(f"AblationRelChangePrimary{ds_k}{hz_k}{cname}", f"{pct_ch:+.2f}")
        for (ds_k, vcode), vals in sorted(by_ds_v.items()):
            mean_ch = sum(vals) / len(vals)
            M.add(f"AblationMeanRelChange{vcode}{ds_k}", f"{mean_ch:+.2f}")
            M.num(f"AblationAbsMeanRelChange{vcode}{ds_k}", abs(mean_ch), 2)
            M.add(f"AblationDirVerb{vcode}{ds_k}", "reduced" if mean_ch < -1e-9 else "increased")
            M.add(f"AblationNWins{vcode}{ds_k}", wins_ds_v[(ds_k, vcode)])
            M.add(f"AblationNConds{vcode}{ds_k}", n_conds_ds_v[(ds_k, vcode)])
            if vcode == prim_code:
                M.add(f"AblationMeanRelChangePrimary{ds_k}", f"{mean_ch:+.2f}")
                M.num(f"AblationAbsMeanRelChangePrimary{ds_k}", abs(mean_ch), 2)
                M.add(f"AblationNWinsPrimary{ds_k}", wins_ds_v[(ds_k, vcode)])
                M.add(f"AblationNCondsPrimary{ds_k}", n_conds_ds_v[(ds_k, vcode)])

        # Also expose direct SFHSqrt vs SFHDF comparison macros regardless of which row is base
        for ds_k in ("Weinstock", "Cgmacros"):
            ch_sqrt = to_float(M.defs.get(f"AblationMeanRelChangeSFHSqrt{ds_k}", ""))
            ch_sfhdf = to_float(M.defs.get(f"AblationMeanRelChangeSFHDF{ds_k}", ""))
            if prim_code == "SFHSqrt" and ch_sfhdf is not None:
                # SFHDF relative to SFHSqrt is positive when SFHSqrt is lower; express reduction of SFHSqrt vs SFHDF
                M.num(f"AblationSqrtRedVsSFHDF{ds_k}", ch_sfhdf, 2)
                w_sfhdf = int(M.defs.get(f"AblationNWinsSFHDF{ds_k}", 0))
                n_sfhdf = int(M.defs.get(f"AblationNCondsSFHDF{ds_k}", 12))
                M.add(f"AblationSqrtWinsVsSFHDF{ds_k}", n_sfhdf - w_sfhdf)
                M.add(f"AblationSqrtCondsVsSFHDF{ds_k}", n_sfhdf)
            elif ch_sqrt is not None:
                M.num(f"AblationSqrtRedVsSFHDF{ds_k}", -ch_sqrt, 2)
                M.add(f"AblationSqrtWinsVsSFHDF{ds_k}", M.defs.get(f"AblationNWinsSFHSqrt{ds_k}", "0"))
                M.add(f"AblationSqrtCondsVsSFHDF{ds_k}", M.defs.get(f"AblationNCondsSFHSqrt{ds_k}", "12"))

        ablation_order = [
            ("SFHSqrt", "Orabona--P\\'al $\\sqrt{t}$-Scale-Free Hedge (HBML-SFH-Sqrt" + (", primary" if prim_code == "SFHSqrt" else "") + "; $\\eta_t = \\sqrt{\\ln K / \\sum_s M_s^2}$)"),
            ("SFHDF", "HBML-SFHDF (" + ("primary: " if prim_code == "SFHDF" else "variant: ") + "cumulative, EMA scale $1/L_t$, $\\alpha=0$, $\\gamma=0.20$)"),
            ("CumDecayMax", "Cumulative Scale-Free Hedge, decayed-max scale ($\\alpha=0$)"),
            ("FTL", "Follow-the-Leader (FTL, hard $\\arg\\min_k C_{t,k}$)"),
            ("RecNoShare", "Recursive Scale-Free Hedge, decayed-max scale ($\\alpha=0$)"),
            ("FSFastDecay", "HBML-FS (recursive Fixed-Share, $\\alpha_n = (n+1)^{-2}$)"),
            ("FSDecay", "Recursive Fixed-Share ($\\alpha_n = (n+1)^{-1}$)"),
            ("FSConstLow", "Recursive Fixed-Share (constant $\\alpha = 0.001$)"),
            ("FSConstMid", "Recursive Fixed-Share (constant $\\alpha = 0.01$)"),
            ("FSConstHigh", "Recursive Fixed-Share (constant $\\alpha = 0.05$)"),
            ("Uniform", "Equal-weight uniform ensemble ($p_{t,k} = 1/K$)"),
        ]
        if prim_code == "SFHDF":
            ablation_order = [ablation_order[1], ablation_order[2], ablation_order[0]] + ablation_order[3:]
        t_lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} l>{\raggedright\arraybackslash}p{0.42\linewidth}ccccc}",
            r"\toprule",
            r"Dataset & Aggregator variant & \shortstack{0.5 hr\\(Full)} & \shortstack{2 hr\\(Full)} & \shortstack{5 hr\\(Full)} & \shortstack{Mean\\$\Delta\%$} & \shortstack{Wins /\\$N_{\text{cfg}}$} \\",
            r"\midrule",
        ]
        for ds_idx, (ds_k, ds_disp) in enumerate([("Weinstock", "Weinstock 2016"), ("Cgmacros", "CGMacros")]):
            if ds_idx > 0:
                t_lines.append(r"\midrule")
            for vcode, vlabel in ablation_order:
                c30 = table_cells[(ds_k, vcode)].get("ThirtyMin")
                c2h = table_cells[(ds_k, vcode)].get("TwoHour")
                c5h = table_cells[(ds_k, vcode)].get("FiveHour")
                mch = M.defs.get(f"AblationMeanRelChange{vcode}{ds_k}", "---")
                nc = M.defs.get(f"AblationNConds{vcode}{ds_k}", "12")
                wns = "---" if vcode == prim_code else f"{M.defs.get(f'AblationNWins{vcode}{ds_k}', '0')}/{nc}"
                s30 = f"{c30:.2f}" if c30 is not None else "---"
                s2h = f"{c2h:.2f}" if c2h is not None else "---"
                s5h = f"{c5h:.2f}" if c5h is not None else "---"
                t_lines.append(f"{ds_disp} & {vlabel} & {s30} & {s2h} & {s5h} & {mch}\\% & {wns} \\\\")
        t_lines += [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{\textbf{Ablation across online aggregation rules, loss-scale estimators, Follow-the-Leader, and Fixed-Share mixing schedules.} "
            r"All variants aggregate the identical constituent expert forecasts over the identical retained participant cohorts and evaluation windows. "
            r"Columns 3--5 report cohort-mean participant-level RMSE (mg/dL) in the full-history configuration at the 30-minute, 2-hour, and 5-hour horizons. "
            f"``Mean $\\Delta\\%$'' is the mean percentage change in RMSE relative to {prim_label_name} across evaluated horizon $\\times$ context configurations per dataset (negative values indicate lower error than {prim_label_name}; positive values indicate higher error). "
            f"``Wins / $N_{{\\text{{cfg}}}}$'' counts configurations in which the variant achieved lower cohort-mean RMSE than {prim_label_name}.}}",
            r"\label{tab:aggregator_ablation}",
            r"\end{table}",
        ]
        with open(os.path.join(TABLES_DIR, "table_aggregator_ablation.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(t_lines) + "\n")

        # Full 24-configuration table across all 11 ablation rules
        all_cells = {}
        for r in fs_rows:
            vcode = var_map.get(r["variant"])
            if not vcode:
                continue
            ds_k = dataset_label(r["dataset"])
            hz_k = horizon_label(r["horizon"])
            cname = CTX_NAME.get(str(r["context"]).strip().lower(), "Full")
            m_rmse = to_float(r.get("mean_rmse", ""))
            if m_rmse is not None:
                all_cells[(ds_k, hz_k, cname, vcode)] = m_rmse
        short_hdr = [
            ("SFHSqrt", r"\shortstack{SFH-\\Sqrt}"),
            ("SFHDF", r"\shortstack{SFH-\\DF}"),
            ("CumDecayMax", r"\shortstack{Cum-\\DM}"),
            ("FTL", "FTL"),
            ("RecNoShare", r"\shortstack{Rec-\\0}"),
            ("FSFastDecay", r"\shortstack{FS\\$n^{-2}$}"),
            ("FSDecay", r"\shortstack{FS\\$n^{-1}$}"),
            ("FSConstLow", r"\shortstack{FS\\.001}"),
            ("FSConstMid", r"\shortstack{FS\\.01}"),
            ("FSConstHigh", r"\shortstack{FS\\.05}"),
            ("Uniform", "Unif."),
        ]
        if prim_code == "SFHDF":
            short_hdr = [short_hdr[1], short_hdr[2], short_hdr[0]] + short_hdr[3:]
        all_lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{2pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} ll" + "c" * len(short_hdr) + "}",
            r"\toprule",
            "Hor. & Ctx & " + " & ".join(lbl for _, lbl in short_hdr) + r" \\",
            r"\midrule",
        ]
        hz_order = [("ThirtyMin", "0.5 h"), ("TwoHour", "2 h"), ("FiveHour", "5 h")]
        ctx_order = [("SixHr", "6 h"), ("TwelveHr", "12 h"), ("TwentyFourHr", "24 h"), ("Full", "Full")]
        for ds_idx, (ds_k, ds_disp) in enumerate([("Weinstock", "Weinstock 2016"), ("Cgmacros", "CGMacros")]):
            if ds_idx > 0:
                all_lines.append(r"\midrule")
            all_lines.append(rf"\multicolumn{{{2 + len(short_hdr)}}}{{l}}{{\textbf{{{ds_disp}}}}} \\")
            all_lines.append(r"\midrule")
            for hz_k, hz_disp in hz_order:
                for cname, c_disp in ctx_order:
                    vals = [all_cells.get((ds_k, hz_k, cname, vc)) for vc, _ in short_hdr]
                    valid = [v for v in vals if v is not None]
                    lo = min(valid) if valid else None
                    cells = []
                    for v in vals:
                        if v is None:
                            cells.append("---")
                        elif lo is not None and abs(v - lo) < 5e-3:
                            cells.append(rf"\textbf{{{v:.2f}}}")
                        else:
                            cells.append(f"{v:.2f}")
                    all_lines.append(f"{hz_disp} & {c_disp} & " + " & ".join(cells) + r" \\")
        all_lines += [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{\textbf{Full 24-configuration RMSE across all eleven online aggregation rules.} "
            r"Cohort-mean participant-level RMSE (mg/dL) for every horizon $\times$ context configuration in Weinstock 2016 and CGMacros. "
            r"Columns match the eleven rules in Supplementary Table~\ref{tab:aggregator_ablation}: \texttt{HBML-SFH-Sqrt} (primary), \texttt{HBML-SFHDF}, \texttt{Cum-DecayMax} (Cum-DM), \texttt{FTL}, \texttt{Rec-NoShare} (Rec-0), recursive Fixed-Share (\texttt{HBML-FS} $\alpha_n=(n+1)^{-2}$, $(n+1)^{-1}$, and constants $0.001, 0.01, 0.05$), and \texttt{Uniform} (Unif.). Bold marks the lowest mean RMSE in each row.}",
            r"\label{tab:aggregator_ablation_all}",
            r"\end{table}",
        ]
        with open(os.path.join(TABLES_DIR, "table_aggregator_ablation_all.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(all_lines) + "\n")

    rows = need("hbml_ceg_comparison.csv")
    if rows:
        ceg_vmap = {
            "HBML-SFH-Sqrt": "SFHSqrt",
            "HBML-SFHDF": "SFHDF",
            "HBML-SFH": "SFH",
            "HBML-SFH-SD": "SFHSD",
            "HBML-SFH-Meta": "SFHMeta",
            "HBML-FS": "FS",
        }
        for r in rows:
            vcode = ceg_vmap.get(str(r.get("model", "")).strip())
            if not vcode:
                continue
            ds_k = dataset_label(r["dataset"])
            hz_k = horizon_label(r["horizon"])
            cname = CTX_NAME.get(str(r["context"]).strip().lower(), "Full")
            ab = to_float(r.get("A+Bpct", ""))
            ap = to_float(r.get("Apct", ""))
            M.num(f"CEGVariant{vcode}{ds_k}{hz_k}{cname}AB", ab)
            M.num(f"CEGVariant{vcode}{ds_k}{hz_k}{cname}A", ap)

    rows = need("gamma_sensitivity.csv")
    if rows:
        from collections import defaultdict
        by_gcfg = defaultdict(dict)
        n_pat = None
        for r in rows:
            g_val = to_float(r.get("gamma", ""))
            m_val = to_float(r.get("mean_rmse", ""))
            if g_val is not None and m_val is not None:
                by_gcfg[(r["dataset"], r["horizon"], r["context"])][g_val] = m_val
            if n_pat is None and r.get("n_patients"):
                n_pat = int(float(r["n_patients"]))
        if n_pat is not None:
            M.add("GammaSensNPatients", n_pat)
        M.add("GammaSensNConfigs", len(by_gcfg))
        all_gs = [g for gmap in by_gcfg.values() for g in gmap]
        if all_gs:
            M.num("GammaSensMaxGamma", max(all_gs), 1)
        reds, spans = [], []
        for gmap in by_gcfg.values():
            if 0.0 in gmap and 0.2 in gmap:
                reds.append((gmap[0.0] - gmap[0.2]) / gmap[0.0] * 100.0)
                pos = [v for k, v in gmap.items() if k >= 0.05]
                if pos:
                    spans.append((max(pos) - min(pos)) / gmap[0.2] * 100.0)
        if reds:
            M.num("GammaSensZeroVsDefaultMinPct", min(reds), 2)
            M.num("GammaSensZeroVsDefaultMaxPct", max(reds), 2)
        if spans:
            M.num("GammaSensPosSpanMaxPct", max(spans), 2)

    # 10b. Weight concentration, 7-expert pool, clipped forecasts, hypoglycemia events, and regimes
    M.section("Weight concentration, 7-expert pool, and sensor-range clipping diagnostics")
    rows = read_rows("weight_diagnostics.csv")
    if rows:
        sources.append("weight_diagnostics.csv")
        maxw_all = []
        for r in rows:
            if r.get("matches_tables") == "no":
                continue
            ds_k = dataset_label(r["dataset"])
            hz_k = horizon_label(r["horizon"])
            cname = CTX_NAME.get(str(r["context"]).strip().lower(), "Full")
            key = f"{ds_k}{hz_k}{cname}"
            mw = to_float(r.get("mean_max_weight", ""))
            if mw is not None:
                M.num(f"WeightMaxMean{key}", mw, 2)
                maxw_all.append(mw)
            M.add(f"WeightDomARIMAETSCount{key}", r.get("dom_count_ARIMA_ETS", ""))
            M.num(f"WeightDomARIMAETSPct{key}", to_float(r.get("dom_pct_ARIMA_ETS", "")), 1)
            p7 = to_float(r.get("hbml_pool7_rmse", ""))
            if p7 is not None:
                M.num(f"PoolSevenRMSE{key}", p7, 2)
                pers_v = to_float(M.defs.get(f"BaselinePersistence{key}", ""))
                if pers_v is not None:
                    M.num(f"PoolSevenDiffPersistence{key}", abs(p7 - pers_v), 2)
            chb = to_float(r.get("clipped_hbml_rmse", ""))
            if chb is not None:
                M.num(f"ClippedRMSEHBML{key}", chb, 2)
            for ex in ("ARIMA", "ETS", "NHITS", "NODE", "XGBoost", "Persistence", "RunningMean"):
                M.num(f"WeightMean{ex}{key}", to_float(r.get(f"mean_w_{ex}", "")), 2)
                M.num(f"WeightDomPct{ex}{key}", to_float(r.get(f"dom_pct_{ex}", "")), 1)
                cex = to_float(r.get(f"clipped_{ex}_rmse", ""))
                if cex is not None:
                    M.num(f"ClippedRMSE{ex}{key}", cex, 2)
        if maxw_all:
            M.num("WeightMaxMeanMin", min(maxw_all), 2)
            M.num("WeightMaxMeanMax", max(maxw_all), 2)

    M.section("Event-level hypoglycemia detection and Parkes Error Grid")
    rows = read_rows("hypoglycemia_events.csv")
    if rows:
        sources.append("hypoglycemia_events.csv")
        for r in rows:
            ds_k = dataset_label(r["dataset"])
            hz_k = horizon_label(r["horizon"])
            m_k = clean_name(r["model"])
            key = f"{m_k}{ds_k}{hz_k}"
            M.add(f"HypoEpisodes{ds_k}{hz_k}", r.get("n_episodes", ""))
            M.add(f"HypoParticipantsWithEpisodes{ds_k}{hz_k}", r.get("n_participants_with_episodes", ""))
            M.add(f"HypoLeftCensored{ds_k}{hz_k}", r.get("n_episodes_left_censored", ""))
            M.add(f"HypoNotEvaluable{ds_k}{hz_k}", r.get("n_episodes_not_evaluable", ""))
            M.add(f"HypoDetected{key}", r.get("n_detected", ""))
            M.num(f"HypoEpSens{key}", to_float(r.get("episode_sensitivity_pct", "")), 1)
            M.num(f"HypoEpSensWarnTen{key}", to_float(r.get("sensitivity_warn10min_pct", "")), 1)
            M.num(f"HypoEpSensWarnFifteen{key}", to_float(r.get("sensitivity_warn15min_pct", "")), 1)
            M.num(f"HypoEpSensWarnTwenty{key}", to_float(r.get("sensitivity_warn20min_pct", "")), 1)
            M.num(f"HypoEpSensAny{key}", to_float(r.get("episode_sensitivity_any_pct", r.get("episode_sensitivity_pct", ""))), 1)
            if "chance_sensitivity_pct" in r:
                M.num(f"HypoChanceSens{key}", to_float(r.get("chance_sensitivity_pct", "")), 1)
            if "above_chance_pp" in r:
                ac_v = to_float(r.get("above_chance_pp", ""))
                M.num(f"HypoAboveChance{key}", ac_v, 1)
                if ac_v is not None:
                    M.add(f"HypoAboveChanceSigned{key}", "+0.0" if abs(round(ac_v, 1)) < 1e-9 else f"{ac_v:+.1f}")
            M.num(f"HypoLeadTime{key}", to_float(r.get("mean_lead_time_min", "")), 1)
            M.num(f"HypoLeadTimeDet{key}", to_float(r.get("mean_lead_time_detected_min", r.get("mean_lead_time_min", ""))), 1)
            M.num(f"HypoPointSens{key}", to_float(r.get("point_sensitivity_pct", "")), 1)
            M.num(f"HypoPointPPV{key}", to_float(r.get("point_ppv_pct", "")), 1)
            M.num(f"HypoPointFOne{key}", to_float(r.get("point_f1_pct", "")), 1)
            M.num(f"HypoClusterPPV{key}", to_float(r.get("cluster_ppv_pct", "")), 1)
            M.add(f"HypoAlertClusters{key}", r.get("n_alert_clusters", ""))
            M.add(f"HypoTrueAlertClusters{key}", r.get("true_alert_clusters", ""))
            M.num(f"HypoFalseAlertsDay{key}", to_float(r.get("false_alerts_per_day", "")), 2)
            M.num(f"HypoFalseAlertsCalDay{key}", to_float(r.get("false_alerts_per_calendar_day", "")), 2)
            M.num(f"HypoParkesA{key}", to_float(r.get("parkes_a_pct", "")), 1)
            M.num(f"HypoParkesAB{key}", to_float(r.get("parkes_ab_pct", "")), 1)

    rows = read_rows("hypoglycemia_threshold_sweep.csv")
    if rows:
        sources.append("hypoglycemia_threshold_sweep.csv")
        t_word = {"70": "Seventy", "72": "SeventyTwo", "74": "SeventyFour", "76": "SeventySix", "78": "SeventyEight", "80": "Eighty", "82": "EightyTwo", "85": "EightyFive", "88": "EightyEight", "90": "Ninety"}
        best_f1 = {}
        best_ac = {}
        for r in rows:
            m_k = clean_name(r["model"])
            t_raw = str(int(round(float(r["threshold_mgdl"]))))
            t_k = t_word.get(t_raw, clean_name(t_raw))
            key = f"{m_k}{t_k}"
            es = to_float(r.get("episode_sensitivity_pct", ""))
            cs = to_float(r.get("chance_sensitivity_pct", ""))
            ac = to_float(r.get("above_chance_pp", ""))
            fa = to_float(r.get("false_alerts_per_day", ""))
            pf = to_float(r.get("point_f1_pct", ""))
            M.num(f"HypoSweepEpSens{key}", es, 1)
            M.num(f"HypoSweepChanceSens{key}", cs, 1)
            M.num(f"HypoSweepAboveChance{key}", ac, 1)
            M.num(f"HypoSweepFalseAlertsDay{key}", fa, 2)
            M.num(f"HypoSweepPointFOne{key}", pf, 1)
            if pf is not None and (m_k not in best_f1 or pf > best_f1[m_k][0]):
                best_f1[m_k] = (pf, t_raw, es, fa)
            if ac is not None and (m_k not in best_ac or ac > best_ac[m_k][0]):
                best_ac[m_k] = (ac, t_raw, es, fa)
        for m_k, (pf, t_raw, es, fa) in best_f1.items():
            M.num(f"HypoSweepPeakFOne{m_k}", pf, 1)
            M.add(f"HypoSweepPeakFOneThresh{m_k}", t_raw)
            M.num(f"HypoSweepPeakFOneSens{m_k}", es, 1)
            M.num(f"HypoSweepPeakFOneFAD{m_k}", fa, 2)
        for m_k, (ac, t_raw, es, fa) in best_ac.items():
            M.num(f"HypoSweepPeakAboveChance{m_k}", ac, 1)
            M.add(f"HypoSweepPeakAboveChanceThresh{m_k}", t_raw)

    M.section("Hypoglycemia: sensitivity at matched false-alert rates (Weinstock, 30 min, full history)")
    rows = read_rows("hypoglycemia_matched_far.csv")
    if rows:
        sources.append("hypoglycemia_matched_far.csv")
        far_word = {0.25: "TwentyFive", 0.35: "ThirtyFive", 0.45: "FortyFive", 0.55: "FiftyFive",
                    0.65: "SixtyFive", 0.75: "SeventyFive", 0.85: "EightyFive", 1.0: "Hundred"}
        warn_word = {0: "Zero", 10: "Ten", 15: "Fifteen", 20: "Twenty"}
        for r in rows:
            far = round(float(r["false_alerts_per_day"]), 2)
            w = int(float(r["min_warning_min"]))
            if far not in far_word or w not in warn_word:
                continue
            key = f"{clean_name(r['model'])}Warn{warn_word[w]}Far{far_word[far]}"
            M.num(f"HypoMatchedSens{key}", to_float(r.get("sensitivity_pct", "")), 1)
            M.num(f"HypoMatchedSensLow{key}", to_float(r.get("ci95_low", "")), 1)
            M.num(f"HypoMatchedSensHigh{key}", to_float(r.get("ci95_high", "")), 1)
            d = to_float(r.get("diff_vs_reference_pp", ""))
            if d is not None:
                lo, hi = to_float(r.get("diff_ci95_low", "")), to_float(r.get("diff_ci95_high", ""))
                M.add(f"HypoMatchedDiff{key}", f"{d:+.1f}")
                if lo is not None and hi is not None:
                    M.add(f"HypoMatchedDiffLow{key}", f"{lo:+.1f}")
                    M.add(f"HypoMatchedDiffHigh{key}", f"{hi:+.1f}")
                    # HBML relative to this comparator, for prose
                    M.add(f"HypoMatchedCmp{key}", "higher than" if lo > 0 else ("lower than" if hi < 0
                          else "not distinguishable from"))
        npe = to_float(rows[0].get("n_participants_with_episodes", ""))
        if npe is not None:
            M.add("HypoMatchedNParticipantsWithEpisodes", int(npe))

        # Write Supplementary Table of matched-FAR sensitivity across 0, 10, 15, 20 min warning times
        mfar_map = {}
        for r in rows:
            mfar_map[(int(float(r["min_warning_min"])), round(float(r["false_alerts_per_day"]), 2), r["model"])] = r
        def _fmt_ci_sens(row):
            s = to_float(row.get("sensitivity_pct", ""))
            lo = to_float(row.get("ci95_low", ""))
            hi = to_float(row.get("ci95_high", ""))
            if s is None:
                return "---"
            if lo is None or hi is None:
                return f"{s:.1f}"
            return f"{s:.1f} [{lo:.1f}, {hi:.1f}]"
        def _fmt_ci_diff(row):
            d = to_float(row.get("diff_vs_reference_pp", ""))
            lo = to_float(row.get("diff_ci95_low", ""))
            hi = to_float(row.get("diff_ci95_high", ""))
            if d is None:
                return "---"
            if lo is None or hi is None:
                return f"{d:+.1f}"
            return f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"
        mfar_lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} lccccc}",
            r"\toprule",
            r"\shortstack{Min.\\warning} & \shortstack{False alerts\\/ day} & \shortstack{HBML sens.\\\% [95\% CI]} & \shortstack{Best expert (ARIMA)\\{[95\% CI]}} & \shortstack{Persistence\\{[95\% CI]}} & \shortstack{HBML $-$ Persistence\\(pp) [95\% CI]} \\",
            r"\midrule",
        ]
        warn_disp = {0: r"$\ge 5$~min", 10: r"$\ge 10$~min", 15: r"$\ge 15$~min", 20: r"$\ge 20$~min"}
        for wi, wmin in enumerate((0, 10, 15, 20)):
            if wi > 0:
                mfar_lines.append(r"\midrule")
            for fval in (0.45, 0.55, 0.65, 0.75, 0.85):
                rh = mfar_map.get((wmin, fval, "HBML"), {})
                rb = mfar_map.get((wmin, fval, "BestExpert"), {})
                rp = mfar_map.get((wmin, fval, "Persistence"), {})
                mfar_lines.append(
                    f"{warn_disp[wmin]} & {fval:.2f} & {_fmt_ci_sens(rh)} & {_fmt_ci_sens(rb)} & {_fmt_ci_sens(rp)} & {_fmt_ci_diff(rp)} \\\\"
                )
        mfar_lines += [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{\textbf{30-minute Weinstock pre-onset hypoglycemia sensitivity at matched false-alert rates across minimum warning times ($\ge 5$, $10$, $15$, and $20$~min).} Values are pooled pre-onset sensitivities (\%) across \HypoEpisodesWeinstockThirtyMin{} evaluable episodes (\HypoParticipantsWithEpisodesWeinstockThirtyMin{} contributing of \NWeinstockThirtyMin{} retained participants) with 2,000-resample participant-clustered bootstrap 95\% confidence intervals obtained by interpolating each detector's 70--90~mg/dL threshold sweep without extrapolation (``---'' marks false-alert rates below ARIMA's minimum operating rate of \HypoFalseAlertsDayBestExpertWeinstockThirtyMin{} alerts/day). Paired differences ``HBML $-$ Persistence'' show HBML sensitivity minus current-reading persistence sensitivity at each matched false-alert rate.}",
            r"\label{tab:hypoglycemia_matched_far}",
            r"\end{table}",
        ]
        with open(os.path.join(TABLES_DIR, "table_hypoglycemia_matched_far.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(mfar_lines) + "\n")

    M.section("Pool mechanism: leave-one-expert-out, no-reference pool, interleaved, short-ctx, and CV fixed weights")
    pm_rows = read_rows("pool_mechanism_summary.csv")
    if pm_rows:
        sources.append("pool_mechanism_summary.csv")
        pm_cells = {}
        pm_ns = {}
        for r in pm_rows:
            ds_k = dataset_label(r["dataset"])
            hz_k = horizon_label(r["horizon"])
            ctx_raw = str(r.get("context", "")).strip().lower()
            ctx_k = CTX_NAME.get(ctx_raw, clean_name(ctx_raw))
            var = clean_name(r["variant"])
            mr = to_float(r.get("mean_rmse", ""))
            df = to_float(r.get("diff_vs_hbml", ""))
            lo = to_float(r.get("diff_ci95_low", ""))
            hi = to_float(r.get("diff_ci95_high", ""))
            # Context-specific mechanism macros across 6h/12h/24h/full
            ckey = f"{ds_k}{hz_k}{ctx_k}{var}"
            M.num(f"PoolMechCtxRMSE{ckey}", mr, 2)
            if df is not None:
                M.add(f"PoolMechCtxDiff{ckey}", "+0.00" if abs(round(df, 2)) < 1e-9 else f"{df:+.2f}")
            if ctx_raw != "full":
                continue
            key = f"{ds_k}{hz_k}{var}"
            M.num(f"PoolMechRMSE{key}", mr, 2)
            if df is not None:
                M.add(f"PoolMechDiff{key}", "+0.00" if abs(round(df, 2)) < 1e-9 else f"{df:+.2f}")
            if lo is not None:
                M.add(f"PoolMechDiffLow{key}", "+0.00" if abs(round(lo, 2)) < 1e-9 else f"{lo:+.2f}")
            if hi is not None:
                M.add(f"PoolMechDiffHigh{key}", "+0.00" if abs(round(hi, 2)) < 1e-9 else f"{hi:+.2f}")
            pm_cells[(r["dataset"], hz_k, r["variant"])] = (mr, df, lo, hi)
            pm_ns[(r["dataset"], hz_k)] = r.get("n", "")
        var_order = [
            ("HBML", r"\texttt{HBML} (primary 7-expert pool)"),
            ("HBML-interleaved", r"\texttt{HBML-interleaved} ($h+1$ independent copies)"),
            ("HBML-shortctx-pool", r"\texttt{HBML} short-context pool (\texttt{ARIMA}/\texttt{ETS}/\texttt{N-HITS})"),
        ]
        if any(k[2] == "HBML-no-XGB-NODE" for k in pm_cells):
            var_order.append(("HBML-no-XGB-NODE", r"\texttt{HBML} without \texttt{XGBoost} \& \texttt{NODE} (short-ctx + ref.)"))
        var_order += [
            ("Uniform", r"Uniform ensemble ($p_k = 1/7$)"),
            ("FixedConvex-CV", r"Fixed convex weights (5-fold CV)"),
            ("HBML-no-reference", r"\texttt{HBML} without Persistence \& RunningMean"),
            ("HBML-minus-ARIMA", r"\texttt{HBML} minus \texttt{ARIMA}"),
            ("HBML-minus-ETS", r"\texttt{HBML} minus \texttt{ETS}"),
            ("HBML-minus-NHITS", r"\texttt{HBML} minus \texttt{N-HITS}"),
            ("HBML-minus-NODE", r"\texttt{HBML} minus \texttt{NODE}"),
            ("HBML-minus-XGBoost", r"\texttt{HBML} minus \texttt{XGBoost}"),
            ("HBML-minus-Persistence", r"\texttt{HBML} minus \texttt{Persistence}"),
            ("HBML-minus-RunningMean", r"\texttt{HBML} minus \texttt{RunningMean}"),
        ]
        pm_lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} >{\raggedright\arraybackslash}p{0.27\linewidth}ccc}",
            r"\toprule",
            r"Pool / weighting variant & \shortstack{0.5 hr RMSE\\($\Delta$ [95\% CI])} & \shortstack{2 hr RMSE\\($\Delta$ [95\% CI])} & \shortstack{5 hr RMSE\\($\Delta$ [95\% CI])} \\",
            r"\midrule",
        ]
        for ds_idx, (ds_raw, ds_disp) in enumerate([("weinstock", "Weinstock 2016"), ("cgmacros", "CGMacros")]):
            if ds_idx > 0:
                pm_lines.append(r"\midrule")
            pm_lines.append(rf"\multicolumn{{4}}{{l}}{{\textbf{{{ds_disp}}}}} \\")
            pm_lines.append(r"\midrule")
            for vraw, vdisp in var_order:
                cells = []
                for hz_k in ("ThirtyMin", "TwoHour", "FiveHour"):
                    val = pm_cells.get((ds_raw, hz_k, vraw))
                    if not val or val[0] is None:
                        cells.append("---")
                    elif vraw == "HBML":
                        cells.append(f"{val[0]:.2f}")
                    else:
                        mr, df, lo, hi = val
                        cells.append(f"{mr:.2f} ({df:+.2f} [{lo:+.2f},{hi:+.2f}])")
                pm_lines.append(f"{vdisp} & " + " & ".join(cells) + r" \\")
        pm_lines += [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{\textbf{Pool mechanism diagnostics on cached engine v2.3 full-history forecasts: leave-one-expert-out ablations, reference-free pool, uniform ensemble, and 5-fold cross-validated fixed convex weights.} Cohort-mean RMSE (mg/dL) and paired cohort-mean difference relative to primary \texttt{HBML} (positive values indicate higher RMSE than \texttt{HBML}; negative values indicate lower RMSE), with 5{,}000-resample participant-level bootstrap 95\% confidence intervals.}",
            r"\label{tab:pool_mechanism}",
            r"\end{table}",
        ]
        with open(os.path.join(TABLES_DIR, "table_pool_mechanism.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(pm_lines) + "\n")

    # External GlucoBench cohorts (Hall 2018 & Dubosson / D1NAMO)
    _abs_csv_cache = {}
    def _read_abs_csv(rel_p):
        if rel_p in _abs_csv_cache:
            return _abs_csv_cache[rel_p]
        p = os.path.join(BASE_DIR, rel_p)
        if not os.path.exists(p):
            _abs_csv_cache[rel_p] = []
            return []
        with open(p, newline="", encoding="utf-8") as f:
            rows_out = list(csv.DictReader(f))
        _abs_csv_cache[rel_p] = rows_out
        return rows_out

    M.section("Transported and personal fixed convex weights (round 5, Major 3)")
    tw = read_rows("transported_weights_summary.csv")
    tw_names = {"weinstock": "Weinstock", "cgmacros": "Cgmacros", "hall": "Hall", "dubosson": "Dubosson"}
    tw_h = {"0.5": "ThirtyMin", "2": "TwoHour", "5": "FiveHour", "2.0": "TwoHour", "5.0": "FiveHour"}
    if tw:
        sources.append("transported_weights_summary.csv")
        cnt = {"Transport": [0, 0, 0], "Personal": [0, 0, 0]}   # better, worse, total (95% CI excludes 0)
        cnt_h = {}
        lines = [r"\begin{table}[htbp]", r"\centering", r"\scriptsize",
                 r"\begin{tabular}{llllrrr}", r"\toprule",
                 r"Target & Horizon & Variant & $N$ & RMSE & $\Delta$ vs HBML [95\% CI] & Better / $N$ \\", r"\midrule"]
        for r in tw:
            var = r["variant"]
            if var == "HBML":
                continue
            tgt, hz = tw_names.get(r["target"], r["target"]), tw_h.get(str(r["horizon"]), str(r["horizon"]))
            d, lo, hi = to_float(r["diff_vs_hbml"]), to_float(r["diff_ci95_low"]), to_float(r["diff_ci95_high"])
            key = clean_name(var) + tgt + hz
            M.add(f"TWDiff{key}", f"{d:+.2f}")
            if lo is not None and hi is not None:
                M.add(f"TWDiffLow{key}", f"{lo:+.2f}")
                M.add(f"TWDiffHigh{key}", f"{hi:+.2f}")
            M.num(f"TWRMSE{key}", to_float(r["mean_rmse"]), 2)
            kind = "Transport" if var.startswith("Transported") else ("Personal" if var.startswith("Personal") else None)
            if kind and lo is not None and hi is not None:
                cnt[kind][2] += 1
                cnt[kind][0] += int(hi < 0)
                cnt[kind][1] += int(lo > 0)
                ch = cnt_h.setdefault((kind, hz), [0, 0, 0])
                ch[0] += int(hi < 0)
                ch[1] += int(lo > 0)
                ch[2] += 1
            lines.append(f"{r['target'].capitalize()} & {r['horizon']} h & {var} & {r['n']} & {float(r['mean_rmse']):.2f} & "
                         f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}] & {r['n_better_than_hbml']}/{r['n']} \\\\")
        for kind, (b, w, n) in cnt.items():
            M.add(f"TWN{kind}Better", b)
            M.add(f"TWN{kind}Worse", w)
            M.add(f"TWN{kind}", n)
        for (kind, hz), (b, w, n) in cnt_h.items():
            M.add(f"TWN{kind}Better{hz}", b)
            M.add(f"TWN{kind}Worse{hz}", w)
            M.add(f"TWN{kind}{hz}", n)
        tw_fit = read_rows("transported_weights_fitted.csv") or []
        for hz_raw, hz in (("0.5", "ThirtyMin"), ("2", "TwoHour"), ("5", "FiveHour")):
            rm = [100.0 * float(r["RunningMean"]) for r in tw_fit if tw_h.get(str(r["horizon"]), "") == hz and "RunningMean" in r]
            if rm:
                M.num(f"TWFitRunningMeanPctMin{hz}", min(rm), 0)
                M.num(f"TWFitRunningMeanPctMax{hz}", max(rm), 0)
        lines += [r"\bottomrule", r"\end{tabular}",
                  r"\caption{\textbf{Fixed convex weights that need no labels from the target cohort, compared with online HBML (full history).} "
                  r"Transported-$c$: simplex weights fitted once on every scored target of cohort $c$ and applied unchanged to the target cohort. "
                  r"Personal-burnin: each participant's own weights fitted on their first 288 scored targets and then frozen. "
                  r"All variants, including HBML, are scored on the same targets after each participant's fitting window. "
                  r"$\Delta$: paired cohort-mean RMSE difference from HBML (negative = lower RMSE than HBML) with participant bootstrap 95\% CI; "
                  r"``Better'' counts participants with lower RMSE than HBML.}",
                  r"\label{tab:transported_weights}", r"\end{table}"]
        with open(os.path.join(TABLES_DIR, "table_transported_weights.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    else:
        for kind in ("Transport", "Personal"):
            for suf in ("Better", "Worse", ""):
                M.add(f"TWN{kind}{suf}", "[pending]")
        with open(os.path.join(TABLES_DIR, "table_transported_weights.tex"), "w", encoding="utf-8") as f:
            f.write("\\begin{table}[htbp]\\centering\\small Pending: run \\texttt{analyze\\_transported\\_weights.py} on the cached forecasts."
                    "\\caption{\\textbf{Fixed convex weights that need no labels from the target cohort, compared with online HBML.}}"
                    "\\label{tab:transported_weights}\\end{table}\n")

    M.section("External validation cohorts (Hall 2018 & Dubosson D1NAMO)")
    ext_tex_a = []
    ext_tex_b = []
    for ds_raw, ds_k, ds_disp in (("hall", "Hall", "Hall 2018"), ("dubosson", "Dubosson", "Dubosson T1D")):
        r_sum = _read_abs_csv(f"external_results/{ds_raw}/rmse_summary.csv")
        st_rows = _read_abs_csv(f"external_results/{ds_raw}/statistical_tests_best_expert.csv")
        mech_rows = _read_abs_csv(f"external_results/{ds_raw}/pool_mechanism_summary.csv")
        hypo_rows = _read_abs_csv(f"external_results/{ds_raw}/clinical_hypo.csv")
        mfar_rows = _read_abs_csv(f"external_results/{ds_raw}/clinical_hypo_matched_far.csv")
        w_rows = _read_abs_csv(f"external_results/{ds_raw}/weights_summary.csv")

        if r_sum:
            M.add(f"ExtN{ds_k}", r_sum[0].get("n", ""))
            n_hb_win = 0
            for r in r_sum:
                hz_k = horizon_label(r["horizon"])
                ctx_raw = str(r["context"]).strip().lower()
                ctx_k = CTX_NAME.get(ctx_raw, clean_name(ctx_raw))
                key = f"{ds_k}{hz_k}{ctx_k}"
                hb_v = to_float(r.get("HBML_mean", ""))
                be_v = to_float(r.get("BestExpert_mean", ""))
                if hb_v is not None and be_v is not None and hb_v < be_v:
                    n_hb_win += 1
                M.num(f"ExtRMSE{key}HBML", hb_v, 2)
                M.num(f"ExtRMSE{key}HBMLsd", to_float(r.get("HBML_sd", "")), 2)
                M.add(f"ExtBestExpert{key}", r.get("best_expert", ""))
                M.num(f"ExtBestRMSE{key}", be_v, 2)
                M.num(f"ExtInterleavedRMSE{key}", to_float(r.get("HBML_Interleaved_mean", "")), 2)
                M.num(f"ExtShortCtxRMSE{key}", to_float(r.get("HBML_ShortCtx_mean", "")), 2)
                M.num(f"ExtFTLRMSE{key}", to_float(r.get("FTL_mean", "")), 2)
                M.num(f"ExtUniformRMSE{key}", to_float(r.get("Uniform_mean", "")), 2)
            M.add(f"ExtNConfigs{ds_k}", len(r_sum))
            M.add(f"ExtNHBMLLowest{ds_k}", n_hb_win)

        if st_rows:
            st_map = {}
            n_eq_boot = 0
            n_eq_rel5 = 0
            n_sig_better = 0
            for r in st_rows:
                hz_k = horizon_label(r["horizon"])
                ctx_raw = str(r["context"]).strip().lower()
                ctx_k = CTX_NAME.get(ctx_raw, clean_name(ctx_raw))
                key = f"{ds_k}{hz_k}{ctx_k}"
                d = to_float(r.get("paired_diff_mean", ""))
                lo = to_float(r.get("ci95_mean_low", ""))
                hi = to_float(r.get("ci95_mean_high", ""))
                tlo = to_float(r.get("tost_boot_ci90_low", ""))
                thi = to_float(r.get("tost_boot_ci90_high", ""))
                pbh = to_float(r.get("wilcoxon_p_bh", ""))
                tp = to_float(r.get("tost_boot_p", ""))
                trp = to_float(r.get("tost_rel5_p", ""))
                if d is not None:
                    M.add(f"ExtPairedDiff{key}", f"{d:+.2f}")
                M.num(f"ExtDiffLow{key}", lo, 2)
                M.num(f"ExtDiffHigh{key}", hi, 2)
                if tlo is not None:
                    M.add(f"ExtTOSTLow{key}", f"{tlo:+.2f}")
                if thi is not None:
                    M.add(f"ExtTOSTHigh{key}", f"{thi:+.2f}")
                M.add(f"ExtWilcoxonPBH{key}", tex_p(pbh))
                M.add(f"ExtTOSTBootP{key}", tex_p(tp))
                M.add(f"ExtTOSTRelFiveP{key}", tex_p(trp))
                M.add(f"ExtNImproved{key}", r.get("n_improved", ""))
                M.num(f"ExtPctImproved{key}", to_float(r.get("pct_improved", "")), 1)
                if str(r.get("equiv_boot", "")).strip().lower() == "true":
                    n_eq_boot += 1
                if trp is not None and trp < 0.05:
                    n_eq_rel5 += 1
                if pbh is not None and pbh < 0.05 and d is not None and d > 0:
                    n_sig_better += 1
                st_map[(hz_k, ctx_raw)] = r
            M.add(f"ExtNEquivBoot{ds_k}", n_eq_boot)
            # configurations in which HBML trails the cohort-leading expert, and the 5-h deficit range
            diffs = [(horizon_label(r["horizon"]), to_float(r.get("paired_diff_mean", ""))) for r in st_rows]
            M.add(f"ExtNTrailBest{ds_k}", sum(1 for _, d in diffs if d is not None and d < 0))
            d5 = [-d for hz, d in diffs if hz == "FiveHour" and d is not None]
            if d5:
                M.num(f"ExtFiveHourDeficitMin{ds_k}", min(d5), 1)
                M.num(f"ExtFiveHourDeficitMax{ds_k}", max(d5), 1)
            tl5 = [to_float(r.get("tost_boot_ci90_low", "")) for r in st_rows if horizon_label(r["horizon"]) == "FiveHour"]
            tl5 = [v for v in tl5 if v is not None]
            if tl5:
                M.num(f"ExtFiveHourTOSTLowMin{ds_k}", min(tl5), 1)
            pmin = [to_float(r.get("tost_boot_p", "")) for r in st_rows]
            pmin = [v for v in pmin if v is not None]
            if pmin:
                M.num(f"ExtTOSTBootPMin{ds_k}", min(pmin), 2)
            M.add(f"ExtNEquivRelFive{ds_k}", n_eq_rel5)
            M.add(f"ExtNSigBHBetter{ds_k}", n_sig_better)
            _lo = [to_float(r.get("ci95_mean_low", "")) for r in st_rows]
            _hi = [to_float(r.get("ci95_mean_high", "")) for r in st_rows]
            M.add(f"ExtNBCaBetter{ds_k}", sum(1 for v in _lo if v is not None and v > 0))
            M.add(f"ExtNBCaWorse{ds_k}", sum(1 for v in _hi if v is not None and v < 0))

            for r_s in r_sum:
                hz_k = horizon_label(r_s["horizon"])
                ctx_raw = str(r_s["context"]).strip().lower()
                st_r = st_map.get((hz_k, ctx_raw), {})
                pbh = to_float(st_r.get("wilcoxon_p_bh", ""))
                tp = to_float(st_r.get("tost_boot_p", ""))
                trp = to_float(st_r.get("tost_rel5_p", ""))
                d = to_float(st_r.get("paired_diff_mean", ""))
                tlo = to_float(st_r.get("tost_boot_ci90_low", ""))
                thi = to_float(st_r.get("tost_boot_ci90_high", ""))
                ext_tex_a.append(
                    f"{ds_disp} & {r_s['horizon']} & {r_s['context']} & {r_s['n']} & "
                    f"{float(r_s['HBML_mean']):.2f} & {r_s['best_expert']} ({float(r_s['BestExpert_mean']):.2f}) & "
                    f"{d:+.2f} [{tlo:+.2f}, {thi:+.2f}] & {tex_p(pbh)} & {tex_p(tp)} & {tex_p(trp)} \\\\"
                )
                nxn = to_float(r_s.get("HBML_NoXGBNODE_mean", ""))
                nxn_s = f"{nxn:.2f}" if nxn is not None else "---"
                ext_tex_b.append(
                    f"{ds_disp} & {r_s['horizon']} & {r_s['context']} & "
                    f"{float(r_s['HBML_mean']):.2f} & {float(r_s['Uniform_mean']):.2f} & {float(r_s['FTL_mean']):.2f} & "
                    f"{float(r_s['HBML_Interleaved_mean']):.2f} & {float(r_s['HBML_ShortCtx_mean']):.2f} & {nxn_s} \\\\"
                )

        for r in mech_rows:
            hz_k = horizon_label(r["horizon"])
            ctx_k = CTX_NAME.get(str(r["context"]).strip().lower(), clean_name(r["context"]))
            var_k = clean_name(r["variant"])
            mr = to_float(r.get("mean_rmse", ""))
            df = to_float(r.get("diff_vs_hbml", ""))
            lo = to_float(r.get("diff_ci95_low", ""))
            hi = to_float(r.get("diff_ci95_high", ""))
            M.num(f"ExtMechRMSE{ds_k}{hz_k}{ctx_k}{var_k}", mr, 2)
            if df is not None:
                M.add(f"ExtMechDiff{ds_k}{hz_k}{ctx_k}{var_k}", f"{df:+.2f}")
            if lo is not None:
                M.add(f"ExtMechDiffLow{ds_k}{hz_k}{ctx_k}{var_k}", f"{lo:+.2f}")
            if hi is not None:
                M.add(f"ExtMechDiffHigh{ds_k}{hz_k}{ctx_k}{var_k}", f"{hi:+.2f}")

        for r in w_rows:
            hz_k = horizon_label(r["horizon"])
            ctx_k = CTX_NAME.get(str(r["context"]).strip().lower(), clean_name(r["context"]))
            M.num(f"ExtWeightMeanRunningMean{ds_k}{hz_k}{ctx_k}", to_float(r.get("mean_w_RunningMean", "")), 2)
            M.num(f"ExtWeightDomPctRunningMean{ds_k}{hz_k}{ctx_k}", to_float(r.get("dom_pct_RunningMean", "")), 1)

        for r in hypo_rows:
            hz_k = horizon_label(r["horizon"])
            m_k = clean_name(r["model"])
            key = f"{m_k}{ds_k}{hz_k}"
            M.add(f"ExtHypoEpisodes{ds_k}{hz_k}", r.get("n_episodes", ""))
            M.num(f"ExtHypoEpSens{key}", to_float(r.get("episode_sensitivity_pct", "")), 1)
            ac_v = to_float(r.get("above_chance_pp", ""))
            if ac_v is not None:
                M.add(f"ExtHypoAboveChance{key}", f"{ac_v:+.1f}")
            M.num(f"ExtHypoClusterPPV{key}", to_float(r.get("cluster_ppv_pct", "")), 1)
            M.num(f"ExtHypoFarDay{key}", to_float(r.get("false_alerts_per_day", "")), 2)
            M.num(f"ExtHypoFarCalDay{key}", to_float(r.get("false_alerts_per_calendar_day", "")), 2)
            M.num(f"ExtHypoParkesAB{key}", to_float(r.get("parkes_ab_pct", "")), 1)

        far_word = {0.25: "TwentyFive", 0.35: "ThirtyFive", 0.45: "FortyFive", 0.55: "FiftyFive",
                    0.65: "SixtyFive", 0.75: "SeventyFive", 0.85: "EightyFive", 1.0: "Hundred"}
        warn_word = {0: "Zero", 10: "Ten", 15: "Fifteen", 20: "Twenty"}
        for r in mfar_rows:
            far = round(float(r["false_alerts_per_day"]), 2)
            w = int(float(r["min_warning_min"]))
            if far not in far_word or w not in warn_word:
                continue
            key = f"{ds_k}{clean_name(r['model'])}Warn{warn_word[w]}Far{far_word[far]}"
            M.num(f"ExtMatchedSens{key}", to_float(r.get("sensitivity_pct", "")), 1)
            d = to_float(r.get("diff_vs_reference_pp", ""))
            lo = to_float(r.get("diff_ci95_low", ""))
            hi = to_float(r.get("diff_ci95_high", ""))
            if d is not None:
                M.add(f"ExtMatchedDiff{key}", f"{d:+.1f}")
            if lo is not None:
                M.add(f"ExtMatchedDiffLow{key}", f"{lo:+.1f}")
            if hi is not None:
                M.add(f"ExtMatchedDiffHigh{key}", f"{hi:+.1f}")

    # Hall diagnosis subgroup summary (computed directly from hall_manifest + rmse_participant)
    hall_man = _read_abs_csv("hall/hall_manifest.csv")
    hall_part = _read_abs_csv("external_results/hall/rmse_participant.csv")
    if hall_man and hall_part:
        diag_map = {r["pid"]: r["diagnosis"] for r in hall_man}
        pheno_name = {"normoglycemic": "Normo", "pre-diabetic": "Prediabetes", "T2D": "TypeTwo"}
        from collections import defaultdict
        by_ph = defaultdict(list)
        for r in hall_part:
            if r.get("context") == "full":
                ph = pheno_name.get(diag_map.get(r["id"], ""))
                if ph:
                    by_ph[(ph, horizon_label(r["horizon"]))].append(r)
        for ph in ("Normo", "Prediabetes", "TypeTwo"):
            rows0 = by_ph.get((ph, "ThirtyMin"), [])
            if rows0:
                M.add(f"ExtHall{ph}N", len(rows0))
            for hz_k in ("ThirtyMin", "TwoHour", "FiveHour"):
                sub = by_ph.get((ph, hz_k), [])
                if not sub:
                    continue
                hb_m = sum(float(x["HBML"]) for x in sub) / len(sub)
                exp_m = {c: sum(float(x[c]) for x in sub) / len(sub)
                         for c in ("ARIMA", "ETS", "NHITS", "NODE", "XGBoost", "Persistence", "RunningMean")}
                bm = min(exp_m, key=exp_m.get)
                M.num(f"ExtHall{ph}HBML{hz_k}", hb_m, 2)
                M.add(f"ExtHall{ph}BestName{hz_k}", bm)
                M.num(f"ExtHall{ph}BestRMSE{hz_k}", exp_m[bm], 2)

    if ext_tex_a:
        ext_lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{2.5pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} lccccccccc}",
            r"\toprule",
            r"Cohort & \shortstack{Hor.\\(h)} & Ctx & $N$ & \texttt{HBML} & \shortstack{Best expert\\(RMSE)} & \shortstack{Paired $\Delta$\\{[90\% CI]}} & $p_{\mathrm{BH}}$ & \shortstack{$p_{\mathrm{TOST}}$\\($\pm 1.0$)} & \shortstack{$p_{\mathrm{TOST}}$\\(5\%)} \\",
            r"\midrule",
        ]
        prev_ds = None
        for ln in ext_tex_a:
            cur_ds = ln.split("&", 1)[0].strip()
            if prev_ds is not None and cur_ds != prev_ds:
                ext_lines.append(r"\midrule")
            prev_ds = cur_ds
            ext_lines.append(ln)
        ext_lines += [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{\textbf{External validation on untouched GlucoBench cohorts (Hall 2018, $N=\ExtNHall$; Dubosson D1NAMO T1D, $N=\ExtNDubosson$) using locked Engine v2.3 — primary accuracy and equivalence.} Cohort-mean RMSE (mg/dL), leading constituent expert, paired difference ($\text{RMSE}_{\text{best}} - \text{RMSE}_{\text{HBML}}$, mg/dL) with 90\% bootstrap TOST interval, BH-adjusted Wilcoxon $p$-value, and $\pm 1.0$~mg/dL and $\pm 5\%$ relative TOST $p$-values (comparator aggregators and sub-pools continue below).}",
            r"\label{tab:external_validation}",
            r"\end{table}",
            r"",
            r"\begin{table}[htbp]",
            r"\ContinuedFloat",
            r"\centering",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} lcccccccc}",
            r"\toprule",
            r"Cohort & \shortstack{Hor.\\(h)} & Ctx & \texttt{HBML} & \texttt{Uniform} & \texttt{FTL} & Interleaved & \shortstack{Short-ctx\\pool} & \shortstack{No \texttt{XGB}/\\\texttt{NODE}} \\",
            r"\midrule",
        ]
        prev_ds = None
        for ln in ext_tex_b:
            cur_ds = ln.split("&", 1)[0].strip()
            if prev_ds is not None and cur_ds != prev_ds:
                ext_lines.append(r"\midrule")
            prev_ds = cur_ds
            ext_lines.append(ln)
        ext_lines += [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{\textbf{External validation (continued) — aggregator baselines and sub-pool sensitivity.} Cohort-mean RMSE (mg/dL) for primary \texttt{HBML-SFH-Sqrt}, equal-weight \texttt{Uniform}, Follow-the-Leader (\texttt{FTL}), $(h+1)$-learner interleaved variant, equal-context \{\texttt{ARIMA},\texttt{ETS},\texttt{N-HITS}\} sub-pool, and reference-retained pool excluding \texttt{XGBoost} and \texttt{NODE}. The interleaved and sub-pool columns were added after the external results had been seen and are exploratory.}",
            r"\end{table}",
        ]
        with open(os.path.join(TABLES_DIR, "table_external_validation.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(ext_lines) + "\n")

    # ------------------------------------------------------------------------------------------------
    # Pre-registered T1D replication (analysis_plans/preregistration_T1D_replication.md): AZT1D, OhioT1DM,
    # BrisT1D (primary), pooled analysis P2, and the BrisT1D 15-minute sensitivity stratum S1.
    # Only pre-registered outputs are read: the exploratory variant columns written as a side effect
    # by analysis/evaluate_external_cohort.py (interleaved, sub-pools, FTL, Uniform) are deliberately ignored.
    # ------------------------------------------------------------------------------------------------
    M.section("T1D replication with a prospectively specified analysis (AZT1D, OhioT1DM, BrisT1D, pooled, BrisT1D 15-min)")
    REP_COHORTS = (("azt1d", "AZT", "AZT1D"), ("ohiot1dm", "Ohio", "OhioT1DM"),
                   ("brist1d", "Bris", "BrisT1D"), ("brist1d_15min", "BrisFifteen", "BrisT1D 15-min"))
    rep_far_word = {0.25: "TwentyFive", 0.35: "ThirtyFive", 0.45: "FortyFive", 0.55: "FiftyFive",
                    0.65: "SixtyFive", 0.75: "SeventyFive", 0.85: "EightyFive", 1.0: "Hundred"}
    rep_warn_word = {0: "Zero", 10: "Ten", 15: "Fifteen", 20: "Twenty"}
    rep_ctx_order = {"6": 0, "12": 1, "24": 2, "full": 3}
    hz_disp = {"ThirtyMin": "0.5", "TwoHour": "2", "FiveHour": "5"}

    def _rep_verdict(r):
        """Pre-registered verdict order: equivalent, HBML worse, HBML better, inconclusive."""
        if str(r.get("equiv_boot", "")).strip().lower() == "true":
            return "Equivalent"
        lo, hi = to_float(r.get("ci95_mean_low", "")), to_float(r.get("ci95_mean_high", ""))
        if hi is not None and hi < 0:
            return "HBML worse"
        if lo is not None and lo > 0:
            return "HBML better"
        return "Inconclusive"

    def _sgn(v, nd=2):
        return f"{v:+.{nd}f}" if v is not None else None

    def _rep_stats_macros(prefix, rows, tex_rows, disp, descriptive=False):
        """Macros (and table rows) for one cohort's (or the pooled) best-expert statistics."""
        rows = sorted(rows, key=lambda r: (float(r["horizon"]), rep_ctx_order[str(r["context"]).strip()]))
        counts = {"Equivalent": 0, "HBML worse": 0, "HBML better": 0, "Inconclusive": 0}
        by_hz = {}
        n_sig_better = n_sig_worse = 0
        for r in rows:
            hz_k = horizon_label(r["horizon"])
            ctx_raw = str(r["context"]).strip().lower()
            key = f"{prefix}{hz_k}{CTX_NAME[ctx_raw]}"
            d = to_float(r.get("paired_diff_mean", ""))
            lo, hi = to_float(r.get("ci95_mean_low", "")), to_float(r.get("ci95_mean_high", ""))
            tlo, thi = to_float(r.get("tost_boot_ci90_low", "")), to_float(r.get("tost_boot_ci90_high", ""))
            tp, pbh = to_float(r.get("tost_boot_p", "")), to_float(r.get("wilcoxon_p_bh", ""))
            v = _rep_verdict(r)
            if not descriptive:
                counts[v] += 1
            M.num(f"Rep{key}HBML", to_float(r.get("hbml_mean", "")), 2)
            M.num(f"Rep{key}Best", to_float(r.get("expert_mean", "")), 2)
            M.add(f"Rep{key}Diff", _sgn(d))
            M.add(f"Rep{key}DiffLow", _sgn(lo))
            M.add(f"Rep{key}DiffHigh", _sgn(hi))
            M.add(f"Rep{key}TOSTLow", _sgn(tlo))
            M.add(f"Rep{key}TOSTHigh", _sgn(thi))
            M.add(f"Rep{key}TOSTP", tex_p(tp))
            M.add(f"Rep{key}WilcoxonPBH", tex_p(pbh))
            M.add(f"Rep{key}NImproved", r.get("n_improved", ""))
            M.add(f"Rep{key}NWorse", r.get("n_worse", ""))
            if pbh is not None and pbh < 0.05 and d is not None:
                if d > 0:
                    n_sig_better += 1
                elif d < 0:
                    n_sig_worse += 1
            by_hz.setdefault(hz_k, []).append((d, int(float(r.get("n_improved", 0) or 0)), lo, hi))
            if tex_rows is not None:
                exp = r.get("expert", r.get("_best", ""))
                tex_rows.append(
                    f"{disp} & {r['horizon'].replace('.0', '') if r['horizon'] != '0.5' else '0.5'} & {ctx_raw} & "
                    f"{r.get('n_participants', '')} & {float(r['hbml_mean']):.2f} & {exp} ({float(r['expert_mean']):.2f}) & "
                    f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}] & "
                    + (f"[{tlo:+.2f}, {thi:+.2f}]" if tlo is not None else "---") + " & "
                    f"{tex_p(pbh) or '---'} & {tex_p(tp) if tp is not None else '---'} & {'descriptive' if descriptive else v} \\\\"
                )
        for hz_k, vals in by_hz.items():
            ds_ = [x[0] for x in vals if x[0] is not None]
            ni = [x[1] for x in vals]
            if ds_:
                M.add(f"Rep{prefix}{hz_k}DiffMin", _sgn(min(ds_)))
                M.add(f"Rep{prefix}{hz_k}DiffMax", _sgn(max(ds_)))
            M.add(f"Rep{prefix}{hz_k}NImprovedMin", min(ni))
            M.add(f"Rep{prefix}{hz_k}NImprovedMax", max(ni))
            M.add(f"Rep{prefix}{hz_k}NCIAboveZero", sum(1 for x in vals if x[2] is not None and x[2] > 0))
            M.add(f"Rep{prefix}{hz_k}NCIBelowZero", sum(1 for x in vals if x[3] is not None and x[3] < 0))
        M.add(f"Rep{prefix}NConfigs", len(rows))
        if descriptive:
            return
        M.add(f"Rep{prefix}NEquiv", counts["Equivalent"])
        M.add(f"Rep{prefix}NBetter", counts["HBML better"])
        M.add(f"Rep{prefix}NWorseVerdict", counts["HBML worse"])
        M.add(f"Rep{prefix}NInconclusive", counts["Inconclusive"])
        M.add(f"Rep{prefix}NSigBHBetter", n_sig_better)
        M.add(f"Rep{prefix}NSigBHWorse", n_sig_worse)
        M.add(f"Rep{prefix}NCIAboveZero", sum(1 for v in by_hz.values() for x in v if x[2] is not None and x[2] > 0))
        M.add(f"Rep{prefix}NCIBelowZero", sum(1 for v in by_hz.values() for x in v if x[3] is not None and x[3] < 0))
        tps = [to_float(r.get("tost_boot_p", "")) for r in rows]
        tps = [p for p in tps if p is not None]
        if tps:
            M.add(f"Rep{prefix}TOSTPMax", tex_p(max(tps)))

    rep_tex = []
    rep_tex_fifteen = []
    rep_hypo_tex = []
    for ds_raw, ds_k, ds_disp in REP_COHORTS:
        st_rows = _read_abs_csv(f"external_results/{ds_raw}/statistical_tests_best_expert.csv")
        if not st_rows:
            continue
        ns = sorted({int(float(r["n_participants"])) for r in st_rows})
        M.add(f"RepN{ds_k}", ns[-1])
        if len(ns) > 1:
            M.add(f"RepN{ds_k}Min", ns[0])
        _rep_stats_macros(ds_k, st_rows, rep_tex_fifteen if ds_k == "BrisFifteen" else rep_tex, ds_disp,
                          descriptive=(ds_k == "BrisFifteen"))

        man_rows = _read_abs_csv(f"{ds_raw}/{ds_raw}_manifest.csv")
        if man_rows:
            sp = [float(m["span_days"]) for m in man_rows]
            M.num(f"RepSpanDaysMin{ds_k}", min(sp), 0)
            M.num(f"RepSpanDaysMax{ds_k}", max(sp), 0)
            M.num(f"RepSpanDaysMedian{ds_k}", sorted(sp)[len(sp) // 2], 0)
            M.add(f"RepNRaw{ds_k}", len(man_rows))
            M.add(f"RepNClippedHighMax{ds_k}", max(int(m["n_clipped_high"]) for m in man_rows))
            M.add(f"RepNClippedLowMax{ds_k}", max(int(m["n_clipped_low"]) for m in man_rows))

        for r in _read_abs_csv(f"external_results/{ds_raw}/clinical_hypo.csv"):
            hz_k = horizon_label(r["horizon"])
            m_k = clean_name(r["model"])
            M.add(f"RepHypoEpisodes{ds_k}{hz_k}", r.get("n_episodes", ""))
            M.add(f"RepHypoParticipantsWithEpisodes{ds_k}{hz_k}", r.get("n_participants_with_episodes", ""))
            M.num(f"RepHypoEpSens{m_k}{ds_k}{hz_k}", to_float(r.get("episode_sensitivity_pct", "")), 1)
            M.num(f"RepHypoFarCalDay{m_k}{ds_k}{hz_k}", to_float(r.get("false_alerts_per_calendar_day", "")), 2)
            M.num(f"RepParkesAB{m_k}{ds_k}{hz_k}", to_float(r.get("parkes_ab_pct", "")), 1)

        mfar = _read_abs_csv(f"external_results/{ds_raw}/clinical_hypo_matched_far.csv")
        agg_cmp = {}
        cells = {}
        for r in mfar:
            far = round(float(r["false_alerts_per_day"]), 2)
            w = int(float(r["min_warning_min"]))
            if far not in rep_far_word or w not in rep_warn_word:
                continue
            key = f"{ds_k}{clean_name(r['model'])}Warn{rep_warn_word[w]}Far{rep_far_word[far]}"
            sens = to_float(r.get("sensitivity_pct", ""))
            M.num(f"RepMatchedSens{key}", sens, 1)
            d = to_float(r.get("diff_vs_reference_pp", ""))
            lo, hi = to_float(r.get("diff_ci95_low", "")), to_float(r.get("diff_ci95_high", ""))
            M.add(f"RepMatchedDiff{key}", _sgn(d, 1))
            M.add(f"RepMatchedDiffLow{key}", _sgn(lo, 1))
            M.add(f"RepMatchedDiffHigh{key}", _sgn(hi, 1))
            cells[(w, far, r["model"])] = (sens, d, lo, hi)
            if r["model"] in ("BestExpert", "Persistence") and d is not None:
                agg_cmp.setdefault((r["model"], w), []).append((far, d, lo, hi))
        for (model, w), vals in agg_cmp.items():
            k = f"{ds_k}{model}Warn{rep_warn_word[w]}"
            M.add(f"RepMatchedNRates{k}", len(vals))
            M.add(f"RepMatchedNSigBetter{k}", sum(1 for v in vals if v[2] is not None and v[2] > 0))
            M.add(f"RepMatchedNSigWorse{k}", sum(1 for v in vals if v[3] is not None and v[3] < 0))
            sig_b = [v[1] for v in vals if v[2] is not None and v[2] > 0]
            sig_w = [v[1] for v in vals if v[3] is not None and v[3] < 0]
            if sig_b:
                M.add(f"RepMatchedSigBetterMin{k}", _sgn(min(sig_b), 1))
                M.add(f"RepMatchedSigBetterMax{k}", _sgn(max(sig_b), 1))
                M.num(f"RepMatchedSigBetterFarMin{k}", min(v[0] for v in vals if v[2] is not None and v[2] > 0), 2)
            if sig_w:
                M.add(f"RepMatchedSigWorseMin{k}", _sgn(max(sig_w), 1))
                M.add(f"RepMatchedSigWorseMax{k}", _sgn(min(sig_w), 1))
        if ds_k != "BrisFifteen":
            for w in (0, 15):
                for far in sorted(rep_far_word):
                    hb = cells.get((w, far, "HBML"))
                    if not hb or hb[0] is None:
                        continue

                    def _c(m):
                        c = cells.get((w, far, m))
                        if not c or c[0] is None:
                            return "---"
                        if c[1] is None:
                            return f"{c[0]:.1f}"
                        return f"{c[0]:.1f} ({c[1]:+.1f} [{c[2]:+.1f}, {c[3]:+.1f}])"
                    rep_hypo_tex.append(f"{ds_disp} & {w} & {far:.2f} & {hb[0]:.1f} & {_c('BestExpert')} & {_c('Persistence')} \\\\")

    pooled = _read_abs_csv("external_results/pooled_t1d/pooled_statistical_tests.csv")
    if pooled:
        M.add("RepNPooled", max(int(float(r["n_participants"])) for r in pooled))
        for r in pooled:
            bests = sorted({v for k, v in r.items() if k.startswith("best_expert_")})
            r["expert"] = "/".join(bests)
        _rep_stats_macros("Pooled", pooled, rep_tex, "Pooled")

    rep_head = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} lcccccccccl}",
        r"\toprule",
        r"Cohort & \shortstack{Hor.\\(h)} & Ctx & $N$ & \texttt{HBML} & \shortstack{Best expert\\(RMSE)} & \shortstack{$\Delta$\\{[95\% BCa CI]}} & \shortstack{90\% TOST\\interval} & $p_{\mathrm{BH}}$ & \shortstack{$p_{\mathrm{TOST}}$\\($\pm 1.0$)} & Verdict \\",
        r"\midrule",
    ]

    def _rep_body(rows):
        out, prev = [], None
        for ln in rows:
            cur = ln.split("&", 1)[0].strip()
            if prev is not None and cur != prev:
                out.append(r"\midrule")
            prev = cur
            out.append(ln)
        return out

    if rep_tex:
        lines = rep_head + _rep_body(rep_tex) + [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{\textbf{T1D replication (prospectively specified analysis): accuracy and equivalence of locked \texttt{HBML-SFH-Sqrt} against the best single expert.} "
            r"Cohort-mean RMSE (mg/dL); best expert = lowest cohort-mean RMSE in that configuration, chosen in hindsight (for Pooled, the best expert of each participant's own cohort). "
            r"$\Delta = \text{RMSE}_{\text{best}} - \text{RMSE}_{\text{HBML}}$ (positive favors HBML) with BCa 95\% CI and the 90\% participant-bootstrap interval of the primary TOST ($\pm 1.0$~mg/dL; 10{,}000 resamples). "
            r"$p_{\mathrm{BH}}$: two-sided Wilcoxon, Benjamini--Hochberg adjusted within each cohort (across the 12 pooled tests for Pooled). "
            r"Verdicts follow the order specified in the plan: equivalent if $p_{\mathrm{TOST}} < 0.05$; otherwise HBML worse or better if the 95\% CI lies entirely below or above 0; otherwise inconclusive. Because equivalence is checked first, an equivalent configuration can still have a 95\% CI entirely below or above 0; read the CI column for direction.}",
            r"\label{tab:t1d_replication}",
            r"\end{table}",
        ]
        with open(os.path.join(TABLES_DIR, "table_t1d_replication.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    if rep_tex_fifteen:
        lines = [l for l in rep_head] + _rep_body(rep_tex_fifteen) + [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{\textbf{Prospectively specified sensitivity analysis S1: BrisT1D participants with 15-minute sampling ($N=\RepNBrisFifteen$; FreeStyle Libre~2, one also using Dexcom G6), run through the unchanged 5-minute engine.} "
            r"Columns as in Supplementary Table~\ref{tab:t1d_replication}. With fewer than six participants the bootstrap TOST is not computed, so this stratum is descriptive and is not pooled with the primary cohorts.}",
            r"\label{tab:t1d_replication_fifteen}",
            r"\end{table}",
        ]
        with open(os.path.join(TABLES_DIR, "table_t1d_replication_fifteen.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    if rep_hypo_tex:
        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} lccccc}",
            r"\toprule",
            r"Cohort & \shortstack{Min.\ warning\\(min)} & \shortstack{False alerts\\per scored day} & \shortstack{\texttt{HBML}\\sens.\ (\%)} & \shortstack{Best expert sens.\ (\%)\\(HBML $-$ expert, pp [95\% CI])} & \shortstack{Persistence sens.\ (\%)\\(HBML $-$ persistence, pp [95\% CI])} \\",
            r"\midrule",
        ] + _rep_body(rep_hypo_tex) + [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{\textbf{T1D replication (secondary, descriptive): 30-minute pre-onset hypoglycemia sensitivity at matched false-alert rates (full history).} "
            r"Each detector was swept over alert thresholds of 70--90~mg/dL and interpolated to each false-alert rate (no extrapolation; ``---'' where a detector's swept range does not reach that rate). "
            r"Differences are HBML minus comparator (positive favors HBML) with participant-clustered bootstrap 95\% CIs (2{,}000 resamples). "
            r"Thresholds were swept on the evaluation episodes, so these comparisons are descriptive.}",
            r"\label{tab:t1d_replication_hypo}",
            r"\end{table}",
        ]
        with open(os.path.join(TABLES_DIR, "table_t1d_replication_hypo.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    M.section("Validation audits: neural fit windows, cohort sensitivity, and gap-burden tertiles")
    fit_rows = _read_abs_csv("validation_results/validation_fit_windows.csv")
    coh_rows = _read_abs_csv("validation_results/validation_cohort_sensitivity.csv")
    gap_rows = _read_abs_csv("validation_results/validation_gap_burden.csv")

    if fit_rows:
        for r in fit_rows:
            if r.get("context") == "full" and r.get("expert") in ("NHITS", "NODE"):
                ds_k = dataset_label(r["dataset"])
                hz_k = horizon_label(r["horizon"])
                exp_k = clean_name(r["expert"])
                key = f"{ds_k}{hz_k}{exp_k}"
                M.num(f"ValFitTrainMed{key}", to_float(r.get("train_win_med_of_medians", "")), 1)
                M.num(f"ValFitTrainPTen{key}", to_float(r.get("train_win_p10_of_medians", "")), 1)
                M.num(f"ValFitValMed{key}", to_float(r.get("val_win_med_of_medians", "")), 1)
                M.add(f"ValFitRefits{key}", r.get("total_refits", ""))
                M.add(f"ValFitFallbacks{key}", r.get("total_fallbacks", ""))
                M.add(f"ValFitNoESCount{key}", r.get("refits_without_early_stopping", ""))
                no_es_pct = to_float(r.get("pct_refits_without_early_stopping", ""))
                M.num(f"ValFitNoESPct{key}", no_es_pct, 2)
                if no_es_pct is not None:
                    M.num(f"ValFitESActivePct{key}", 100.0 - no_es_pct, 2)
        tot_fb = sum(int(float(r.get("total_fallbacks", 0) or 0)) for r in fit_rows)
        M.add("ValFitGrandTotalFallbacks", tot_fb)

    # Manifest-derived span & raw cohort size macros (hall & dubosson)
    import datetime as _dt
    for ds_raw, ds_k in (("hall", "Hall"), ("dubosson", "Dubosson")):
        man_rows = _read_abs_csv(f"{ds_raw}/{ds_raw}_manifest.csv")
        if man_rows:
            M.add(f"ExtNRaw{ds_k}", len(man_rows))
            spans_all = []
            spans_elig = []
            for mr in man_rows:
                try:
                    t0 = _dt.datetime.fromisoformat(mr["start_ts"])
                    t1 = _dt.datetime.fromisoformat(mr["end_ts"])
                    d_span = (t1 - t0).total_seconds() / 86400.0
                    spans_all.append(d_span)
                    if int(float(mr.get("n_points", 0) or 0)) >= 600:
                        spans_elig.append(d_span)
                except Exception:
                    pass
            use_sp = spans_elig or spans_all
            if use_sp:
                M.num(f"ExtSpanDaysMin{ds_k}", min(use_sp), 1)
                M.num(f"ExtSpanDaysMax{ds_k}", max(use_sp), 1)

    coh_name = {"retained_ge288": "Retained", "all_scorable_ge1": "AllScorable", "common_all_conditions": "Common"}
    coh_tex_rows = []
    for r in coh_rows:
        if r.get("context") != "full":
            continue
        ds_k = dataset_label(r["dataset"])
        hz_k = horizon_label(r["horizon"])
        c_k = coh_name.get(r["cohort_set"], clean_name(r["cohort_set"]))
        key = f"{ds_k}{hz_k}{c_k}"
        M.add(f"ValCohN{key}", r.get("n", ""))
        M.num(f"ValCohHBML{key}", to_float(r.get("hbml_rmse", "")), 2)
        M.num(f"ValCohBestRMSE{key}", to_float(r.get("best_expert_rmse", "")), 2)
        d = to_float(r.get("mean_diff_best_minus_hbml", ""))
        if d is not None:
            M.add(f"ValCohDiff{key}", f"{d:+.2f}")
        M.add(f"ValCohWilcoxonP{key}", tex_p(to_float(r.get("wilcoxon_p", ""))))
        M.add(f"ValCohTOSTBootP{key}", tex_p(to_float(r.get("tost_boot_p", ""))))
        if ds_k == "Weinstock":
            c_disp = {"Retained": r"Retained ($\ge 288$)", "AllScorable": r"All scorable ($\ge 1$)", "Common": r"Common ($N=195$)"}[c_k]
            coh_tex_rows.append(
                f"{r['horizon']} h & {c_disp} & {r['n']} & {float(r['hbml_rmse']):.2f} & {r['best_expert']} ({float(r['best_expert_rmse']):.2f}) & "
                f"{d:+.2f} & {tex_p(to_float(r['wilcoxon_p']))} & {tex_p(to_float(r['tost_boot_p']))} \\\\"
            )

    gap_name = {"T1_LowGap": "LowGap", "T2_MedGap": "MedGap", "T3_HighGap": "HighGap"}
    gap_tex_rows = []
    for r in gap_rows:
        ds_k = dataset_label(r["dataset"])
        hz_k = horizon_label(r["horizon"])
        g_k = gap_name.get(r["stratum"], clean_name(r["stratum"]))
        key = f"{ds_k}{hz_k}{g_k}"
        M.num(f"ValGapMissingPct{key}", to_float(r.get("mean_missing_pct", "")), 1)
        M.num(f"ValGapMaxMissingPct{key}", to_float(r.get("max_missing_pct", "")), 1)
        M.num(f"ValGapBridgedPct{key}", to_float(r.get("mean_bridged_pct", "")), 1)
        M.num(f"ValGapSegments{key}", to_float(r.get("mean_segments", "")), 1)
        M.num(f"ValGapHBML{key}", to_float(r.get("hbml_rmse", "")), 2)
        M.num(f"ValGapBestRMSE{key}", to_float(r.get("best_expert_rmse", "")), 2)
        d = to_float(r.get("diff_best_minus_hbml", ""))
        if d is not None:
            M.add(f"ValGapDiff{key}", f"{d:+.2f}")
        M.num(f"ValGapHypoSens{key}", to_float(r.get("hypo_sens_pct", "")), 1)
        ac = to_float(r.get("above_chance_pp", ""))
        if ac is not None:
            M.add(f"ValGapAboveChance{key}", f"{ac:+.1f}")
        M.num(f"ValGapClusterPPV{key}", to_float(r.get("cluster_ppv_pct", "")), 1)
        M.num(f"ValGapFarDay{key}", to_float(r.get("false_alerts_per_day", "")), 2)
        if ds_k == "Weinstock":
            g_disp = {"LowGap": "T1 (Low gap)", "MedGap": "T2 (Med gap)", "HighGap": "T3 (High gap)"}[g_k]
            gap_tex_rows.append(
                f"{r['horizon']} h & {g_disp} & {r['n']} & {float(r['mean_missing_pct']):.1f} & {float(r['mean_bridged_pct']):.1f} & "
                f"{float(r['hbml_rmse']):.2f} & {r['best_expert']} ({float(r['best_expert_rmse']):.2f}) & {d:+.2f} & "
                f"{float(r['hypo_sens_pct']):.1f} & {float(r['cluster_ppv_pct']):.1f} \\\\"
            )

    if coh_tex_rows or gap_tex_rows:
        va_lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{subtable}{\linewidth}\centering",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} llcccccc}",
            r"\toprule",
            r"Horizon & \shortstack{Cohort\\definition} & $N$ & \shortstack{\texttt{HBML}\\RMSE} & \shortstack{Best expert\\RMSE} & \shortstack{Diff\\($\text{best}-\text{HBML}$)} & \shortstack{Wilcoxon\\$p$} & \shortstack{$p_{\mathrm{TOST}}$\\($\pm 1.0$)} \\",
            r"\midrule",
        ] + coh_tex_rows + [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{Weinstock 2016 eligibility sensitivity across all scorable ($N=200$), retained ($\ge 288$), and common ($N=195$) cohorts (full history).}",
            r"\end{subtable}",
            r"\par\medskip",
            r"\begin{subtable}{\linewidth}\centering",
            r"\setlength{\tabcolsep}{2pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} llcccccccc}",
            r"\toprule",
            r"Horizon & \shortstack{Missingness\\tertile} & $N$ & \shortstack{Missing\\(\%)} & \shortstack{Bridged\\(\%)} & \shortstack{\texttt{HBML}\\RMSE} & \shortstack{Best expert\\RMSE} & Diff & \shortstack{Hypo sens.\\(\%)} & \shortstack{Cluster PPV\\(\%)} \\",
            r"\midrule",
        ] + gap_tex_rows + [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{Weinstock 2016 stratification by total missing-slot tertile (full history; CGMacros has 0.0\% missingness throughout).}",
            r"\end{subtable}",
            r"\caption{\textbf{Zero-retraining validation audits on cached Engine v2.3 Weinstock outputs.} Panel (a) compares participant inclusion thresholds; panel (b) reports accuracy and pre-onset hypoglycemia detection by missing-data tertile. These are descriptive audits of the forecasts and do not establish the safety of acting on them.}",
            r"\label{tab:validation_audits}",
            r"\end{table}",
        ]
        with open(os.path.join(TABLES_DIR, "table_validation_audits.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(va_lines) + "\n")
    else:   # not yet computed: visible placeholders keep the manuscript compiling
        for m in ("HBML", "Persistence", "BestExpert"):
            for ww in ("Zero", "Ten", "Fifteen", "Twenty"):
                for ff in ("FortyFive", "SixtyFive", "EightyFive"):
                    key = f"{m}Warn{ww}Far{ff}"
                    for stem in ("Sens", "SensLow", "SensHigh", "Diff", "DiffLow", "DiffHigh", "Cmp"):
                        M.add(f"HypoMatched{stem}{key}", "[pending]")
        M.add("HypoMatchedNParticipantsWithEpisodes", "[pending]")

    M.section("Operational glycemic regime summary (30-min, full history)")
    rows = read_rows("regime_summary_table.csv")
    if rows:
        sources.append("regime_summary_table.csv")
        reg_map = {
            "STABLE": "Stable",
            "STABLE_OOR": "StableOOR",
            "RISING": "Rising",
            "FALLING": "Falling",
            "HIGHVAR": "HighVar",
            "RECOVERY": "Recovery",
            "HYPO_TRANS": "HypoTrans",
        }
        reg_out_cnt = {"Weinstock": 0, "Cgmacros": 0}
        for r in rows:
            ds_k = dataset_label(r["dataset"])
            rg_k = reg_map.get(r["regime"], clean_name(r["regime"]))
            key = f"{rg_k}{ds_k}"
            hb_v = to_float(r.get("hbml_rmse", ""))
            be_v = to_float(r.get("best_expert_rmse", ""))
            M.num(f"RegimeShare{key}", to_float(r.get("step_share_pct", "")), 1)
            M.num(f"RegimeHBMLRMSE{key}", hb_v, 2)
            M.add(f"RegimeBestExpert{key}", r.get("best_expert", ""))
            M.num(f"RegimeBestExpertRMSE{key}", be_v, 2)
            M.add(f"RegimeTopFreqExpert{key}", r.get("top_freq_expert", ""))
            M.num(f"RegimeTopFreqPct{key}", to_float(r.get("top_freq_pct", "")), 1)
            M.num(f"RegimeHBMLFreqPct{key}", to_float(r.get("hbml_freq_pct", "")), 1)
            if hb_v is not None and be_v is not None and be_v > 0:
                hb_r, be_r = round(hb_v, 2), round(be_v, 2)
                if hb_r < be_r:
                    M.add(f"RegimeCmpVerb{key}", "outperformed")
                    M.add(f"RegimeCmpAdj{key}", "lower")
                    reg_out_cnt[ds_k] = reg_out_cnt.get(ds_k, 0) + 1
                elif hb_r == be_r:
                    M.add(f"RegimeCmpVerb{key}", "matched")
                    M.add(f"RegimeCmpAdj{key}", "comparable")
                else:
                    M.add(f"RegimeCmpVerb{key}", "trailed")
                    M.add(f"RegimeCmpAdj{key}", "higher")
                M.num(f"RegimeAbsRelGap{key}", abs(hb_v - be_v) / be_v * 100.0, 1)
        for ds_k, cnt in reg_out_cnt.items():
            M.add(f"RegimeNOutperformed{ds_k}", cnt)

    M.section("Secondary analysis: multi-seed stochastic stability")
    rows = read_rows("seed_stability.csv")
    if rows:
        sources.append("seed_stability.csv")
        for r in rows:
            key = f"{dataset_label(r['dataset'])}{horizon_label(r['horizon'])}"
            M.add(f"SeedN{key}", r.get("n_participants", ""))
            M.add(f"SeedCount{key}", r.get("n_seeds", ""))
            for m_k in ("NHITS", "NODE", "XGBoost", "HBML"):
                M.num(f"SeedMeanRMSE{m_k}{key}", to_float(r.get(f"{m_k}_mean_rmse", "")), 2)
                M.num(f"SeedWithinSD{m_k}{key}", to_float(r.get(f"{m_k}_within_patient_seed_sd", "")), 3)
                M.num(f"SeedCohortSD{m_k}{key}", to_float(r.get(f"{m_k}_cohort_mean_seed_sd", "")), 3)

    # 11. Secondary analyses (optional tables; silently skipped if absent)
    M.section("Secondary analysis: population-trained models")
    rows = read_rows("population_comparison.csv")
    if rows:
        sources.append("population_comparison.csv")
        for r in rows:
            sch = "Within" if r["scheme"] == "within" else "Cross"
            key = f"{dataset_label(r['dataset'])}{horizon_label(r['horizon'])}{CTX_NAME.get(str(r['context']).lower(), 'Full')}"
            for col, nm in (("Pop-NHITS_rmse", "NHITS"), ("Pop-XGBoost_rmse", "XGBoost"), ("HBML_rmse", "HBML"),
                            ("HBML+Pop_rmse", "HBMLPlusPop"), ("best_personal_rmse", "BestPersonal")):
                M.num(f"Pop{sch}{nm}{key}", to_float(r.get(col, "")))
            M.add(f"Pop{sch}BestPersonalName{key}", r.get("best_personal_expert", ""))
            M.add(f"Pop{sch}N{key}", r.get("n", ""))
            for pre, nm in (("hbml_vs_popnhits", "HBMLvsNHITS"), ("hbml_vs_popxgb", "HBMLvsXGBoost"),
                            ("pop_added_vs_hbml", "Added"), ("pop_added_vs_best", "AddedvsBest")):
                M.num(f"Pop{sch}RelPct{nm}{key}", to_float(r.get(f"{pre}_rel_pct", "")), 1)
                M.num(f"Pop{sch}PctImproved{nm}{key}", to_float(r.get(f"{pre}_pct_improved", "")), 1)
                M.add(f"Pop{sch}P{nm}{key}", tex_p(to_float(r.get(f"{pre}_wilcoxon_p", ""))))

    M.section("Data: 5-minute grid, gaps and forecast coverage (analysis/analyze_segments.py)")
    rows = read_rows("grid_summary.csv")
    if rows:
        sources.append("grid_summary.csv")
        from ExpMethods.globals import GlobalValues as GV
        M.num("GridMaxGapMin", GV.max_gap_min, 0)
        M.num("GridWarmupMin", GV.min_segment_history * GV.grid_step_min, 0)
        M.num("GridBurnInHours", GV.burn_in_steps * GV.grid_step_min / 60, 0)
        win = {"72": "SixHr", "120": "Full", "144": "TwelveHr", "288": "TwentyFourHr"}
        for r in rows:
            thr = to_float(r["max_gap_min"])
            pre = "Grid" if abs(thr - GV.max_gap_min) < 1e-9 else f"GridSens{int(thr)}"
            pre = pre.replace("60", "Sixty").replace("45", "FortyFive").replace("90", "Ninety")
            if not re.fullmatch(r"[A-Za-z]+", pre):
                continue
            ds = dataset_label(r["dataset"])
            M.add(f"{pre}NParticipants{ds}", r["n_participants"])
            for col, nm, nd in (("missing_pct", "MissingPct", 1), ("filled_pct", "FilledPct", 1),
                                ("long_gap_pct", "LongGapPct", 1), ("irregular_pct", "IrregularPct", 2),
                                ("segments_median", "SegmentsMedian", 0), ("segments_q1", "SegmentsQOne", 0),
                                ("segments_q3", "SegmentsQThree", 0), ("segment_hours_median", "SegmentHoursMedian", 1),
                                ("segment_hours_q1", "SegmentHoursQOne", 1), ("segment_hours_q3", "SegmentHoursQThree", 1),
                                ("time_in_segments_ge_10h_pct", "TimeInLongSegmentsPct", 1)):
                M.num(f"{pre}{nm}{ds}", to_float(r.get(col, "")), nd)
            M.add(f"{pre}DroppedReadings{ds}", r.get("n_duplicates", ""))
            for hk in ("half", "2", "5"):
                key = f"{ds}{horizon_label(hk)}"
                M.num(f"{pre}KeptPct{key}", to_float(r.get(f"kept_pct_{hk}", "")), 1)
                M.num(f"{pre}SkippedPct{key}", 100 - (to_float(r.get(f"kept_pct_{hk}", "")) or 100), 1)
                M.add(f"{pre}NKept{key}", f"{int(float(r[f'n_kept_{hk}'])):,}".replace(",", "{,}")
                      if r.get(f"n_kept_{hk}") else "")
                for L, cn in win.items():
                    M.num(f"{pre}SegLocalKeptPct{key}{cn}", to_float(r.get(f"seglocal{L}_pct_{hk}", "")), 1)
                    M.num(f"{pre}BridgedHalfPct{key}{cn}", to_float(r.get(f"bridged50_{L}_pct_{hk}", "")), 1)
                    M.num(f"{pre}BridgedMeanPct{key}{cn}", to_float(r.get(f"bridged_mean_{L}_pct_{hk}", "")), 1)

    M.section("Secondary analysis: expert refit interval")
    rows = read_rows("retrain_cadence.csv")
    if rows:
        sources.append("retrain_cadence.csv")
        hours_word = {6: "SixHour", 12: "TwelveHour", 24: "TwentyFourHour", 48: "FortyEightHour"}
        for r in rows:
            hw = hours_word.get(int(round(float(r["hours"]))))
            if not hw:
                continue
            key = f"{dataset_label(r['dataset'])}{horizon_label(r['horizon'])}"
            M.add(f"CadenceN{key}", r.get("n", ""))
            M.num(f"Cadence{hw}FitSeconds{key}", to_float(r.get("fit_s_per_participant", "")), 0)
            for col in r:
                if col.endswith("_rmse"):
                    M.num(f"Cadence{hw}{clean_name(col[:-5])}{key}", to_float(r[col]))
            M.num(f"Cadence{hw}RelPctHBML{key}", to_float(r.get("HBML_rel_pct_vs_ref", "")), 1)
            M.add(f"Cadence{hw}PHBML{key}", tex_p(to_float(r.get("HBML_p_vs_ref", ""))))

    M.section("Runtime environment versions")
    env_rows = read_rows("runtime_env.csv")
    if env_rows:
        sources.append("runtime_env.csv")
        env_map = {r["package"]: r["version"] for r in env_rows}
    else:
        env_map = {"python": "3.11+", "numpy": "1.26+", "scipy": "1.13+", "pandas": "2.2+"}
    for pkg, nm in (("python", "Python"), ("numpy", "Numpy"), ("scipy", "Scipy"), ("pandas", "Pandas"),
                    ("torch", "Torch"), ("xgboost", "Xgboost"), ("statsforecast", "Statsforecast"),
                    ("neuralforecast", "Neuralforecast")):
        if pkg in env_map:
            M.add(f"Env{nm}Version", env_map[pkg])
    if "cpu" in env_map:
        hw = f"a shared compute node ({env_map['cpu']}; {env_map.get('cpu_cores', '?')} logical CPUs, {env_map.get('ram_gb', '?')}~GB RAM"
        gpu = env_map.get("gpu", "none")
        hw += f"; GPU: {gpu})" if gpu and gpu != "none" else "; no GPU)"
        hw += f", {env_map.get('os', '')}"
        M.add("EnvHardware", hw.replace("_", "\\_").replace("%", "\\%"))
    else:
        M.add("EnvHardware", "[hardware not recorded: run record\\_runtime\\_env.py on the simulation machine]")

    M.section("Loss variants, direct Mixture-EG, and base-expert loss retraining")
    def _loss_var_key(name):
        return (str(name).replace("15", "Fifteen").replace("25", "TwentyFive")
                .replace("20", "Twenty").replace("-", "").replace("_", ""))

    def _loss_ds_key(raw):
        r = str(raw).strip().lower()
        if "weinstock" in r:
            return "Weinstock"
        if "cgm" in r:
            return "Cgmacros"
        if "hall" in r:
            return "Hall"
        if "dubosson" in r:
            return "Dubosson"
        return clean_name(raw).capitalize()

    lv_rmse_rows = _read_abs_csv("loss_results/loss_variants_rmse_summary.csv")
    lv_hypo_rows = _read_abs_csv("loss_results/loss_variants_hypo_matched_far.csv")
    lv_rmse_map = {}
    if lv_rmse_rows:
        for r in lv_rmse_rows:
            if str(r.get("context", "")).strip().lower() != "full":
                continue
            ds_k = _loss_ds_key(r["dataset"])
            hz_k = horizon_label(r["horizon"])
            var_k = _loss_var_key(r["variant"])
            key = f"{ds_k}{hz_k}{var_k}"
            mr = to_float(r.get("mean_rmse", ""))
            ma = to_float(r.get("mean_mae", ""))
            d_se = to_float(r.get("diff_vs_se", ""))
            lo_se = to_float(r.get("ci95_low_vs_se", ""))
            hi_se = to_float(r.get("ci95_high_vs_se", ""))
            d_un = to_float(r.get("diff_vs_uniform", ""))
            M.num(f"LossVarRMSE{key}", mr, 2)
            M.num(f"LossVarMAE{key}", ma, 2)
            if d_se is not None:
                M.add(f"LossVarDiffSE{key}", f"{d_se:+.2f}")
            if lo_se is not None:
                M.add(f"LossVarDiffSELow{key}", f"{lo_se:+.2f}")
            if hi_se is not None:
                M.add(f"LossVarDiffSEHigh{key}", f"{hi_se:+.2f}")
            if d_un is not None:
                M.add(f"LossVarDiffUni{key}", f"{d_un:+.2f}")
            lv_rmse_map[(r["dataset"], str(r["horizon"]), r["variant"])] = r

    far_word_lv = {0.65: "SixtyFive", 0.75: "SeventyFive", 1.0: "Hundred"}
    warn_word_lv = {0: "Zero", 15: "Fifteen"}
    lv_hypo_map = {}
    if lv_hypo_rows:
        for r in lv_hypo_rows:
            ds_k = _loss_ds_key(r["dataset"])
            far = round(float(r["false_alerts_per_day"]), 2)
            w = int(float(r["min_warning_min"]))
            lv_hypo_map[(r["dataset"], w, far, r["model"])] = r
            if far not in far_word_lv or w not in warn_word_lv:
                continue
            key = f"{ds_k}{_loss_var_key(r['model'])}Warn{warn_word_lv[w]}Far{far_word_lv[far]}"
            M.num(f"LossVarHypoSens{key}", to_float(r.get("sensitivity_pct", "")), 1)
            d = to_float(r.get("diff_vs_persistence_pp", ""))
            lo = to_float(r.get("diff_ci95_low_vs_pers", ""))
            hi = to_float(r.get("diff_ci95_high_vs_pers", ""))
            if d is not None:
                M.add(f"LossVarHypoDiff{key}", f"{d:+.1f}")
            if lo is not None:
                M.add(f"LossVarHypoDiffLow{key}", f"{lo:+.1f}")
            if hi is not None:
                M.add(f"LossVarHypoDiffHigh{key}", f"{hi:+.1f}")

    retrain_specs = [
        ("asym_hypo", "ExpertAsymHypo", r"\texttt{asym\_hypo} (4$\times$ low miss)"),
        ("huber20", "ExpertHuberTwenty", r"\texttt{huber20} ($\delta=20$)"),
        ("pinball20", "ExpertPinballTwenty", r"\texttt{pinball20} ($\tau=0.20$)"),
    ]
    retrain_rmse_map = {}
    retrain_hypo_map = {}
    for dir_name, exp_key, _ in retrain_specs:
        r_rows = _read_abs_csv(f"loss_results/experts_{dir_name}/loss_variants_rmse_summary.csv")
        for r in r_rows:
            if str(r.get("context", "")).strip().lower() != "full":
                continue
            ds_k = _loss_ds_key(r["dataset"])
            hz_k = horizon_label(r["horizon"])
            var_k = _loss_var_key(r["variant"])
            M.num(f"LossVarRetrainRMSE{exp_key}{ds_k}{hz_k}{var_k}", to_float(r.get("mean_rmse", "")), 2)
            retrain_rmse_map[(dir_name, r["dataset"], str(r["horizon"]), r["variant"])] = r
        h_rows = _read_abs_csv(f"loss_results/experts_{dir_name}/loss_variants_hypo_matched_far.csv")
        for r in h_rows:
            ds_k = _loss_ds_key(r["dataset"])
            far = round(float(r["false_alerts_per_day"]), 2)
            w = int(float(r["min_warning_min"]))
            retrain_hypo_map[(dir_name, r["dataset"], w, far, r["model"])] = r
            if far not in far_word_lv or w not in warn_word_lv:
                continue
            key = f"{exp_key}{ds_k}{_loss_var_key(r['model'])}Warn{warn_word_lv[w]}Far{far_word_lv[far]}"
            M.num(f"LossVarRetrainHypoSens{key}", to_float(r.get("sensitivity_pct", "")), 1)
            d = to_float(r.get("diff_vs_persistence_pp", ""))
            lo = to_float(r.get("diff_ci95_low_vs_pers", ""))
            hi = to_float(r.get("diff_ci95_high_vs_pers", ""))
            if d is not None:
                M.add(f"LossVarRetrainHypoDiff{key}", f"{d:+.1f}")
            if lo is not None:
                M.add(f"LossVarRetrainHypoDiffLow{key}", f"{lo:+.1f}")
            if hi is not None:
                M.add(f"LossVarRetrainHypoDiffHigh{key}", f"{hi:+.1f}")

    def _stack2(top, bot):
        return (
            r"{\renewcommand{\arraystretch}{0.92}"
            r"\begin{tabular}[c]{@{}c@{}}"
            f"{top}\\\\\\relax {bot}"
            r"\end{tabular}}"
        )

    if lv_rmse_map:
        def _lv_rmse_cell(row, with_diff=False):
            if not row:
                return "---"
            mr = to_float(row.get("mean_rmse", ""))
            if mr is None:
                return "---"
            if not with_diff:
                return f"{mr:.2f}"
            d = to_float(row.get("diff_vs_se", ""))
            lo = to_float(row.get("ci95_low_vs_se", ""))
            hi = to_float(row.get("ci95_high_vs_se", ""))
            if d is None or lo is None or hi is None:
                return f"{mr:.2f}"
            return _stack2(f"{mr:.2f} ({d:+.2f})", f"[{lo:+.2f}, {hi:+.2f}]")

        lv_lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\footnotesize",
            r"\begin{subtable}{\linewidth}\centering",
            r"\setlength{\tabcolsep}{3pt}",
            r"\renewcommand{\arraystretch}{1.28}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} lc c cccc}",
            r"\toprule",
            r"Cohort & \shortstack{Hor.\\(h)} & \texttt{HBML-SE} & \shortstack{\texttt{HBML-MAE}\\($\Delta$ [95\% CI])} & \shortstack{\texttt{HBML-Huber15}\\($\Delta$ [95\% CI])} & \shortstack{\texttt{HBML-MixEG}\\($\Delta$ [95\% CI])} & \shortstack{\texttt{MixEG-Interl}\\($\Delta$ [95\% CI])} \\",
            r"\midrule",
        ]
        ds_lv = [("weinstock", "Weinstock 2016"), ("cgmacros", "CGMacros"), ("hall", "Hall 2018"), ("dubosson", "Dubosson T1D")]
        for di, (ds_raw, ds_disp) in enumerate(ds_lv):
            if di > 0:
                lv_lines.append(r"\midrule")
            for hz in ("0.5", "2", "5"):
                lv_lines.append(
                    f"{ds_disp} & {hz} & "
                    f"{_lv_rmse_cell(lv_rmse_map.get((ds_raw, hz, 'HBML-SE')))} & "
                    f"{_lv_rmse_cell(lv_rmse_map.get((ds_raw, hz, 'HBML-MAE')), True)} & "
                    f"{_lv_rmse_cell(lv_rmse_map.get((ds_raw, hz, 'HBML-Huber15')), True)} & "
                    f"{_lv_rmse_cell(lv_rmse_map.get((ds_raw, hz, 'HBML-MixEG')), True)} & "
                    f"{_lv_rmse_cell(lv_rmse_map.get((ds_raw, hz, 'HBML-MixEG-interleaved')), True)} \\\\"
                )
        lv_lines += [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{Online loss functions and direct Mixture-EG applied to cached Engine~v2.3 MSE base experts (full history).}",
            r"\end{subtable}",
            r"\par\medskip",
            r"\begin{subtable}{\linewidth}\centering",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} lcccccc}",
            r"\toprule",
            r"Cohort & Hor.\ (h) & \texttt{HBML-SE} & \texttt{HBML-AsymHypo} & \texttt{HBML-Pinball20} & \texttt{Uniform} & \texttt{FTL} \\",
            r"\midrule",
        ]
        for di, (ds_raw, ds_disp) in enumerate(ds_lv):
            if di > 0:
                lv_lines.append(r"\midrule")
            for hz in ("0.5", "2", "5"):
                lv_lines.append(
                    f"{ds_disp} & {hz} & "
                    f"{_lv_rmse_cell(lv_rmse_map.get((ds_raw, hz, 'HBML-SE')))} & "
                    f"{_lv_rmse_cell(lv_rmse_map.get((ds_raw, hz, 'HBML-AsymHypo')))} & "
                    f"{_lv_rmse_cell(lv_rmse_map.get((ds_raw, hz, 'HBML-Pinball20')))} & "
                    f"{_lv_rmse_cell(lv_rmse_map.get((ds_raw, hz, 'Uniform')))} & "
                    f"{_lv_rmse_cell(lv_rmse_map.get((ds_raw, hz, 'FTL')))} \\\\"
                )
        lv_lines += [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{Asymmetric and quantile online weighting (\texttt{HBML-AsymHypo}, \texttt{HBML-Pinball20}) vs.\ \texttt{Uniform} and \texttt{FTL} on cached MSE experts.}",
            r"\end{subtable}",
            r"\caption{\textbf{Alternative online losses, direct Mixture-EG, and base-expert loss retraining across all four cohorts (full history).} In panel (a), $\Delta$ denotes paired cohort-mean RMSE difference relative to \texttt{HBML-SE} (negative indicates lower RMSE than \texttt{HBML-SE}), with 95\% participant-level bootstrap confidence intervals (retrained base-expert sensitivity continues below).}",
            r"\label{tab:loss_variants}",
            r"\end{table}",
            r"",
            r"\begin{table}[htbp]",
            r"\ContinuedFloat",
            r"\centering",
            r"\footnotesize",
            r"\begin{subtable}{\linewidth}\centering",
            r"\setcounter{subtable}{2}",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} lccccccc}",
            r"\toprule",
            r"Base-expert training loss & Cohort & \shortstack{0.5 h\\\texttt{HBML-SE}} & \shortstack{2 h\\\texttt{HBML-SE}} & \shortstack{5 h\\\texttt{HBML-SE}} & \shortstack{0.5 h\\\texttt{MixEG}} & \shortstack{2 h\\\texttt{MixEG}} & \shortstack{0.5 h\\\texttt{Uniform}} \\",
            r"\midrule",
        ]
        retrain_tbl_specs = [("cached MSE", None)] + [(disp, dn) for dn, _, disp in retrain_specs]
        for ti, (tdisp, dn) in enumerate(retrain_tbl_specs):
            if ti > 0:
                lv_lines.append(r"\midrule")
            for ds_raw, ds_disp in ds_lv:
                src = lv_rmse_map if dn is None else {(d, h, v): retrain_rmse_map.get((dn, d, h, v)) for (rn, d, h, v) in retrain_rmse_map if rn == dn}
                lv_lines.append(
                    f"{tdisp} & {ds_disp} & "
                    f"{_lv_rmse_cell(src.get((ds_raw, '0.5', 'HBML-SE')))} & "
                    f"{_lv_rmse_cell(src.get((ds_raw, '2', 'HBML-SE')))} & "
                    f"{_lv_rmse_cell(src.get((ds_raw, '5', 'HBML-SE')))} & "
                    f"{_lv_rmse_cell(src.get((ds_raw, '0.5', 'HBML-MixEG')))} & "
                    f"{_lv_rmse_cell(src.get((ds_raw, '2', 'HBML-MixEG')))} & "
                    f"{_lv_rmse_cell(src.get((ds_raw, '0.5', 'Uniform')))} \\\\"
                )
        lv_lines += [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{Full base-expert retraining sensitivity: retraining \texttt{XGBoost}, \texttt{NODE}, and \texttt{N-HITS} under \texttt{asym\_hypo}, \texttt{huber20}, and \texttt{pinball20} vs.\ cached MSE experts.}",
            r"\end{subtable}",
            r"\caption{\textbf{Alternative online losses and base-expert loss retraining (continued).}}",
            r"\end{table}",
        ]
        with open(os.path.join(TABLES_DIR, "table_loss_variants.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(lv_lines) + "\n")

    # Merged, legible CGMacros metabolic-stratum tables (avoiding 6 separate pages while keeping readable font size)
    cg_rmse_specs = [
        ("non-T2D", r"Without diabetes ($n=\NCgmacrosNoDiabetes$)"),
        ("pre-T2D", r"Prediabetes ($n=\NCgmacrosPrediabetes$)"),
        ("T2D", r"Type 2 diabetes ($n=\NCgmacrosTypeTwo$)"),
    ]
    cg_rmse_parts = []
    for st_code, st_disp in cg_rmse_specs:
        srows = read_rows(f"rmse_mean_cgmacros_{st_code}.csv")
        if not srows:
            continue
        blk = []
        for ri, r in enumerate(srows):
            hz_raw = str(r.get("horizon", "")).strip()
            hz_disp = "0.5" if hz_raw in ("0.5", "half") else hz_raw
            m_disp = r.get("model", "")
            cells = [f"{r.get(f'mean.{ck}', '')}~({r.get(f'sd.{ck}', '')})" for ck in ("6", "12", "24", "full")]
            st_col = st_disp if ri == 0 else ""
            blk.append(f"{st_col} & {hz_disp} & {m_disp} & " + " & ".join(cells) + r" \\")
            if m_disp == "HBML" and ri < len(srows) - 1:
                blk.append(r"\cmidrule(lr){2-7}")
        cg_rmse_parts.append(blk)
    if cg_rmse_parts:
        hdr = [
            r"\toprule",
            r" & & & \multicolumn{4}{c}{Context Window (hr)} \\",
            r"\cmidrule(lr){4-7}",
            r"Subgroup & Hor.\ (hr) & Model & 6 & 12 & 24 & full \\",
            r"\midrule",
        ]
        part1 = cg_rmse_parts[0] + ([r"\midrule"] + cg_rmse_parts[1] if len(cg_rmse_parts) > 1 else [])
        lt_lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{4pt}",
            r"\renewcommand{\arraystretch}{0.88}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} lclcccc}",
        ] + hdr + part1 + [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{\textbf{Forecasting performance across CGMacros glycemic-status subgroups.} Mean (SD) participant-level RMSE (mg/dL; minimum \NMinScored{} scored targets) across participants without diabetes ($n=\NCgmacrosNoDiabetes$), with prediabetes ($n=\NCgmacrosPrediabetes$), and with type 2 diabetes ($n=\NCgmacrosTypeTwo$, continued below). Bold values mark the lowest mean RMSE per configuration.}",
            r"\label{tab:rmse_cgmacros_subgroups}",
            r"\end{table}",
        ]
        if len(cg_rmse_parts) > 2:
            lt_lines += [
                r"\begin{table}[htbp]",
                r"\ContinuedFloat",
                r"\centering",
                r"\footnotesize",
                r"\setlength{\tabcolsep}{4pt}",
                r"\renewcommand{\arraystretch}{0.88}",
                r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} lclcccc}",
            ] + hdr + cg_rmse_parts[2] + [
                r"\bottomrule",
                r"\end{tabular*}",
                r"\caption{\textbf{Forecasting performance across CGMacros glycemic-status subgroups (continued: type 2 diabetes, $n=\NCgmacrosTypeTwo$).}}",
                r"\end{table}",
            ]
        with open(os.path.join(TABLES_DIR, "table_cgmacros_subgroups_rmse.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(lt_lines) + "\n")

    cg_ceg_rows_tex = []
    for si, (st_code, st_disp) in enumerate(cg_rmse_specs):
        crows = read_rows(f"ceg_cgmacros_{st_code}.csv")
        if not crows:
            continue
        if si > 0:
            cg_ceg_rows_tex.append(r"\midrule")
        for ri, r in enumerate(crows):
            hz_raw = str(r.get("horizon", "")).strip()
            hz_disp = "0.5" if hz_raw in ("0.5", "half") else hz_raw
            st_col = st_disp if ri == 0 else ""
            cg_ceg_rows_tex.append(
                f"{st_col} & {hz_disp} & {r.get('context', '')} & "
                f"{r.get('A+Bpct', '')} & {r.get('Cpct', '')} & {r.get('D1pct', '')} & "
                f"{r.get('D2pct', '')} & {r.get('E1pct', '')} & {r.get('E2pct', '')} \\\\"
            )
            if str(r.get("context", "")).strip() == "full" and ri < len(crows) - 1:
                cg_ceg_rows_tex.append(r"\cmidrule(lr){2-9}")
    if cg_ceg_rows_tex:
        ceg_lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} lcccccccc}",
            r"\toprule",
            r" & & & \multicolumn{6}{c}{\% in Region} \\",
            r"\cmidrule(lr){4-9}",
            r"Subgroup & Hor.\ (hr) & Context (hr) & A+B & C & D\textsubscript{1} & D\textsubscript{2} & E\textsubscript{1} & E\textsubscript{2} \\",
            r"\midrule",
        ] + cg_ceg_rows_tex + [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{\textbf{Clarke Error Grid classification of HBML forecasts across CGMacros glycemic-status subgroups.} Mean participant-level region percentages across participants without diabetes ($n=\NCgmacrosNoDiabetes$), with prediabetes ($n=\NCgmacrosPrediabetes$), and with type 2 diabetes ($n=\NCgmacrosTypeTwo$).}",
            r"\label{tab:ega_cgmacros_subgroups}",
            r"\end{table}",
        ]
        with open(os.path.join(TABLES_DIR, "table_cgmacros_subgroups_ceg.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(ceg_lines) + "\n")

    if lv_hypo_map:
        def _lv_h_cell(row, with_diff=False):
            if not row:
                return "---"
            s = to_float(row.get("sensitivity_pct", ""))
            if s is None:
                return "---"
            if not with_diff:
                return f"{s:.1f}"
            d = to_float(row.get("diff_vs_persistence_pp", ""))
            lo = to_float(row.get("diff_ci95_low_vs_pers", ""))
            hi = to_float(row.get("diff_ci95_high_vs_pers", ""))
            if d is None or lo is None or hi is None:
                return f"{s:.1f}"
            return _stack2(f"{s:.1f} ({d:+.1f})", f"[{lo:+.1f}, {hi:+.1f}]")

        hypo_cfg = [
            ("weinstock", "Weinstock 2016", [(0, 0.65), (0, 0.75), (15, 0.65), (15, 0.75)], True),
            ("hall", "Hall 2018", [(0, 0.65), (0, 0.75), (0, 1.0), (15, 0.65), (15, 0.75), (15, 1.0)], False),
        ]
        src_specs = [("cached MSE", None)] + [(r"\texttt{" + dn.replace("_", r"\_") + "}", dn) for dn, _, _ in retrain_specs]
        lh_lines = []
        for ci, (ds_raw, ds_disp, pairs, is_first) in enumerate(hypo_cfg):
            lh_lines += [
                r"\begin{table}[htbp]",
                *([] if is_first else [r"\ContinuedFloat"]),
                r"\centering",
                r"\footnotesize",
                r"\setlength{\tabcolsep}{2.5pt}",
                r"\renewcommand{\arraystretch}{1.18}",
                r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} lccccccc}",
                r"\toprule",
                r"Base experts & \shortstack{Min.\\warn} & \shortstack{FAR\\/day} & \shortstack{\texttt{HBML-SE}\\($\Delta$ vs Pers.)} & \shortstack{\texttt{HBML-AsymHypo}\\($\Delta$ vs Pers.)} & \shortstack{\texttt{HBML-Pinball20}\\($\Delta$ vs Pers.)} & \shortstack{\texttt{HBML-MixEG}\\($\Delta$ vs Pers.)} & \texttt{Pers.} \\",
                r"\midrule",
            ]
            for pi, (wmin, fval) in enumerate(pairs):
                if pi > 0:
                    lh_lines.append(r"\midrule")
                wdisp = r"$\ge 5$~min" if wmin == 0 else rf"$\ge {wmin}$~min"
                for sdisp, dn in src_specs:
                    src = lv_hypo_map if dn is None else {(d, w, f, m): retrain_hypo_map.get((dn, d, w, f, m)) for (rn, d, w, f, m) in retrain_hypo_map if rn == dn}
                    lh_lines.append(
                        f"{sdisp} & {wdisp} & {fval:.2f} & "
                        f"{_lv_h_cell(src.get((ds_raw, wmin, fval, 'HBML-SE')), True)} & "
                        f"{_lv_h_cell(src.get((ds_raw, wmin, fval, 'HBML-AsymHypo')), True)} & "
                        f"{_lv_h_cell(src.get((ds_raw, wmin, fval, 'HBML-Pinball20')), True)} & "
                        f"{_lv_h_cell(src.get((ds_raw, wmin, fval, 'HBML-MixEG')), True)} & "
                        f"{_lv_h_cell(src.get((ds_raw, wmin, fval, 'Persistence')), False)} \\\\"
                    )
            if is_first:
                lh_lines += [
                    r"\bottomrule",
                    r"\end{tabular*}",
                    rf"\caption{{\textbf{{Matched false-alert rate (FAR) 30-minute hypoglycemia sensitivity across alternative online losses and base-expert training losses ({ds_disp}).}} Values are pooled pre-onset sensitivity (\%) and difference vs.\ current-reading \texttt{{Persistence}} ($\Delta$ in pp with 2{{,}}000-resample participant-clustered bootstrap 95\% CI). ``---'' denotes FAR targets below a detector's lowest swept threshold ({hypo_cfg[1][1]} continues below).}}",
                    r"\label{tab:loss_variants_hypo}",
                    r"\end{table}",
                    r"",
                ]
            else:
                lh_lines += [
                    r"\bottomrule",
                    r"\end{tabular*}",
                    rf"\caption{{\textbf{{Matched false-alert rate (FAR) 30-minute hypoglycemia sensitivity (continued: {ds_disp}).}}}}",
                    r"\end{table}",
                ]
        with open(os.path.join(TABLES_DIR, "table_loss_variants_hypo.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(lh_lines) + "\n")

    # Macros used in the manuscript
    used = set()
    tex_files = [os.path.join(SECTIONS_DIR, f) for f in ("introduction.tex", "results.tex", "discussion.tex", "methods.tex", "supplement.tex")]
    tex_files.append(paths.MAIN_TEX)
    pat = re.compile(r"\\((?:" + "|".join(MACRO_PREFIXES) + r")[A-Za-z]*)")
    for p in tex_files:
        if os.path.exists(p):
            body = "\n".join(l for l in open(p, encoding="utf-8").read().splitlines() if not l.lstrip().startswith("%"))
            used |= set(pat.findall(body))
    # CGMacros spelling aliases, only where the manuscript uses them (\...CGMacros... == \...Cgmacros...)
    M.section("Aliases: CGMacros spelling")
    for u in sorted(used):
        base = u.replace("CGMacros", "Cgmacros")
        if base != u and base in M.defs:
            M.add(u, f"\\{base}")
    missing = sorted(u for u in used if u not in M.defs)
    M.section("Used in the manuscript but not available from the tables (shown as ?? in the PDF)")
    for name in missing:
        M.add(name, "\\MacroMissing")

    # Write only the macros the manuscript needs: every \\Name found in the section files, main.tex and the
    # generated or hand-written tables, plus the macros those macros are defined from (aliases).
    scan = list(tex_files) + sorted(glob.glob(os.path.join(TABLES_DIR, "*.tex")))
    needed = referenced_macros(scan, M.defs)
    n_pruned = len(M.defs) - len(needed)

    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    out = [f"% Auto-generated by manuscript/generate_results_macros.py on {stamp}. DO NOT EDIT BY HAND.",
           "% Sources (overleaf/tables/, with modification times):"]
    mt = {}
    for s in sources:
        t = os.path.getmtime(os.path.join(TABLES_DIR, s))
        mt[s] = t
        out.append(f"%   {s}  {datetime.datetime.fromtimestamp(t).strftime('%Y-%m-%d %H:%M')}")
    out.append("\\providecommand{\\MacroMissing}{\\textcolor{red}{\\textbf{??}}}")
    for title, names in M.sections:
        names = [n for n in names if n in needed]
        if not names:
            continue
        out.append("")
        out.append(f"% --- {title} ---")
        out += [f"\\newcommand{{\\{n}}}{{{M.defs[n]}}}" for n in names]
    tmp = OUTPUT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    os.replace(tmp, OUTPUT_FILE)

    # Tables and figures generated in the same pipeline run should have similar ages.
    core = [mt[s] for s in ("rmse_pivot_mean.csv", "statistical_tests_best_expert.csv", "baselines_comparison.csv",
                            "max_ceg.csv") if s in mt]
    if core and max(core) - min(core) > 6 * 3600:
        warnings_.append("core tables were written more than 6 hours apart; some of them may be stale")
    if "rmse_pivot_mean.csv" in mt:
        ref_t = mt["rmse_pivot_mean.csv"]
        for ds_fig in ("weinstock", "cgmacros"):
            fig_p = os.path.join(paths.IMAGES_DIR, "regimes", f"fig3_stacked_freq_{ds_fig}_hhalf_cfull.pdf")
            if os.path.exists(fig_p) and (ref_t - os.path.getmtime(fig_p) > 6 * 3600):
                warnings_.append(f"stale regime figure (>6 h older than rmse_pivot_mean.csv): {os.path.relpath(fig_p, BASE_DIR)}")
    if not quiet:
        print(f"Wrote {len(needed)} macros to {OUTPUT_FILE} ({n_pruned} computed but not used by the manuscript were left out)")
        for w in warnings_:
            print(f"  WARNING: {w}")
        if missing:
            print(f"  WARNING: {len(missing)} macro(s) used in the manuscript have no value (shown as ??): "
                  + ", ".join(missing[:12]) + (" ..." if len(missing) > 12 else ""))
    if strict and (missing or warnings_):
        return 1
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="Exit with status 1 if anything is missing or stale.")
    a = ap.parse_args()
    sys.exit(generate_macros(strict=a.strict))
