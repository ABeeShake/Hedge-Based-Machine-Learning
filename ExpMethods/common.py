"""ExpMethods/common.py -- canonical constants, paths, I/O, clinical, and LaTeX helpers.

Single source of truth for shared protocol definitions, fast forecast loading,
vectorized Clarke Error Grid classification, hypoglycemia episode detection,
CSV I/O, and LaTeX table/macro generation across all analysis and post-review scripts.
Dependency-light: stdlib + NumPy + pandas only (no torch or matplotlib at import time).
"""
import csv
import math
import os
import re

import numpy as np
import pandas as pd

from ExpMethods.globals import GlobalValues as G

# ----------------------------------------------------------------------------- paths (see ExpMethods/paths.py)
from ExpMethods.paths import (  # noqa: E402,F401
    EXT_RESULTS_DIR, IMAGES_DIR, OUTPUTS_DIR, OVERLEAF_DIR, POST_REVIEW_DIR, ROOT, SECTIONS_DIR, TABLES_DIR,
)

# ----------------------------------------------------------------------------- protocol constants
EXPERTS = list(G.experts)
HORIZONS = [("half", "0.5", 6), ("2", "2", 24), ("5", "5", 60)]
HORIZON_STEPS = {"half": 6, "2": 24, "5": 60}
HORIZON_LABEL = {"half": "0.5", "2": "2", "5": "5"}
HORIZON_DISPLAY = {"0.5": "30 min", "2": "2 h", "5": "5 h"}
HORIZON_FLOATS = [0.5, 2.0, 5.0]
HORIZON_STRS = ["0.5", "2", "5"]
CONTEXTS = ["6", "12", "24", "full"]

DEV_COHORTS = ["weinstock", "cgmacros"]
EXT_COHORTS = ["hall", "dubosson", "azt1d", "ohiot1dm", "brist1d"]
REP_COHORTS = ["azt1d", "ohiot1dm", "brist1d"]
ALL_COHORTS = ["weinstock", "cgmacros", "hall", "dubosson", "azt1d", "ohiot1dm", "brist1d"]

DATASET_LABEL = {
    "weinstock": "Weinstock",
    "cgmacros": "CGMacros",
    "hall": "Hall 2018",
    "dubosson": "Dubosson",
    "azt1d": "AZT1D",
    "ohiot1dm": "OhioT1DM",
    "brist1d": "BrisT1D",
    "brist1d_15min": "BrisT1D 15-min",
    "pooled": "Pooled T1D",
}

START = int(G.burn_in_steps)
MIN_SCORED = int(G.min_scored_points)
NS = 1_000_000_000

GLUCOSE_COLUMNS = ("Libre.GL", "Dexcom.GL", "glucose", "GlucoseValue", "CGM", "gl", "value")
TIMESTAMP_COLUMNS = ("Timestamp", "timestamp", "ts", "datetime", "time")


# ----------------------------------------------------------------------------- normalization & CLI
def normalize_horizon(h):
    """Canonical horizon string: 'half'/0.5 -> '0.5', 2/2.0 -> '2', 5/5.0 -> '5'."""
    s = str(h).strip()
    if s in ("half", "0.5"):
        return "0.5"
    return s[:-2] if s.endswith(".0") else s


def add_cli_flag(parser, kebab, snake=None, **kwargs):
    """Register a canonical --kebab-case flag with optional backward-compatible --snake_case alias."""
    flags = [kebab] if (snake is None or snake == kebab) else [kebab, snake]
    return parser.add_argument(*flags, **kwargs)


# ----------------------------------------------------------------------------- CSV & forecast I/O
def write_csv(path, rows):
    """Write a list of dicts to CSV preserving key union order; creates parent dirs if needed."""
    if not rows:
        return
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv_rows(path):
    """Read CSV into list[dict] via stdlib csv.DictReader."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_csv_df(path):
    """Read summary/participant CSV with normalized string horizon/context/id columns."""
    df = pd.read_csv(path, dtype={"horizon": str, "context": str, "id": str})
    if "horizon" in df.columns:
        df["horizon"] = df["horizon"].map(normalize_horizon)
    if "context" in df.columns:
        df["context"] = df["context"].astype(str)
    return df


def read_manifest(dataset, root=ROOT):
    """Load `{pid: source_id}` from `<root>/<dataset>/<dataset>_manifest.csv`."""
    p = os.path.join(root, dataset, f"{dataset}_manifest.csv")
    with open(p, newline="") as f:
        return {r["pid"]: str(r["source_id"]) for r in csv.DictReader(f)}


def load_forecasts_matrix(fc_path, experts=None):
    """Fast C-engine forecast CSV loader returning (f_mat [T, K], canonical column names).

    Preserves canonical `experts` order (default `EXPERTS`) and maps legacy `HoltWinters` -> `ETS`.
    """
    target_experts = EXPERTS if experts is None else list(experts)
    with open(fc_path, "r", encoding="utf-8", newline="") as f:
        header_line = f.readline()
    if not header_line:
        return np.empty((0, 0), dtype=float), []
    header = next(csv.reader([header_line]))
    header_set = set(header)
    col_map = {}
    for c in target_experts:
        if c in header_set:
            col_map[c] = c
        elif c == "ETS" and "HoltWinters" in header_set:
            col_map[c] = "HoltWinters"
    cols = list(col_map.keys())
    if not cols:
        return np.empty((0, 0), dtype=float), []
    src_cols = [col_map[c] for c in cols]
    df = pd.read_csv(fc_path, usecols=src_cols, engine="c", dtype=np.float64)
    return df[src_cols].to_numpy(dtype=np.float64, copy=False), cols


# ----------------------------------------------------------------------------- clinical helpers
CEG_ZONE_NAMES = ("A", "B", "C", "D1", "D2", "E1", "E2")


def clarke_zones(ref_values, pred_values):
    """Vectorized Clarke Error Grid classification matching ExpMethods.visualizations exactly.

    Returns (zone_codes [int8: 0=A, 1=B, 2=C, 3=D1, 4=D2, 5=E1, 6=E2], counts_dict).
    """
    r = np.asarray(ref_values, dtype=float)
    p = np.asarray(pred_values, dtype=float)
    if len(r) != len(p):
        raise AssertionError("Unequal Number of Observations")
    zones = np.ones(len(r), dtype=np.int8)  # default: B (1)
    is_a = (np.abs(r - p) <= 0.2 * r) | ((r < 70.0) & (p < 70.0))
    rem = ~is_a
    is_e1 = rem & (r <= 70.0) & (p >= 180.0)
    rem &= ~is_e1
    is_e2 = rem & (r >= 180.0) & (p <= 70.0)
    rem &= ~is_e2
    is_c = rem & (
        ((r >= 70.0) & (r <= 290.0) & (p >= r + 110.0))
        | ((r >= 130.0) & (r <= 180.0) & (p <= (7.0 / 5.0) * r - 182.0))
    )
    rem &= ~is_c
    is_d1 = rem & (r <= 70.0) & (r > 0.0) & (p >= 70.0) & (p <= 180.0)
    rem &= ~is_d1
    is_d2 = rem & (r >= 240.0) & (p >= 70.0) & (p <= 180.0)

    zones[is_a] = 0
    zones[is_c] = 2
    zones[is_d1] = 3
    zones[is_d2] = 4
    zones[is_e1] = 5
    zones[is_e2] = 6

    cnts = np.bincount(zones, minlength=7)
    counts = {name: int(cnts[idx]) for idx, name in enumerate(CEG_ZONE_NAMES)}
    return zones, counts


def find_hypo_episodes(y, true_thresh=70.0, min_ep_slots=3, min_gap_slots=6, join_slots=2,
                       onset_lookback_slots=6, return_flow=False):
    """True hypoglycemic episodes on the full observed trajectory (every real reading, scored or not).

    Readings < true_thresh are joined into runs across at most `join_slots` - 1 missing slots;
    runs closer than `min_gap_slots` (30 min) are merged; runs with >= `min_ep_slots` readings
    below the threshold (15 min) are episodes. Episodes with no real reading >= true_thresh in
    the `onset_lookback_slots` (30 min) before their first low reading are left-censored and
    excluded.

    Returns `(episodes, n_left_censored)` by default, or `(episodes, flow_dict)` when
    `return_flow=True`.
    """
    y = np.asarray(y, dtype=float)
    obs = np.flatnonzero(~np.isnan(y))
    low = obs[y[obs] < true_thresh]

    if len(low) == 0:
        if return_flow:
            return [], dict(low_runs=0, merged=0, duration_qualified=0, left_censored=0)
        return [], 0

    # Vectorized run grouping (join_slots gap threshold)
    cuts = np.flatnonzero(np.diff(low) > join_slots) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(low)]
    run_st = low[starts]
    run_en = low[ends - 1]
    run_k = ends - starts
    n_runs = len(run_st)

    # Merge runs closer than min_gap_slots
    if n_runs > 1:
        m_cuts = np.flatnonzero((run_st[1:] - run_en[:-1]) >= min_gap_slots) + 1
        m_starts = np.r_[0, m_cuts]
        m_ends = np.r_[m_cuts, n_runs]
        m_st = run_st[m_starts]
        m_en = run_en[m_ends - 1]
        m_k = np.add.reduceat(run_k, m_starts)
    else:
        m_st, m_en, m_k = run_st, run_en, run_k
    n_merged = len(m_st)

    qual = m_k >= min_ep_slots
    q_st = m_st[qual]
    q_en = m_en[qual]
    n_qual = len(q_st)

    episodes = []
    n_cens = 0
    for st, en in zip(q_st.tolist(), q_en.tolist()):
        pre = y[max(0, st - onset_lookback_slots):st]
        if not np.any(pre[~np.isnan(pre)] >= true_thresh):
            n_cens += 1
            continue
        episodes.append((st, en))

    if return_flow:
        flow = dict(low_runs=n_runs, merged=n_merged, duration_qualified=n_qual, left_censored=n_cens)
        return episodes, flow
    return episodes, n_cens


# ----------------------------------------------------------------------------- LaTeX & macro helpers
def tex_p(p, nan_str="---", ensuremath=False):
    """Format a p-value for LaTeX: three decimals from 0.001 up, else ``$m\\times10^{e}$``.

    The standard p-value format of this project. ``ensuremath=True`` writes the small-p form as
    ``\\ensuremath{...}`` instead of ``$...$`` so it is safe inside math mode (needed for macros).
    ``nan_str`` is returned for None or NaN.
    """
    if p is None or p != p:
        return nan_str
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    body = f"{m}\\times10^{{{int(e)}}}"
    return f"\\ensuremath{{{body}}}" if ensuremath else f"${body}$"


def fmt_p_floor(x):
    """p-value with a 10^-4 floor (``$<10^{-4}$``), else three decimals; ``---`` if missing or non-finite."""
    if x is None or not math.isfinite(float(x)):
        return "---"
    x = float(x)
    return "$<10^{-4}$" if x <= 1.001e-4 else f"{x:.3f}"


def fmt_p_sci(p):
    """p-value for the baseline tables: three decimals, or ``\\ensuremath{m\\times 10^{e}}`` below 0.001; ``---`` if missing."""
    if p is None or pd.isna(p):
        return "---"
    p = float(p)
    if p < 1e-3:
        base, exp = f"{p:.1e}".split("e")
        return f"\\ensuremath{{{base}\\times 10^{{{int(exp)}}}}}"
    return f"{p:.3f}"


def bold_tex_p(s):
    """Bold a formatted p-value cleanly without mathptmx \\boldmath warnings."""
    if s == "$<10^{-4}$":
        return r"$<\mathbf{10}^{\mathbf{-4}}$"
    if s.startswith("$") and s.endswith("$") and r"\times10^{" in s:
        mant, exp = s[1:-1].split(r"\times10^{", 1)
        exp = exp.rstrip("}")
        return f"$\\mathbf{{{mant}}}\\times\\mathbf{{10}}^{{\\mathbf{{{exp}}}}}$"
    return f"\\textbf{{{s}}}"


def write_latex_table(path, spec, headers, rows, caption, label,
                      size="\\scriptsize", tabcolsep="3pt"):
    """Write a standard booktabs tabular* LaTeX table (supporting 'MID' midrule sentinels)."""
    out = [
        "\\begin{table}[htbp]",
        "\\centering",
        size,
        f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}",
        f"\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}} {spec}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        out.append("\\midrule" if r == "MID" else " & ".join(str(x) for x in r) + " \\\\")
    out += [
        "\\bottomrule",
        "\\end{tabular*}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\end{table}",
    ]
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


def referenced_macros(tex_paths, defs: dict) -> set:
    """Names in ``defs`` that the given .tex files use (``\\Name``, comments ignored), plus, transitively, the
    macros their definitions refer to. Used to write only the macros the manuscript needs."""
    ref = re.compile(r"\\([A-Za-z]+)")
    queue = []
    for path in tex_paths:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                body = "\n".join(ln for ln in fh.read().splitlines() if not ln.lstrip().startswith("%"))
            queue += [n for n in ref.findall(body) if n in defs]
    needed = set()
    while queue:
        n = queue.pop()
        if n not in needed:
            needed.add(n)
            queue += [m for m in ref.findall(str(defs[n])) if m in defs]
    return needed


class MacroRegistry:
    """Ordered LaTeX \\newcommand registry for auto-generated manuscript macros."""

    def __init__(self, header_comment="% Auto-generated macros; do not edit by hand."):
        self._header = header_comment
        self._items = {}

    def add(self, name: str, value) -> None:
        """Define macro ``\\<name>`` with the string form of ``value`` (a later add of the same name replaces it)."""
        self._items[name] = str(value)

    def __len__(self):
        return len(self._items)

    def write(self, path: str, only: set | None = None) -> None:
        """Write macros as ``\\newcommand`` lines under the header comment (only those in ``only`` if given)."""
        with open(path, "w") as f:
            f.write(f"{self._header}\n")
            for k, v in self._items.items():
                if only is None or k in only:
                    f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
