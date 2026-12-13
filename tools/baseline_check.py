#!/usr/bin/env python3
"""baseline_check.py -- prove that the manuscript's numbers still come out of the code unchanged.

Level (a) reproducibility check: from the locked result CSVs to every number, table and macro in the paper.
No simulation outputs (Outputs/) or clinical data are needed, only the cohort manifests listed below.

What it does
  1. Copies the code repository (tracked files) and the manuscript (overleaf/) to a temporary directory,
     so neither working tree is ever modified.
  2. Re-runs, in that copy, the CSV-only analysis steps (statistics, pooled replication, post-review
     comparisons and coverage) and the manuscript steps (manuscript/generate_results_macros.py,
     manuscript/generate_post_review_outputs.py --no-figure, manuscript/check_macros.py).
  3. Compares the results with the frozen baseline in baseline/manuscript_baseline.json:
       * every macro the manuscript uses must have exactly the baseline value (these ARE the rounded numbers
         printed in the paper, so exact equality is the paper's tolerance: no rounded number may change);
       * every LaTeX table the manuscript \\input{}s must be identical (comment lines ignored);
       * every CSV a step rewrote must match the copy it replaced within rel 1e-9 / abs 1e-12
         (floating-point noise across BLAS builds is ~1e-14).
     It also checks that the CSV tables read directly by \\csvreader still have their baseline content.

Usage
    python tools/baseline_check.py [--overleaf overleaf] [--quick] [--keep]
    python tools/baseline_check.py --update      # freeze the current manuscript state as the baseline

--quick skips analysis/post_review/coverage.py (about a minute). Exit status 0 = identical, 1 = differences found,
2 = could not run (missing inputs).
"""

import argparse
import csv
import datetime
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = os.path.join(ROOT, "baseline", "manuscript_baseline.json")
MACRO_FILES = ["sections/generated_macros.tex", "sections/post_review_macros.tex"]
COHORT_MANIFESTS = ["hall", "dubosson", "azt1d", "ohiot1dm", "brist1d", "brist1d_15min"]

# CSV-only steps whose outputs feed the manuscript, with the arguments used for the locked results.
ANALYSIS_STEPS = [
    ["analysis/calculate_statistics.py"],
    ["analysis/pool_external_cohorts.py", "--cohorts", "azt1d,ohiot1dm,brist1d"],
    ["analysis/post_review/comparisons.py", "--n-boot", "10000", "--out", "external_results/post_review"],
    ["analysis/post_review/coverage.py", "--out", "external_results/post_review"],
]
MANUSCRIPT_STEPS = [
    ["manuscript/generate_results_macros.py"],
    ["manuscript/generate_post_review_outputs.py", "--no-figure"],
    ["manuscript/check_macros.py"],
]
REL_TOL, ABS_TOL = 1e-9, 1e-12

NEWCOMMAND = re.compile(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$")


# ───────────────────────── reading the manuscript ─────────────────────────
def manuscript_sources(ovl):
    files = [os.path.join(ovl, "main.tex")] + sorted(glob.glob(os.path.join(ovl, "sections", "*.tex")))
    return [f for f in files if not any(f.endswith(m) for m in MACRO_FILES)]


def macro_values(ovl):
    vals = {}
    for rel in MACRO_FILES:
        path = os.path.join(ovl, rel)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                m = NEWCOMMAND.match(line)
                if m:
                    vals[m.group(1)] = m.group(2)
    return vals


def inputs_of_manuscript(ovl):
    """Table .tex files \\input{} by the manuscript and CSVs read by \\csvreader."""
    text = "".join(open(f, encoding="utf-8").read() for f in manuscript_sources(ovl))
    tex = sorted(set(re.findall(r"\\input\{\\tables\{([^}]+)\}\}", text)))
    csvs = sorted(set(re.findall(r"\\tables\{([^}]+\.csv)\}", text)))
    tex = [t if t.endswith(".tex") else t + ".tex" for t in tex]
    return [f"tables/{t}" for t in tex], [f"tables/{c}" for c in csvs]


def used_macros(ovl, defined):
    files = manuscript_sources(ovl) + sorted(glob.glob(os.path.join(ovl, "tables", "*.tex")))
    names = set()
    for f in files:
        names |= set(re.findall(r"\\([A-Za-z]+)", open(f, encoding="utf-8").read()))
    return sorted(names & set(defined))


def tex_digest(path):
    with open(path, encoding="utf-8") as fh:
        body = "".join(l for l in fh if not l.lstrip().startswith("%"))
    return hashlib.sha256(body.encode()).hexdigest()


def file_digest(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def snapshot(ovl):
    vals = macro_values(ovl)
    tex, csvs = inputs_of_manuscript(ovl)
    return {
        "macros": {k: vals[k] for k in used_macros(ovl, vals)},
        "tables_tex": {t: tex_digest(os.path.join(ovl, t)) for t in tex},
        "tables_csv": {c: file_digest(os.path.join(ovl, c)) for c in csvs},
    }


# ───────────────────────── running in a scratch copy ─────────────────────────
def git_files(repo):
    try:
        out = subprocess.check_output(
            ["git", "-C", repo, "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            stderr=subprocess.DEVNULL,
        )
        return [f for f in out.decode().split("\0") if f]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def copy_tree(src, dst, skip_prefixes=()):
    files = git_files(src)
    if files is None:  # not a git checkout: copy everything except caches
        files = []
        for d, dirs, fs in os.walk(src):
            dirs[:] = [x for x in dirs if x not in (".git", "__pycache__", "hedge-env", "Outputs")]
            files += [os.path.relpath(os.path.join(d, f), src) for f in fs]
    for rel in files:
        if any(rel == p or rel.startswith(p + "/") for p in skip_prefixes):
            continue
        s, t = os.path.join(src, rel), os.path.join(dst, rel)
        if not os.path.isfile(s):
            continue
        os.makedirs(os.path.dirname(t), exist_ok=True)
        shutil.copy2(s, t)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.reader(fh))


def as_float(x):
    try:
        v = float(x)
    except ValueError:
        return None
    return v


def compare_csv(old, new):
    """Return (ok, worst_abs, worst_rel, message)."""
    a, b = read_csv(old), read_csv(new)
    if len(a) != len(b) or (a and b and a[0] != b[0]):
        return False, None, None, f"shape/header differs ({len(a)} vs {len(b)} rows)"
    worst_abs = worst_rel = 0.0
    for ra, rb in zip(a, b):
        if len(ra) != len(rb):
            return False, None, None, "row length differs"
        for x, y in zip(ra, rb):
            if x == y:
                continue
            fx, fy = as_float(x), as_float(y)
            if fx is None or fy is None:
                return False, None, None, f"value differs: {x!r} vs {y!r}"
            if math.isnan(fx) and math.isnan(fy):
                continue
            d = abs(fx - fy)
            r = d / max(abs(fx), 1e-300)
            worst_abs, worst_rel = max(worst_abs, d), max(worst_rel, r)
            if not (d <= ABS_TOL or r <= REL_TOL):
                return False, worst_abs, worst_rel, f"numeric difference {x} vs {y}"
    return True, worst_abs, worst_rel, ""


def snapshot_csvs(root):
    out = {}
    for d in ("external_results", os.path.join("overleaf", "tables")):
        for p in glob.glob(os.path.join(root, d, "**", "*.csv"), recursive=True):
            out[os.path.relpath(p, root)] = file_digest(p)
    return out


def run_steps(work, steps, label):
    for step in steps:
        cmd = [sys.executable, "-m", step[0][:-3].replace("/", ".")] + step[1:]
        print(f"  [{label}] {' '.join(step)}", flush=True)
        env = dict(os.environ, HBML_OVERLEAF_DIR=os.path.join(work, "overleaf"))  # never write outside the scratch copy
        res = subprocess.run(cmd, cwd=work, capture_output=True, text=True, env=env)
        if res.returncode != 0:
            print(res.stdout[-3000:], res.stderr[-3000:], sep="\n")
            raise SystemExit(f"FAILED: {' '.join(step)} (exit {res.returncode})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--overleaf",
        default=os.environ.get("HBML_OVERLEAF_DIR") or os.path.join(ROOT, "overleaf"),
        help="manuscript repository (default: $HBML_OVERLEAF_DIR, then ./overleaf)",
    )
    ap.add_argument("--update", action="store_true", help="freeze the current manuscript as the baseline")
    ap.add_argument(
        "--manifests-dir",
        default=os.environ.get("HBML_MANIFEST_DIR"),
        help="folder holding <cohort>_manifest.csv for hall, dubosson, azt1d, ohiot1dm, brist1d and "
        "brist1d_15min (flat, or in <cohort>/ subfolders). Default: $HBML_MANIFEST_DIR, then "
        "<repo>/<cohort>/ and ~/Documents/HedgeProject_Archive/manifests",
    )
    ap.add_argument("--quick", action="store_true", help="skip analysis/post_review/coverage.py")
    ap.add_argument("--keep", action="store_true", help="keep the scratch directory")
    a = ap.parse_args()
    ovl = os.path.abspath(a.overleaf)
    if not os.path.exists(os.path.join(ovl, "main.tex")):
        print(f"Manuscript not found at {ovl} (pass --overleaf).")
        return 2

    if a.update:
        snap = snapshot(ovl)
        snap["meta"] = {
            "created": datetime.date.today().isoformat(),
            "code_commit": subprocess.run(
                ["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True
            ).stdout.strip(),
            "manuscript_commit": subprocess.run(
                ["git", "-C", ovl, "rev-parse", "--short", "HEAD"], capture_output=True, text=True
            ).stdout.strip(),
            "n_macros": len(snap["macros"]),
            "n_tables_tex": len(snap["tables_tex"]),
            "n_tables_csv": len(snap["tables_csv"]),
        }
        os.makedirs(os.path.dirname(BASELINE), exist_ok=True)
        with open(BASELINE, "w", encoding="utf-8") as fh:
            json.dump(snap, fh, indent=1, sort_keys=True)
            fh.write("\n")
        print(
            f"Baseline written: {snap['meta']['n_macros']} macros, {snap['meta']['n_tables_tex']} LaTeX tables, "
            f"{snap['meta']['n_tables_csv']} csvreader tables -> {os.path.relpath(BASELINE, ROOT)}"
        )
        return 0

    if not os.path.exists(BASELINE):
        print("No baseline yet: run with --update first.")
        return 2
    with open(BASELINE, encoding="utf-8") as fh:
        base = json.load(fh)

    search = [a.manifests_dir] if a.manifests_dir else []
    search += [None, os.path.expanduser("~/Documents/HedgeProject_Archive/manifests")]
    found, missing = {}, []
    for d in COHORT_MANIFESTS:
        name = f"{d}_manifest.csv"
        cands = []
        for root_dir in search:
            cands += (
                [os.path.join(ROOT, d, name)]
                if root_dir is None
                else [os.path.join(root_dir, name), os.path.join(root_dir, d, name)]
            )
        hit = next((c for c in cands if os.path.exists(c)), None)
        if hit:
            found[d] = hit
        else:
            missing.append(f"{d}/{name}")
    if missing:
        print("Missing cohort manifests (needed for sample-size and span macros): " + ", ".join(missing))
        print(
            "Put them in a folder and pass --manifests-dir (or set HBML_MANIFEST_DIR), "
            "e.g. ~/Documents/HedgeProject_Archive/manifests."
        )
        return 2

    tmp = tempfile.mkdtemp(prefix="hbml_baseline_")
    work = os.path.join(tmp, "repo")
    try:
        print(f"Scratch copy: {work}")
        copy_tree(ROOT, work, skip_prefixes=("overleaf",))
        copy_tree(ovl, os.path.join(work, "overleaf"))
        for d in COHORT_MANIFESTS:
            os.makedirs(os.path.join(work, d), exist_ok=True)
            shutil.copy2(found[d], os.path.join(work, d, f"{d}_manifest.csv"))
        pristine = os.path.join(tmp, "pristine")
        copy_tree(work, pristine)
        before = snapshot_csvs(work)

        steps = [s for s in ANALYSIS_STEPS if not (a.quick and s[0] == "analysis/post_review/coverage.py")]
        run_steps(work, steps, "analysis")
        run_steps(work, MANUSCRIPT_STEPS, "manuscript")

        problems = []
        # 1. macros used by the manuscript
        now = macro_values(os.path.join(work, "overleaf"))
        for name, val in base["macros"].items():
            if name not in now:
                problems.append(f"macro \\{name}: no longer defined (baseline {val!r})")
            elif now[name] != val:
                problems.append(f"macro \\{name}: {val!r} -> {now[name]!r}")
        # 2. LaTeX tables
        for rel, digest in base["tables_tex"].items():
            p = os.path.join(work, "overleaf", rel)
            if not os.path.exists(p):
                problems.append(f"{rel}: missing")
            elif tex_digest(p) != digest:
                problems.append(f"{rel}: content differs from baseline")
        # 3. csvreader tables (inputs; must be unchanged)
        for rel, digest in base["tables_csv"].items():
            p = os.path.join(work, "overleaf", rel)
            if not os.path.exists(p) or file_digest(p) != digest:
                problems.append(f"{rel}: differs from baseline")
        # 4. CSVs rewritten by the analysis steps
        after = snapshot_csvs(work)
        worst = (0.0, 0.0)
        n_rewritten = 0
        for rel, digest in sorted(after.items()):
            if before.get(rel) == digest:
                continue
            n_rewritten += 1
            old = os.path.join(pristine, rel)
            if not os.path.exists(old):
                problems.append(f"{rel}: new file written by the pipeline")
                continue
            ok, wa, wr, msg = compare_csv(old, os.path.join(work, rel))
            if wa is not None:
                worst = (max(worst[0], wa), max(worst[1], wr))
            if not ok:
                problems.append(f"{rel}: {msg}")

        print(
            f"\nCompared {len(base['macros'])} manuscript macros, {len(base['tables_tex'])} LaTeX tables, "
            f"{len(base['tables_csv'])} csvreader tables and {n_rewritten} regenerated CSVs "
            f"(largest CSV difference: abs {worst[0]:.2g}, rel {worst[1]:.2g})."
        )
        if problems:
            print(f"BASELINE MISMATCH ({len(problems)}):")
            for p in problems[:200]:
                print("  " + p)
            return 1
        print("OK: every number, table and macro in the manuscript reproduces the baseline.")
        return 0
    finally:
        if a.keep:
            print(f"(kept {tmp})")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
