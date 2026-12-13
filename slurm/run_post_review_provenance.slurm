#!/bin/bash
#SBATCH --job-name=hbml_post_review_prov
#SBATCH --partition=LocalQ
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/post_review_prov_%j.out
#SBATCH --error=slurm_logs/post_review_prov_%j.err

# ==============================================================================
# Post-review plan Sections 10.1-10.2: reconciliation of the MetaboNet releases with the original
# source files, and horizon alignment (implementation details: plan Section 12, 1 Dec 2026 entry).
#
# COHORTS (default "azt1d brist1d") are reconciled one after the other; each looks for exactly one
# .zip in <cohort>/ (OhioT1DM: set OHIO_SOURCE to its XML directory or zip and add ohiot1dm).
# Writes external_results/post_review/s10_prov_*.csv and RUN_PROV.txt. No git commit or push.
#
#   sbatch slurm/run_post_review_provenance.slurm
#   COHORTS=ohiot1dm OHIO_SOURCE=ohiot1dm_original sbatch slurm/run_post_review_provenance.slurm
# ==============================================================================

set -euo pipefail
mkdir -p slurm_logs
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" FAST_ENGINE_DEVICE="cpu"
PY="./hedge-env/bin/python3"
[ -x "$PY" ] || PY="python3"
OUT=external_results/post_review
COHORTS="${COHORTS:-azt1d brist1d}"
mkdir -p "$OUT"

{
echo "job: ${SLURM_JOB_ID:-none}  host: $(hostname)  submit_dir: $(pwd)  cohorts: $COHORTS"
echo "git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)  dirty: $(git status --porcelain 2>/dev/null | grep -v '^??' | wc -l) tracked files modified"
echo "plan sha256: $(sha256sum analysis_plans/post_review_analysis_plan_2026-11-28.md | cut -d' ' -f1)"
echo "start: $(date -Is)"
} | tee -a "$OUT/RUN_PROV.txt"

"$PY" tests/test_post_review_synthetic.py

for c in $COHORTS; do
    if [ "$c" = "ohiot1dm" ]; then
        SRC="${OHIO_SOURCE:?set OHIO_SOURCE to the OhioT1DM XML directory or zip}"
    else
        n=$(ls -1 "$c"/*.zip 2>/dev/null | wc -l)
        [ "$n" -eq 1 ] || { echo "ERROR: expected exactly one .zip in $c/ (found $n)" >&2; exit 1; }
        SRC=$(ls -1 "$c"/*.zip)
    fi
    echo "source $c: $SRC sha256 $( [ -f "$SRC" ] && sha256sum "$SRC" | cut -d' ' -f1 || echo directory)" | tee -a "$OUT/RUN_PROV.txt"
    echo "=== $c ($(date)) ==="
    "$PY" -m analysis.post_review provenance --cohort "$c" --source "$SRC" --out "$OUT"
    for f in "s10_prov_readings_$c" "s10_prov_targets_$c" "s10_prov_alignment_$c" "s10_prov_participant_$c" s10_prov_rescore s10_prov_summary; do
        [ -s "$OUT/$f.csv" ] || { echo "ERROR: $OUT/$f.csv was not written." >&2; exit 1; }
    done
done
echo "end: $(date -Is)" | tee -a "$OUT/RUN_PROV.txt"
