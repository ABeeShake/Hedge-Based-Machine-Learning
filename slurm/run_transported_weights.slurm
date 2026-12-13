#!/bin/bash
#SBATCH --job-name=hbml_transport_w
#SBATCH --partition=LocalQ
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/transported_weights_%j.out
#SBATCH --error=slurm_logs/transported_weights_%j.err

# ==============================================================================
# Exploratory (post-lock) fixed-weight comparison: weights transported between cohorts and
# per-participant weights frozen after one day, against online HBML (Supplementary Table
# tab:transported_weights; manuscript macros \TWN...).
#
# Reads cached Engine v2.3 full-history forecasts for weinstock, cgmacros, hall and dubosson from
# Outputs/<dataset>/h-*hr/context-fullhr/forecasts/. It does NOT run on azt1d, ohiot1dm or brist1d:
# the pre-registration excludes exploratory analyses on those cohorts.
#
#   1. checks that full-history forecasts exist for each cohort (stops if any is missing,
#      instead of silently dropping it);
#   2. analysis/analyze_transported_weights.py
#        -> overleaf/tables/transported_weights_summary.csv, transported_weights_fitted.csv
#   3. manuscript/generate_results_macros.py
#        -> overleaf/tables/table_transported_weights.tex and the \TWN... / \TWDiff... macros
#
# No git commit or push. Safe to rerun: every step overwrites its own outputs.
#
# Submit from the HedgeProject root:
#   sbatch slurm/run_transported_weights.slurm
# ==============================================================================

set -euo pipefail
mkdir -p slurm_logs
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export FAST_ENGINE_DEVICE="cpu"

PY="./hedge-env/bin/python3"
[ -x "$PY" ] || PY="python3"

COHORTS="weinstock,cgmacros,hall,dubosson"
N_BOOT="${N_BOOT:-5000}"

echo "=============================================================================="
echo "SLURM Job ID:       ${SLURM_JOB_ID:-}"
echo "Cohorts:            $COHORTS"
echo "Bootstrap resamples: $N_BOOT"
echo "Python interpreter: $PY"
echo "Start time:         $(date)"
echo "=============================================================================="

echo "=== [1/3] Checking cached full-history forecasts ==="
missing=0
for ds in ${COHORTS//,/ }; do
    for h in half 2 5; do
        d="Outputs/$ds/h-${h}hr/context-fullhr/forecasts"
        n=$(ls -1 "$d" 2>/dev/null | grep -c "_forecasts.csv$" || true)
        echo "  $d: $n participant forecast files"
        if [ "$n" -eq 0 ]; then
            missing=1
        fi
    done
done
if [ "$missing" -eq 1 ]; then
    echo "ERROR: full-history forecasts are missing for at least one cohort/horizon (see above)." >&2
    echo "Sync or recompute them before running this job." >&2
    exit 1
fi

echo "=== [2/3] analysis/analyze_transported_weights.py ($(date)) ==="
"$PY" -m analysis.analyze_transported_weights --cohorts "$COHORTS" --n_boot "$N_BOOT"
for f in overleaf/tables/transported_weights_summary.csv overleaf/tables/transported_weights_fitted.csv; do
    if [ ! -s "$f" ]; then
        echo "ERROR: $f was not written." >&2
        exit 1
    fi
done
echo "Rows in summary: $(($(wc -l < overleaf/tables/transported_weights_summary.csv) - 1))"

echo "=== [3/3] manuscript/generate_results_macros.py ($(date)) ==="
"$PY" -m manuscript.generate_results_macros
if grep -q "TWNTransport}{\[pending\]}" overleaf/sections/generated_macros.tex; then
    echo "ERROR: transported-weight macros are still [pending]." >&2
    exit 1
fi
grep -E "newcommand\{\\\\TWN(Transport|Personal)(Better|Worse)?\}" overleaf/sections/generated_macros.tex || true

echo "=============================================================================="
echo "Transported-weights analysis completed at $(date)"
echo "Copy back: overleaf/tables/transported_weights_*.csv, overleaf/tables/table_transported_weights.tex,"
echo "           overleaf/sections/generated_macros.tex"
echo "=============================================================================="
