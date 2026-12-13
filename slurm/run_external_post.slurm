#!/bin/bash
#SBATCH --job-name=hbml_ext_post
#SBATCH --partition=LocalQ
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/ext_post_%j.out
#SBATCH --error=slurm_logs/ext_post_%j.err

set -euo pipefail
mkdir -p slurm_logs
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

PY="./hedge-env/bin/python3"
[ -x "$PY" ] || PY="python3"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export FAST_ENGINE_DEVICE="cpu"

DATASET="${DATASET:-hall}"
echo "=== [1/2] Post-processing $DATASET conditions ==="
"$PY" -m simulation.run_postprocess_chunk --dataset "$DATASET" --all --no_plot_ceg

echo "=== [2/2] Running self-contained external cohort report for $DATASET ==="
"$PY" -m analysis.evaluate_external_cohort --dataset "$DATASET"

mkdir -p "external_results/${DATASET}"
mv Outputs/external/"${DATASET}"/* "external_results/${DATASET}/"
echo "Moved external cohort results to external_results/${DATASET}/"

echo "=== Finished $DATASET external evaluation at $(date) ==="
