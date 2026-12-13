"""simulation/run_postprocess_chunk.py — Chunk-Executable Post-Processing for SLURM Batch Jobs.

Runs Stage 2 post-processing (HBML weights, regrets, Clarke Error Grids)
on individual experimental conditions (0-23) or all completed conditions.

Usage Examples:
---------------
  # Post-process a single condition by array index (0-23):
  python3 -m simulation.run_postprocess_chunk --condition_idx 0

  # On SLURM, see slurm/run_external_post.slurm and slurm/rerun_all_cached_post.slurm.

  # Post-process all conditions that have completed simulations:
  python3 -m simulation.run_postprocess_chunk --all_completed
"""

import os
import sys
import glob
import argparse
import subprocess

from simulation.run_simulation_chunk import build_condition_registry, is_patient_complete, get_patient_id


def process_condition(cond, overwrite=False, plot_ceg=True):
    cond_dir = cond["output_dir"]
    ds = cond["dataset"]
    
    if not os.path.exists(cond_dir):
        print(f"[Skip] Directory does not exist: {cond_dir}")
        return False
        
    print("=" * 80)
    print(f"Post-processing condition [{cond['condition_idx']}]: {ds} | Horizon: {cond['horizon_str']}hr | Context: {cond['context_str']}hr")
    print(f"Directory: {cond_dir}")
    print("=" * 80)
    
    cmd = [
        sys.executable, "-m", "analysis.process_results",
        "--output_dir", cond_dir,
        "--data_dir", f"./{ds}",
        "--adaptive_eta",
        "--update_loss_type", "mse",
        "--norm_type", "ratio",
        "--advanced_methods",
    ]
    if overwrite:
        cmd.append("--overwrite")
    if plot_ceg:
        cmd.append("--plot_ceg")
        
    res = subprocess.run(cmd)
    if res.returncode == 0:
        print(f"✓ Condition [{cond['condition_idx']}] post-processing completed successfully.")
        return True
    else:
        print(f"✗ Condition [{cond['condition_idx']}] post-processing failed with exit code {res.returncode}.")
        return False


def main():
    parser = argparse.ArgumentParser(description="Run post-processing in chunks for SLURM batch jobs.")
    parser.add_argument("--condition_idx", type=int, default=None, help="Condition index to process. Auto-detects SLURM_ARRAY_TASK_ID.")
    parser.add_argument("--dataset", type=str, default=None, help="Optional dataset name (e.g. ohiot1dm) to scope condition indices.")
    parser.add_argument("--all_completed", action="store_true", default=False, help="Process all conditions where all simulations are finished.")
    parser.add_argument("--all", action="store_true", default=False, help="Process all conditions for the selected dataset(s).")
    parser.add_argument("--overwrite", action="store_true", default=True, help="Overwrite existing post-processed files.")
    parser.add_argument("--no_plot_ceg", action="store_false", dest="plot_ceg", default=True, help="Disable CEG plotting.")
    args = parser.parse_args()

    ds_scope = [args.dataset] if (args.dataset and args.dataset != "all") else None
    registry = build_condition_registry(datasets=ds_scope)

    cond_idx = args.condition_idx
    if cond_idx is None and "SLURM_ARRAY_TASK_ID" in os.environ:
        try:
            cond_idx = int(os.environ["SLURM_ARRAY_TASK_ID"])
            print(f"[SLURM] Detected SLURM_ARRAY_TASK_ID={cond_idx}")
        except ValueError:
            pass

    if cond_idx is not None:
        if 0 <= cond_idx < len(registry):
            process_condition(registry[cond_idx], overwrite=args.overwrite, plot_ceg=args.plot_ceg)
        else:
            print(f"[Error] Invalid condition index {cond_idx}.")
            sys.exit(1)
    elif args.all_completed:
        for cond in registry:
            ds = cond["dataset"]
            csv_files = [
                f for f in sorted(glob.glob(os.path.join(ds, "*.csv")))
                if os.path.basename(f) != f"{ds}.csv" and not os.path.basename(f).endswith("_manifest.csv")
            ]
            complete = all(is_patient_complete(cond["output_dir"], get_patient_id(f), cond=cond) for f in csv_files)
            if complete and csv_files:
                process_condition(cond, overwrite=args.overwrite, plot_ceg=args.plot_ceg)
            else:
                print(f"[Pending] Condition [{cond['condition_idx']}] not yet complete, skipping post-processing.")
    elif args.all:
        from concurrent.futures import ThreadPoolExecutor
        import pandas as pd
        workers = min(8, max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 4))))
        if workers > 1:
            print(f"[Batch] Running all {len(registry)} conditions across {workers} workers...")
            with ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(lambda c: process_condition(c, overwrite=args.overwrite, plot_ceg=args.plot_ceg), registry))
        else:
            for cond in registry:
                process_condition(cond, overwrite=args.overwrite, plot_ceg=args.plot_ceg)
        # Consolidate race-free per-condition rmse.csv and maxae.csv into dataset-level files
        for ds in sorted({c["dataset"] for c in registry}):
            for metric in ("rmse", "maxae"):
                parts = sorted(glob.glob(os.path.join("Outputs", ds, "h-*", "context-*", f"{metric}.csv")))
                if parts:
                    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
                    dedup_cols = [c for c in ["dataset", "horizon", "context", "eta", "model", "id"] if c in df.columns]
                    df = df.drop_duplicates(subset=dedup_cols, keep="last")
                    df.to_csv(os.path.join("Outputs", ds, f"{metric}.csv"), index=False)
    else:
        print("Please specify --condition_idx <0-23>, --all_completed, or --all.")


if __name__ == "__main__":
    main()
