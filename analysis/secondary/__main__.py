"""Dispatcher: python -m analysis.secondary <name> [args]  (same as python -m analysis.secondary.<name> [args])."""
import runpy
import sys

NAMES = ('seed_stability', 'retrain_cadence', 'population_models')

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in NAMES:
        sys.exit("usage: python -m analysis.secondary <" + "|".join(NAMES) + "> [args]")
    name = sys.argv[1]
    sys.argv = [f"analysis.secondary.{name}"] + sys.argv[2:]
    runpy.run_module(f"analysis.secondary.{name}", run_name="__main__", alter_sys=True)
