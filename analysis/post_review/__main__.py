"""Dispatcher: python -m analysis.post_review <name> [args]  (same as python -m analysis.post_review.<name> [args])."""
import runpy
import sys

NAMES = ('calibration', 'compact_pool', 'comparisons', 'coverage', 'detector', 'detector_variants', 'devmix',
         'devmix_robust', 'errors_cost', 'provenance', 'windows_anchored', 'windows_gaps')

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in NAMES:
        sys.exit("usage: python -m analysis.post_review <" + "|".join(NAMES) + "> [args]")
    name = sys.argv[1]
    sys.argv = [f"analysis.post_review.{name}"] + sys.argv[2:]
    runpy.run_module(f"analysis.post_review.{name}", run_name="__main__", alter_sys=True)
