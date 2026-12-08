"""ExpMethods/paths.py -- every filesystem location the pipeline reads or writes, in one place.

All locations are relative to the repository root, except the manuscript repository, which may live
elsewhere (``overleaf/`` is a separate git repository). Set ``HBML_OVERLEAF_DIR`` to point at it, e.g.

    HBML_OVERLEAF_DIR=~/papers/hbml-manuscript make manuscript

Stdlib only, so it can be imported by any script before anything else.
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Simulation inputs and outputs
OUTPUTS_DIR = os.path.join(ROOT, "Outputs")

# Locked result files that are committed with the code
EXT_RESULTS_DIR = os.path.join(ROOT, "external_results")
POST_REVIEW_DIR = os.path.join(EXT_RESULTS_DIR, "post_review")
VALIDATION_DIR = os.path.join(ROOT, "validation_results")
LOSS_RESULTS_DIR = os.path.join(ROOT, "loss_results")
FS_COMPARISON_DIR = os.path.join(ROOT, "fs_comparison")

# Manuscript repository (tables, macros and figures are written into it)
OVERLEAF_DIR = os.path.abspath(
    os.path.expanduser(os.environ.get("HBML_OVERLEAF_DIR") or os.path.join(ROOT, "overleaf"))
)
TABLES_DIR = os.path.join(OVERLEAF_DIR, "tables")
SECTIONS_DIR = os.path.join(OVERLEAF_DIR, "sections")
IMAGES_DIR = os.path.join(OVERLEAF_DIR, "images")
MAIN_TEX = os.path.join(OVERLEAF_DIR, "main.tex")
