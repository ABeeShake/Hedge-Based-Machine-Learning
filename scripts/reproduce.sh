#!/bin/bash
# reproduce.sh -- thin wrapper around the Makefile (kept so existing instructions still work).
#
#   bash reproduce.sh --tables-only   # = make test check manuscript   (locked CSVs -> macros/tables; seconds)
#   bash reproduce.sh --skip-sim      # = make test paper              (Outputs/ forecasts -> everything)
#   bash reproduce.sh                 # = make test all                (raw data -> simulation -> everything; VM scale)
#
# Run `make help` for one target per paper figure and table.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODE=all
for arg in "$@"; do
    case "$arg" in
        --tables-only|--skip-process) MODE=tables ;;
        --skip-sim) MODE=paper ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done
case "$MODE" in
    tables) make test check manuscript ;;
    paper)  make test paper ;;
    all)    make test all ;;
esac
