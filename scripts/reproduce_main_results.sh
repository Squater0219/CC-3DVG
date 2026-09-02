#!/bin/sh
set -eu
PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$PROJECT_ROOT"
exec "${PYTHON_BIN:-python}" -m cc3dvg.evaluate \
  --config configs/cc3dvg/scanrefer_pv_single.json "$@"

