#!/bin/sh
set -eu
PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$PROJECT_ROOT/artifacts}"
required="
$ARTIFACT_ROOT/checkpoints/cc3dvg_scanrefer_pv_single_seed111.pth
$ARTIFACT_ROOT/cache/pv_single_scanrefer/validation/manifest.json
$ARTIFACT_ROOT/cache/cc3dvg/selector_val.pth
$ARTIFACT_ROOT/cache/cc3dvg/localizer_val.pth
"
missing=0
for path in $required; do
  if [ ! -e "$path" ]; then
    echo "MISSING: $path" >&2
    missing=1
  else
    echo "FOUND: $path"
  fi
done
if [ "$missing" -ne 0 ]; then
  echo "Place licensed datasets/checkpoints/caches as documented in README.md." >&2
  exit 2
fi
echo "Artifact layout is complete. Checkpoint and cache-structure validation occurs during evaluation."

