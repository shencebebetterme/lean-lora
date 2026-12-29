#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if (( $# > 1 )) || [[ $# == 1 && $1 != "--peft" ]]; then
    echo "Usage: scripts/check.sh [--peft]" >&2
    exit 2
fi
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
lake --wfail build
lake env lean -DwarningAsError=true tests/Examples.lean
lake env lean -DwarningAsError=true tests/Audit.lean
lake env leanchecker Lora.Algebra Lora.Merge Lora.Check Lora.Rounding Lora.Wire Lora.Replay Lora.Peft Lora.Mixed Lora Main
"${PYTHON:-python3}" tests/check.py
"${PYTHON:-python3}" tests/words.py
"${PYTHON:-python3}" tests/bundles.py
"${PYTHON:-python3}" -S tests/mixed.py

tmp=$(mktemp -d)
trap 'rm -f "$tmp/Replay.lean" "$tmp/Tampered.lean" "$tmp/rejected.log"; rmdir "$tmp"' EXIT
for case in examples/*/case.json examples/half/observed.json examples/bad/{scale,hidden-weight}.json; do
    echo "Replaying $case"
    .lake/build/bin/lora --emit-lean "$case" > "$tmp/Replay.lean"
    lake env lean -DwarningAsError=true "$tmp/Replay.lean"
done
.lake/build/bin/lora --emit-lean examples/linear/case.json > "$tmp/Replay.lean"
sed 's/  claimedScale := .*/  claimedScale := mkRat (71) 1/' "$tmp/Replay.lean" > "$tmp/Tampered.lean"
if lake env lean -DwarningAsError=true "$tmp/Tampered.lean" >"$tmp/rejected.log" 2>&1; then
    echo "Modified coefficient unexpectedly accepted" >&2
    exit 1
fi
grep -q 'decide' "$tmp/rejected.log" || { cat "$tmp/rejected.log" >&2; exit 1; }
echo "The kernel rejected the altered scale."
if [[ ${1:-} == "--peft" ]]; then
    "${PYTHON:-python3}" scripts/capture.py
    "${PYTHON:-python3}" scripts/capture_mixed.py
fi
