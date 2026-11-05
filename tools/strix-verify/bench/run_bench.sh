#!/usr/bin/env bash
# The basal-bench runs of the strix parity report, one after another (one GPU job at a time), then the comparison.
#
#   ./run_bench.sh          # ~1.5 h on the 8060S; answers in $OUT/<prefix>.<mode>.json, logs in $OUT/logs
#
#   1. u32: basal-bench as shipped (its own measure(), timings included), eager then strix, 32 items per call
#   2. u1:  the same with one item per call (BENCH_CHUNK=1), no timings
#   3. f32: strix of $FORK (this branch), 32 items per call, no timings
#
# Runs 1 and 2 use the basal installed in $PY's environment (for the report: upstream 2.5.3); run 3 puts $FORK first
# on PYTHONPATH. Items come from $CASES (basal-run case lines) through make_items.py, once.
#
# Env: PY, MODEL, CASES, OUT, FORK.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${PY:-$HOME/basal-env/bin/python}
MODEL=${MODEL:-$HOME/.cache/huggingface/hub/models--Remek--basal-2.0-4.5B/snapshots/e5ba9149760d99b73b1963d8e0ccf948b58afacb}
CASES=${CASES:-$HOME/strix-verify/cases-test.jsonl}
OUT=${OUT:-$HOME/strix-verify/bench}
FORK=${FORK:-$(cd "$HERE/../../.." && pwd)}
export HF_HUB_OFFLINE=1

mkdir -p "$OUT/logs"
cd "$OUT" || exit 1
[ -f items-test.jsonl ] || "$PY" "$HERE/make_items.py" "$CASES" items-test.jsonl || exit 1
ARGS=(--model "$MODEL" --questions items-test.jsonl --n 2000)

echo "== 1. basal-bench as shipped, eager and strix, 32 items per call"
"$PY" "$HERE/bench_dump.py" u32 "${ARGS[@]}" --modes eager strix --out u32-summary.json > logs/u32.log 2>&1 || echo "FAILED u32"
grep -A4 '^mode' logs/u32.log
echo "== 2. one item per call, eager and strix"
BENCH_CHUNK=1 BENCH_NOTIME=1 "$PY" "$HERE/bench_dump.py" u1 "${ARGS[@]}" --modes eager strix > logs/u1.log 2>&1 || echo "FAILED u1"
grep -A4 '^mode' logs/u1.log
echo "== 3. strix of $FORK, 32 items per call"
PYTHONPATH=$FORK BENCH_NOTIME=1 "$PY" "$HERE/bench_dump.py" f32 "${ARGS[@]}" --modes strix > logs/f32.log 2>&1 || echo "FAILED f32"
grep -A3 '^mode' logs/f32.log
echo "== pairwise"
"$PY" "$HERE/compare.py" u32.eager.json u32.strix.json u1.eager.json u1.strix.json f32.strix.json
