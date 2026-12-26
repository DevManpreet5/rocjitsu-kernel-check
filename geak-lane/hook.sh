# Sourced by ../measure.sh when GEAK_CPU_LANE is 1 or timing. Uses its variables TASK_DIR, RUN, MEASURE_TIMEOUT, reuse.
#   GEAK_CPU_LANE=1       a kernel that FAILS on the CPU never reaches the GPU; every other one gets GEAK's normal full GPU test.
#   GEAK_CPU_LANE=timing  as 1, and a kernel that PASSES on the CPU is only timed on the GPU at first. If it is fast enough to be kept,
#                         GEAK's full GPU test still runs (it reuses the timing just made). UNCLEAR always gets the full GPU test.
# Returns 0: go on with the full GPU test.  Returns 1: the result line was printed, nothing more to do.
cpu_lane_before_gpu() {
  local d; d="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  python3 "$d/lane.py" "$TASK_DIR" > "$RUN/.cpu_lane.log" 2>&1 < /dev/null
  local rc=$?
  if [ $rc -eq 1 ] && grep -q '^CPU fast lane.*: FAIL' "$RUN/.cpu_lane.log"; then
    cp "$RUN/.cpu_lane.log" "$RUN/.measure.log"
    [ -n "${MEASURE_NATIVE_RC_FILE:-}" ] && echo 1 > "$MEASURE_NATIVE_RC_FILE"
    echo "STATUS=0 SPEEDUP= CLEAN= SINGLE=0"; return 1
  fi
  [ "$GEAK_CPU_LANE" = timing ] && [ $rc -eq 0 ] || return 0
  # Passed on the CPU: time it. ut_driver.py calls a run with only some gates "partial" (exit 1), so the number is read from its report.
  local t0; t0="$(date +%s)"
  ( timeout "$MEASURE_TIMEOUT" python3 "$d/warm.py" "$TASK_DIR" 201>&- ) >> "$RUN/.cpu_lane.log" 2>&1 < /dev/null      # compile first, else GEAK may time everything twice
  ( timeout "$MEASURE_TIMEOUT" python3 "$1/run_task_entry.py" "$TASK_DIR" unittest.py --gates timing,restore 201>&- ) > "$RUN/.measure.log" 2>&1
  local r; r="$(python3 - "$TASK_DIR/run/ut_report.json" "${KEEP_THRESHOLD:-1.045}" "$t0" "${LANE_KEEP_ABOVE:-0}" <<'PY'
import json, sys
try:
    p, thr, t0 = sys.argv[1], max(float(sys.argv[2]), float(sys.argv[4])), float(sys.argv[3])      # GEAK keeps a kernel only above the threshold and above the best so far
    d = json.load(open(p)); t = d["gates"]["timing"]; s = float(t["weighted_speedup"])
    fresh = float(d["started"]) >= t0          # the report of this run, not an older one
    print(s if t["status"] == "pass" and fresh and 0 < s < thr * 0.98 else "")          # 2 % below the limit and nearer: full test
except Exception:
    print("")
PY
)"
  if [ -n "$r" ]; then
    { echo; cat "$RUN/.cpu_lane.log"; echo "GPU: timing only. $r x is below what GEAK would keep (threshold ${KEEP_THRESHOLD:-1.045}, best so far ${LANE_KEEP_ABOVE:-none}), so the full GPU test was not run."; } >> "$RUN/.measure.log"
    [ -n "${MEASURE_NATIVE_RC_FILE:-}" ] && echo 0 > "$MEASURE_NATIVE_RC_FILE"
    echo "STATUS=1 SPEEDUP=$r CLEAN= SINGLE=0"; return 1
  fi
  reuse=(--reuse); return 0
}
