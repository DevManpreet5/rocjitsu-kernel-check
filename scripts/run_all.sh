#!/bin/bash
# run_all.sh : a small matmul and its copies with planted bugs. "matmul" and "matmul_reasm" must PASS, all others must FAIL
. "$(dirname "$(readlink -f "$0")")/env.sh"; cd "$RJ"
$LOW python scripts/compile_triton.py > logs/compile.log 2>&1 || { tail logs/compile.log; exit 1; }
scripts/check.sh matmul 64 64 64
for t in matmul matmul_reasm matmul_xf32 matmul_nobarrier{0..4} matmul_nowait matmul_wrong matmul_oob matmul_overrun matmul_groups; do scripts/check.sh $t 50 70 90; done
