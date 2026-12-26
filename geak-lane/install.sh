#!/bin/bash
# install.sh GEAK_DIR : puts the CPU fast lane into a GEAK V5 checkout. It stays off until GEAK_CPU_LANE is set. See README.md.
set -e; here=$(dirname "$(readlink -f "$0")"); R=$(dirname "$here"); G=$(readlink -f "$1"); D=$G/geakx/stages/optimize/cpu_lane
[ -f "$G/geakx/stages/optimize/measure.sh" ] || { echo "no GEAK V5 checkout in $G"; exit 1; }
[ ! -e "$D" ] || { echo "$D exists already"; exit 1; }
patch -p1 --dry-run -s -d "$G" < "$here/geak.patch"
mkdir -p "$D/checker"; cp "$here"/{README.md,geak.patch,geak_driver.py,hook.sh,lane.py,warm.py} "$D/"
cp "$R"/check/{check,runner,barrier}.py "$R"/scripts/{sandbox,ldscheck}.py "$R/scripts/limit.sh" "$R"/configs/gfx9{42,50}_waw.json "$D/checker/"
SP=$(echo "$R"/venv/lib/python3*/site-packages); A=$R/third_party/aiter
cat > "$D/lane.env" <<X
# where things are on THIS machine (values already set in the environment win)
KC_ROOT=$R
KC_PYTHON=$R/venv/bin/python
KC_ROCJITSU=$SP/_rocm_sdk_devel/bin/rocjitsu
KC_TRITON=$R/tritons/${TRITON:-3.8.0}
KC_PYTHONPATH=$A:$A/aiter/jit/utils
KC_READ=$A
AITER_TRITON_ONLY=1
LANE_ARCH=gfx950
LANE_TIMEOUT=300
LANE_MEM=9G
X
patch -p1 -s -d "$G" < "$here/geak.patch"; echo "installed in $D; check the paths in lane.env"
