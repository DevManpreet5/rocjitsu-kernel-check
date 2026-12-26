#!/bin/bash
# check.sh ORIGINAL.py CHANGED.py [DRIVER.py] [arch=gfx950] : PASS / FAIL / UNCLEAR with the reason. See check.py
. "$(dirname "$(readlink -f "$0")")/../scripts/env.sh"; exec python "$RJ/check/check.py" "$@"
