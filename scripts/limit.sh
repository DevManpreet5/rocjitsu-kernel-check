#!/bin/bash
# limit.sh SIZE cmd... : run cmd with its own memory limit, inside one shared limit for all runs (TOTAL_MEM, default 40G). Needs systemd.
systemctl --user set-property --runtime rjcheck.slice MemoryMax=${TOTAL_MEM:-40G} MemorySwapMax=0 2>/dev/null; s=$1; shift
exec systemd-run --user --scope --quiet --collect --slice=rjcheck.slice -p MemoryMax=$s -p MemorySwapMax=0 -- "$@"
