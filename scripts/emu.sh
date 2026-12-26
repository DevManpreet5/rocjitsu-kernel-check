#!/bin/bash
# emu.sh ARCH TRITON SCRIPT.py [VAR=value ..] [-- args] : run a Python script in the sandbox and the emulator, with the race detector on
#   ARCH    gfx942 (MI300X) or gfx950 (MI350X, MI355X)
#   TRITON  a folder below tritons/ (for example 3.8.0), or "venv" for the Triton installed in venv/
#   Scripts that import aiter find it in third_party/aiter.
# Settings: MEM=10G  CPUS=0-3  KEEP=1 (keep the compiled kernels and the full log)  RACE=0 (detector off)
# Prints the script's own output, then "exit code" and the number of race reports. Emulator times mean nothing.
. "$(dirname "$(readlink -f "$0")")/env.sh"
[ $# -ge 3 ] || { sed -n '2,8p' "$0"; exit 64; }
a=$1; tv=$2; s=$(readlink -f "$3") || exit 66; shift 3; E=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do E+=("$1"); shift; done; shift
P=; [ "$tv" = venv ] || { P=$RJ/tritons/$tv; [ -d "$P" ] || { echo "no Triton in $P"; exit 66; }; }
R=$(dirname "$s"); [ -d "$RJ/third_party" ] && R=$R:$RJ/third_party; A=$RJ/third_party/aiter; [ -d "$A" ] && P=${P:+$P:}$A:$A/aiter/jit/utils
c=$RJ/configs/${a}_race.json; [ "$RACE" = 0 ] && c=$RJ/configs/$a.json
D=$(mktemp -d "$RJ/tmp/sbx/r.XXXXXX") || exit 1
SBX_READ=$R PYTHONPATH=$P "$RJ/scripts/limit.sh" "${MEM:-10G}" $LOW python "$RJ/scripts/sandbox.py" "$D" env AITER_TRITON_ONLY=1 "${E[@]}" \
  "$(which rocjitsu)" --config "$c" -- "$RJ/venv/bin/python" "$s" "$@" > "$D/out.txt" 2>&1; rc=$?
# leave out the race reports and the C compiler's warnings; both are in out.txt with KEEP=1
awk '/^RACE/{r=1} !r&&!/^\[rocjitsu\]|^[ \t]*$|^In file included|^ +from \/|: (warning|note): |^ *[0-9]* \|/{print} /^END_RACE/{r=0}' "$D/out.txt" | tail -n "${TAIL:-12}" | cut -c1-330
echo "exit code $rc, race reports: $(grep -ac '^RACE' "$D/out.txt")"
if [ -n "$KEEP" ]; then echo "kept in $D"; else rm -r -- "$D"; fi
exit $rc
