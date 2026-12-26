#!/bin/bash
# prebuild.sh build|move|check ... : see README.md. Settings come from the environment: PYTHON, TRITON (folder with the Triton to use, optional), VLLM_SRC, ROCJITSU (only for "check" without a GPU)
set -e; here=$(dirname "$(realpath "$0")"); [ -n "$TRITON" ] && export PYTHONPATH=$TRITON${PYTHONPATH:+:$PYTHONPATH}; run=()
[ "$1" = check ] && [ -n "$ROCJITSU" ] && run=($ROCJITSU --)
exec "${run[@]}" "${PYTHON:-python3}" "$here/prebuild.py" "$@"
