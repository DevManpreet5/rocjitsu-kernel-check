#!/bin/bash
# check.sh TAG [M N K] : run one kernel from build/ in the emulator with the race detector on and print one verdict line
. "$(dirname "$(readlink -f "$0")")/env.sh"; cd "$RJ"
log=logs/check_$(echo "$*" | tr ' ' _).log
timeout 300 $LOW rocjitsu --config configs/gfx942_race.json -- python scripts/run_kernel.py "$@" > $log 2>&1; rc=$?; races=$(grep -c '^RACE' $log)
case $rc in 0) o=output-ok;; 2) o=WRONG-OUTPUT;; 3) o=GPU-FAULT;; 4) o=PAST-END-WRITE;; 124) o=TIMEOUT;; *) o=CRASH-rc$rc;; esac
v=PASS; { [ $rc -ne 0 ] || [ $races -ne 0 ]; } && v=FAIL
printf '%-4s %-18s %-10s %-14s races=%-3s %s\n' $v "$1" "${*:2}" $o $races "$(grep -oE 'past_end_writes=[0-9]+' $log)"
