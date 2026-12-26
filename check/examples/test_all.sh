#!/bin/bash
# runs the compare command on every example: good_* must PASS, bad_* must FAIL. JOBS = how many at once. Extra arguments go to check.py, for example triton=3.9.0
. "$(dirname "$(readlink -f "$0")")/../../scripts/env.sh"; cd "$RJ/check/examples"; export RJ O=$RJ/logs/check_examples.txt; : > $O
ls good*.py bad*.py | xargs -P ${JOBS:-3} -I{} bash -c 'r=$("$RJ/check/check.sh" good.py {} driver.py '"$*"' 2>&1); c=$?; case {} in good*) w=0;; *) w=1;; esac; [ $c = $w ] && k=as_expected || k=UNEXPECTED; printf "%s {}: %s\n\n" "$k" "$r" >> "$O"'
cat $O; echo "$(grep -c ^as_expected $O) as expected, $(grep -c ^UNEXPECTED $O) not"; ! grep -q ^UNEXPECTED $O
