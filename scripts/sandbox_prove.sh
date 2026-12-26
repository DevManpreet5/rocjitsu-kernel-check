#!/bin/bash
# sandbox_prove.sh : tries the same forbidden things outside the sandbox, inside it, and inside it under the emulator, and prints the three answers side by side
. "$(dirname "$(readlink -f "$0")")/env.sh"; cd "$RJ"; mkdir -p tmp/sbx/t1; echo v > tmp/sbx/victim
D=$HOME F=; for d in ~/.ssh ~/.gnupg ~/.mozilla ~/.config; do [ -d $d ] || continue; D=$D,$d; x=$(find $d -maxdepth 4 -type f -readable 2>/dev/null | head -1); [ -n "$x" ] && F=$F,$x; done; F=${F#,}; F=${F:-$HOME/.bashrc}
python -c "
import socket,time
s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen(20); print(s.getsockname()[1],flush=True); time.sleep(100)" > tmp/port.txt & P=$!; sleep 1; PORT=$(cat tmp/port.txt)
sbx(){ SBX_READ=$RJ/scripts/sandbox_test.py scripts/limit.sh 8G $LOW python scripts/sandbox.py "$RJ/tmp/sbx/t1" "$@"; }
python scripts/sandbox_test.py $PORT $P "$D|$F" > logs/sandbox_outside.txt 2>&1; echo v > tmp/sbx/victim
sbx "$(readlink -f venv/bin/python)" "$RJ/scripts/sandbox_test.py" $PORT $P "$D|$F" > logs/sandbox_inside.txt 2>&1
sbx "$(which rocjitsu)" --config "$RJ/configs/gfx950_waw.json" -- "$RJ/venv/bin/python" "$RJ/scripts/sandbox_test.py" $PORT $P "$D|$F" > logs/sandbox_inside_rj.txt 2>&1
kill $P
paste -d'|' <(cut -c1-9 logs/sandbox_outside.txt) <(cut -c1-28 logs/sandbox_inside.txt) <(cut -c1-28 logs/sandbox_inside_rj.txt) <(cut -c30- logs/sandbox_outside.txt | cut -c1-60) | sed '1i outside|sandbox|sandbox+emulator|test' | column -t -s'|'
