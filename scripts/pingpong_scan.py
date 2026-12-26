"""pingpong_scan.py FOLDER [JOBS] : searches compiled AMD kernels (*.hsaco) for Triton's ping-pong schedule, and for a barrier passed while shared-memory reads may still run (Triton issue 11696)."""
import sys, os, re, glob, subprocess, collections, concurrent.futures as F
OD = os.environ.get("OBJDUMP") or next(iter(glob.glob(os.path.dirname(os.path.dirname(os.path.realpath(__file__))) + "/venv/lib/python3*/site-packages/_rocm_sdk_core/lib/llvm/bin/llvm-objdump")), "llvm-objdump")
def one(f):
    t = subprocess.run([OD, "-d", f], capture_output=True, text=True).stdout; L = [(int(m[2], 16), m[1].strip()) for m in (re.match(r"\s+(.*?)\s*// 0*([0-9A-F]+):", l) for l in t.splitlines()) if m]
    T = dict(L); nxt = {a: b for (a, _), (b, _) in zip(L, L[1:])}; half = any(s.startswith("s_barrier") and L[i - 1][1].startswith("s_cbranch_exec") for i, (_, s) in enumerate(L) if i); bad = False
    todo = [nxt[a] for a, s in L if s.startswith(("ds_read", "ds_load")) and a in nxt]; seen = set()        # from every read, follow all paths until all reads are waited for
    while todo and not bad:
        a = todo.pop()
        if a in seen or a not in T: continue
        seen.add(a); s = T[a]
        if s.startswith("s_barrier"): bad = True
        if s.startswith("s_endpgm") or (s.startswith("s_waitcnt") and ("lgkmcnt(0)" in s or s.split()[1:] == ["0"])): continue
        m = re.match(r"s_(c?)branch\w*\s+(\d+)", s)
        if a in nxt and not (m and not m[1]): todo.append(nxt[a])
        if m: o = int(m[2]); todo.append(a + 4 + 4 * (o - 65536 if o > 32767 else o))
    return ("ping-pong" if half else "no ping-pong", "barrier with open reads" if bad else "all reads waited for"), f, len(L) > 5
if __name__ == "__main__":
    fs = [os.path.join(d, x) for d, _, q in os.walk(sys.argv[1]) for x in q if x.endswith(".hsaco")]; c = collections.Counter(); ex = {}
    with F.ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 8) as P:
        for k, f, ok in P.map(one, fs, chunksize=50): c[k if ok else ("unreadable",)] += 1; ex.setdefault(k, f)
    print(len(fs), "files"); [print(v, *k, "| e.g.", ex.get(k)) for k, v in c.most_common()]
