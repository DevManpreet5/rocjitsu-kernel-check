"""barrier.py : is a reported shared-memory (LDS) race possible at all, or does a barrier always lie between the two instructions?
rocJITsu also reports a pair when only the wait before the barrier is missing. AMD's compiler leaves that wait out on purpose (SIMemoryLegalizer.cpp: "LDS operations for all waves are
executed in a total global ordering"), and a Triton author cannot change it. AMD's own open question about it: ROCm/rocm-systems issue 18029.
This is NOT a proof that the kernel is safe on a real GPU: Triton issue 11696 shows wrong output on a real MI300X from such a missing wait (Triton 3.8.0, ping-pong schedule). So the checker answers UNCLEAR, not PASS.
Two instructions can only race if some stretch of code without a barrier (from the start of the kernel or from a barrier on) contains both. Assumes that all waves pass the same barriers in the same order."""
import glob, os, re, subprocess
def code(f, objdump):
    t = subprocess.run([objdump, "-d", f], capture_output=True, text=True, timeout=120).stdout
    return [(int(m[2], 16), m[1].strip()) for m in (re.match(r"\s+(.*?)\s*// 0*([0-9A-F]+):", l) for l in t.splitlines()) if m]
def stretches(ins):
    """sets of addresses that can run at the same time in two threads: no barrier forces an order between them. None if the code jumps to unknown places.
    Usually that is every stretch without a barrier. Triton's "block ping-pong" schedule is different: one half of the threads passes an extra barrier before a loop, the other half after it,
    so inside the loop the halves run one barrier apart. Then both halves are followed step by step, and the stretches they are in at the same time are put together."""
    T = dict(ins); nxt = {a: b for (a, _), (b, _) in zip(ins, ins[1:])}
    if any(re.match(r"s_(setpc|swappc|cbranch_i_fork|cbranch_g_fork)", t) for t in T.values()) or not ins: return None
    bar = [a for a, t in ins if t.startswith("s_barrier")]; skip = {}
    def target(a, t): o = int(t.split()[1]); return a + 4 + 4 * (o - 65536 if o > 32767 else o)
    for a, t in ins:
        if t.startswith("s_cbranch_exec"):
            h = [b for b in bar if a < b < target(a, t)]
            if h: skip[a] = h[0]
            if len(h) > 1: return None
    half = sorted(set(skip.values()))
    if half:                                    # which half takes the first extra barrier? Triton writes: thread number > 255 (upper half of 8 waves of 64)
        k = next(i for i, (a, _) in enumerate(ins) if a in skip and skip[a] == half[0]); m = re.match(r"s_and_saveexec_b64 \S+, (\S+)", ins[k - 1][1]); src = m and m[1].rstrip(",")
        if not src: return None
        d = [t for _, t in ins[:k] if re.match(r"v_cmp_\w+ " + re.escape(src) + ",", t)]; ok = d and re.match(r"v_cmp_(lt_u32_e\d+ \S+, (s\d+|0xff), v0|gt_u32_e\d+ \S+, v0, (s\d+|0xff))$", d[-1]); r = ok and (ok[2] or ok[3])
        if not ok or (r != "0xff" and not any(t in (f"s_movk_i32 {r}, 0xff", f"s_mov_b32 {r}, 0xff") for _, t in ins[:k])): return None
    if half and (len(half) != 2 or any(not T[a].startswith("s_cbranch_execz") for a in skip)): return None        # not the ping-pong pattern: nothing can be promised
    memo = {}
    def run(s, kind):
        """addresses reachable from s without a barrier, and the barriers that come next. kind 0 takes the first half barrier and skips the second, kind 1 the other way round"""
        if (s, kind) in memo: return memo[s, kind]
        seen, todo, stop = set(), [s], set()
        while todo:
            a = todo.pop()
            if a in seen or a not in T: continue
            seen.add(a); t = T[a]
            if t.startswith("s_barrier"): stop.add(a); continue
            if t.startswith("s_endpgm"): continue
            m = re.match(r"s_(c?)branch", t)
            if a in skip: todo.append(nxt[a] if (skip[a] == half[0]) == (kind == 0) else target(a, t)); continue
            if a in nxt and not (m and not m[1]): todo.append(nxt[a])
            if m: todo.append(target(a, t))
        memo[s, kind] = (seen, stop); return memo[s, kind]
    first = ins[0][0]
    if not half: return [run(s, 0)[0] for s in [first] + [nxt[b] for b in bar if b in nxt]]
    out, done = [], set()
    for ka, kb in ((0, 0), (1, 1), (0, 1)):
        todo = [(first, first)]
        while todo:
            q = todo.pop()
            if (q, ka, kb) in done: continue
            done.add((q, ka, kb)); (x, sx), (y, sy) = run(q[0], ka), run(q[1], kb)
            if ka != kb: out.append((x, y))
            elif q[0] == q[1]: out.append(x)
            todo += [(nxt[a], nxt[b]) for a in sx for b in sy if a in nxt and b in nxt]
    return out
def together(S, p, c, wp=None, wc=None):
    """can the instructions at p and c run at the same time? wp, wc: the waves (0 to 7) that ran them. They matter for ping-pong only: the upper half of the 8 waves passes the first extra barrier"""
    up = lambda w: {0, 1} if w is None else {0 if int(w) >= 4 else 1}      # kind 0 = takes the first half barrier = upper half
    for s in S:
        if isinstance(s, set):
            if p in s and c in s and (wp is None or wc is None or not any(isinstance(q, tuple) for q in S) or up(wp) == up(wc)): return True
        elif (0 in up(wp) and 1 in up(wc) and p in s[0] and c in s[1]) or (1 in up(wp) and 0 in up(wc) and p in s[1] and c in s[0]): return True
    return False
_c = {}
def only_wait_missing(folder, kernel, names, places, objdump, waves=None):
    """True if in every compiled version that fits, no barrier-free stretch holds both instructions of any reported place"""
    fs = glob.glob(f"{folder}/**/{glob.escape(kernel[:150])}*.hsaco", recursive=True) or glob.glob(f"{folder}/**/*.hsaco", recursive=True)          # aiter adds its settings to the kernel name, not to the file name
    if not fs or not objdump or not os.path.exists(objdump): return False
    for p, c in places:
        fit = 0
        for f in fs:
            if f not in _c: i = code(f, objdump); _c[f] = (dict(i), stretches(i))
            T, S = _c[f]
            if S is None: return False
            if p in T and c in T and T[p].split()[0] == names[0] and T[c].split()[0] == names[1]:
                fit += 1
                if any(together(S, p, c, *w) for w in (waves or {}).get((p, c)) or [(None, None)]): return False
        if not fit: return False
    return True
if __name__ == "__main__":
    import sys; i = code(sys.argv[1], sys.argv[2]); S = stretches(i); p, c = (int(x, 16) for x in sys.argv[3:5]); print("barriers", sum(t.startswith("s_barrier") for _, t in i), "| can run at the same time:", "unknown" if S is None else together(S, p, c))
