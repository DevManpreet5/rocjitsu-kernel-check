"""Used by aka_scan.py with LDSCHECK=1: after each barrier every thread reads back the shared-memory cells it has just stored and
compares. Two threads that stored DIFFERENT values in one cell -> at least one of them sees a mismatch. Counters are in a GPU buffer."""
import re, os, torch, atexit
from triton.backends.amd.compiler import HIPBackend
N = 4096; buf = torch.zeros(2 * N, dtype=torch.int32, device="cuda"); names = []; missed = {}
ST = re.compile(r'^\s*store (?:volatile )?(<\d+ x [\w]+>|\w+) (.+), ptr addrspace\(3\) ((?:getelementptr.*?\)|[^,]+)), align \d+')
W = {"half": 16, "bfloat": 16, "float": 32, "double": 64, "i1": 0}
def width(t):
    m = re.match(r'<(\d+) x (\w+)>', t); n, e = (int(m[1]), m[2]) if m else (1, t); w = W.get(e, int(e[1:]) if re.fullmatch(r'i\d+', e) else 0); return n * w
def patch(ll, name):
    out, pend, c, plant = [], [], 0, os.environ.get("LDSPLANT")
    for l in ll.split("\n"):
        s = l.strip(); m = ST.match(l)
        if re.match(r'^[\w.$"-]+:', l) or s.startswith(("br ", "switch ", "ret ")):
            if pend and s.startswith(("br ", "switch ", "ret ")): missed[name] = missed.get(name, 0) + len(pend)
            pend = []
        if m and width(m[1]) and len(names) < N:
            t, v, p = m[1], m[2], m[3]; w = width(t)
            if plant and len(names) == int(plant):       # control: make the value different in every thread
                k = f"%pl{c}"; out += [f"  {k}w = call i32 @llvm.amdgcn.workitem.id.x()", f"  {k}b = bitcast {t} {v} to i{w}", f"  {k}z = " + (f"zext i32 {k}w to i{w}" if w > 32 else f"trunc i32 {k}w to i{w}" if w < 32 else f"add i32 {k}w, 0"), f"  {k}y = shl i{w} {k}z, {os.environ.get('LDSSHIFT', '0')}", f"  {k}x = xor i{w} {k}b, {k}y", f"  {k}v = bitcast i{w} {k}x to {t}"]
                l = l.replace(f"store {t} {v},", f"store {t} {k}v,"); v = k + "v"; print("LDSPLANT", name, flush=True)
            names.append((name, s[:150])); pend.append((len(names) - 1, t, v, p, w))
        out.append(l)
        if "@llvm.amdgcn.s.barrier()" in s and s.startswith(("call", "tail call")):
            for i, t, v, p, w in pend:
                fm = re.match(r"(?:<(\d+) x )?float>?$", t) if os.environ.get("LDSREL") else None       # LDSREL=1: count only float values that differ by more than 0.01 % + 1e-6
                if fm:
                    m_ = int(fm[1] or 1); V = f"<{m_} x float>"; k = f"%lc{c}"; c += 1; A = buf.data_ptr(); vec = lambda x: "<" + ", ".join([f"float {x}"] * m_) + ">"
                    out += [f"  {k}r = load volatile i{w}, ptr addrspace(3) {p}, align 1", f"  {k}q = bitcast i{w} {k}r to {V}", f"  {k}u = bitcast {t} {v} to i{w}", f"  {k}v = bitcast i{w} {k}u to {V}", f"  {k}d = fsub {V} {k}q, {k}v", f"  {k}e = call {V} @llvm.fabs.v{m_}f32({V} {k}d)", f"  {k}f = call {V} @llvm.fabs.v{m_}f32({V} {k}v)",
                            f"  {k}g = fmul {V} {k}f, {vec('0x3F1A36E2E0000000')}", f"  {k}j = fadd {V} {k}g, {vec('0x3EB0C6F7A0000000')}", f"  {k}h = fcmp ugt {V} {k}e, {k}j", f"  {k}i = bitcast <{m_} x i1> {k}h to i{m_}", f"  {k}n = icmp ne i{m_} {k}i, 0", f"  {k}z = zext i1 {k}n to i32",
                            f"  {k}a = atomicrmw add ptr addrspace(1) inttoptr (i64 {A + 8*i} to ptr addrspace(1)), i32 1 monotonic", f"  {k}b = atomicrmw add ptr addrspace(1) inttoptr (i64 {A + 8*i + 4} to ptr addrspace(1)), i32 {k}z monotonic"]; continue
                k = f"%lc{c}"; c += 1; A = buf.data_ptr()
                out += [f"  {k}r = load volatile i{w}, ptr addrspace(3) {p}, align 1", f"  {k}v = bitcast {t} {v} to i{w}", f"  {k}n = icmp ne i{w} {k}r, {k}v", f"  {k}z = zext i1 {k}n to i32",
                        f"  {k}a = atomicrmw add ptr addrspace(1) inttoptr (i64 {A + 8*i} to ptr addrspace(1)), i32 1 monotonic", f"  {k}b = atomicrmw add ptr addrspace(1) inttoptr (i64 {A + 8*i + 4} to ptr addrspace(1)), i32 {k}z monotonic"]
            pend = []
    ll = "\n".join(out)
    for m_ in sorted(set(re.findall(r"@llvm.fabs.v(\d+)f32", ll)), key=int):
        if not re.search(rf"declare .*@llvm.fabs.v{m_}f32\(", ll): ll += f"\ndeclare <{m_} x float> @llvm.fabs.v{m_}f32(<{m_} x float>)\n"
    if plant and not re.search(r"declare .*@llvm.amdgcn.workitem.id.x\(", ll): ll += "\ndeclare i32 @llvm.amdgcn.workitem.id.x()\n"
    return ll
orig = HIPBackend.make_amdgcn
def make_amdgcn(src, metadata, options): s = src if isinstance(src, str) else src.decode(); return orig(patch(s, re.search(r"define amdgpu_kernel void @(\w+)", s)[1]), metadata, options)
HIPBackend.make_amdgcn = staticmethod(make_amdgcn)
def report():
    b = buf.cpu().view(-1, 2); d = {}
    for (n, s), (a, m) in zip(names, b.tolist()): e = d.setdefault(n, [0, 0, 0, 0]); e[0] += 1; e[1] += a > 0; e[2] += a; e[3] += m
    for n, (st, ch, a, m) in d.items(): print(f"LDSCHECK {n} stores={st} checked={ch} unchecked_stores={missed.get(n, 0)} comparisons={a} DIFFERENT={m}", flush=True)
    for (n, s), (a, m) in zip(names, b.tolist()):
        if m: print(f"LDSDIFF {n} {m}/{a} {s}", flush=True)
