"""Compile the Triton kernels for gfx942 (no GPU, no torch) and make the planted-bug copies in build/."""
import re, subprocess, time, triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import kernels
sig = dict(A="*fp32", B="*fp32", C="*fp32", M="i32", N="i32", K="i32", BM="constexpr", BN="constexpr", BK="constexpr")
for name in ("matmul", "matmul_xf32", "matmul_wrong", "matmul_oob", "matmul_overrun", "matmul_groups"):
    t = time.time()
    k = triton.compile(ASTSource(getattr(kernels, name), sig, dict(BM=32, BN=32, BK=32)),
                       target=GPUTarget("hip", "gfx942", 64), options=dict(num_warps=4))
    print(name, "compile s", round(time.time() - t, 2), "LDS bytes", k.metadata.shared)
    open(f"build/{name}.hsaco", "wb").write(k.asm["hsaco"])
    if name == "matmul": asm = k.asm["amdgcn"]
open("build/matmul.s", "w").write(asm)

def assemble(tag, text):
    open(f"build/{tag}.s", "w").write(text)
    subprocess.run(["clang", "-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx942",
                    f"build/{tag}.s", "-o", f"build/{tag}.hsaco"], check=True)
L = asm.splitlines(True)
assemble("matmul_reasm", asm)                                   # control: same text, only re-assembled
b = [i for i, l in enumerate(L) if l.strip() == "s_barrier"]
print("barriers at lines", [i + 1 for i in b])
for n, i in enumerate(b):                                       # planted race: one barrier removed
    assemble(f"matmul_nobarrier{n}", "".join(L[:i] + ["\t; s_barrier removed (planted race)\n"] + L[i+1:]))
# planted race 2: the first wait after the first global load is removed
g = next(i for i, l in enumerate(L) if re.match(r"\s*(global_load|flat_load|buffer_load)", l))
w = next(i for i in range(g, len(L)) if "s_waitcnt" in L[i])
print("wait removed at line", w + 1, L[w].strip())
assemble("matmul_nowait", "".join(L[:w] + ["\t; wait removed (planted race)\n"] + L[w+1:]))
