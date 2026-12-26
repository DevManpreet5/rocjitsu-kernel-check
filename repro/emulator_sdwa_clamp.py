"""rocJITsu 0.3.0 ignores "clamp" on SDWA integer add/subtract.
The kernel computes max(e, 126) - 126 (never below 0). The compiler uses:  v_sub_u32_e64 vX, vY, sZ clamp
Step 2 replaces this one instruction by its SDWA form (same registers, same meaning, same 8 bytes) and runs again.
Usage: rocjitsu --config configs/gfx950.json -- python repro/emulator_sdwa_clamp.py      exit code 1 = the emulator is wrong."""
import sys, os, glob, re, subprocess, tempfile
if len(sys.argv) < 2:
    os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(); sys.exit(max(subprocess.run([sys.executable, __file__, s]).returncode for s in ("normal", "sdwa")))
import torch, triton, triton.language as tl
c = os.environ["TRITON_CACHE_DIR"]; B = next(p for p in sys.path if os.path.exists(p + "/_rocm_sdk_core/lib/llvm/bin/llvm-mc")) + "/_rocm_sdk_core/lib/llvm/bin/"
@triton.jit
def k(x, y, N: tl.constexpr):
    o = tl.arange(0, N); v = tl.load(x + o).to(tl.uint32, bitcast=True); e = (v >> 23) & 0xFF
    tl.store(y + o, tl.maximum(e, 126) - 126)              # 0 for every |x| < 1
if sys.argv[1] == "sdwa":
    f = glob.glob(c + "/*/k.hsaco")[0]; arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    line = next(l for l in subprocess.run([B + "llvm-objdump", "-d", f], capture_output=True, text=True).stdout.splitlines() if "v_sub_u32_e64" in l and "clamp" in l); old = line.split("//")[0].strip()
    new = old.replace("_e64", "_sdwa") + " dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD"
    enc = lambda a: bytes(int(h, 16) for h in re.search(r"encoding: \[(.*?)\]", subprocess.run([B + "llvm-mc", "-triple=amdgcn-amd-amdhsa", "-mcpu=" + arch, "-show-encoding"], input=a, capture_output=True, text=True).stdout)[1].split(","))
    d = open(f, "rb").read(); assert d.count(enc(old)) == 1 and len(enc(old)) == len(enc(new)) == 8; open(f, "wb").write(d.replace(enc(old), enc(new))); print("replaced:", old, "\n    with:", new)
x = torch.tensor([0., 1e-6, .01, .1, .3, .6, 1., 2., 5., 1000.] * 6 + [0.] * 4); y = torch.full((64,), -7, dtype=torch.int32).cuda(); k[(1,)](x.cuda(), y, 64); y = y.cpu()
want = ((x.view(torch.int32) >> 23) & 0xFF).clamp_min(126) - 126; bad = int((y != want).sum())
print(f"{sys.argv[1]:6s} Triton {triton.__version__}: {'WRONG' if bad else 'correct'} ({bad} of 64)\n   input    {[round(v, 6) for v in x[:10].tolist()]}\n   expected {want[:10].tolist()}\n   got      {y[:10].tolist()}"); sys.exit(bad > 0)
