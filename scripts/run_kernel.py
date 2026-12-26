"""Run build/<tag>.hsaco through the HIP runtime and compare C with numpy. Usage: run_kernel.py tag [M N K]
Exit: 0 output correct, 2 output wrong, 3 HIP error, 4 wrote past the end of C."""
import ctypes as ct, os, sys, time
import numpy as np
tag = sys.argv[1]; M, N, K = map(int, sys.argv[2:5]) if len(sys.argv) > 4 else (64, 64, 64)
hip = ct.CDLL(os.environ["ROCM_CORE"] + "/lib/libamdhip64.so.7"); P = ct.c_void_p
hip.hipGetErrorString.restype = ct.c_char_p
def ck(r, what):
    if r: print(f"HIP ERROR {what}: {hip.hipGetErrorString(r).decode()}"); sys.exit(3)
name = ct.create_string_buffer(100); ck(hip.hipDeviceGetName(name, 100, 0), "device")
rng = np.random.default_rng(0)
A = rng.standard_normal((M, K), dtype=np.float32); B = rng.standard_normal((K, N), dtype=np.float32)
GUARD = int(os.environ.get("GUARD", 65536))  # floats after C that no correct kernel may touch
Cg = np.full(M * N + GUARD, -12345.0, np.float32); Cg[:M * N] = np.nan
def buf(a):
    p = P(); ck(hip.hipMalloc(ct.byref(p), ct.c_size_t(a.nbytes)), "malloc")
    ck(hip.hipMemcpy(p, a.ctypes.data_as(P), ct.c_size_t(a.nbytes), 1), "copy to GPU"); return p
a, b, c = buf(A), buf(B), buf(Cg)
mod, fn = P(), P(); data = open(f"build/{tag}.hsaco", "rb").read()
ck(hip.hipModuleLoadData(ct.byref(mod), data), "load module")
fname = next((n for n in ("matmul_xf32", "matmul_wrong", "matmul_oob", "matmul_overrun", "matmul_groups") if tag == n), "matmul")
ck(hip.hipModuleGetFunction(ct.byref(fn), mod, fname.encode()), "get function")
args = [a, b, c, ct.c_int32(M), ct.c_int32(N), ct.c_int32(K), P(None), P(None)]
arr = (P * len(args))(*[ct.cast(ct.byref(x), P) for x in args])
grid = -(-M // 32) * -(-N // 32); t = time.time()
ck(hip.hipModuleLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 8192, None, arr, None), "launch")
ck(hip.hipDeviceSynchronize(), "sync"); dt = time.time() - t
ck(hip.hipMemcpy(Cg.ctypes.data_as(P), c, ct.c_size_t(Cg.nbytes), 2), "copy back")
C = Cg[:M * N].reshape(M, N); guard = int((Cg[M * N:] != -12345.0).sum())
ref = (A.astype(np.float64) @ B).astype(np.float32); err = np.abs(C - ref)
if tag == "matmul_xf32":  # numpy model of xf32: inputs cut to a 10-bit mantissa, sums in f32
    def cut(x, rnd):
        u = x.view(np.uint32); u = (u + (0x0FFF + ((u >> 13) & 1)) * rnd) & 0xFFFFE000; return u.astype(np.uint32).view(np.float32)
    for r, t_ in ((0, "truncate"), (1, "round")):
        print(f"  vs xf32 model ({t_}): max_err={np.abs(C - (cut(A, r).astype(np.float64) @ cut(B, r))).max():.2e}")
ok = bool(np.isfinite(C).all() and err.max() <= 1e-4)
sim = "memfd:rocjitsu_" in open("/proc/self/maps").read()
print(f"{tag} {M}x{N}x{K} device={name.value.decode()!r} in_emulator={sim} workgroups={grid} launch_s={dt:.3f} "
      f"max_err={np.nanmax(err):.2e} wrong={int((~(err <= 1e-4)).sum())}/{C.size} past_end_writes={guard} OUTPUT {'CORRECT' if ok else 'WRONG'}")
sys.exit(2 if not ok else 4 if guard else 0)
