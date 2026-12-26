"""triton_pingpong_race.py [rounds=4] : Triton's "block ping-pong" schedule gives wrong output on MI350X (gfx950, emulated). Plain Triton, no other library.
The kernel rounds A to FP4 inside the loop and multiplies it with B (256x256x256 tile, 8 warps). All inputs are 1, so every output must be K.
Ping-pong lets the two halves of the warps run one barrier apart. The rounding step has barriers of its own inside the loop, so one half overwrites shared memory while the other half still reads it.
On by default. TRITON_HIP_USE_BLOCK_PINGPONG=0 gives the right output."""
import sys, os, torch, triton, triton.language as tl
@triton.jit
def kernel(a, b, c, sb, K, KB, KS, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tl.assume(K > 0); tl.assume(KB > 0); tl.assume(KS > 0)
    m, n = tl.arange(0, BM), tl.arange(0, BN); acc = tl.zeros((BM, BN), dtype=tl.float32)
    pa, pb, ps = a + m[:, None] * K + tl.arange(0, BK)[None, :], b + tl.arange(0, BK // 2)[:, None] + n[None, :] * KB, sb + n[:, None] * KS + tl.arange(0, BK // 32)[None, :]
    for _ in range(0, tl.cdiv(K, BK)):
        x = tl.load(pa).reshape(BM, BK // 32, 32); top = tl.max(tl.abs(x), axis=2, keep_dims=True); code = (x / top * 2).to(tl.uint8)        # FP4 code 2 is 1.0
        lo, hi = tl.split(code.reshape(BM, BK // 32, 16, 2)); x4 = (lo | (hi << 4)).reshape(BM, BK // 2); scale = (top * 127).to(tl.uint8).reshape(BM, BK // 32)      # 127 is 2^0
        acc = tl.dot_scaled(x4, scale, "e2m1", tl.load(pb), tl.load(ps), "e2m1", acc=acc); pa += BK; pb += BK // 2; ps += BK // 32
    tl.store(c + m[:, None] * BN + n[None, :], acc)
T = 256; K = T * int(([a[7:] for a in sys.argv if a.startswith("rounds=")] or [4])[0]); D = "cuda"
a, b, s, c = torch.ones(T, K, dtype=torch.bfloat16, device=D), torch.full((T, K // 2), 0x22, dtype=torch.uint8, device=D), torch.full((T, K // 32), 127, dtype=torch.uint8, device=D), torch.zeros(T, T, device=D)
kernel[(1,)](a, b, c, s, K, K // 2, K // 32, T, T, T, num_warps=8, num_stages=2, waves_per_eu=1, matrix_instr_nonkdim=16); c = c.cpu(); bad = c != K
print(f"Triton {triton.__version__} ping-pong={os.environ.get('TRITON_HIP_USE_BLOCK_PINGPONG', 'default (on)')}: must be {K}; wrong {int(bad.sum())} of {c.numel()}, for example {c[bad][:3].tolist()}", "WRONG" if bad.any() else "OK")
