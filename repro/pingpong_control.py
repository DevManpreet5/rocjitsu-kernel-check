"""pingpong_control.py [round|noround] : the same FP4 matmul with the same ping-pong schedule. round: A is rounded to FP4 inside the loop (the loop then has barriers of its own). noround: A is already FP4.
If only "round" is wrong, the extra barriers are the cause and not ping-pong itself."""
import sys, os, torch, triton, triton.language as tl
@triton.jit
def kernel(a, a4, sa, b, sb, c, K, KB, KS, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, ROUND: tl.constexpr):
    tl.assume(K > 0); tl.assume(KB > 0); tl.assume(KS > 0); m, n = tl.arange(0, BM), tl.arange(0, BN); acc = tl.zeros((BM, BN), dtype=tl.float32)
    pa, p4, pt = a + m[:, None] * K + tl.arange(0, BK)[None, :], a4 + m[:, None] * KB + tl.arange(0, BK // 2)[None, :], sa + m[:, None] * KS + tl.arange(0, BK // 32)[None, :]
    pb, ps = b + tl.arange(0, BK // 2)[:, None] + n[None, :] * KB, sb + n[:, None] * KS + tl.arange(0, BK // 32)[None, :]
    for _ in range(0, K // BK):
        if ROUND:
            x = tl.load(pa).reshape(BM, BK // 32, 32); top = tl.max(tl.abs(x), axis=2, keep_dims=True); code = (tl.abs(x) / top * 4).to(tl.uint8); code = tl.where(x < 0, code | 8, code)
            lo, hi = tl.split(code.reshape(BM, BK // 32, 16, 2)); x4 = (lo | (hi << 4)).reshape(BM, BK // 2); xs = (top * 0.5 + 126).to(tl.uint8).reshape(BM, BK // 32)
        else: x4 = tl.load(p4); xs = tl.load(pt)
        acc = tl.dot_scaled(x4, xs, "e2m1", tl.load(pb), tl.load(ps), "e2m1", acc=acc); pa += BK; p4 += BK // 2; pt += BK // 32; pb += BK // 2; ps += BK // 32
    tl.store(c + m[:, None] * BN + n[None, :], acc)
R = sys.argv[1] == "round"; T = 256; K = 4 * T; torch.manual_seed(0); fp4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6]); pack = lambda q: (q[:, ::2] | q[:, 1::2] << 4).to(torch.uint8).cuda()
ca, cb, ea, eb = torch.randint(0, 5, (T, K)) + 8 * torch.randint(0, 2, (T, K)), torch.randint(0, 16, (T, K)), torch.randint(127, 129, (T, K // 32)), torch.randint(127, 129, (T, K // 32)); ca[:, ::32] = 4
x, y = fp4[ca] * (ea - 126).repeat_interleave(32, 1), fp4[cb] * (eb - 126).repeat_interleave(32, 1); ref = (x.double() @ y.double().T).float(); c = torch.zeros(T, T, device="cuda")
kernel[(1,)](x.bfloat16().cuda(), pack(ca), ea.to(torch.uint8).cuda(), pack(cb), eb.to(torch.uint8).cuda(), c, K, K // 2, K // 32, T, T, T, R, num_warps=8, num_stages=2, waves_per_eu=1, matrix_instr_nonkdim=16)
bad = c.cpu() != ref; print(f"Triton {triton.__version__} {sys.argv[1]} ping-pong={os.environ.get('TRITON_HIP_USE_BLOCK_PINGPONG', 'default (on)')}: wrong {int(bad.sum())} of {bad.numel()}", "WRONG" if bad.any() else "OK")
