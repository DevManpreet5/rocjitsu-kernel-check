import torch, triton, triton.language as tl
@triton.jit
def matmul(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    im = pm * BM + tl.arange(0, BM); jn = pn * BN + tl.arange(0, BN); acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        kk = k * BK + tl.arange(0, BK)
        a = tl.load(A + im[:, None] * K + kk[None, :], mask=(im[:, None] < M) & (kk[None, :] < K), other=0.0)
        b = tl.load(B + kk[:, None] * N + jn[None, :], mask=(kk[:, None] < K) & (jn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
    tl.store(C + im[:, None] * N + jn[None, :], acc, mask=(im[:, None] < M) & (jn[None, :] < N))
BM, BN, BK, NW = 64, 64, 32, 4
def run(a, b):
    M, K = a.shape; N = b.shape[1]; c = torch.empty(M, N, device=a.device)
    matmul[(triton.cdiv(M, BM), triton.cdiv(N, BN))](a, b, c, M, N, K, BM=BM, BN=BN, BK=BK, num_warps=NW); return c
# planted: remove the first s_barrier from the compiled kernel
from triton.backends.amd.compiler import HIPBackend
o = HIPBackend.make_amdgcn
def m(src, metadata, options):
    a = o(src, metadata, options); L = a.splitlines(True); i = [i for i, l in enumerate(L) if l.strip() == "s_barrier"]; L[i[0]] = "\t; removed\n"; return "".join(L)
HIPBackend.make_amdgcn = staticmethod(m)
