"""Small Triton kernel under test: C = A @ B with 32x32 tiles (same style as a GEAK matmul task)."""
import triton, triton.language as tl

@triton.jit
def matmul(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    n_tiles = (N + BN - 1) // BN
    om = (pid // n_tiles) * BM + tl.arange(0, BM)
    on = (pid % n_tiles) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        ok = k + tl.arange(0, BK)
        a = tl.load(A + om[:, None] * K + ok[None, :], mask=(om[:, None] < M) & (ok[None, :] < K), other=0.0)
        b = tl.load(B + ok[:, None] * N + on[None, :], mask=(ok[:, None] < K) & (on[None, :] < N), other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(C + om[:, None] * N + on[None, :], acc, mask=(om[:, None] < M) & (on[None, :] < N))

@triton.jit
def matmul_wrong(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Planted logic bug: the K loop stops one tile early when K is not a multiple of BK."""
    pid = tl.program_id(0)
    n_tiles = (N + BN - 1) // BN
    om = (pid // n_tiles) * BM + tl.arange(0, BM)
    on = (pid % n_tiles) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K // BK * BK, BK):
        ok = k + tl.arange(0, BK)
        a = tl.load(A + om[:, None] * K + ok[None, :], mask=(om[:, None] < M) & (ok[None, :] < K), other=0.0)
        b = tl.load(B + ok[:, None] * N + on[None, :], mask=(ok[:, None] < K) & (on[None, :] < N), other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(C + om[:, None] * N + on[None, :], acc, mask=(om[:, None] < M) & (on[None, :] < N))

@triton.jit
def matmul_oob(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Planted crash: no masks, and rows are written 1 GiB past the end of C."""
    pid = tl.program_id(0)
    n_tiles = (N + BN - 1) // BN
    om = (pid // n_tiles) * BM + tl.arange(0, BM)
    on = (pid % n_tiles) * BN + tl.arange(0, BN)
    tl.store(C + (1 << 28) + om[:, None] * N + on[None, :], tl.zeros((BM, BN), dtype=tl.float32))

@triton.jit
def matmul_xf32(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Same kernel with Triton's default dot precision (xf32 on MI300X)."""
    pid = tl.program_id(0)
    n_tiles = (N + BN - 1) // BN
    om = (pid // n_tiles) * BM + tl.arange(0, BM)
    on = (pid % n_tiles) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        ok = k + tl.arange(0, BK)
        a = tl.load(A + om[:, None] * K + ok[None, :], mask=(om[:, None] < M) & (ok[None, :] < K), other=0.0)
        b = tl.load(B + ok[:, None] * N + on[None, :], mask=(ok[:, None] < K) & (on[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
    tl.store(C + om[:, None] * N + on[None, :], acc, mask=(om[:, None] < M) & (on[None, :] < N))

@triton.jit
def matmul_overrun(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Planted bug: no row mask on the store, so rows M..63 are written just past the end of C."""
    pid = tl.program_id(0)
    n_tiles = (N + BN - 1) // BN
    om = (pid // n_tiles) * BM + tl.arange(0, BM)
    on = (pid % n_tiles) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        ok = k + tl.arange(0, BK)
        a = tl.load(A + om[:, None] * K + ok[None, :], mask=(om[:, None] < M) & (ok[None, :] < K), other=0.0)
        b = tl.load(B + ok[:, None] * N + on[None, :], mask=(ok[:, None] < K) & (on[None, :] < N), other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(C + om[:, None] * N + on[None, :], acc, mask=on[None, :] < N)

@triton.jit
def matmul_groups(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Planted race BETWEEN workgroups: every workgroup stores to the same first tile."""
    pid = tl.program_id(0)
    n_tiles = (N + BN - 1) // BN
    om = (pid // n_tiles) * BM + tl.arange(0, BM)
    on = (pid % n_tiles) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        ok = k + tl.arange(0, BK)
        a = tl.load(A + om[:, None] * K + ok[None, :], mask=(om[:, None] < M) & (ok[None, :] < K), other=0.0)
        b = tl.load(B + ok[:, None] * N + on[None, :], mask=(ok[:, None] < K) & (on[None, :] < N), other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(C + (om[:, None] % BM) * N + on[None, :] % BN, acc, mask=(om[:, None] < M) & (on[None, :] < N))
