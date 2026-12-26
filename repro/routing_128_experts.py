"""Problem 2: MoE routing with 128 experts does not start with the MI300X (gfx942) settings in GEAK's copy.
aiter's own file gfx942-MOE_ROUTING_SIGMOID_TOPK1.json has other values. Both are tried here.
Run: python routing_128_experts.py [rows]      Exit code 1 = at least one setting does not start."""
import sys, torch, triton, triton.language as tl

# ---- kernel by AMD (MIT License, see NOTICE.md), copied without changes from GEAK (branch GEAK_v3.2, knowledge_base.json, entry moe_routing_sigmoid_top1_v7)
@triton.jit
def _routing_sigmoid_top1_kernel(
    X_ptr,
    W_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wk,
    stride_wn,
    stride_topk_ids_m,
    stride_topk_ids_n,
    stride_topk_weights_m,
    stride_topk_weights_n,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TOPK: tl.constexpr,
    FUSED_SHARED_EXPERTS: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    _TOPK: tl.constexpr = TOPK + 1 if FUSED_SHARED_EXPERTS else TOPK

    offs_topk = tl.arange(0, _TOPK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        offs_k_iter = k + offs_k
        mask_k = offs_k_iter < K

        X_ptrs = X_ptr + (
            offs_m[:, None] * stride_xm
            + offs_k_iter[None, :] * stride_xk
        )
        W_ptrs = W_ptr + (
            offs_k_iter[:, None] * stride_wk + offs_n[None, :] * stride_wn
        )

        x = tl.load(X_ptrs, mask=(mask_m[:, None] & mask_k[None, :]), other=0.0)
        w = tl.load(W_ptrs, mask=(mask_k[:, None] & mask_n[None, :]), other=0.0)

        acc = tl.dot(x, w, acc=acc)

    acc = tl.sigmoid(acc)
    topk_ids = tl.argmax(acc, axis=1, tie_break_left=True)
    topk_weights = tl.max(acc, axis=1)

    topk_ids_buffer = tl.zeros((BLOCK_M, _TOPK), dtype=tl.int32)
    topk_weights_buffer = tl.zeros((BLOCK_M, _TOPK), dtype=tl.float32)

    if FUSED_SHARED_EXPERTS:
        topk_ids_buffer = tl.where(
            (offs_topk[None, :] < _TOPK - 1), topk_ids[:, None], N
        )
        topk_weights_buffer = tl.where(
            (offs_topk[None, :] < _TOPK - 1), topk_weights[:, None], 1.0
        )
    else:
        topk_ids_buffer = topk_ids[:, None]
        topk_weights_buffer = topk_weights[:, None]

    topk_ids_ptrs = (
        topk_ids_ptr
        + offs_m[:, None] * stride_topk_ids_m
        + offs_topk[None, :] * stride_topk_ids_n
    )

    topk_weights_ptrs = (
        topk_weights_ptr
        + offs_m[:, None] * stride_topk_weights_m
        + offs_topk[None, :] * stride_topk_weights_n
    )

    tl.store(topk_ids_ptrs, topk_ids_buffer)
    tl.store(topk_weights_ptrs, topk_weights_buffer)

def launch(x, w, ids, wt, cfg):
    M, K = x.shape; N = w.shape[1]
    _routing_sigmoid_top1_kernel[(triton.cdiv(M, cfg["BLOCK_M"]),)](x, w, ids, wt, M, N, K, *x.stride(), *w.stride(), *ids.stride(), *wt.stride(),
        BLOCK_N=N, TOPK=1, FUSED_SHARED_EXPERTS=False, **cfg)
    torch.cuda.synchronize()

S = dict(BLOCK_K=256, num_stages=2, waves_per_eu=0, kpack=2)
GEAK  = {"small": dict(BLOCK_M=16, num_warps=8, **S), "medium": dict(BLOCK_M=16, num_warps=8, **S), "large": dict(BLOCK_M=16, num_warps=8, **S), "xlarge": dict(BLOCK_M=32, num_warps=4, **S)}
AITER = {"small":  dict(BLOCK_M=16, BLOCK_K=256, num_warps=8, num_stages=1, waves_per_eu=0, kpack=1),
         "medium": dict(BLOCK_M=16, BLOCK_K=256, num_warps=8, num_stages=1, waves_per_eu=0, kpack=2),
         "large":  dict(BLOCK_M=16, BLOCK_K=256, num_warps=8, num_stages=1, waves_per_eu=2, kpack=2),
         "xlarge": dict(BLOCK_M=32, BLOCK_K=128, num_warps=8, num_stages=2, waves_per_eu=2, kpack=2)}
M, N, K, fail = int(sys.argv[1]) if len(sys.argv) > 1 else 64, 128, 128, 0
x, w = torch.randn(M, K, dtype=torch.bfloat16).cuda(), torch.randn(K, N, dtype=torch.bfloat16).cuda()
best = (x.cpu().double() @ w.cpu().double()).sigmoid().max(1).values
arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
print("GPU", torch.cuda.get_device_properties(0).name, "triton", triton.__version__)
for who, table in (("GEAK", GEAK), ("aiter", AITER)):
    for size, cfg in table.items():
        ids, wt = torch.zeros((M, 1), dtype=torch.int32).cuda(), torch.zeros((M, 1)).cuda()
        if arch == "gfx950": cfg = {**cfg, "kpack": 1}     # newer chips only accept 1; GEAK and aiter also use 1 there
        try: launch(x, w, ids, wt, cfg); r = "starts, output " + ("correct" if bool(((wt[:, 0].cpu().double() - best).abs() < 1e-5).all()) else "WRONG")
        except Exception as e: r = "DOES NOT START: " + str(e)[:88]; fail = 1
        print(f"  {who:5} {size:6} BLOCK_M={cfg['BLOCK_M']} BLOCK_K={cfg['BLOCK_K']} num_stages={cfg['num_stages']}: {r}")
sys.exit(fail)
