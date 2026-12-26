"""vLLM's Triton MoE kernel (fused_moe.py) with every setting that vLLM's own tuning (benchmarks/kernels/benchmark_moe.py) tries on this GPU.
Default sizes: Mixtral-8x7B on 2 GPUs, the benchmark's own default. Other models: MOE_SIZES="experts,intermediate size,hidden size,experts per token"."""
import ast, functools, os
from itertools import product
import torch, triton
from stubs import SRC, FILES, Platform, real
import vllm.model_executor.layers.fused_moe.utils as U, vllm.model_executor.layers.fused_moe.moe_align_block_size as AL
E, SHARD, HIDDEN, TOPK = map(int, os.environ.get("MOE_SIZES", "8,14336,4096,2").split(",")); BATCHES = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 1536, 2048, 3072, 4096]
U.resolve_moe_use_td = lambda: False; U.moe_use_td_hw_supported = lambda: False; U.enable_swap_ab = lambda m, n: False
def align(topk_ids, bs, ne, expert_map=None, **k):
    """same sizes as vLLM's moe_align_block_size (its result does not change which kernel is needed)"""
    n = topk_ids.numel(); size = n + ne * (bs - 1); size = min(n * bs, size) if n < ne else size; e = lambda *s: torch.empty(*s, dtype=torch.int32, device=topk_ids.device); return e(size), e(-(-size // bs)), e(1)
AL.moe_align_block_size = align; fm = real("vllm.model_executor.layers.fused_moe.fused_moe")
bm = {"product": product, "current_platform": Platform, "on_cdna": lambda: True, "on_rdna": lambda: False, "triton": triton, "BenchmarkConfig": dict, "WMMA_TILE": 16}
for n in ast.parse(open(SRC + "/benchmarks/kernels/benchmark_moe.py").read()).body:
    if isinstance(n, ast.FunctionDef) and n.name in ("get_rocm_tuning_space", "get_configs_compute_bound", "prune_rocm_search_space", "prune_rocm_configs", "need_split_k"): exec(compile(ast.Module([n], []), "bm", "exec"), bm)
bm["merge_unique_dicts"] = lambda a, b: list({tuple(sorted(d.items())): d for d in a + b}.values())      # same result as vLLM's slow one
def jobs(gpu): raw = bm["get_configs_compute_bound"](True, None); return [(b, c) for b in BATCHES for c in bm["prune_rocm_search_space"](b, SHARD, HIDDEN, raw, True, TOPK)]
DT = torch.bfloat16
@functools.lru_cache(64)
def tensors(b, dev): e = lambda *s, t=DT: torch.empty(*s, dtype=t, device=dev); return e(b, HIDDEN), e(E, SHARD, HIDDEN), e(b * TOPK, SHARD // 2), e(E, HIDDEN, SHARD // 2), e(b, TOPK, t=torch.int64), e(b, TOPK, t=torch.float32), e(b, TOPK, SHARD), e(b, TOPK, HIDDEN)
def launch(job, dev):
    b, config = job; x, w1, x2, w2, ids, w, c1, c3 = tensors(b, dev); s, e, p = fm._prepare_expert_assignment(ids, config, b, TOPK, E, None, ignore_invalid_experts=True)
    a = dict(compute_type=triton.language.bfloat16, use_fp8_w8a8=False, use_int8_w8a8=False, use_int8_w8a16=False, use_int4_w4a16=False, per_channel_quant=False, block_shape=None, B_bias=None, per_out_ch_quant=False)
    fm.dispatch_fused_moe_kernel(x, w1, c1, None, None, None, w, s, e, p, False, TOPK, config, **a)
    fm.dispatch_fused_moe_kernel(x2, w2, c3, None, None, None, w, s, e, p, True, 1, config, num_input_tokens=b, **a)
