"""vLLM's Triton attention on AMD (TRITON_ATTN): attention for prefill and decode, the split decode with its second step, and writing the KV cache.
A setting is one (model shape, number of GPUs, KV cache above 2 GB or not, batch). Triton makes another kernel when a whole number equals 1 or divides by 16, so there are batches for each case, on both sides of each limit where vLLM changes the way it splits a decode."""
import torch, triton
from stubs import real, FILES
import vllm.model_executor.layers.quantization.utils.quant_utils as Q, vllm.v1.kv_cache_interface as K
Q.FP8_DTYPE, Q.get_fp8_min_max = torch.float8_e4m3fn, lambda: (torch.finfo(torch.float8_e4m3fn).min, torch.finfo(torch.float8_e4m3fn).max); K.is_quantized_kv_cache = lambda d: d.startswith(("fp8", "int8", "int4"))
class Mode:                                # only the values that the kernels compare with
    NONE, FP8_PER_TENSOR, INT8_PER_TOKEN_HEAD, FP8_PER_TOKEN_HEAD, INT4_PER_TOKEN_HEAD = range(5)
K.KVQuantMode = Mode; H = real("vllm.v1.attention.ops.triton_attention_helpers"); U = real("vllm.v1.attention.ops.triton_unified_attention"); W = real("vllm.v1.attention.ops.triton_reshape_and_cache_flash")
# heads, KV heads, head size, sliding windows (-1: none). Source: each model's public config.json
MODELS = {"Llama-3.1-8B, Qwen3-8B, Mixtral-8x7B": (32, 8, 128, (-1,)), "Mistral-7B-v0.1": (32, 8, 128, (4096,)), "Llama-3.3-70B, Qwen3-32B": (64, 8, 128, (-1,)), "Qwen3-30B-A3B": (32, 4, 128, (-1,)), "Qwen2.5-7B": (28, 4, 128, (-1,)),
          "gpt-oss-20b, gpt-oss-120b": (64, 8, 64, (-1, 128)), "gemma-3-27b": (32, 16, 128, (-1, 1024)), "gemma-3-12b": (16, 8, 256, (-1, 1024)), "Phi-4-mini": (24, 8, 128, (-1,)), "GLM-4.5-Air": (96, 8, 128, (-1,))}
QLEN, BLOCKS, CUS = (1, 4, 40), (2048, 2047), {"gfx942": 304, "gfx950": 256}      # query tokens; width of the block table; compute units of the GPU
def limits(kv, cus): return (2 * cus - 1) // (16 * kv), 128 // kv      # triton_attn.py: up to this many requests a decode is split into 64 parts, up to this many into 16, above that it is not split
def requests(kv, cus):
    """1, a multiple of 16 and another number, in each of the three ranges (where the range has one)"""
    a, b = sorted(limits(kv, cus)); r = {1}
    for lo, hi in ((1, a), (a, b), (b, b + 40)): z = range(lo + 1, hi + 1); r |= set([n for n in z if n % 16 == 0][:1] + [n for n in z if n % 16][:1])
    return sorted(r)
def jobs(gpu):
    r = []
    for m, (h, kv, d, win) in MODELS.items():
        for tp in (1, 2, 4, 8):
            if h % tp or kv % tp: continue
            for w in win:
                for big in (False, True): r += [(h // tp, kv // tp, d, w, big, n, q, b, CUS[gpu]) for n in requests(kv // tp, CUS[gpu]) for q in QLEN for b in BLOCKS]
    return list(dict.fromkeys(r))
def launch(job, dev):
    h, kv, d, w, big, n, q, nb, cus = job; B = torch.bfloat16; E = lambda *s, t=B: torch.empty(*s, dtype=t, device=dev); i32 = lambda *s: E(*s, t=torch.int32); tok = n * q
    kc = E(4, kv, 16, 2 * d).transpose(1, 2); k, v = kc.split(d, -1)          # vLLM's layout: blocks, KV heads, 16 tokens, key and value side by side
    for x in (k, v): x.ptr_range = lambda: 1 << 40 if big else 1 << 20         # what vLLM's set_triton_ptr_range tells Triton about the size of the real KV cache
    many, lim = limits(kv, cus); seg = 64 if n <= many else 16; one = torch.ones(1, device=dev); rows = max(tok, 1)
    x, o = E(tok, h, d), E(tok, h, d)
    U.unified_attention(q=x, k=k, v=v, out=o, cu_seqlens_q=i32(n + 1), max_seqlen_q=q, seqused_k=i32(n), max_seqlen_k=1000, softmax_scale=d ** -.5, causal=True, window_size=(w - 1 if w > 0 else -1, 0), block_table=i32(n, nb), softcap=0,
        q_descale=None, k_descale=one.expand(n, kv), v_descale=one.expand(n, kv), seq_threshold_3D=lim, num_par_softmax_segments=seg, softmax_segm_output=E(rows, h, seg, triton.next_power_of_2(d), t=torch.float32), softmax_segm_max=E(rows, h, seg, t=torch.float32), softmax_segm_expsum=E(rows, h, seg, t=torch.float32), kv_quant_mode=Mode.NONE)
    W.triton_reshape_and_cache_flash(E(tok, kv, d), E(tok, kv, d), k, v, E(tok, t=torch.int64), "auto", one, one)
