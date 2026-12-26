"""vLLM's Triton attention for DeepSeek-style models (TRITON_MLA): decode in two steps, with a bf16 or an FP8 KV cache."""
import torch, triton
from stubs import real, FILES
import vllm.model_executor.warmup.jit_warmup_triton_helper as J
def dispatcher(kernel, warmup_inputs):
    """what vLLM's own decorator does at a normal call: the function returns the grid and the arguments, then the kernel is launched"""
    def wrap(f):
        def go(*a, **k): grid, args = f(*a, **k); kernel[grid](**args)
        return go
    return wrap
J.triton_kernel_dispatcher_with_warmup = dispatcher; D = real("vllm.v1.attention.ops.triton_decode_attention")
# heads, KV rank, position size. Source: each model's public config.json
MODELS = {"DeepSeek-V3, R1": (128, 512, 64), "Kimi-K2": (64, 512, 64), "DeepSeek-V2-Lite": (16, 512, 64)}
CUS = {"gfx942": 304, "gfx950": 256}; SEQS, BLOCKS = (1, 3, 16), (2047, 2048)
def splits(length, cus): return min(triton.next_power_of_2(max(1, length // 512)), 2 * cus)      # triton_mla.py: _compute_num_kv_splits
def shapes(): return list(dict.fromkeys((h // tp, r, p, fp8) for h, r, p in MODELS.values() for tp in (1, 2, 4, 8, 16) if h // tp for fp8 in (False, True)))
def jobs(gpu): return [(*s, big, ws, n, sp, b) for s in shapes() for big in (False, True) for ws in (False, True) for n in SEQS for sp in sorted({splits(1 << i, CUS[gpu]) for i in range(9, 19)}) for b in BLOCKS]
def launch(job, dev):
    h, r, p, fp8, big, ws, n, sp, nb = job; B = torch.bfloat16; E = lambda *s, t=B: torch.empty(*s, dtype=t, device=dev)
    kc = E(4, 16, 1, r + p, t=torch.float8_e4m3fn if fp8 else B); vc = kc[..., :r]; one = torch.ones(1, device=dev)
    for x in (kc, vc): x.ptr_range = lambda: 1 << 40 if big else 1 << 20         # big: a KV cache above 2 GB per layer, or one allocation for all layers
    mid = E(n, h, sp, r + 1, t=torch.float32); mid.ptr_range = lambda: 1 << 40 if ws else 1 << 20      # ws: vLLM's shared scratch buffer above 2 GB
    D.decode_attention_fwd(E(n, h, r + p), kc, vc, E(n, h, r), E(n, h, t=torch.float32), E(n, nb, t=torch.int32), E(n, t=torch.int32), mid, sp, 0.1, 16, k_scale=one, v_scale=one, is_mla=True, sliding_window=None)
def random_jobs(gpu, R):
    s, sp = R.choice(shapes()), splits(R.randint(1, 163840), CUS[gpu]); most = max(1, (1 << 31) // (s[0] * sp * (s[1] + 1) * 4))       # keeps the test itself small
    return (*s, R.random() < .5, R.random() < .5, min(most, R.choice((1, R.randint(1, 40), R.randint(1, 1024)))), sp, R.randint(2, 10240))
