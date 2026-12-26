"""vLLM's Triton kernels for LoRA adapters (shrink and expand), default settings, bf16. For the linear layers of common models."""
import torch, triton
from stubs import real, FILES
import vllm.envs as envs, vllm.utils.torch_utils as TU
envs.VLLM_TUNED_CONFIG_FOLDER = None; TU.async_tensor_h2d = lambda x, dtype, device: torch.tensor(x, dtype=dtype).to(device)
real("vllm.lora.ops.triton_ops.kernel_utils"); L = real("vllm.lora.ops.triton_ops.utils"); S = real("vllm.lora.ops.triton_ops.lora_shrink_op"); X = real("vllm.lora.ops.triton_ops.lora_expand_op")
# heads, KV heads, head size, hidden size, MLP size. Source: each model's public config.json
MODELS = {"Llama-3.1-8B, Mistral-7B": (32, 8, 128, 4096, 14336), "Qwen3-8B": (32, 8, 128, 4096, 12288), "Qwen2.5-7B": (28, 4, 128, 3584, 18944), "Llama-3.3-70B": (64, 8, 128, 8192, 28672), "Qwen3-32B": (64, 8, 128, 5120, 25600)}
RANKS, LORAS, TOKENS = (8, 16, 32, 64), (1, 4, 16), (1, 5, 6, 16, 128, 129, 130)      # highest LoRA rank; adapters loaded at once; tokens in the batch (vLLM changes its settings at 128; with rank 8, an even number of tokens needs another kernel than an odd one)
def layers():
    """(input size, output sizes) of the four LoRA layers of a model on 1 to 8 GPUs"""
    r = []
    for h, kv, d, hid, ff in MODELS.values():
        for tp in (1, 2, 4, 8):
            if h % tp == kv % tp == 0: r += [(hid, (h * d // tp, kv * d // tp, kv * d // tp)), (h * d // tp, (hid,)), (hid, (ff // tp, ff // tp)), (ff // tp, (hid,))]
    return list(dict.fromkeys(r))
def jobs(gpu): return [(i, o, r, l, m) for i, o in layers() for r in RANKS for l in LORAS for m in TOKENS]
def random_jobs(gpu, R): return (*R.choice(layers()), R.choice(RANKS), R.randint(1, 32), R.choice((R.randint(1, 128), R.randint(1, 8192))))
def launch(job, dev):
    k, outs, rank, loras, m = job; B = torch.bfloat16; E = lambda *s, t=B: torch.empty(*s, dtype=t, device=dev); i32 = lambda *s: E(*s, t=torch.int32); s = len(outs)
    A, Bw = [E(loras, 1, rank, k) for _ in outs], [E(loras, 1, o, rank) for o in outs]; buf = E(s, m, rank, t=torch.float32); L._LORA_A_PTR_DICT.clear(); L._LORA_B_PTR_DICT.clear()
    meta = i32(m), i32(m), i32(loras + 1), i32(loras + 2), i32(loras + 1), torch.tensor([False]), torch.tensor([1])      # punica: which token uses which adapter
    S._lora_shrink(E(m, k), A, buf, *meta, 1.0); X._lora_expand(buf, Bw, E(m, sum(outs)), *meta, offset_start=0, add_inputs=True)
