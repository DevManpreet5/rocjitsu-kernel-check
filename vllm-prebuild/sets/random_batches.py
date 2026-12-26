"""Only for "check": RANDOM_OF=vllm_mla (or vllm_lora) tries 20,000 random batches, to find kernels that the set's own list forgot."""
import importlib, os, random
BASE = os.environ["RANDOM_OF"]; V = importlib.import_module(BASE); launch, FILES = V.launch, V.FILES
def jobs(gpu): R = random.Random(1); return [V.random_jobs(gpu, R) for _ in range(20000)]
