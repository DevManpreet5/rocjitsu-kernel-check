"""Only for "check": 20,000 random batches for the models of vllm_attention. Finds kernels that its list of batches forgot.
Left out: more than 32,768 tokens in one batch (inputs above 2 GB need other kernels) and a context of at most 16 tokens."""
import random
import vllm_attention as V
BASE, launch, FILES = "vllm_attention", V.launch, V.FILES
def jobs(gpu, count=20000):
    R = random.Random(1); shapes = list(dict.fromkeys(j[:5] for j in V.jobs(gpu))); r = []
    while len(r) < count:
        n, q = R.choice((1, R.randint(1, 40), R.randint(1, 1024))), R.choice((1, 1, R.randint(2, 8), R.randint(2, 8192)))
        if n * q <= 32768: r.append((*R.choice(shapes), n, q, R.randint(2, 8192), V.CUS[gpu]))
    return r
