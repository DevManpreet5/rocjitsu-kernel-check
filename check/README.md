# Compare a changed kernel with its original

```bash
check/check.sh ORIGINAL.py CHANGED.py DRIVER.py [arch=gfx942] [triton=3.8.0] [timeout=300]
```
Runs both versions in the emulator, in the sandbox and with the same Triton, and prints one verdict with the reasons. **Only problems that the original doesn't have count**, because good kernels can have race reports too.

| Verdict | Exit code | Meaning |
|---|:---:|---|
| `PASS` | 0 | no new problem at these sizes. This does not prove that the kernel is correct |
| `FAIL` | 1 | does not compile or start, wrong or missing output, a write outside a buffer, a changed input, the same output buffer in every call, or a new race |
| `UNCLEAR` | 2 | the emulator can't decide, for example after a timeout. Let the real GPU decide |

## The driver
The kernel files each have a `run` function that launches the kernel. The driver says which sizes to try and what the right answer is. This is all of `examples/driver.py`:
```python
import torch
SIZES = [(64, 64, 64), (50, 70, 90), (1, 3, 200), (129, 65, 33)]
def data(s): m, n, k = s; return torch.randn(m, k), torch.randn(k, n)
def run(kernel, s): a, b = data(s); return kernel.run(a.to("cuda"), b.to("cuda"))
def reference(s): a, b = data(s); return (a.double() @ b.double()).float()
TOL = 3e-3      # Triton's default tl.dot uses the less exact xf32 format on MI300X
```
- `reference` and `TOL` are optional. Without `reference`, the original's output is the right answer.
- **Use sizes that are not multiples of the tile size**, and at least one large one. Many bugs are invisible at 64 x 64 x 64.
- The driver can also be a task folder of AMD's [AgentKernelArena](https://github.com/AMD-AGI/AgentKernelArena).

## Try it
```bash
check/check.sh check/examples/good.py check/examples/good_renamed.py check/examples/driver.py     # PASS
check/check.sh check/examples/good.py check/examples/bad_barrier.py check/examples/driver.py      # FAIL
check/examples/test_all.sh                                                                        # all examples
python check/examples/mutate.py KERNEL.py OUTDIR                                                  # plant bugs in your own kernel
```

## When is it UNCLEAR?
- A run did not finish in time, or needs something that the emulator or this machine doesn't have.
- The only new report is a "write after read" inside one wave. The detector is known to be too strict there.
- A barrier lies between the two instructions, and only the wait before it is missing. AMD's compiler often leaves it out on purpose, but in [triton #11696](https://github.com/triton-lang/triton/issues/11696) this pattern gave wrong output on a real MI300X.
- Several threads store to the same place, and the values could not be compared. If they can be compared, the same value is harmless and different values are a FAIL.

## Files
| File | What |
|---|---|
| `check.py` | starts both versions, compares the results and gives the verdict |
| `runner.py` | runs inside the emulator: guard areas, marker values, and a watch on the inputs |
| `barrier.py` | reads the machine code: can the two instructions of a race report run at the same time at all? |
| `aka_driver.py` | the driver for AgentKernelArena tasks |
| `examples/` | 4 harmless and 8 broken versions of a small matmul |
