# One-minute test for a real MI350X or MI355X

Does Triton's "block ping-pong" schedule give wrong output on real hardware? In the emulator it does ([details](../docs/PINGPONG_BUG.md)), but nobody has run this on a real GPU yet.

```bash
python pingpong_check.py
```
It needs only torch and Triton, and it installs and changes nothing. Use a GPU that is free. It takes about a minute: 20 seconds with ping-pong on, 20 with it off, plus compiling. It compares every output with an exact reference from the CPU.

| Result | Exit code | Meaning |
|---|:---:|---|
| `FAIL` | 1 | Wrong output. If only ping-pong on is wrong, the bug is real on hardware. Until it's fixed, set `TRITON_HIP_USE_BLOCK_PINGPONG=0` and start with an empty Triton cache |
| `PASS` | 0 | No wrong output in these runs. It is a timing problem, so read it as "not seen", not "impossible" |
| `NOT TESTED` | 2 | Another GPU, an error, or a Triton version that doesn't use ping-pong here |

**Whatever it says, please [post the full output](https://github.com/DevManpreet5/rocjitsu-kernel-check/issues/new?template=mi355x-result.yml).** It lists the GPU, the versions and the counts. A PASS helps too.

| Option | Meaning |
|---|---|
| `--seconds 60` | test longer (default 20 for each of the two modes) |
| `--sizes 1x4,2x16,8x8` | tiles x loop rounds. Use an even number of rounds: with an odd one, Triton doesn't use ping-pong and the test proves nothing |
| `--any-gpu` | give a verdict on another GPU too. Without it, the answer there is always NOT TESTED |

In the emulator, with Triton main and small sizes, it says FAIL: 8 of 8 runs are wrong with ping-pong on, and 0 of 11 with it off.
