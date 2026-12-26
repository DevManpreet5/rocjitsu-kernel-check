1. Tests if Triton's "block ping-pong" schedule gives wrong output on a real MI350X or MI355X. Needs only torch and Triton; nothing is installed or changed.
2. Run on a free GPU: `python pingpong_check.py`. It takes about a minute (20 seconds with ping-pong on, 20 with it off, plus compiling); `--seconds 60` tests longer.
3. **FAIL** (exit 1): wrong output with ping-pong on. If off is right, the bug is real. Until it's fixed, set `TRITON_HIP_USE_BLOCK_PINGPONG=0`, with an empty Triton cache.
4. **PASS** (exit 0): no wrong output. It is a timing problem, so a PASS means "not seen in this many runs", not "impossible".
5. **NOT TESTED** (exit 2): another GPU, an error, or a Triton that doesn't use ping-pong here. Please keep the full output: it lists the GPU, the versions and the counts.
