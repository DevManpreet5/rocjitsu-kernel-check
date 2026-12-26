# Triton's ping-pong schedule gives wrong output on the MI350X

**In short:** Triton's "block ping-pong" schedule is on by default. If the loop also has barriers of its own, the two halves of the threads end up in the wrong steps, and one half overwrites shared memory that the other half still has to read. The output is wrong, without any error.

| | |
|---|---|
| **Seen on** | emulated MI350X (`gfx950`), Triton 3.8.0, 3.9.0, AMD's nightly and triton-lang main of 23 December 2026 |
| **Not proven yet** | on a real MI350X or MI355X. [`mi355x/pingpong_check.py`](../mi355x/README.md) is made for that and takes about a minute |
| **Until there is a fix** | `TRITON_HIP_USE_BLOCK_PINGPONG=0`, with an empty Triton cache |
| **Is it new?** | As far as I can tell, yes. The cause is different from all the reports below, none of their fixes helps, and I found no public report of it. I haven't filed one yet |

The [post](https://devmanpreet5-portfolio.vercel.app/blog2/index.html) explains the same thing with moving pictures. In the tables below, this bug is called "bug 1".

**On this page:** [Who is affected](#who-is-affected) · [The cause](#the-cause) · [Which K shows it](#which-k-shows-it) · [Known reports](#the-known-reports-next-to-it) · [Triton main](#newest-triton-lang-main) · [Repeat it](#repeat-it)

## Who is affected
You need all of these:
- an MI350X or MI355X
- `tl.dot_scaled` with 256 x 256 tiles and 8 warps
- a loop with at least 2 rounds that also passes data through shared memory, for example because it rounds its input to FP4
- row lengths that let Triton use ping-pong, see [Which K shows it](#which-k-shows-it)

In aiter, that is `batched_gemm_a16wfp4` with one of its shipped settings (N = 8192, K = 8192, more than 256 rows).

## The cause
Ping-pong as planned: one half of the waves multiplies while the other half loads, and at every barrier they swap.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/pingpong-dark.gif">
  <img src="img/pingpong-light.gif" width="860" alt="Animation of ping-pong as planned. Waves 0 to 3 multiply while waves 4 to 7 load, and at every barrier they swap.">
</picture>

What happens in this loop, between the same two barriers:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/breaks-dark.gif">
  <img src="img/breaks-light.gif" width="860" alt="Animation between two barriers. Waves 0 to 3 write to shared memory after 171 instructions. Waves 4 to 7 read the same place after 592 instructions and get the overwritten data.">
</picture>

Ping-pong lets waves 0-3 ("lower half") run one barrier ahead of waves 4-7 ("upper half"). That is only safe if the loop has just the barriers that ping-pong planned for.
Rounding A to FP4 adds steps that pass data through shared memory, and each step brings its own barriers. The loop then has 8 barriers, so the two halves are in the wrong steps at the same time:

```
Triton 3.9.0, repro/triton_pingpong_race.py. Both columns run at the same time, between the same two barriers.
waves 0-3 (one barrier ahead)                      waves 4-7
s_barrier                          @4338           s_barrier                          @3398
  ... 171 instructions                               ... 592 instructions
ds_write_b128 v165, ...            @4750           ds_read_b128 v[232:235], v16       @41B8
ds_write_b128 v165, ... offset:256 @4758   ---->   ds_read_b128 v[252:255], v16 +512  @41C0   reads what waves 0-3 just wrote
s_waitcnt lgkmcnt(0)               @47A8           s_waitcnt lgkmcnt(0)               @42EC
s_barrier                          @48D0           s_barrier                          @4338
```
Every wait is there and every wave passes every barrier. The barriers just pair up the wrong steps. The write comes after 171 instructions and the read after 592, so on a real GPU the write should usually come first.

**In the source:** `transformTwoClusterWithAsyncAndAll` in `BlockPingpong.cpp` moves the async copies into one step and puts "all other ops" into the other. It never checks if those ops need barriers. For a plain `tl.dot`, the pass does check for extra shared-memory work and gives up; for `tl.dot_scaled` it returns before that check.

**Control** (`repro/pingpong_control.py`, same tile, same schedule, Triton 3.9.0):

| | ping-pong on | ping-pong off |
|---|---|---|
| A rounded inside the loop | 20,471 of 65,536 values wrong, 9 races | right, 0 races |
| A already in FP4 | right, 1 report (see "Side find") | right, 0 races |

## Which K shows it
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/which-k-dark.png">
  <img src="img/which-k-light.png" width="860" alt="Loop rounds against scales per row. All wrong results are in the columns 16, 32, 48 and 64. K = 1024 gives wrong output.">
</picture>

**With tightly packed rows, K must be a multiple of 512. A test with K = 768 passes and proves nothing.** (Tests of 27 December, Triton 3.9.0, emulated MI350X.)

Each loop round covers 256 of K, and each row of the second matrix has one scale for every 32 numbers. Triton uses ping-pong only if the number of scales per row is a multiple of 16.

| K | loop rounds | scales per row | output |
|---:|---:|---:|---|
| 256 | 1 | 8 | right |
| 512 | 2 | 16 | **wrong** |
| 768 | 3 | 24 | right |
| 1024 | 4 | 32 | **wrong** |
| 1280 | 5 | 40 | right |
| 1536 | 6 | 48 | **wrong** |
| 1792 | 7 | 56 | right |
| 2048 | 8 | 64 | **wrong** |

Is it the number of rounds or the length of the rows? Five more runs with unused space at the end of each row separate the two:

| loop rounds | scales per row | output |
|---:|---:|---|
| 3 | 32 | **wrong** |
| 5 | 48 | **wrong** |
| 4 | 40 | right |
| 2 | 24 | right |
| 1 | 16 | right |

So the bug follows the row length. The last row is right because a single round has no second round to collide with.

Repeat the first table with `scripts/emu.sh gfx950 3.9.0 repro/triton_pingpong_race.py -- rounds=3` and other numbers of rounds. The script always packs its rows tightly, so it can't do the second table.

## The known reports next to it
I ran the public script of each report, with one line changed (see `repro/README.md`). The race detector flagged all three on the broken version. These three are confirmed on real GPUs by their authors. The emulator's output was right in all three, so there the race report is the only sign.

| | where the two accesses are | what is missing | ping-pong off helps | fixed by | in 3.9.0 and AMD's nightly | in main |
|---|---|---|---|---|---|---|
| **Bug 1** | in the loop, the two halves of the waves | nothing: the barriers pair the wrong steps | **yes** | **no fix found** | still wrong | still wrong |
| **aotriton #295** | before the loop, waves of the same half | the barrier | no (report: 2400 of 2400 wrong) | #11719, by my reading | has the fix | has the fix |
| **ROCm/triton #985** | in the loop, one single wave | the order: the copy moved above the wait | no | LLVM 41c4167c | has the fix, 0 races | **8 races again**, see below |
| **triton #11696** | in the loop, the two halves | the wait before the barrier | yes | #11765 | has the fix, 0 races | has the fix, 0 races |

```
aotriton #295 (kernel inside torch)        ROCm/triton #985 (3.8.0)                    triton #11696 (3.8.0, MI300X)
ds_read2_b32 v[34:35], v66   @3C7C         ds_read_b128 v[28:31], v20      @217C       ds_read2_b32 ...            @1F88
  no s_barrier here                          no s_waitcnt lgkmcnt here                   no s_waitcnt lgkmcnt(0) here
global_load_lds_dword ...    @4150         buffer_load_dwordx4 ... lds     @21A8       s_barrier                   @1FFC
s_barrier                    @4674         s_waitcnt lgkmcnt(5)            @21B8       s_waitcnt lgkmcnt(14)       @2000
                                                                                       ds_write2st64_b32 ...       @2118
```

**About #295:** its authors did not find the missing instruction. The emulator points at one: key tile 2 is copied over key tile 0 before the loop, with no barrier after the reads of tile 0. That fits their finding that tile 0 gets values of tile 2, and it is the case that #11719 describes. AOTriton's compiler (`aa3cf1a1`) does not have #11719. I did not rebuild their image, so the link to #11719 is my reading, not a test.

## The five fixes in FlagTree #2051
| fix | what it changes | why it is not bug 1 |
|---|---|---|
| #8906 | another schedule, only for plain `tl.dot` with 3 stages | bug 1 uses `tl.dot_scaled` with 2 stages |
| #9027 | places the inputs of a dot before the dot (compile error) | bug 1 compiles |
| #10585 | no ping-pong if a load in the loop has a changing mask, plain `tl.dot` | bug 1 has no masks |
| #11208 | no ping-pong for loops with two scaled dots (compile error) | bug 1 has one |
| #11765 | the wait of #11696, in the schedule for plain `tl.dot` | bug 1 has all its waits |

3.9.0 and AMD's nightly contain all of them except #11208. The main I tested contains all five, and bug 1 is still there.

**The closest relative is FlagTree #2049** (merged 17 December): there too the two halves are one barrier apart and every wait is right for its own wave. But it is about attention loops with two dots, and its fix changes only that schedule. Two reports sound alike but are not it: triton #13269 (`dot_scaled` wrong on MI350X) was closed because its test script was broken, and #13059 is an overflow in Triton's loop analysis. Triton PR #12877 (open) turns ping-pong off for a race checker because that checker can't follow it; it fixes nothing.

## Newest triton-lang main
AMD's nightly is not main: its Triton branched off on 1 October and misses 576 newer commits. So I built main myself, commit `c68bbcd2` (23 December), with the LLVM and AMD compiler files that Triton itself pins.

| on main, emulated MI350X | ping-pong on | off |
|---|---|---|
| `mi355x/pingpong_check.py` | 8 of 8 runs wrong | 0 of 11 wrong |
| `repro/triton_pingpong_race.py` | 20,480 of 65,536 values wrong, 11 races | right, 0 races |
| aiter `batched_gemm_a16wfp4`, 257 x 512 x 1024 | 32,768 of 131,584 values wrong, 9 races | right, 0 races |
| control, A already in FP4 | right | not run on main |

**A second thing on main: #985 may be back.** Its script gets 8 race reports on main, like on the broken 3.8.0, and 0 on 3.9.0 and the nightly. The loop has the same order as in the report again: the next copy (`@1D94`) starts before the wait for the reads (`@1D80`). With 2 warps or without async copy it is clean, as in the report. The output is right in the emulator, but it was right there on 3.8.0 too, where real GPUs were wrong. A possible reason is LLVM change #224065 of 14 October, which brought part of the reverted optimization back; I did not test that. No release has it yet. To check it, run the script from the report on a real MI355X with a build of main.

## Side find, not a proven bug
The normal FP4 matmul (A already in FP4) has 2 shared-memory reads still open at the ping-pong barrier, the pattern of #11696. #11765 fixed it only for `tl.dot`; the `tl.dot_scaled` schedule still has the bare `s_barrier`. The output is right in the emulator, and the other half only starts a slow copy from main memory after it, so it may never show. **Unclear.**

## Repeat it
```
scripts/emu.sh gfx950 3.9.0 mi355x/pingpong_check.py -- --seconds 1 --sizes 1x4      # the MI355X test in the emulator: FAIL
scripts/emu.sh gfx950 3.9.0 repro/triton_pingpong_race.py                            # the smallest version: WRONG
scripts/emu.sh gfx950 3.9.0 repro/triton_pingpong_race.py TRITON_HIP_USE_BLOCK_PINGPONG=0      # schedule off: OK
scripts/emu.sh gfx950 3.9.0 repro/pingpong_control.py -- round                       # rounding inside the loop: WRONG
scripts/emu.sh gfx950 3.9.0 repro/pingpong_control.py -- noround                     # the control: OK
scripts/emu.sh gfx950 3.8.0 third_party/rocm_triton_985.py -- --reps 2 --n 256       # the three public scripts, after changing one line each
scripts/emu.sh gfx942 3.8.0 third_party/triton_11696.py -- 1
scripts/emu.sh gfx950 venv third_party/aotriton_295.py -- 1,1,2049,2049,64 1
```
