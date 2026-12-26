"""Does Triton's "block ping-pong" schedule give wrong output on an MI350X / MI355X (gfx950)?
Runs one matmul kernel many times, first with ping-pong on (Triton's default), then off, and compares every output with an exact reference from the CPU.

The kernel rounds A to FP4 inside its loop. That step passes data through shared memory (LDS) and needs barriers of its own. Ping-pong lets the upper half of the
waves run one barrier behind the lower half, so one half can overwrite shared memory while the other half still reads it."""
import argparse, glob, json, os, subprocess, sys, tempfile, time

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--seconds", type=float, default=20, help="test time for each of the two modes (default 20)")
p.add_argument("--sizes", default="1x4,2x16,8x8", help="tiles x rounds, tried in turn: 8x8 is 8*8 workgroups with 8 loop rounds each")
p.add_argument("--any-gpu", action="store_true", help="run on another GPU than gfx950 too")
p.add_argument("--worker", help=argparse.SUPPRESS)
args = p.parse_args()
T = 256  # tile size: only 256x256 tiles with 8 warps get this ping-pong schedule


def worker():
    import torch, triton, triton.language as tl

    @triton.jit
    def kernel(a, b, sb, c, K, KB, KS, N, TILES_N, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        tl.assume(K > 0); tl.assume(KB > 0); tl.assume(KS > 0); tl.assume(N > 0); tl.assume(TILES_N > 0)  # needed for direct copies into shared memory, and so for ping-pong
        pid = tl.program_id(0)
        m, n = pid // TILES_N * BM + tl.arange(0, BM), pid % TILES_N * BN + tl.arange(0, BN)
        pa = a + m[:, None] * K + tl.arange(0, BK)[None, :]
        pb = b + tl.arange(0, BK // 2)[:, None] + n[None, :] * KB
        ps = sb + n[:, None] * KS + tl.arange(0, BK // 32)[None, :]
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for _ in range(0, K // BK):
            # round A to FP4: one power-of-two scale for each 32 numbers, two 4-bit codes in each byte
            x = tl.load(pa).reshape(BM, BK // 32, 32)
            top = tl.max(tl.abs(x), axis=2, keep_dims=True)
            code = (tl.abs(x) / top * 4).to(tl.uint8)
            code = tl.where(x < 0, code | 8, code)
            lo, hi = tl.split(code.reshape(BM, BK // 32, 16, 2))
            a4 = (lo | (hi << 4)).reshape(BM, BK // 2)
            sa = (top * 0.5 + 126).to(tl.uint8).reshape(BM, BK // 32)
            acc = tl.dot_scaled(a4, sa, "e2m1", tl.load(pb), tl.load(ps), "e2m1", acc=acc)
            pa += BK; pb += BK // 2; ps += BK // 32
        tl.store(c + m[:, None] * N + n[None, :], acc)

    torch.manual_seed(0)
    fp4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
    cases = []
    for s in args.sizes.split(","):
        tiles, rounds = map(int, s.split("x")); n, k = tiles * T, rounds * T
        x = torch.randint(-4, 5, (n, k // 32, 32)) / 2                                  # -2 to 2 in steps of 0.5
        x[..., 0] = 2                                                                   # so that the scale of every group is known
        x = (x * torch.randint(1, 3, (n, k // 32, 1))).reshape(n, k)
        codes, scale = torch.randint(0, 16, (n, k)), torch.randint(127, 129, (n, k // 32))  # scale 127 means 1, 128 means 2
        y = fp4[codes] * (scale - 126).repeat_interleave(32, 1)
        ref = x.double() @ y.double().T                                                 # small multiples of 0.25: float32 holds them exactly
        cases.append((s, tiles, n, k, x.bfloat16().cuda(), (codes[:, ::2] | codes[:, 1::2] << 4).to(torch.uint8).cuda(), scale.to(torch.uint8).cuda(), ref.float().cuda()))

    def launch(case):
        _, tiles, n, k, a, b, sb, ref = case
        c = torch.full((n, n), -1.0, device="cuda")
        kernel[(tiles * tiles,)](a, b, sb, c, k, k // 2, k // 32, n, tiles, T, T, T, num_warps=8, num_stages=2, waves_per_eu=1, matrix_instr_nonkdim=16)
        return c != ref

    r = {"runs": 0, "wrong_runs": 0, "wrong_values": 0, "by_size": {c[0]: [0, 0] for c in cases}, "rows": [T, -1]}
    end = 0
    while r["runs"] < len(cases) or time.time() < end:
        case = cases[r["runs"] % len(cases)]; bad = launch(case); k = int(bad.sum())
        r["runs"] += 1; r["by_size"][case[0]][0] += 1
        if r["runs"] == len(cases): end = time.time() + args.seconds                    # the clock starts when every size ran once, so compiling costs no test time
        if k:
            r["wrong_runs"] += 1; r["wrong_values"] += k; r["by_size"][case[0]][1] += 1
            rows = bad.any(1).nonzero()[:, 0] % T; r["rows"] = [min(r["rows"][0], int(rows.min())), max(r["rows"][1], int(rows.max()))]
    asm = [open(f).read() for f in glob.glob(os.environ["TRITON_CACHE_DIR"] + "/**/*.amdgcn", recursive=True)]
    r["barriers"] = max((t.count("s_barrier") for t in asm), default=0)
    r["gpu"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "?").split(":")[0]
    r["name"], r["triton"], r["torch"] = torch.cuda.get_device_name(0), triton.__version__, torch.__version__
    json.dump(r, open(args.worker, "w"))


def main():
    out = {}
    for mode in ("on", "off"):
        with tempfile.TemporaryDirectory() as d:                                        # an own, empty Triton cache for each mode
            env = {k: v for k, v in os.environ.items() if k != "TRITON_HIP_USE_BLOCK_PINGPONG"}
            env["TRITON_CACHE_DIR"] = d + "/cache"
            if mode == "off": env["TRITON_HIP_USE_BLOCK_PINGPONG"] = "0"                # "on" is Triton's own default
            q = subprocess.run([sys.executable, os.path.abspath(__file__), *sys.argv[1:], "--worker", d + "/r.json"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if not os.path.exists(d + "/r.json"):
                print(q.stdout[-3000:]); print(f"NOT TESTED: the run with ping-pong {mode} stopped with an error (see above)."); return 2
            r = out[mode] = json.load(open(d + "/r.json"))
        if mode == "on": print(f"{r['name']} ({r['gpu']}), Triton {r['triton']}, torch {r['torch']}")
        rows = f", rows {r['rows'][0]} to {r['rows'][1]} of the 256-row tile" if r["wrong_runs"] else ""
        print(f"ping-pong {mode:3s}: {r['wrong_runs']} of {r['runs']} runs wrong ({r['wrong_values']} wrong values{rows}); " + ", ".join(f"{s}: {w}/{n}" for s, (n, w) in r["by_size"].items()), flush=True)
    on, off = out["on"], out["off"]
    if on["gpu"] != "gfx950" and not args.any_gpu: print(f"NOT TESTED: this GPU is {on['gpu']}. The problem is about gfx950 (MI350X, MI355X)."); return 2
    if on["barriers"] <= off["barriers"]: print("NOT TESTED: this Triton did not use the ping-pong schedule for this kernel, so both runs were the same."); return 2
    if off["wrong_runs"]: print("FAIL: wrong output even with ping-pong off, so there is another problem too."); return 1
    if on["wrong_runs"]: print("FAIL: ping-pong gives wrong output on this GPU, and switching it off fixes it."); return 1
    print("PASS: every output was right, with ping-pong on and off."); return 0


sys.exit(worker() if args.worker else main())
