"""aiter: gemm_afp4wfp4_preshuffle stops with a CompilationError when K is not a whole number of K blocks.
The kernel loads its inputs only under `if EVEN_K:` and has no `else`. This lists every shipped setting (gfx950) that runs into it, with aiter's own repair (get_splitk) applied. Reads files only.
Run: python3 -I afp4_preshuffle_uneven_k.py AITER_DIR"""
import ast, glob, json, os, re, sys
A = sys.argv[1]; src = open(A + "/aiter/ops/triton/gemm/basic/gemm_afp4wfp4.py").read(); ns = {"triton": type("T", (), {"cdiv": staticmethod(lambda a, b: -(-a // b))})}
for n in ast.parse(src).body:
    if isinstance(n, ast.FunctionDef) and n.name == "get_splitk": exec(compile(ast.Module([n], []), "splitk", "exec"), ns)      # aiter's own function
def even(K, c):
    """does the kernel get a whole number of blocks for this K (K counts FP4 values)?"""
    kb, b, s = K // 2, c["BLOCK_SIZE_K"], c.get("NUM_KSPLIT", 1)
    if s > 1: _, b, s = ns["get_splitk"](kb, b, s)
    if b >= 2 * kb: return "smaller block"
    return kb % (b // 2) == 0
bad = tot = 0
for f in sorted(glob.glob(A + "/aiter/ops/triton/configs/gfx950*/**/gemm_afp4wfp4_preshuffled/*.json", recursive=True)):
    m = re.search(r"-N=(\d+)-K=(\d+)", f); prev = 0
    for r, c in json.load(open(f)).items():
        if not isinstance(c, dict): continue
        v = int(re.sub(r"\D", "", r) or 0); rng = f"M={prev + 1}..{v}" if r.startswith("M_LEQ") else f"M>{prev}"; prev = v or prev
        if m:
            tot += 1; K = int(m[2])
            if even(K, c) is False: bad += 1; print(f"{f.split('/configs/')[1].split('/')[0]} N={m[1]} K={K} {rng}: BLOCK_SIZE_K={c['BLOCK_SIZE_K']} NUM_KSPLIT={c.get('NUM_KSPLIT', 1)}")
        elif os.path.basename(f).upper().count("DEFAULT") or not m:
            ks = [K for K in range(256, 16385, 256) if even(K, c) is False]
            if ks: print(f"default file {f.split('/configs/')[1].split('/')[0]} {rng}: fails for {len(ks)} of 64 possible K up to 16384, for example {ks[:4]}")
print(f"{bad} of {tot} shipped settings for a fixed K run into it"); sys.exit(bad > 0)
