"""A kernel recorded in GEAK v3.2's public knowledge base with a 1.31x speedup returns wrong top-k values for long rows (tested wrong: 40000 and 128256 columns;
right: 600, 1500, 8192, where another kernel is used). Cause, in topk_stage1_kernel: `big = tl.where(eq, tl.zeros_like(cols), cols + CHUNK_SIZE); idx = tl.min(big)`
always gives index 0, not the position of the maximum, so the largest value is returned k times.
Usage: python geak_topk_wrong_index.py [columns]   (any GPU, or under rocjitsu)"""
import importlib.util, os, torch
D = os.path.dirname(os.path.realpath(__file__)) + "/geak_topk/"
def load(f): s = importlib.util.spec_from_file_location(f, D + f + ".py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
import sys; N = int((sys.argv + ["128256"])[1]); print("device:", torch.cuda.get_device_name(0)); x = torch.randn(2, N, generator=torch.Generator().manual_seed(1)); right = torch.topk(x, 4).values
for f in ("orig", "kernel"): v, i = load(f).triton_op(x.cuda(), 4); print(f"{f:7} row 0 values", [round(z, 3) for z in v[0].tolist()], "positions", i[0].tolist(), "right" if torch.equal(v.cpu(), right) else "WRONG, should be " + str([round(z, 3) for z in right[0].tolist()]))
