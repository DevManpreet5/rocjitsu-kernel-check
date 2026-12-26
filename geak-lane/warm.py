"""warm.py TASK_DIR : compile the candidate before it is timed, by calling every timed size once through GEAK's own leg_runner.
Without it the first timed run also compiles. GEAK then reads the GPU as "waiting for the CPU" (HOST_BOUND_RETRIES) and may time everything twice."""
import importlib.util, json, os, subprocess, sys
import unittest.mock                                       # the real one, before the task folder (which has its own unittest.py) is on the path
def load(name, path): s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
task = os.path.abspath(sys.argv[-1])
if sys.argv[1] != "--child":
    ov = load("harness_lib", task + "/harness_lib.py").build_candidate_overlay(task, json.load(open(task + "/meta.json"))); ov = ov[1] if isinstance(ov, tuple) else ov
    p = os.environ.get("PYTHONPATH"); sys.exit(subprocess.run([sys.executable, os.path.abspath(__file__), "--child", task], env={**os.environ, "PYTHONPATH": ov + (os.pathsep + p if p else "")}).returncode)
sys.path.insert(0, task); lr = load("leg_runner", task + "/leg_runner.py"); load0 = lr._load
def patched(name, path):
    m = load0(name, path)
    if name == "harness_lib": m.time_op = lambda call, **k: (call(), None)[1]
    return m
lr._load = patched; sys.argv = ["leg_runner.py", "--task", task, "--mode", "time"]; lr.main()
