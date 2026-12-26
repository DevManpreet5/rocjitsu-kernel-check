"""Stand-ins, so that vLLM's own kernel files load without installing vLLM. The kernel files themselves are read unchanged from VLLM_SRC."""
import importlib.util, os, sys, types, torch, triton, triton.language as tl
SRC = os.environ.get("VLLM_SRC") or sys.exit("set VLLM_SRC to a folder with vLLM's source (the same version as on the GPU machine)")
class Dummy:                              # any other vLLM name: can be called and has any attribute, does nothing
    def __call__(self, *a, **k): return a[0] if len(a) == 1 and callable(a[0]) else Dummy()
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        return Dummy()
    def __or__(self, o): return self
    __ror__ = __or__
class Any_(types.ModuleType):
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        return Dummy()
class Finder:
    def find_spec(self, name, path=None, target=None): return importlib.util.spec_from_loader(name, self, is_package=True) if name.split(".")[0] == "vllm" else None
    def create_module(self, spec): return Any_(spec.name)
    def exec_module(self, m): m.__path__ = []
sys.meta_path.insert(0, Finder()); no = staticmethod(lambda *a, **k: False)
class Platform:                           # vLLM's answers on an MI300X (gfx942) or MI350X (gfx950)
    is_rocm = staticmethod(lambda: True); is_cuda = is_xpu = is_integrated_gpu = is_device_capability = is_device_capability_family = has_device_capability = no
    fp8_dtype = staticmethod(lambda: torch.float8_e4m3fn)
import vllm.triton_utils, vllm.platforms, vllm.platforms.rocm as rocm, vllm.envs
vllm.triton_utils.tl, vllm.triton_utils.triton, vllm.platforms.current_platform, vllm.envs.VLLM_BATCH_INVARIANT = tl, triton, Platform, False
for n in "on_gfx1x on_gfx11 on_gfx1100 on_gfx1201 on_gfx950 on_gfx90a on_rdna4 on_gfx12x".split(): setattr(rocm, n, lambda: False)
FILES = []
def real(name):
    """load the real file of this vLLM module"""
    f = f"{SRC}/{name.replace('.', '/')}.py"; s = importlib.util.spec_from_file_location(name, f); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); FILES.append(f); return m
