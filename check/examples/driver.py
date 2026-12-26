import torch
SIZES = [(64, 64, 64), (50, 70, 90), (1, 3, 200), (129, 65, 33)]
def data(s): m, n, k = s; return torch.randn(m, k), torch.randn(k, n)
def run(kernel, s): a, b = data(s); return kernel.run(a.to("cuda"), b.to("cuda"))
def reference(s): a, b = data(s); return (a.double() @ b.double()).float()
TOL = 3e-3      # Triton's default tl.dot uses the less exact xf32 format on MI300X
