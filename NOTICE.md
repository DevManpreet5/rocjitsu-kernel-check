# Parts that come from others

| File | From | License |
|---|---|---|
| `configs/*.json` | rocJITsu's own `gfx942_cdna3.json` and `gfx950_mi350x.json` ([rocm-systems](https://github.com/ROCm/rocm-systems), `emulation/rocjitsu/configs`), with the race detector and a CPU limit added | MIT, Copyright (c) 2025-2026 Advanced Micro Devices, Inc. |
| `repro/geak_topk/orig.py`, `kernel.py` | aiter's top-k kernel and a changed copy, both as recorded in [GEAK](https://github.com/AMD-AGI/GEAK), branch `GEAK_v3.2`, `knowledge_base.json` | MIT, Copyright (C) 2025-2026 Advanced Micro Devices, Inc. |
| The kernel `_routing_sigmoid_top1_kernel` in `repro/routing_overrun.py` and `repro/routing_128_experts.py` | aiter's MoE routing kernel, as recorded in the same GEAK file | MIT, Copyright (C) 2025-2026 Advanced Micro Devices, Inc. |
| Context lines in `geak-lane/geak.patch` | GEAK V5 | Apache License 2.0, Copyright (c) 2026 Advanced Micro Devices, Inc. |

The idea to compare race reports by kernel, kind of race and instruction names, and the use of odd sizes, come from AMD's [AgentKernelArena](https://github.com/AMD-AGI/AgentKernelArena).

## MIT License (for the parts marked MIT above)
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

The Apache License 2.0 is at https://www.apache.org/licenses/LICENSE-2.0
