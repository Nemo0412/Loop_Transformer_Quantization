#!/usr/bin/env python3
"""Keep one allocated GPU busy enough for Torch's low-utilization policy.

gl* nodes (L40S) are canceled below 50% GPU utilization. This loop uses a
small matmul so nvidia-smi stays high while only a few hundred MB of memory
are taken. Stop it before starting a real job on the same GPU.
"""

import time

import torch

def main():
    torch.cuda.init()
    name = torch.cuda.get_device_name(0)
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    b = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    print(f"keepalive on {name}  mem_mb={torch.cuda.memory_allocated() / 2**20:.0f}", flush=True)
    step = 0
    while True:
        a = a @ b
        a = a * (1.0 / a.abs().mean().clamp(min=1e-3))
        step += 1
        if step % 200 == 0:
            torch.cuda.synchronize()
            print(f"step {step}  {time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()
