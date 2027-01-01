"""Host-to-device rate of 1 GiB pinned copies, used for the host tier in host.yaml."""

import statistics
import time

import torch

n = 1 << 30
host = torch.empty(n, dtype=torch.uint8).pin_memory()
host.fill_(1)
card = torch.empty(n, dtype=torch.uint8, device="cuda")
rates = []
for _ in range(12):
    torch.cuda.synchronize()
    start = time.perf_counter()
    card.copy_(host, non_blocking=True)
    torch.cuda.synchronize()
    rates.append(n / (time.perf_counter() - start) / 1e9)
print("h2d GB/s", [round(x, 2) for x in rates], "median", round(statistics.median(rates), 2))
print("free/total", torch.cuda.mem_get_info())
