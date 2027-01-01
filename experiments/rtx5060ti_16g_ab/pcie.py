import torch, time, statistics as st

n = 1 << 30
h = torch.empty(n, dtype=torch.uint8).pin_memory()
h.fill_(1)
d = torch.empty(n, dtype=torch.uint8, device="cuda")
r = []
for i in range(12):
    torch.cuda.synchronize()
    t = time.perf_counter()
    d.copy_(h, non_blocking=True)
    torch.cuda.synchronize()
    r.append(n / (time.perf_counter() - t) / 1e9)
print("h2d GB/s", [round(x, 2) for x in r], "median", round(st.median(r), 2))
print("free/total", torch.cuda.mem_get_info())
