"""Evaluate replay cost and its derivatives in a fit, without rerunning the scheduler."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

Terms = dict[str, np.ndarray]


def _parts(t: Terms):
    """Express max(compute, read) as read + max(0, compute-read).

    The same construction with a min handles ring versus one-shot.
    A TTFT has one entry per state before the first token. For a mean
    TPOT, all states collapse into a single weighted entry.
    """
    n, layers, latency, head = t["base"][:4]
    if "seq" in t:
        index, compute, slope, read, count = t["tab"].T
        index = index.astype(int)
        fixed, link, cast = t["extra"]
        w = np.ones_like(fixed)
        subset = np.arange(len(w))
    else:
        compute, slope, read, count = t["tab"].T
        index = np.zeros(len(read), dtype=int)
        fixed = t["base"][4:5]
        w, link, cast = t["extra"]
        link, first, inv = np.unique(link, return_index=True, return_inverse=True)
        cast = cast[first]
        w = np.bincount(inv, weights=w)
        subset = np.zeros(len(w), dtype=int)

    def total(ix, values):
        return np.bincount(ix, weights=values, minlength=len(fixed))

    # When the read already dominates at peak bandwidth on a pure
    # decode, the max can never switch branches. Eliminate those terms.
    active = (slope != 0) | (compute > read)
    projected = cast > head
    fixed = fixed + total(index[~active], latency * count[~active])
    linear = total(index[~active], (read[~active] - latency) * count[~active])
    linear = linear + total(subset[~projected], w[~projected] * head)
    ix = np.r_[index[active], subset[projected]]
    floor = np.r_[np.full(active.sum(), latency), np.zeros(projected.sum())]
    work = np.r_[compute[active] - slope[active], cast[projected]]
    prefill = np.r_[slope[active], np.zeros(projected.sum())]
    memory = np.r_[read[active] - latency, np.full(projected.sum(), head)]
    weight = np.r_[count[active], w[projected]]
    fixed = fixed + total(ix, floor * weight)
    linear = linear + total(ix, memory * weight)
    roof = (ix, (work - floor) * weight, prefill * weight, memory * weight)
    if n > 1:
        factor = 2 * layers * w
        network = (subset, (2 * (n - 1) - 1) * factor, (n - 1) * (1 - 2 / n) * link * factor)
        hop = total(subset, factor)
        fixed = fixed + total(subset, (n - 1) * link * factor)
    else:
        network = (subset[:0], link[:0], link[:0])
        hop = np.zeros(len(fixed))
    return (fixed, linear, hop), roof, network


def _join(rows):
    return [np.concatenate(column) for column in zip(*rows, strict=True)]


class Response:
    """Pack the states of the whole training portion of a fold into one vector."""

    def __init__(self, ttft: list[Terms], tpot: list[Terms]):
        if not ttft or not tpot:
            raise ValueError("need both time-to-first-token and decode measurements")
        self.n = len(ttft)
        self.ntp = len(tpot)
        scalar, roofs, links, paths = [], [], [], []
        groups = defaultdict(list)
        self.requests = 0
        offset = 0
        for j, t in enumerate(ttft + tpot):
            s, roof, network = _parts(t)
            scalar.append((*s, np.full(len(s[0]), j, dtype=int)))
            roofs.append((roof[0] + offset, *roof[1:]))
            links.append((network[0] + offset, *network[1:]))
            if j < self.n:
                req, ix = t["seq"].T
                size = int(req[-1] + 1)
                if size % 2 or ix.max() >= len(s[0]):
                    raise ValueError("expected an even number of complete requests")
                paths.append((req + self.requests, ix + offset))
                groups[size].append((j, self.requests))
                self.requests += size
            offset += len(s[0])
        self.fixed, self.linear, self.network, self.row = _join(scalar)
        self.layer, self.work, self.prefill, self.memory = _join(roofs)
        self.link, self.alpha, self.beta = _join(links)
        self.request, self.path = _join(paths)
        self.windows = []
        for size, pairs in groups.items():
            rows, start = np.array(pairs).T
            self.windows.append((size // 2, rows, start[:, None] + np.arange(size)))

    def evaluate(self, log_values: np.ndarray, *, jac: bool = False):
        """One vector of log(bandwidth, hop, launch, prefill, host) per observation."""
        bw, hop, launch, efficiency, host = np.exp(log_values).T
        inv = 1 / bw[self.row]
        rate = self.prefill * (1 / efficiency[self.row[self.layer]])
        delta = self.work + rate - self.memory * inv[self.layer]
        ring = self.alpha * hop[self.row[self.link]] - self.beta

        def total(ix, w):
            return np.bincount(ix, weights=w, minlength=len(self.fixed))

        def by_request(y):
            return np.bincount(self.request, weights=y[self.path], minlength=self.requests)

        costs = (
            self.fixed
            + self.linear * inv
            + self.network * hop[self.row]
            + launch[self.row]
            + total(self.layer, np.maximum(0, delta))
            + total(self.link, np.minimum(0, ring))
        )
        times = by_request(costs)
        # The derivative follows the pair at the median, even when the
        # two requests involved change between optimizer iterations.
        pair = np.empty((self.n, 2), dtype=int)
        for k, rows, indices in self.windows:
            sel = np.argpartition(times[indices], (k - 1, k), axis=1)[:, k - 1 : k + 1]
            pair[rows] = np.take_along_axis(indices, sel, axis=1)
        y = np.r_[times[pair].mean(axis=1) + host[: self.n], costs[-self.ntp :]]
        if not jac:
            return y

        def reduce(derivative):
            return np.r_[by_request(derivative)[pair].mean(axis=1), derivative[-self.ntp :]]

        return y, np.column_stack(
            [
                reduce(inv * (-self.linear + total(self.layer, self.memory * (delta > 0)))),
                reduce(hop[self.row] * (self.network + total(self.link, self.alpha * (ring < 0)))),
                reduce(launch[self.row]),
                reduce(total(self.layer, -rate * (delta > 0))),
                np.r_[host[: self.n], np.zeros(self.ntp)],
            ]
        )
