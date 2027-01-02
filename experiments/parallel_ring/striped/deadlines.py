"""A schedule envelope for the four-stripe detector, in 1 GHz cycles.

Derived from the layer schedule and timing assumptions of strongkeep-debug,
Lamport PR #455 at b43a55b, Apache-2.0. Modified by Neutize for striped reads.
This replay starts at the receiver. Check every queue slot before recycling it.
Use all 80 floors of a real step, including changes to time spent outside the layers.
The Lamport engine and its leaderboard score are unchanged.
"""

import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

from lamport import _core, machine


def rounded(a, b):
    return (a + b - 1) // b


def chunks(count, group=False):
    """Count output slices in 64 columns, gate and up evaluated side by side."""
    n = 2 if group else 1
    steps = rounded(count, 14 // n)
    small, plus = divmod(count, steps)
    return [v * n for v in [small + 1] * plus + [small] * (steps - plus)]


class Raster:
    """One layer or the vocabulary head. A word is a 4 KiB page.

    The producer returns 16 pages per burst. The consumer can leave a partial
    slot live across waves. Each slot holds a tag, final beat time including
    check and steering, and credit return. A negative return means in use.
    """

    def __init__(self, opening, length, receiver, banks):
        self.opening = opening
        self.length = length
        self.receiver = receiver
        self.banks = banks
        self.fifo = [(-1, 0, 0)] * banks
        self.word = 0
        self.finished = 0
        self.clock = 0
        self.stall = 0
        self.refresh = []
        self.tally = Counter()
        self.restart = True
        self.check_margin = 10**9

    def consume(self, packets, duration):
        # Packet order is strictly increasing. A partially-used entry stays allocated.
        first = self.word // 16
        stop = self.word + packets
        last = (stop - 1) // 16
        assert last - first < self.banks
        latest = 0
        for packet in range(first, last + 1):
            ix = packet % self.banks
            tag, arrive, free = self.fifo[ix]
            if tag != packet:
                # No entry may be overwritten before the final reader's acknowledgement.
                assert tag == packet - self.banks or (tag == -1 and packet < self.banks)
                assert tag < 0 or free > 0
                self.stall += max(0, free - self.finished)
                launch = max(self.finished, free)
                if packet % 16 == 0 or self.restart:
                    self.tally["open"] += 1
                    launch += self.opening
                    self.restart = False
                launch += (launch + self.receiver) % 2
                self.finished = launch + self.length
                self.tally["burst"] += 1
                arrive = self.finished + self.receiver
                assert free <= launch
                self.fifo[ix] = (packet, arrive, -1)
            else:
                assert free == -1
            # Even return and odd read starts select opposite FIFO phases.
            latest = max(arrive, latest)
        begin = max(self.clock, latest + 18)
        begin += 1 - (begin % 2)
        # Pay 8 ns transport, 8 ns steering and 2 ns to latch the fault.
        # The nominal receiver reserves 24 ns in total. Even an error in
        # the final bit has to be visible before the first FIFO read.
        # Extra receiver delay moves both the flag and the data.
        first_read = begin - 16
        last_flag = latest - 24 + 8 + 8 + 2
        assert first_read % 2 == 1 and first_read >= last_flag
        self.check_margin = min(self.check_margin, first_read - last_flag)
        self.clock = begin + duration
        for packet in range(first, stop // 16):
            ix = packet % self.banks
            tag, arrive, free = self.fifo[ix]
            assert tag == packet and begin - 16 >= arrive + 2 and free == -1
            self.fifo[ix] = (packet, arrive, self.clock + 2)
        self.word = stop

    def dense(self, rows, slices, paired=False, end=False):
        cut = chunks(slices, paired)
        for index, active in enumerate(cut):
            if index and end:
                self.finished = self.clock
                self.restart = True
            for _ in range(rows // 64):
                self.consume(active, 32)
            self.clock += 117 if end or index + 1 == len(cut) else 52

    def window(self):
        # QK and PV staggered by two ticks. Four current packets are already local.
        for n in range(135):
            for bp in [n, n - 2]:
                if 0 <= bp < 128:
                    self.consume(32, 64)
                else:
                    self.clock += 64
            self.clock += 64
        self.clock += 64 + 49 + 144

    def refresh_barrier(self, count):
        self.restart = True
        self.finished += self.receiver + self.length
        self.refresh.append(self.finished)
        self.tally["refresh"] += count
        self.finished += self.opening * count

    def block(self, ring, count, guard):
        self.consume(16, 64)
        self.clock += 128
        self.dense(8192, 20)
        self.clock += 215
        self.clock += 1 - self.clock % 2
        self.window()
        self.dense(1024, 128)
        self.clock += 140
        self.refresh_barrier(count)
        self.clock += ring + 128
        self.dense(8192, 56, True)
        self.clock += 215
        self.dense(3584, 128)
        self.clock += 140
        assert self.word == 2145 * 16
        self.refresh_barrier(count)
        append = max(self.finished, self.clock)
        write = 2 * (self.opening + self.length + 32 + 8)
        self.slack = ring + self.clock - append - write - guard
        self.tally.update(open=2, burst=2)
        self.body = self.clock - ring
        assert self.tally == Counter(open=138, burst=2147, refresh=2 * count)


def bound(budget, opening=120, length=32, receiver=24, banks=16, hop=75, count=49, guard=0):
    """Hold Lamport floors fixed while changing the physical service times."""
    if (
        min(opening - 120, length - 32, receiver - 24, hop - 75, guard) < 0
        or not (4 <= banks <= 16)
        or count not in (37, 49)
    ):
        raise ValueError("Only slower service, 4 to 16 slots and 37 or 49 refreshes are supported")
    # 172.8 B/ns. Explicitly keep integer rounding inside each sweep of the links.
    ring = 14 * (hop + rounded(65536 * 5, 864)) + 96
    a = Raster(opening, length, receiver, banks)
    a.block(ring, count, guard)
    z = Raster(opening, length, receiver, banks)
    z.dense(8192, 251, end=True)
    assert z.word == 2008 * 16 and z.tally == Counter(open=126, burst=2008)
    bandwidth = 1600  # The reference floor is held fixed in every perturbation.
    ref = 8192 * 16032
    cap = max(ref / bandwidth, 64 * ref / (14 * 4096 * 2 * 0.7))
    gathers = [7 * (hop + rounded(32 * n * 64 * 2 * 5, 864)) + 128 for n in chunks(251)]
    collect = sum(t + t % 2 for t in gathers)
    layers = budget["layers"]
    assert len(layers) == 80

    def layer_time(floor, sync):
        return 27 + max(a.body, floor) + max(sync, 2 * ring) + max(0, -a.slack)

    elapsed = sum(layer_time(*layer) for layer in layers)
    outside = budget["engine_ns"] - sum(sum(t) for t in layers)
    start = (
        32 * (opening + length + 16 + receiver) + ring + 2 * (opening + length + receiver) + 1024
    )
    elapsed += outside + 27 + start + max(0, z.clock - cap) + collect
    full = Counter(open=34, burst=34)
    full.update({k: v * 80 for k, v in a.tally.items()})
    full.update(z.tally)
    # Put the full non-layer budget at each step boundary. Also check a
    # workload which starts on a 10 ms grid using consecutive refresh groups.
    # Refresh does not reset on that boundary. Pair each position with its next visit.
    issued = []
    t = 0
    for normal, sync in layers:
        t += 27
        for at in a.refresh:
            issued.extend(t + at + j * opening for j in range(count))
        t += layer_time(normal, sync) - 27
    assert len(issued) == 160 * count
    assert issued[-1] + opening <= elapsed and all(y - x >= opening for x, y in pairwise(issued))

    # One rotation of 11648 groups, including the gap between consecutive steps.
    def stamp(k):
        cycle, position = divmod(k, len(issued))
        return max(10_000_000, elapsed) * cycle + issued[position]

    gap = max(stamp(i + 11648) - stamp(i) for i in range(len(issued)))
    return dict(
        check_ns=min(a.check_margin, z.check_margin),
        tpot_ms=round(elapsed / 1e6, 9),
        refresh_ms=round(gap / 1e6, 9),
        max_body=a.body,
        stall=a.stall * 80,
        slack=a.slack,
        head=z.clock,
        collect=collect,
        commands=sum(full.values()),
        actions=dict(full),
    )


def native_budget():
    d = Path(__file__).resolve().parent
    m = machine.load(d / "machine.yaml").data
    model = str(d.parents[2] / "models/llama-3.1-70b/config.json")
    c = _core.CostModel.from_machine_json(model, json.dumps(m))
    request = json.dumps({key + "_format": "fp8" for key in ("compute", "weight", "kv")})
    result = json.loads(
        c.search(request, json.dumps(dict(contexts=[4096.0] * 32)), 8, [1], "engine")
    )["best"]["step"]
    assert result["feasible"] and result["realisable_engine"]
    assert len(result["layers"]) == 80
    winner = json.loads((d / "sizing.json").read_text())["results"][0]["best"]
    assert abs(winner["tpot_s"] - result["tpot"]) < 1e-12
    p = [(1e9 * max(z["t_comp"], z["t_read"]), 1e9 * z["t_sync"]) for z in result["layers"]]
    return dict(engine_ns=result["tpot"] * 1e9, layers=p)


if __name__ == "__main__":
    base = native_budget()
    for case in [
        {},
        dict(count=37),
        dict(opening=132, hop=100),
        dict(opening=132, hop=110),
        dict(opening=140),
        dict(opening=141),
        dict(hop=127),
        dict(hop=128),
        dict(length=33),
        dict(length=34),
        dict(receiver=32),
        dict(banks=12),
    ]:
        print(case, bound(base, **case))
