"""Compare four orderings at the digital memory-test interface.

Use two 16-pair groups and 16 ports. Also test two planes.
Model isolated cells, or A and B in different pages.
The checkerboard parity of each is independent. No probability weights.
"""

from __future__ import annotations

import runpy
from collections import Counter
from itertools import permutations, product
from pathlib import Path

S = runpy.run_path(str(Path(__file__).resolve().parents[1] / "screen.py"))
N = 16
ALL = 65535
TYPES = ("transition", "rewrite", "read", "any write")
OTHER = ("blocked", "corrupt rewrite", "late flip", "bad read+flip", "bad read", "state")
BIT = (0, 1)
SLOTS = tuple(product(range(N), repeat=2))


def partitions():
    # Each partition visits eight ports and eight column pairs first.
    words = [7, 49, 75, 120, 106, 92, 38, 21, 37, 83, 41, 90, 58, 78, 52, 69]
    assert len(set(words)) == 16
    assert all(x.bit_count() in (3, 4) for x in words)
    assert all(x & ~y and y & ~x for x, y in permutations(words, 2))
    return tuple(sum(((x >> k) & 1) << p for p, x in enumerate(words)) for k in range(7))


def program(groups=2, policy="partition"):
    """Yield column address, port mask, write flag, value, checkerboard, activated pairs."""
    pages = range(groups * N)
    if policy not in ("partition", "full"):
        if policy not in ("standard", "extended"):
            raise ValueError(policy)
        for scan in range(4):
            for a, m, w, v in S["march"](len(pages), scan, extended=policy == "extended"):
                yield a, m, w, v, scan % 2, ALL
        return
    for a in pages:
        yield a, ALL, True, 0, 0, ALL
    for k, m in enumerate(partitions()):
        order = range(groups)[::-1] if k % 2 else range(groups)
        for x in BIT:
            for g in order:
                for ports in (m, ALL ^ m):
                    for columns in (m, ALL ^ m):
                        for op in range(5):
                            for j in range(N):
                                if columns >> j & 1:
                                    yield (
                                        g * N + j,
                                        ports,
                                        op in (1, 4),
                                        x ^ (op == 4),
                                        0,
                                        columns if policy == "partition" else ALL,
                                    )
    for a in pages:
        yield a, ALL, False, 0, 0, ALL
    for step, seq in enumerate(("0", "r1", "s0", "r1", "s0", "r")):
        for a in pages[::-1] if step in (3, 4) else pages:
            for op in seq:
                yield a, ALL, op in "01", int(op in "s1"), 1, ALL


def timelines(policy):
    """Build a time index for the two groups directly from the commands."""
    t = {(p, a): [] for p in range(N) for a in range(2 * N)}
    instr = {}
    for now, (a, m, w, v, bg, c) in enumerate(program(2, policy)):
        instr[now] = (m, c, 8 * int(w) + 16 * v + 32 * bg)
        for p in range(N):
            if m >> p & 1:
                t[p, a].append(now)
    size = {"partition": 82, "full": 82, "standard": 40, "extended": 56}[policy]
    assert all(len(lst) == size for lst in t.values())
    return t, instr


def projection(p, a, q, b, t, instr):
    """Merge the two event lists. Bits 0..1 select A and B.

    Bit 2 distinguishes a quiet column from a closed row group.
    The other bank pair must be in the current open group, selected
    by its port mask and also selected by the bank mask.
    """
    same = a // N == b // N
    aa, bb = t[p, a], t[q, b]
    out = bytearray()
    i = j = 0
    end = 1 << 40
    ia, ib = aa[0], bb[0]
    while ia != end or ib != end:
        now = min(ia, ib)
        m, c, ctl = instr[now]
        sel = (now == ia) + 2 * (now == ib)
        if (
            same
            and sel != 3
            and (m >> (p if sel == 2 else q)) & 1
            and (c >> ((a if sel == 2 else b) % 16)) & 1
        ):
            sel |= 4
        out.append(ctl | sel)
        if now == ia:
            i += 1
            ia = aa[i] if i < len(aa) else end
        if now == ib:
            j += 1
            ib = bb[j] if j < len(bb) else end
    return bytes(out)


def histogram(policy="partition"):
    t, instr = timelines(policy)
    bins = Counter()
    for (p, a), (q, b) in permutations(SLOTS, 2):
        kind = "same column" if a == b else "same port" if p == q else "different both"
        bins[kind, projection(p, a, q, b, t, instr)] += 1
    # The other group contributes both address orders. Validate every
    # pair of columns and ports, including the same port twice.
    for (p, a), (q, b) in product(SLOTS, repeat=2):
        bins["different groups", projection(p, a, q, b + N, t, instr)] += 1
        bins["different groups", projection(p, a + N, q, b, t, instr)] += 1
    assert sum(bins.values()) == 256 * 255 + 2 * 256 * 256
    return bins


def decode(trace, i, j, swap, closed):
    for word in trace:
        v = (word >> 4) & 1
        chk = (word >> 5) ^ swap
        yield (word & (7 if closed else 3), bool(word & 8), v ^ (i & chk), v ^ (j & chk))


def conditional(t, kind, a_level, b_level, initial):
    """Test a fault in B when A is unselected and has the given value.

    The state fault applies even if both cells were accessed. A deceptive
    read returns the correct value on the first observation, then flips B.
    """
    x, y = divmod(initial, 2)
    for sel, write, a, b in t:
        if sel & 2:
            enable = x == a_level and sel == 2
            if write:
                bad = (kind == "blocked" and y != b) or (kind == "corrupt rewrite" and y == b)
                y = b ^ (enable and b == b_level and bad)
            else:
                bad = enable and y == b_level
                if y ^ (bad and kind in ("bad read+flip", "bad read")) != b:
                    return True
                if bad and kind in ("bad read+flip", "late flip"):
                    y ^= 1
        if write and sel & 1:
            x = a
        if kind == "state" and x == a_level and y == b_level:
            y ^= 1
    return False


def clean(t, initial):
    x, y = divmod(initial, 2)
    for sel, w, a, b in t:
        if w:
            if sel & 1:
                x = a
            if sel & 2:
                y = b
        elif (sel & 1 and x != a) or (sel & 2 and y != b):
            return False
    return True


def outcomes(t):
    count = Counter()
    for z in range(4):
        assert clean(t, z)
        for event, level, effect in product(range(4), BIT, range(3)):
            if not S["disturb"](t, event, level, effect, z):
                count[TYPES[event]] += 1
        for kind, x, y in product(OTHER, BIT, BIT):
            if not conditional(t, kind, x, y, z):
                count[kind] += 1
    return count


def compare(bins, swap=0, closed=False):
    merged = Counter()
    for (key, raw), n in bins.items():
        r = raw if closed else bytes(v & ~4 for v in raw)
        merged[key, r] += n
    totals, missed = Counter(), Counter()
    for (key, r), n in merged.items():
        for i, j in product(BIT, repeat=2):
            t = tuple(decode(r, i, j, swap, closed))
            totals[key] += n * 4 * 48
            for kind, misses in outcomes(t).items():
                missed[key, kind] += n * misses
    print(
        "swap",
        swap,
        "closed",
        int(closed),
        "distinct",
        len(merged) * 4,
        "cases",
        sum(totals.values()),
        "misses",
        sum(missed.values()),
        flush=True,
    )
    for scope in totals:
        lost = {name: x for (key, name), x in missed.items() if key == scope}
        print(scope, totals[scope], "escaped", lost)
    return totals, missed


def single(t, kind, value, state):
    """Stuck, forbidden transitions, damaging rewrites and three read faults."""
    for sel, w, x, _ in t:
        if not sel & 1:
            continue
        if w:
            if kind == "state":
                state = 1 - value
            elif x == value and (
                (kind == "blocked" and state != x) or (kind == "corrupt rewrite" and state == x)
            ):
                state = 1 - x
            else:
                state = x
        else:
            alarm = state == value and kind in ("bad read", "bad read+flip")
            if state ^ alarm != x:
                return True
            if state == value and kind in ("bad read+flip", "late flip"):
                state ^= 1
    return False


def single_cells(policy):
    t, instr = timelines(policy)
    failures = Counter()
    for stamps in t.values():
        raw = bytes(1 | instr[idx][2] for idx in stamps)
        for i in BIT:
            trace = tuple(decode(raw, i, 0, 0, False))
            for kind, level, state in product(OTHER, BIT, BIT):
                if not single(trace, kind, level, state):
                    failures[kind] += 1
            assert clean(trace, 0) and clean(trace, 2)
    print(policy, "one-cell", len(t) * 2 * 6 * 4, "escaped", dict(failures))
    return failures


def tag_aliases():
    """Read, write, and two-way collision in a 256-word projection."""
    loc = list(product(range(16), range(4), range(4)))
    values = [S["word"](*addr, 0, 0, pos=0) for addr in loc]
    assert len(set(values)) == len(loc)
    ones = (1 << 64) - 1
    checks = detected = swaps = 0
    for i, j in permutations(range(len(loc)), 2):
        x, y = values[i], values[j]
        # A consistent exchange is invisible. Check an explicit inverse.
        for flip in (0, ones):
            store = (y ^ flip, x ^ flip)
            assert (store[1], store[0]) == (x ^ flip, y ^ flip)
            swaps += 1
        same = loc[i][1:] == loc[j][1:]
        # Apply last-writer wins in plane,row order if not simultaneous.
        # Concurrent collisions try first, second, bitwise AND and OR.
        rules = range(4) if same else (int(loc[i][1:] < loc[j][1:]),)
        for w, r in ((False, True), (True, False), (True, True)):
            for which in rules if w else (0,):
                for old in (x, x ^ ones):
                    checks += 1
                    for mask in (0, ones):
                        a, b = x ^ mask, y ^ mask
                        backing = old if w else a
                        dest = (a, b, a & b, a | b)[which] if w else b
                        observed = dest if r else backing
                        if observed != a or dest != b:
                            detected += 1
                            break
    print("tag alarms", detected, "of", checks, "swap controls", swaps)
    assert checks == detected == 437760 and swaps == 130560


def across_planes(policy):
    """One bit per plane. Only earlier/later order matters.

    Old programs finish a plane before starting the next one. The new
    program walks all planes at every sweep, exactly as it orders two
    groups with different global addresses.
    """
    t, instr = timelines(policy)
    cross = Counter()
    for a, b in ((0, N), (N, 0)):
        if policy in ("standard", "extended"):
            one = bytes(instr[n][2] | 1 for n in t[0, 0])
            two = bytes(instr[n][2] | 2 for n in t[0, 0])
            seq = one + two if a == 0 else two + one
        else:
            seq = projection(0, a, 0, b, t, instr)
        cross["cross-plane", seq] += 1
    totals, missed = compare(cross, closed=True)
    assert sum(totals.values()) == 1536
    assert sum(missed.values()) == (1256 if policy in ("standard", "extended") else 0)


def triple_stimulus():
    """Do selected subsets ever activate A while both B and C stay closed?

    This is only a necessary event. It does not imply a later detection.
    """
    sets = tuple(m for a in partitions() for m in (a, ALL ^ a))
    pair = triple = local = missed = 0
    for a, b, c in permutations(range(N), 3):
        if a > c:
            continue
        # Center b drives the disturbance. Treat a and c as an unordered pair.
        trigger = any((m >> b) & 1 and not ((m >> a) & 1 or (m >> c) & 1) for m in sets)
        pair += 1
        triple += int(trigger)
        if all(max(abs(p // 4 - b // 4), abs(p % 4 - b % 4)) <= 1 for p in (a, c)):
            local += 1
            missed += int(not trigger)
    print("one active and two quiet", triple, "of", pair, "near port", local - missed, "of", local)
    return triple, local - missed, local


def near(i, j):
    return max(abs(i // 4 - j // 4), abs(i % 4 - j % 4)) <= 1


def trials(policy, sw):
    """A disturbs B only when B and C are unselected. C has no other effect."""
    n = Counter()
    losses = Counter()
    ref = list(program(1, policy))
    for a, b, c in permutations(range(16), 3):
        if not near(a, b) or not near(a, c):
            continue
        for bi, bj in product(range(2), repeat=2):
            z = []
            for page, m, w, v, alpha, _ in ref:
                if page != 0:
                    continue
                sel = (m >> a & 1) + 2 * (m >> b & 1)
                if not sel:
                    continue
                z.append(
                    (
                        sel | (4 if (m >> c & 1) else 0),
                        w,
                        v ^ (bi & (alpha ^ sw)),
                        v ^ (bj & (alpha ^ sw)),
                    )
                )
            for event, state, effect, init in product(range(4), range(2), range(3), range(4)):
                n[event] += 1
                if not S["disturb"](z, event, state, effect, init):
                    losses[event] += 1
    return n, losses


def neighborhood():
    # The same trace repeats for each page. Count the two checker parities,
    # four initial data combinations and all 24 disturbance rules.
    for policy, swap, lost in (
        ("standard", 0, 80480),
        ("extended", 0, 58368),
        ("partition", 0, 0),
        ("partition", 1, 0),
    ):
        totals, misses = trials(policy, swap)
        print(policy, "swap", swap, "triples", sum(totals.values()), "misses", dict(misses))
        assert sum(totals.values()) == 156672 and sum(misses.values()) == lost


def compare_orders():
    # Separate checks of the physical-select and column-only definitions.
    cases = (("standard", 40412704), ("extended", 24444480), ("full", 2703360), ("partition", 0))
    for policy, expected in cases:
        print("order", policy, flush=True)
        across_planes(policy)
        a = single_cells(policy)
        bins = histogram(policy)
        totals, missed = compare(bins, closed=True)
        assert sum(totals.values()) == 150798336
        assert sum(missed.values()) == expected
        if policy == "partition":
            assert not a
            assert not compare(bins, swap=1, closed=True)[1]
        elif policy == "full":
            assert {name for name, _ in missed} == {"same port"}
            assert not compare(bins, closed=False)[1]
    tag_aliases()
    assert triple_stimulus() == (1456, 204, 204)
    neighborhood()


if __name__ == "__main__":
    compare_orders()
