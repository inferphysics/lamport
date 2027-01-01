"""Allocate whole-group spares from a raw diagnostic fault list.

Use physical group IDs, including faulty spare groups. One ID spans 16
ports and 16 bank pairs, or 1 MiB. Diagnosing and certifying a list
is external. Discard any stack that cannot be covered.
"""

from __future__ import annotations

import math
import runpy
from collections.abc import Iterable
from pathlib import Path

R = runpy.run_path(str(Path(__file__).resolve().parents[1] / "replay.py"))
LIVE = math.ceil(R["END_AT"] / 16)
PHASES = 2 * R["PLANES"]
FIRST = 1440
SLOTS = R["ROWS"] - FIRST
TOTAL = R["ROWS"] * PHASES
DISABLED = (1 << 14) - 1


def parity_word(key: int) -> int:
    return key | ((key.bit_count() & 1) << 14)


def encode(group: int) -> int:
    row, phase = divmod(group, PHASES)
    half, plane = divmod(phase, R["PLANES"])
    return parity_word((plane << 12) | (half << 11) | row)


def destination(group: int, slot: int) -> int:
    return (FIRST + slot) * PHASES + group % PHASES


def faults(groups: Iterable[int]) -> set[int]:
    bad = set(groups)
    if any(g < 0 or g >= TOTAL for g in bad):
        raise ValueError("invalid physical group")
    return bad


def assign(groups: Iterable[int]) -> list[int]:
    """Maximum matching. A greedy assignment can strand a repairable group."""
    bad = faults(groups)
    owner: dict[int, int] = {}

    def claim(group: int, seen: set[int]) -> bool:
        for slot in range(SLOTS):
            if slot in seen or destination(group, slot) in bad:
                continue
            seen.add(slot)
            if slot not in owner or claim(owner[slot], seen):
                owner[slot] = group
                return True
        return False

    for group in sorted(bad):
        if group < LIVE and not claim(group, set()):
            raise ValueError("no spare assignment")
    return [encode(owner[s]) if s in owner else parity_word(DISABLED) for s in range(SLOTS)]


def verify(words: list[int], groups: Iterable[int]) -> dict[int, int]:
    """Validate the complete table read back at startup, before enabling inference."""
    if len(words) != SLOTS:
        raise ValueError("invalid table size")
    bad = faults(groups)
    changes: dict[int, int] = {}
    for slot, word in enumerate(words):
        if not 0 <= word < 2**15 or word.bit_count() % 2:
            raise ValueError("invalid word or parity")
        if word == parity_word(DISABLED):
            continue
        plane, low = divmod(word % 2**14, 4096)
        half, row = divmod(low, 2048)
        group = (row * 2 + half) * R["PLANES"] + plane
        if plane >= R["PLANES"] or group >= LIVE or group in changes or group not in bad:
            raise ValueError("invalid, duplicate or unexpected source")
        target = destination(group, slot)
        if target in bad or target < LIVE or target >= TOTAL:
            raise ValueError("unusable spare")
        changes[group] = target
    if set(changes) != {g for g in bad if g < LIVE}:
        raise ValueError("incomplete assignment")
    return changes


def check(groups: Iterable[int]) -> int:
    """Enumerate all groups. Verify the first and last page in each."""
    bad = faults(groups)
    redirects = verify(assign(bad), bad)
    used = set()
    for group in range(LIVE):
        target = redirects.get(group, group)
        assert target not in used and target not in bad
        used.add(target)
        for offset in (0, 255):
            logical, physical = (R["locate"](g * 256 + offset) for g in (group, target))
            assert logical[:3] == physical[:3]
            assert R["inverse"](*physical) == target * 256 + offset
    return len(redirects)


if __name__ == "__main__":
    print("live, physical, slots", LIVE, TOTAL, SLOTS)
    print("redirected groups", check([*range(12), 134, 10799, 10800, 10925]))
