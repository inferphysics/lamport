"""Check single-word protection and full-page address substitution.

The check is a linear error-detection circuit. All arithmetic below is
exclusive-or. No randomness or independent error probabilities are used.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

PAGE_BITS = 25
BEATS = 32
BEAT_PINS = (6, 1, 4, 7, 16)
BUNDLES = (
    (8, 17, 25, 26),
    (15, 24),
    (2, 10, 11, 19, 20, 28, 29),
    (0, 9, 18, 27),
    (5, 13, 14, 22, 23),
    (3, 12, 21),
)


def data_column(i: int) -> int:
    # Change 18 columns. Move their marker from bit 11 to bit 10,
    # and store even parity on the low ten bits by toggling bit 4.
    if 352 <= i <= 354 or (i & 543 == 543 and i != 895):
        return 1024 | (i ^ ((i.bit_count() & 1) << 4))
    return 2048 | (i.bit_count() % 2 << 10) | i if i else 7


def address_column(j: int) -> int:
    return (1 << (j % 3)) | (8 << (j // 3 % 3)) | (64 << (j // 9))


def location(stack: int, port: int, plane: int, row: int, pair: int, beat: int) -> int:
    """Requested, pre-remap location. Select a rotation with the low beat bits."""
    if not (
        0 <= stack < 8
        and 0 <= port < 16
        and 0 <= plane < 4
        and 0 <= row < 1456
        and 0 <= pair < 32
        and 0 <= beat < BEATS
    ):
        raise ValueError((stack, port, plane, row, pair, beat))
    page = (((stack * 16 + port) * 4 + plane) * 2048 + row) * 32 + pair
    result = sum((beat >> j & 1) << slot for j, slot in enumerate(BEAT_PINS))
    for group in BUNDLES:
        for i in range(len(group)):
            result |= (page & 1) << group[(i + beat % 8) % len(group)]
            page >>= 1
    return result


def address_check(tag: int) -> int:
    check = 0
    for j in range(30):
        if tag >> j & 1:
            check ^= address_column(j)
    return check


def classify(syndrome: int) -> str:
    """Decode with the same predicates as protect.v, after deriving all columns separately."""
    if syndrome == 0:
        return "clean"
    if syndrome.bit_count() == 1:
        return "check"
    if syndrome == 7:
        return "data"
    if syndrome.bit_count() % 2:
        i = syndrome & 1023
        if syndrome & 2048:
            if i and not (352 <= i <= 354 or (i & 543 == 543 and i != 895)):
                return "data"
        elif syndrome & 1024:
            j = i & ~16
            if 352 <= j <= 354 or (j & 527 == 527 and j != 879):
                return "data"
    return "poison"


def exhaust() -> tuple[int, int, int]:
    stored = [data_column(i) for i in range(1024)] + [1 << i for i in range(12)]
    address = [address_column(i) for i in range(30)]
    cols = stored + address
    assert len(cols) == len(set(cols)) == 1066
    assert all(c.bit_count() % 2 for c in cols)
    assert all(classify(c) == ("data" if i < 1024 else "check") for i, c in enumerate(stored))
    assert all(classify(c) == "poison" for c in address)
    assert all(classify(a ^ b) == "poison" for a, b in combinations(cols, 2))

    # A wrong address alone contributes one parity per field. Even errors
    # can be zero. Odd errors always affect all three fields and cannot
    # equal the special 7, a unit column or a column with either marker bit.
    assert all(
        (a & 7).bit_count() == (a >> 3 & 7).bit_count() == (a >> 6 & 15).bit_count() == 1
        for a in address
    )
    image = {0}
    for c in address:
        image |= {s ^ c for s in image}
    assert all(classify(s) in ("clean", "poison") for s in image)
    # Four-bit address alias in one beat and miscorrection of three data bits.
    assert address[0] ^ address[1] ^ address[3] ^ address[4] == 0
    assert stored[1] ^ stored[2] ^ stored[4] == stored[7]
    return len(stored), len(address), comb(len(cols), 2)


def independent(values: list[int]) -> int:
    basis: dict[int, int] = {}
    for value in values:
        x = value
        while x:
            pivot = x.bit_length() - 1
            if pivot not in basis:
                basis[pivot] = x
                break
            x ^= basis[pivot]
    return len(basis)


def tag(page: int, beat: int) -> int:
    return address_check(
        location(page >> 22, page >> 18 & 15, page >> 16 & 3, page >> 5 & 2047, page & 31, beat)
    )


def page_proof() -> tuple[list[int], int]:
    """Check swaps of single beats on one page and ordered, intact page substitutions.

    At equal beats, the five beat bits cancel. Every column below is
    the change in a tag from changing just one page bit. The stacked
    25 independent columns distinguish all page numbers. For a beat
    swap on the same page, first check the three invariant tag bits.
    """
    assert sorted([*BEAT_PINS, *(j for g in BUNDLES for j in g)]) == list(range(30))
    cols = [0] * PAGE_BITS
    ranks = []
    pins = [j for group in BUNDLES for j in group]
    invariant = 1 | 8 | 16
    for b in range(8):
        for k in range(PAGE_BITS):
            x = tag(1 << k, b) ^ tag(0, b)
            assert x & invariant == address_column(pins[k]) & invariant
            cols[k] |= x << (10 * b)
        ranks.append(independent(cols))
    assert ranks[-1] == PAGE_BITS
    tested = 0
    for i, j in combinations(range(BEATS), 2):
        delta = tag(0, i) ^ tag(0, j)
        if i % 8 != j % 8:
            # The page contribution cancels in the invariant positions.
            assert delta & invariant
        else:
            # Same rotation, so the page contribution cancels everywhere.
            assert delta
        tested += 1
    return ranks, tested


if __name__ == "__main__":
    print("single stored, address, pairs", exhaust())
    print("ranks, detected beat swaps", page_proof())
