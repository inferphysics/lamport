"""Public design of the one-step lookahead experiment. No GPU required."""

from random import Random

BLOCKS = 30
WARM = 16
WIDTH = 64
BATCHES = {"fit": (6, 8, 10), "test": (6, 7, 8, 9, 10)}
LIVE = {"fit": (64, 128, 192), "test": (96, 160)}
POLICIES = "SP"


def order(split, block):
    """Pair neighboring streams, then repeat in reverse order on fresh prompts."""
    bs = list(BATCHES[split])
    assert 0 <= block < BLOCKS
    n = len(bs)
    epoch, shift = divmod(block, n)
    Random(f"pipeline.positions.{split}.{epoch // 2}").shuffle(bs)
    bs = bs[shift:] + bs[:shift]
    first = []
    for i, b in enumerate(bs):
        arms = POLICIES if (i + shift + epoch) % 2 == 0 else POLICIES[::-1]
        first.extend((0, b, p) for p in arms)
    return first + [(1, b, p) for _, b, p in reversed(first)]


def prompts(split, block, rep, b):
    """Both policies get the exact same batch for a given launch and repetition."""
    length = LIVE[split][0] - WARM
    rng = Random(f"pipeline.inputs.{split}.{block}.{rep}.{b}")
    return [[rng.randrange(500, 22000) for _ in range(length)] for _ in range(b)]


def cells(split):
    return [(b, live) for b in BATCHES[split] for live in LIVE[split]]
