"""Design and validation checks. All timings here are synthetic."""

from collections import Counter
from itertools import product

import pytest
import smol_design as d


def fake_rows(phase="fit", block=0):
    batches, prompts = d.design(phase, block)
    for p, c in product(prompts, batches):
        yield d.FIXED | dict(
            n_kv_max=max(batches) * d.CAP,
            pp=p,
            pl=c,
            n_kv=c * (p + d.STEPS),
            t_pp=0.5,
            t_tg=1.0,
            t=1.5,
            speed_pp=p * c / 0.5,
            speed_tg=c * d.STEPS,
            speed=(p + d.STEPS) * c / 1.5,
        )


def test_balance_and_splits():
    for split, (batches, prompts) in d.GRID.items():
        target = set(product(batches, prompts))
        visits = Counter()
        for i in range(d.BLOCKS[split]):
            kept = d.observations(split, i, list(fake_rows(split, i)))
            assert set(kept) == target
            assert set(kept.values()) == {1 / d.STEPS}
            visits.update(enumerate(kept))
        assert len(visits) == len(target) ** 2
        assert set(visits.values()) == {1}
    for groups in zip(*d.GRID.values(), strict=True):
        assert sum(map(len, groups)) == len(set().union(*groups))
    cs, ps = d.GRID["evaluation"]
    assert set(cs) - d.BOUNDARY == {20, 22, 26, 28}
    assert set(cs) & d.BOUNDARY == {16, 32}
    assert len(ps) == 2


@pytest.mark.parametrize(
    "key,value",
    [
        ("pl", 19),
        ("t_tg", float("nan")),
        ("t_pp", 0.0),
        ("speed_tg", 42.0),
        ("is_pp_shared", 1),
        ("n_kv_max", 49152),
        ("flash_attn", 0),
        ("tg", 127),
        ("n_gpu_layers", 0),
        ("extra", 1),
    ],
)
def test_row_integrity(key, value):
    rows = list(fake_rows())
    rows[-1][key] = value
    with pytest.raises(ValueError):
        d.observations("fit", 0, rows)


def test_warmups_order_and_completeness():
    rows = list(fake_rows())
    for bad in (rows[1:], rows + rows[:1], rows[1:] + rows[:1], rows[:-1] + rows[:1]):
        with pytest.raises(ValueError):
            d.observations("fit", 0, bad)
    with pytest.raises(ValueError):
        d.observations("fit", 1, rows)
    with pytest.raises(ValueError):
        d.design("evaluation", 12)


def test_telemetry_limits():
    sample = dict(
        gpu=d.GPU,
        driver=d.DRIVER,
        load_pct=10,
        temp_c=60,
        total_mib=24576,
        free_mib=16384,
        power_w=37,
        sm_mhz=450,
        mem_mhz=405,
        utc="2000-01-01T00:00:00+00:00",
    )
    assert d.ready(sample)
    for delta in (dict(free_mib=16383), dict(temp_c=61), dict(load_pct=11)):
        assert not d.ready(sample | delta)
    with pytest.raises(ValueError):
        d.ready(sample | dict(driver="unknown"))
