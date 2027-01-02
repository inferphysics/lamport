"""Offline checks. Run with python -m pytest -q experiments/a40_fp16."""

import csv
import io

import pytest
from lamport import machine

from experiments.a40_fp16 import replay, vidur


def test_projection_geometry_and_causal_diagonal():
    # Unfuse Q, K, V and the two gated projections independently.
    projections = [(4096, 4096)] * 4 + [(4096, 11008)] * 2 + [(11008, 4096)]
    assert sum(m * n for m, n in projections) == replay.WEIGHTS
    assert replay.causal_flops(3) == (1 + 2 + 3) * 32 * 128 * 4


def test_published_shapes_and_held_out_errors():
    linear, attention = vidur.load("mlp"), vidur.load("attention")
    assert linear[2048] == pytest.approx(7.45925)
    assert attention[1024] == pytest.approx((0.525 + 0.519) / 2)
    # Only the anchors are available to the fit.
    coeff = replay.derive({t: linear[t] for t in (128, 1024)}, {1024: attention[1024]})
    assert coeff == replay.derive(linear, attention)
    replay.check_profile(machine.load(replay.MACHINE).data, coeff)
    errors = {
        (n, part): predicted / observed - 1
        for n, part, predicted, observed in replay.compare(coeff, linear, attention)
    }
    assert errors[512, "sum"] == pytest.approx(-0.05285, abs=1e-5)
    assert errors[2048, "sum"] == pytest.approx(0.08950, abs=1e-5)
    assert errors[1, "decode linear"] < -0.2


def test_reject_sparse_peak_and_binary_capacity():
    doc = machine.load(replay.MACHINE).data
    compute = doc["device"]["compute"]
    compute["peak_flops_per_s"]["fp16"] *= 2
    with pytest.raises(ValueError, match="dense"):
        replay.check_profile(doc, compute["efficiency"])
    compute["peak_flops_per_s"]["fp16"] /= 2
    doc["device"]["tiers"][0]["capacity_bytes"] = 48 * 2**30
    with pytest.raises(ValueError, match="decimal"):
        replay.check_profile(doc, compute["efficiency"])


@pytest.mark.parametrize("bad", ["0", "-0.3", "inf", "nan"])
def test_reject_invalid_times(bad):
    data = (vidur.HERE / "attention.csv").read_text(encoding="ascii")
    with pytest.raises(ValueError, match="invalid times"):
        vidur.aggregate("attention", data.replace("0.519", bad))


def test_overlapping_grid_requires_two_distinct_rows():
    rows = (vidur.HERE / "attention.csv").read_text(encoding="ascii").splitlines()
    with pytest.raises(ValueError, match="counts"):
        vidur.aggregate("attention", "\n".join(r for r in rows if "0.519" not in r))
    with pytest.raises(ValueError, match="source line"):
        vidur.aggregate("attention", "\n".join([*rows, rows[-1]]))


def test_select_excludes_parallelism_decode_and_cached_prefill():
    row = {
        "num_tensor_parallel_workers": "1",
        "is_prefill": "True",
        "kv_cache_size": "0",
        "batch_size": "1",
        "prefill_chunk_size": "1024",
        "n_q_head": "32",
        "n_kv_head": "32",
        "n_embd": "4096",
        "attention_backend": "AttentionBackend.FLASH_ATTENTION",
        "time_stats.attn_prefill.median": "0.525",
    }
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(row))
    writer.writeheader()
    for key, value in (
        ("num_tensor_parallel_workers", "2"),
        ("is_prefill", "False"),
        ("kv_cache_size", "32"),
        ("batch_size", "2"),
    ):
        writer.writerow({**row, key: value})
    writer.writerow(row)
    excerpt = vidur.select("attention", stream.getvalue().encode())
    assert excerpt == [["6", "1024", "0.525"]]
    writer.writerow({**row, "n_kv_head": "8"})
    with pytest.raises(ValueError, match="geometry"):
        vidur.select("attention", stream.getvalue().encode())


def test_bad_upstream_file_fails_before_parsing(tmp_path):
    (tmp_path / "mlp.csv").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256"):
        vidur.load("mlp", folder=tmp_path)


def test_verified_excerpts_must_include_both_repeated_source_rows():
    text = (vidur.HERE / "attention.csv").read_text(encoding="ascii")
    full = list(csv.reader(io.StringIO(text)))[1:]
    full.append(["123", "256", "0.100"])
    assert vidur.aggregate("attention", text, full)[256] == 0.100
    with pytest.raises(ValueError, match="differs"):
        vidur.aggregate("attention", text, [r for r in full if r[2] != "0.519"])


def test_sweep_keeps_matched_shapes_and_excludes_anchors():
    linear = dict.fromkeys([16, 128, 160, 256, 512, 1024, 2048], 1.0)
    attention = dict.fromkeys([128, 160, 256, 1024, 2048, 3072], 0.25)
    eff = replay.derive(linear, attention)
    rows = list(replay.compare(eff, linear, attention, sweep=True))
    assert [n for n, part, *_ in rows if part == "sum"] == [160, 256, 2048]
    assert [n for n, part, *_ in rows if part == "decode linear"] == [16]
