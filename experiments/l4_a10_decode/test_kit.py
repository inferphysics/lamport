"""Offline checks: split, cards, block integrity, gate, freeze and recovery of a synthetic truth.

Adapted from ../rtx5060ti/test_replay.py (#513). Needs no GPU.
"""

from __future__ import annotations

import csv
import json
import shutil
import statistics

import collect
import pytest
import replay
import sensitivity
import synth
from cards import CARDS
from lamport import _core, machine, public

KEYS = list(CARDS)


@pytest.fixture(scope="module", params=KEYS)
def fake(request, tmp_path_factory):
    card = CARDS[request.param]
    path = tmp_path_factory.mktemp(card.key)
    synth.generate(card, path, noise=0.0)
    return card, path


def copy(fake, tmp_path):
    card, data = fake
    shutil.copytree(data, tmp_path / "run")
    return card, tmp_path / "run"


def step(name, card, data):
    replay.main([name, card.key, "--data", str(data)])


def test_split_is_disjoint_and_padding_is_constant():
    (fit_p, fit_c), (held_p, held_c) = collect.GRID["fit"], collect.GRID["heldout"]
    assert set(fit_p).isdisjoint(held_p) and set(fit_c).isdisjoint(held_c)
    assert min(fit_p) < min(held_p) and max(held_p) < max(fit_p)
    main = [c for c in held_c if c <= collect.MAIN_MAX_BATCH]
    assert main == [10, 12, 14] and min(fit_c) < min(main) and max(main) < max(fit_c)
    assert max(fit_c) <= collect.MAIN_MAX_BATCH  # one engine routine for fit and main points
    assert all(p % 256 == 0 for p in fit_p + held_p)
    assert max(fit_p + held_p) + collect.STEPS <= collect.CELLS


@pytest.mark.parametrize("key", KEYS)
def test_card_matches_its_machine_file_and_the_probe_stride(key):
    card = CARDS[key]
    doc = machine.load(replay.machine_path(card)).data
    assert doc["name"] == card.machine
    assert doc["device"]["paths"][0]["read_bytes_per_s"] == card.nominal_gb_s * 1e9
    assert all(mib * 1024**2 % (16 * card.sms * 128 * 16) == 0 for mib in card.read_mib)


def test_freeze_gate_and_exact_recovery(fake, tmp_path):
    card, data = copy(fake, tmp_path)
    step("fit", card, data)
    with pytest.raises(SystemExit):
        step("heldout", card, data)  # not frozen
    step("freeze", card, data)
    with pytest.raises(SystemExit):
        step("fit", card, data)  # no new fit after the freeze
    step("heldout", card, data)
    points = public.load_corpus(data / "heldout.yaml")
    assert len(points) == 6 and all("SYNTHETIC" in p.source.url for p in points)
    assert len(public.load_corpus(data / "heldout-above16.yaml")) == 4
    calib = str(replay.calib_path(card, data))
    errors = [abs(replay.predict(card, calib, p)[1] / p.value - 1) for p in points]
    assert statistics.median(errors) < 1e-4  # noiseless truth is inside the model
    with (data / "heldout.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="freeze"):
        step("heldout", card, data)  # changed since the freeze


def test_sensitivity_needs_the_freeze(fake, tmp_path, capsys):
    card, data = copy(fake, tmp_path)
    step("fit", card, data)
    with pytest.raises(SystemExit, match="freeze"):
        sensitivity.main([card.key, "--data", str(data)])
    step("freeze", card, data)
    sensitivity.main([card.key, "--data", str(data)])
    assert capsys.readouterr().out.count("omit block") == collect.BLOCKS


def test_synthetic_stays_out_of_the_experiment(fake):
    card, data = fake
    with pytest.raises(ValueError, match="outside"):
        synth.generate(card, collect.HERE / "x")
    with pytest.raises(SystemExit):
        replay.main(["fit", card.key, "--data", str(data), "--out", str(collect.HERE / "x")])
    assert not (collect.HERE / "x").exists()


@pytest.mark.parametrize("change", ["duplicate", "wrong_count", "throughput"])
def test_rejects_corrupted_block(fake, change):
    with (fake[1] / "fit.csv").open(encoding="ascii") as f:
        rows = [r for r in csv.DictReader(f) if r["block"] == "1"]
    collect.check_rows(rows, "fit", 1)
    if change == "duplicate":
        rows[1] = rows[0]
    elif change == "wrong_count":
        rows[-1]["n_kv"] = "0"
    else:
        rows[-1]["speed_tg"] = "0"
    with pytest.raises(ValueError):
        collect.check_rows(rows, "fit", 1)


def test_practice_shares_nothing_with_the_held_out_split():
    prompts = {p for g in collect.PRACTICE.values() for ps, _ in g.values() for p in ps}
    batches = {c for g in collect.PRACTICE.values() for _, cs in g.values() for c in cs}
    assert prompts.isdisjoint(collect.GRID["heldout"][0])
    assert batches.isdisjoint(collect.GRID["heldout"][1])


def test_gate():
    good = {"temp_c": "40", "mem_free_mib": "22000", "util_pct": "0"}
    assert collect.refusal(good) == []
    for key, value in (("temp_c", "73"), ("mem_free_mib", "9000"), ("util_pct", "11")):
        assert len(collect.refusal(good | {key: value})) == 1


def engine(card, slow=False, broken=()):
    """A stand-in for subprocess.run: the probe, then llama-batched-bench."""
    calls = []

    def run(cmd, **_):
        calls.append(cmd)
        if "-npp" not in cmd:
            return collect.subprocess.CompletedProcess(cmd, 0, '{"read_mib_ms": {}}', "")
        opt = {k: cmd[cmd.index(k) + 1] for k in ("-npp", "-npl", "-c")}
        lines = []
        for pp in map(int, opt["-npp"].split(",")):
            for pl in map(int, opt["-npl"].split(",")):
                row = dict.fromkeys(collect.FIELDS[1:], 1.0) | collect.EXPECTED
                row |= {"n_kv_max": int(opt["-c"]), "pp": pp, "pl": pl, "n_kv": pl * (pp + 64)}
                row |= {"t_pp": 1.0, "speed_pp": float(pl * pp)}
                row |= {"t_tg": 1.0, "speed_tg": float(pl * 64)}
                lines.append(json.dumps(row))
        if len(calls) in broken:
            lines.pop()
        log = (
            f"using device CUDA0 ({card.gpu}) offloaded 29/29 layers to GPU CUDA0 KV buffer size "
            "K (f16): 1, V (f16): 1 flash_attn = enabled kv_unified = false file type = F16"
        )
        return collect.subprocess.CompletedProcess(cmd, 0, "\n".join(lines), log)

    return run, calls


@pytest.fixture
def rig(monkeypatch, tmp_path):
    card = CARDS["l4"]
    gpu = dict.fromkeys(collect.GPU_FIELDS, "0") | {"mem_free_mib": "22000"}
    monkeypatch.setattr(collect, "query_gpu", lambda: {"name": card.gpu, "driver": "1", **gpu})
    monkeypatch.setattr(collect.time, "sleep", lambda s: None)
    (tmp_path / "m.gguf").write_bytes(b"model")
    for name in collect.FROZEN_CODE:
        (tmp_path / name).write_text(name)
    monkeypatch.setattr(collect, "HERE", tmp_path)

    def go(practice="", **kwargs):
        run, calls = engine(card, **kwargs)
        monkeypatch.setattr(collect.subprocess, "run", run)
        collect.run_all(
            card, tmp_path / "bench", tmp_path / "m.gguf", tmp_path / "out", practice=practice
        )
        return calls

    return go, tmp_path / "out", monkeypatch


def test_full_run_alternates_and_prints_no_timing(rig, capsys):
    go, out, _ = rig
    assert len(go()) == 1 + 2 * collect.BLOCKS
    for split, (prompts, batches) in collect.GRID.items():
        groups = replay.observations(split, out)
        assert len(groups) == len(prompts) * len(batches)
        assert all(len(v) == collect.BLOCKS for v in groups.values())
    with (out / "telemetry.csv").open() as f:
        order = [r["split"] for r in csv.DictReader(f) if r["phase"] == "pre"]
    assert order[:4] == ["fit", "heldout", "heldout", "fit"]
    assert json.loads((out / "hashes.json").read_text()) == {
        name: collect.sha256_file(out / name) for name in collect.HASHED
    }
    assert capsys.readouterr().out.count("recorded") == collect.BLOCKS
    with pytest.raises(SystemExit, match="Single shot"):
        go()  # never twice into the same folder


def test_bad_process_records_nothing_and_runs_once_more(rig):
    go, out, _ = rig
    go(broken=(3,))
    assert (out / "failures.txt").read_text().count("\n") == 1
    assert all(len(v) == collect.BLOCKS for v in replay.observations("heldout", out).values())


def test_second_failure_or_too_slow_stops_the_run(rig):
    go, out, monkeypatch = rig
    with pytest.raises(ValueError, match="incomplete"):
        go(broken=(3, 4))
    assert not (out / "hashes.json").exists()
    shutil.rmtree(out)
    monkeypatch.setattr(collect, "TIME_LIMIT_S", -1)
    with pytest.raises(RuntimeError, match="would take"):
        go()


def test_calibration_has_three_numbers(fake, tmp_path):
    card, data = copy(fake, tmp_path)
    step("fit", card, data)
    text = replay.calib_path(card, data).read_text()
    doc = json.loads(_core.load_calibration(str(replay.calib_path(card, data)))[0])
    assert doc["machine"] == card.machine and "c0_s" in text and "c1_s" in text


@pytest.mark.parametrize("name", list(collect.PRACTICE))
def test_practice_run_writes_only_practice_files(rig, name):
    go, out, _ = rig
    assert len(go(practice=name)) == 1 + 2 * collect.PRACTICE_BLOCKS
    names = {"telemetry.csv", *(f"{s}.csv" for s in collect.PRACTICE[name])}
    assert {p.name for p in out.glob("*.csv")} == names
    for split in collect.PRACTICE[name]:
        assert replay.observations(split, out, collect.PRACTICE_BLOCKS)
