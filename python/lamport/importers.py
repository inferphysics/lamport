"""Other tools' benchmark results as a public-calibration corpus (``lamport calibrate import``).

**furiosa-perf** (github.com/furiosa-ai/furiosa-perf) is FuriosaAI's serving benchmark for RNGD
(``furiosa-llm``) and GPUs (``vllm``). Each measured point is a self-describing ``record.json``:
the model, the device and how many, the ``parallel`` layout in cards (``tp``, ``pp``, ``dp``),
the backend and its version, the client's options (``random-input-len``, ``random-output-len``,
``max-concurrency``) and a ``summary`` row with the client's latency statistics. Only
fixed-length baseline points from ``vllm bench serve`` that furiosa-perf judged valid are read;
scenario points (AIPerf, multi-turn traffic with think time) are skipped, because the corpus
predicts a fixed-length closed loop.

Each point becomes three corpus rows, as for InferenceMAX (``public.py``):

- mean TPOT, which ``calibrate public`` fits;
- median TTFT, which only its prefill stage reads (``--prefill``);
- output throughput, for validation only.

Layouts are in cards. On a machine whose device is smaller than a card (``furiosa-rngd8``, where
the device is one of a card's 8 PEs), ``tp`` is multiplied by the devices per card
(:func:`devices_per_card`), so a 4-card TP point becomes TP 32 in PEs, Furiosa-LLM's own unit.

A record names a Hugging Face model (``furiosa-ai/Qwen3-32B-FP8``); it maps to a directory under
``models/`` by dropping the organisation, lower-casing and stripping precision and instruct
suffixes (``qwen3-32b``), or by an explicit ``--model-map``. The weight format is taken from the
name (``-FP8`` is FP8, otherwise BF16) unless given; the KV-cache format is not in the record and
defaults to BF16.

**tt-inference-server** (github.com/tenstorrent/tt-inference-server) publishes its sweep results in
``model_performance_reference.json``: per model and hardware key, points with ``theoretical``
and, where an implementation was measured, ``measured`` targets (``ttft_ms``, ``tput_user``,
``tput``). Only measured entries are read (:func:`tt_inference_server`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

RECORD_FILE = "record.json"
_SUFFIXES = ("-fp8-dynamic", "-fp8-block", "-fp8", "-instruct", "-it", "-hf")
_BACKEND_ENGINE = {"furiosa-llm": "furiosa-llm", "vllm": "vllm"}


def model_dir(hf_id: str, models: Path, mapping: Mapping[str, str]) -> str:
    """The ``models/`` directory for a Hugging Face model ID (explicit mapping first)."""
    if hf_id in mapping:
        name = mapping[hf_id]
    else:
        name = hf_id.rsplit("/", 1)[-1].lower()
        stripped = True
        while stripped:
            stripped = False
            for suffix in _SUFFIXES:
                if name.endswith(suffix):
                    name, stripped = name[: -len(suffix)], True
    if not (models / name / "config.json").is_file():
        raise ValueError(
            f"model {hf_id!r}: no models/{name}/config.json; map it with --model-map {hf_id}=<dir>"
        )
    return name


def devices_per_card(m: Mapping[str, Any]) -> int:
    """Devices in one unit of the machine's ``card`` topology level (8 PEs on RNGD), or 1 if it
    has none (the device is the card, as on GPU hosts)."""
    n = 1
    for lvl in m.get("topology", []):
        n *= int(lvl["devices"])
        if lvl["level"] == "card":
            return n
    return 1


def _weight_format(hf_id: str) -> str:
    return "fp8" if re.search(r"fp8", hf_id, re.IGNORECASE) else "bf16"


def _num(summary: Mapping[str, Any], key: str) -> float | None:
    v = summary.get(key)
    return None if v is None else float(v)


def _skip_reason(rec: Mapping[str, Any]) -> str | None:
    """Why a furiosa-perf record can't be a corpus point, or None if it can."""
    summary = rec.get("summary") or {}
    point = rec.get("point") or {}
    if rec.get("client") != "vllm-bench" or rec.get("kind") != "baseline":
        return f"not a fixed-length baseline point ({rec.get('client')})"
    if not summary.get("ok"):
        return f"invalid ({summary.get('fail_reason')})"
    isl, osl = point.get("random-input-len"), point.get("random-output-len")
    if not (isl and osl and point.get("max-concurrency")) or point.get("random-mm-bucket-config"):
        return "not a text generation point"
    if str(rec.get("backend")) not in _BACKEND_ENGINE:
        return f"unknown backend {rec.get('backend')!r}"
    return None


def furiosa_perf(
    paths: Iterable[str | Path],
    *,
    machine: str,
    models: Path,
    model_map: Mapping[str, str] | None = None,
    weight_format: str | None = None,
    kv_format: str = "bf16",
    source_url: str = "",
    source_kind: str = "primary-vendor",
    per_card: int = 1,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Corpus rows from furiosa-perf results directories (searched for ``record.json``).

    ``per_card`` is the target machine's devices per card (:func:`devices_per_card`): a record's
    card-level ``tp`` becomes ``tp * per_card`` devices. Returns the rows and one line per record
    skipped, with the reason.
    """
    if per_card < 1:
        raise ValueError("per_card must be >= 1")
    mapping = dict(model_map or {})
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        files += [path] if path.is_file() else sorted(path.rglob(RECORD_FILE))
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    seen: set[str] = set()
    for f in files:
        rec = json.loads(f.read_text(encoding="utf-8"))
        where = str(f)
        summary = rec.get("summary") or {}
        point = rec.get("point") or {}
        reason = _skip_reason(rec)
        if reason:
            skipped.append(f"{where}: {reason}")
            continue
        isl, osl = point["random-input-len"], point["random-output-len"]
        conc = point["max-concurrency"]
        engine = _BACKEND_ENGINE[str(rec.get("backend"))]
        hf_id = str(rec["model"])
        par = rec.get("parallel") or {}
        tp_cards = int(par.get("tp", rec.get("num_devices", 1)))
        tp = tp_cards * per_card
        pp, dp = int(par.get("pp", 1)), int(par.get("dp", 1))
        version = str(rec.get("backend_version", ""))
        common = {
            "source": {
                "url": source_url or f"furiosa-perf record {f.parent.name}",
                "kind": source_kind,
                "date": str(rec.get("finished", ""))[:10],
                "evidence": "raw-file",
            },
            "engine": engine,
            "engine_version": version,
            "model": model_dir(hf_id, models, mapping),
            "machine": machine,
            "tp": tp,
            **({"pp": pp} if pp > 1 else {}),
            **({"dp": dp} if dp > 1 else {}),
            "weight_format": weight_format or _weight_format(hf_id),
            "kv_format": kv_format,
            "concurrency": int(conc),
            "isl": int(isl),
            "osl": int(osl),
            "notes": f"furiosa-perf {rec.get('hardware')} x{rec.get('num_devices')} "
            f"{rec.get('layout') or 'tp'} {engine} {version}; {hf_id}; KV format assumed"
            + (f"; TP {tp_cards} cards = {tp} devices" if per_card > 1 else ""),
        }
        base = re.sub(r"[^\w.-]+", "-", f"fp-{common['model']}-{rec.get('hardware')}-"
                      f"{tp_cards}x{pp}x{dp}-{version}-{f.parent.name}")  # fmt: skip
        if base in seen:
            skipped.append(f"{where}: duplicate of an earlier record ({base})")
            continue
        seen.add(base)
        tpot = _num(summary, "Mean TPOT(ms)")
        if tpot is None:
            skipped.append(f"{where}: no mean TPOT")
            continue
        rows.append({"id": base, **common, "metric": "tpot", "statistic": "mean",
                     "value": tpot, "unit": "ms"})  # fmt: skip
        ttft = _num(summary, "Median TTFT(s)")
        if ttft is not None:
            rows.append({"id": f"{base}-ttft", **common, "metric": "ttft",
                         "statistic": "median", "value": ttft, "unit": "s"})  # fmt: skip
        tput = _num(summary, "Output Throughput(tok/s)")
        if tput:
            rows.append({"id": f"{base}-tput", **common, "metric": "throughput",
                         "statistic": "mean", "value": tput, "unit": "tok/s"})  # fmt: skip
    return rows, skipped


# --------------------------------------------------------------------------------------------
# tt-inference-server (Tenstorrent)

#: tt-inference-server hardware keys with a Lamport machine file.
TT_DEVICES = {"p150x4": "tenstorrent-p150x4", "p300x2": "tenstorrent-p300x2"}


def _tt_layout(
    spec: Mapping[str, Any] | None,
    hf_id: str,
    device: str,
    impl: str | None,
    entry: Mapping[str, Any],
) -> int:
    """Data-parallel replicas of one measured point, from ``release_model_spec.json``: the
    matching ``perf_reference`` entry's ``data_parallel``, else the spec's
    ``vllm_args.data_parallel_size``, else 1. The point's own ``impl``, or the default one."""
    if spec is None:
        return 1
    impls = (spec.get("model_specs") or {}).get(hf_id, {}).get(device.upper(), {})
    impls = next(iter(impls.values()), {}) if impls else {}  # one inference engine per device
    chosen = impls.get(impl) if impl else None
    if chosen is None:
        chosen = next(
            (v for v in impls.values() if (v.get("device_model_spec") or {}).get("default_impl")),
            None,
        )
    if chosen is None:
        return 1
    dms = chosen.get("device_model_spec") or {}
    for ref in dms.get("perf_reference") or []:
        same = all(ref.get(k) in (None, entry.get(k)) for k in ("isl", "osl", "max_concurrency"))
        if same and ref.get("data_parallel"):
            return int(ref["data_parallel"])
    return int((dms.get("vllm_args") or {}).get("data_parallel_size") or 1)


def tt_inference_server(
    reference: str | Path,
    *,
    machine: str,
    device: str,
    devices: int,
    models: Path,
    spec: str | Path | None = None,
    model_map: Mapping[str, str] | None = None,
    weight_format: str | None = None,
    kv_format: str = "bf16",
    source_url: str = "",
    source_kind: str = "primary-vendor",
) -> tuple[list[dict[str, Any]], list[str]]:
    """Corpus rows from tt-inference-server's ``model_performance_reference.json``.

    Only ``targets.measured`` entries are read, never ``theoretical`` ones (an analytical
    ceiling, not a measurement), and only text generation. ``device`` is the file's hardware key
    (``p300x2``) and ``devices`` the machine file's device count. Each run spans the whole
    device: ``tp = devices / dp``, with ``dp`` from ``spec`` (``release_model_spec.json``) when
    given, else 1. TPOT is ``1000 / tput_user`` (the file's definition for vLLM) and TTFT is the
    mean ``ttft_ms``. A run whose prompt count is at most its concurrency, or that runs one
    request at a time, starts its requests together and none arrives during decode, so its
    points are ``single_batch``. Returns the rows and one line per entry skipped, with the
    reason.
    """
    ref = json.loads(Path(reference).read_text(encoding="utf-8"))
    sp = json.loads(Path(spec).read_text(encoding="utf-8")) if spec else None
    mapping = dict(model_map or {})
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    seen: set[str] = set()
    for hf_id, by_device in ref.items():
        for i, entry in enumerate((by_device or {}).get(device) or []):
            where = f"{hf_id} {device}[{i}]"
            measured = (entry.get("targets") or {}).get("measured")
            if not measured:
                continue  # theoretical targets only: not a measurement
            if (entry.get("task_type") or "text") != "text":
                skipped.append(f"{where}: {entry.get('task_type')} task, not text generation")
                continue
            try:
                model = model_dir(hf_id, models, mapping)
            except ValueError as e:
                skipped.append(f"{where}: {e}")
                continue
            impl = entry.get("impl")
            dp = _tt_layout(sp, hf_id, device, impl, entry)
            if devices % dp:
                skipped.append(f"{where}: data_parallel {dp} doesn't divide {devices} devices")
                continue
            isl, osl = int(entry["isl"]), int(entry["osl"])
            conc = int(entry["max_concurrency"])
            prompts = int(entry.get("num_prompts") or conc)
            tag = f"tt-{model}-{device}-{impl or 'default'}-i{isl}-o{osl}-c{conc}"
            base = re.sub(r"[^\w.-]+", "-", tag)
            if base in seen:
                skipped.append(f"{where}: duplicate of an earlier entry ({base})")
                continue
            seen.add(base)
            wf = weight_format or "bf16"
            common = {
                "source": {
                    "url": source_url or "tt-inference-server model_performance_reference.json",
                    "kind": source_kind, "evidence": "raw-file",
                },
                "engine": "vllm", "model": model, "machine": machine,
                "tp": devices // dp, **({"dp": dp} if dp > 1 else {}),
                "weight_format": wf, "kv_format": kv_format,
                "concurrency": conc, "isl": isl, "osl": osl,
                "single_batch": conc == 1 or prompts <= conc,
                "notes": f"tt-inference-server {device} {impl or 'default impl'}; {hf_id}; "
                f"{prompts} prompts; weight format {'given' if weight_format else 'assumed'}, "
                "KV format assumed",
            }  # fmt: skip
            tput_user = measured.get("tput_user")
            if not tput_user:
                skipped.append(f"{where}: no measured tput_user")
                continue
            rows.append({"id": base, **common, "metric": "tpot", "statistic": "mean",
                         "value": 1000.0 / float(tput_user), "unit": "ms"})  # fmt: skip
            if measured.get("ttft_ms"):
                rows.append({"id": f"{base}-ttft", **common, "metric": "ttft",
                             "statistic": "mean", "value": float(measured["ttft_ms"]),
                             "unit": "ms"})  # fmt: skip
            if measured.get("tput"):
                rows.append({"id": f"{base}-tput", **common, "metric": "throughput",
                             "statistic": "mean", "value": float(measured["tput"]),
                             "unit": "tok/s"})  # fmt: skip
    return rows, skipped
