"""Collect paired examples for the reproducible public serving calibration."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import fetch_inferencemax as snapshot
from lamport import public


def launch_evidence(path: Path) -> set[tuple[str, str, str, int, int, int, int]]:
    """Only verified training launches with both documented GEMM settings."""
    metadata = json.loads(path.read_text(encoding="utf-8"))
    env = metadata["environment"]
    if (
        env["VLLM_TRITON_FP4_GEMM_USE_ASM"] is not None
        or env["VLLM_ROCM_USE_AITER_TRITON_BF16_GEMM"] != "0"
    ):
        raise ValueError("unexpected training launcher environment")
    return {
        (
            row["source"],
            row["machine"],
            row["weight_format"],
            round(0.9 * row["input_tokens"]),
            round(0.9 * row["output_tokens"]),
            tp,
            c,
        )
        for row in metadata["launches"]
        for tp, c in row["pairs"]
    }


def documented(p: public.Point, evidence: set) -> bool:
    """Never use this metadata to route a prediction."""
    return (
        not p.engine_version
        and not p.expert_format
        and public._samples_last_position(p)
        and (p.source.url, p.machine, p.weight_format, p.isl, p.osl, p.tp, p.concurrency)
        in evidence
    )


def _verified_point(p: public.Point) -> public.Point:
    """Apply the fetcher's documented KV evidence to older InferenceX downloads."""
    if (
        p.engine != "vllm"
        or p.kv_format != "bf16"
        or p.source.kind != "open-benchmark"
        or p.source.evidence != "raw-file"
    ):
        return p
    valid = snapshot.verified_fp8_kv(p.machine, p.model, p.source.url, p.engine_version)
    for precision in valid:
        fmt = snapshot.formats(p.model, precision, p.machine)
        if (p.weight_format, p.expert_format) == (fmt["weight_format"], fmt.get("expert_format")):
            return replace(p, kv_format="fp8")
    return p


def normalize_formats(points: list[public.Point]) -> list[public.Point]:
    """Only the format metadata changes. Leave the local snapshot untouched."""
    return [_verified_point(p) for p in points]


def training_points(points: list[public.Point]) -> list[public.Point]:
    return [
        p
        for p in points
        if p.engine == "vllm"
        and p.source.date < "2026-12-13"
        and (
            (p.metric == "tpot" and p.statistic == "mean")
            or (public.prefill_point(p) and p.statistic == "median")
        )
    ]


def assemble(index, profiles):
    """Expose exactly one request overhead to the scorer. Keep the point fit for diagnostics."""
    for name, profile in profiles:
        entry = index[name + ".vllm"]
        row = entry["ttft"]
        previous = entry.pop("serving_profile", None)
        if previous is not None:
            row["serving_overhead_s"] = previous["point_overhead_s"]
        if profile is not None:
            entry["serving_profile"] = profile | {"point_overhead_s": row["serving_overhead_s"]}
            row["serving_overhead_s"] = profile["shared"]["t0"]
    return index


def retain_profiles(index, previous, points):
    """Carry forward a frozen profile only for identical training data and point results."""
    eligible = training_points(points)
    compatible = []
    for key, entry in index.items():
        old = previous.get(key, {})
        profile = old.get("serving_profile")
        if not key.endswith(".vllm") or not profile or not old.get("ttft"):
            continue
        name = key.removesuffix(".vllm")
        mine = [p for p in eligible if p.machine == name]
        if not mine or profile.get("training_sha256") != public.corpus_sha256(mine):
            continue
        original = {k: v for k, v in old.items() if k != "serving_profile"}
        original["ttft"] = old["ttft"] | {"serving_overhead_s": profile["point_overhead_s"]}
        if entry == original and old["ttft"]["serving_overhead_s"] == profile["shared"]["t0"]:
            compatible.append((name, profile))
    return assemble(index, compatible)
