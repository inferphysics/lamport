"""``lamport serve``: run vLLM or SGLang with a plan's launch settings (requirement A1).

The launch file is ``engine-launch-v1`` from ``lamport plan --engine``. The launcher follows
``design/security.md`` §4: it executes only **allow-listed** engine flags and environment
variables, checks every plan value's type and range, and passes arguments as an argv array
(never through a shell). Extra engine arguments after ``--`` are the operator's own and pass
through unchanged, but they may not silently override a flag the plan sets.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Check = Callable[[str], bool]


def _int(lo: int) -> Check:
    return lambda v: v.isdigit() and int(v) >= lo


def _float(v: str) -> bool:
    try:
        x = float(v)
    except ValueError:
        return False
    return math.isfinite(x) and x >= 0.0 and v.strip() == v


def _choice(*values: str) -> Check:
    return lambda v: v in values


def _kv_transfer_config(v: str) -> bool:
    """Exactly the prefill/decode config the planner emits (NIXL, producer or consumer)."""
    try:
        d = json.loads(v)
    except ValueError:
        return False
    return (
        isinstance(d, dict)
        and set(d) == {"kv_connector", "kv_role"}
        and d["kv_connector"] == "NixlConnector"
        and d["kv_role"] in ("kv_producer", "kv_consumer")
    )


def _eplb_config(v: str) -> bool:
    try:
        d = json.loads(v)
    except ValueError:
        return False
    return (
        isinstance(d, dict)
        and set(d) == {"num_redundant_experts"}
        and isinstance(d["num_redundant_experts"], int)
        and d["num_redundant_experts"] >= 1
    )


_DTYPE = _choice("bfloat16", "float16")
_KV = _choice("bfloat16", "float16", "fp8_e4m3", "nvfp4")
_QUANT = _choice("fp8")
_SSM = _choice("bfloat16", "float32", "float16")
_LORA_RANK_VLLM = _choice("1", "8", "16", "32", "64", "128", "256", "320", "512")


@dataclass(frozen=True)
class Many:
    """A flag taking one or more values (``nargs``), each passing ``check``, none repeated."""

    check: Check


# The module names engine.rs targets with LoRA (a subset of both engines' supported targets).
_LORA_TARGETS = Many(_choice(
    "q_proj", "k_proj", "v_proj", "o_proj", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa",
    "kv_b_proj", "gate_proj", "up_proj", "down_proj",
))  # fmt: skip

# Flag -> value check (None = boolean flag without a value). Exactly the flags `engine.rs` emits.
ALLOWED_FLAGS: dict[str, dict[str, Check | Many | None]] = {
    "vllm": {
        "--tensor-parallel-size": _int(1),
        "--data-parallel-size": _int(1),
        "--pipeline-parallel-size": _int(1),
        "--enable-expert-parallel": None,
        "--enable-eplb": None,
        "--eplb-config": _eplb_config,
        "--max-num-seqs": _int(1),
        "--max-num-batched-tokens": _int(1),
        "--max-model-len": _int(1),
        "--kv-transfer-config": _kv_transfer_config,
        "--dtype": _DTYPE,
        "--quantization": _QUANT,
        "--kv-cache-dtype": _KV,
        "--mamba-ssm-cache-dtype": _SSM,
        "--cpu-offload-gb": _float,
        "--enable-lora": None,
        "--max-loras": _int(1),
        "--max-lora-rank": _LORA_RANK_VLLM,
        "--lora-target-modules": _LORA_TARGETS,
        # Launch knobs (engines/vllm/*.yaml).
        "--mm-encoder-tp-mode": _choice("data"),
        "--limit-mm-per-prompt": _choice('{"image": 0}'),
    },
    "sglang": {
        "--tp-size": _int(1),
        "--attn-dp-size": _int(1),
        "--ep-size": _int(1),
        "--pp-size": _int(1),
        "--pp-max-micro-batch-size": _int(1),
        "--pp-async-batch-depth": _int(1),
        "--ep-num-redundant-experts": _int(1),
        "--enable-eplb": None,
        "--max-running-requests": _int(1),
        "--chunked-prefill-size": _int(1),
        "--disaggregation-mode": _choice("prefill", "decode"),
        "--disaggregation-bootstrap-port": _int(1),
        "--context-length": _int(1),
        "--dtype": _DTYPE,
        "--quantization": _QUANT,
        "--kv-cache-dtype": _KV,
        "--mamba-ssm-dtype": _SSM,
        "--cpu-offload-gb": _int(0),
        "--enable-lora": None,
        "--max-loras-per-batch": _int(1),
        "--max-lora-rank": _int(1),
        "--lora-target-modules": _LORA_TARGETS,
        # Architecture launch flags and knobs (engines/sglang/*.yaml).
        "--enable-multimodal": None,
        "--mm-enable-dp-encoder": None,
        "--language-model-only": None,
    },
}
_PARTITION = re.compile(r"^[1-9]\d*(,[1-9]\d*)*$")
ALLOWED_ENV: dict[str, dict[str, re.Pattern[str]]] = {
    "vllm": {
        "VLLM_PP_LAYER_PARTITION": _PARTITION,
        "VLLM_NIXL_SIDE_CHANNEL_PORT": re.compile(r"^[1-9]\d{0,4}$"),
    },
    "sglang": {"SGLANG_PP_LAYER_PARTITION": _PARTITION},
}
DEFAULT_PORT = {"vllm": 8000, "sglang": 30000}
SGLANG_BOOTSTRAP_PORT = 8998  # SGLang's default --disaggregation-bootstrap-port


class LaunchError(ValueError):
    """The launch file or the request to run it is invalid."""


@dataclass(frozen=True)
class Command:
    """One engine process: argv (no shell) and the environment it adds."""

    argv: list[str]
    env: dict[str, str]
    replica: int
    devices: list[int]


def load(path: str | Path) -> dict[str, Any]:
    """Read and validate an ``engine-launch-v1`` file (structure, allow-list, values)."""
    try:
        launch: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise LaunchError(f"{path}: {e}") from e
    validate(launch)
    result: dict[str, Any] = launch
    return result


def validate(launch: Any) -> None:
    """Raise ``LaunchError`` unless ``launch`` is a well-formed, allow-listed launch file."""
    if not isinstance(launch, dict) or launch.get("schema") != "engine-launch-v1":
        raise LaunchError("not an engine-launch-v1 file")
    engine = launch.get("engine")
    if engine not in ALLOWED_FLAGS:
        raise LaunchError(f"unknown engine {engine!r}")
    for key in ("replicas", "devices_per_replica"):
        v = launch.get(key)
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise LaunchError(f"{key} must be an integer >= 1")
    _validate_args(engine, launch.get("args"))
    _validate_env(engine, launch.get("env"))
    if launch.get("role") not in (None, "prefill", "decode"):
        raise LaunchError("role must be prefill or decode")
    first = launch.get("first_device", 0)
    if not isinstance(first, int) or isinstance(first, bool) or first < 0:
        raise LaunchError("first_device must be an integer >= 0")
    port = launch.get("port")
    if port is not None and (not isinstance(port, int) or isinstance(port, bool)
                             or not 1 <= port <= 65535):  # fmt: skip
        raise LaunchError("port must be an integer in [1, 65535]")
    if not isinstance(launch.get("realisable"), bool):
        raise LaunchError("realisable must be true or false")


def _validate_args(engine: str, args: Any) -> None:
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise LaunchError("args must be a list of strings")
    allowed, i, seen = ALLOWED_FLAGS[engine], 0, set()
    while i < len(args):
        flag = args[i]
        if flag not in allowed:
            raise LaunchError(f"flag {flag!r} is not allow-listed for {engine}")
        if flag in seen:
            raise LaunchError(f"flag {flag!r} appears twice")
        seen.add(flag)
        check = allowed[flag]
        if check is None:
            i += 1
            continue
        if isinstance(check, Many):
            j = i + 1
            while j < len(args) and not args[j].startswith("--"):
                j += 1
            values = args[i + 1 : j]
            if not values or len(set(values)) != len(values) or not all(map(check.check, values)):
                raise LaunchError(f"invalid values for {flag}: {values!r}")
            i = j
            continue
        if i + 1 >= len(args) or not check(args[i + 1]):
            got = args[i + 1] if i + 1 < len(args) else "nothing"
            raise LaunchError(f"invalid value for {flag}: {got!r}")
        i += 2


def _validate_env(engine: str, env: Any) -> None:
    if not isinstance(env, dict):
        raise LaunchError("env must be an object")
    for k, v in env.items():
        pattern = ALLOWED_ENV[engine].get(k)
        if pattern is None:
            raise LaunchError(f"environment variable {k!r} is not allow-listed for {engine}")
        if not isinstance(v, str) or not pattern.match(v):
            raise LaunchError(f"invalid value for {k}: {v!r}")


def _flags_in(extra: Sequence[str]) -> set[str]:
    return {a.split("=", 1)[0] for a in extra if a.startswith("--")}


def commands(
    launch: Mapping[str, Any],
    model: str,
    extra: Sequence[str] = (),
    *,
    replica: int | None = None,
    port: int | None = None,
    engine_bin: str | None = None,
    allow_override: bool = False,
    base_env: Mapping[str, str] | None = None,
) -> list[Command]:
    """The engine process(es) for ``launch``: one per replica, or only ``replica`` if given.

    Replica ``i`` gets devices ``[f + i·d, f + (i+1)·d)`` (``f`` = the launch's
    ``first_device``) through ``CUDA_VISIBLE_DEVICES`` (unless the environment already restricts
    devices, which then applies to a single replica) and port ``port + i`` (``port``: the
    argument, else the launch file's, else the engine default). Prefill/decode pools also get a
    distinct NIXL side-channel port (vLLM, ``base + i·d``) or bootstrap port (SGLang prefill)
    per replica, so pools and replicas can share a host.
    """
    validate(launch)
    engine: str = launch["engine"]
    if not model or model.startswith("-"):
        raise LaunchError("--model must name the model (Hugging Face id or local path)")
    clash = _flags_in(extra) & set(ALLOWED_FLAGS[engine]) & set(launch["args"])
    if clash and not allow_override:
        raise LaunchError(
            f"extra engine arguments override planned flags {sorted(clash)}; "
            "remove them, or pass --allow-override"
        )
    n, d = launch["replicas"], launch["devices_per_replica"]
    env_in = os.environ if base_env is None else base_env
    preset = env_in.get("CUDA_VISIBLE_DEVICES")
    if preset is not None and n > 1 and replica is None:
        raise LaunchError(
            "CUDA_VISIBLE_DEVICES is set and the plan has several replicas: pass --replica"
        )
    which = range(n) if replica is None else [replica]
    if replica is not None and not 0 <= replica < n:
        raise LaunchError(f"--replica must be in [0, {n})")
    base_port = port if port is not None else launch.get("port") or DEFAULT_PORT[engine]
    first = launch.get("first_device", 0)
    out = []
    for i in which:
        devices = list(range(first + i * d, first + (i + 1) * d))
        env = dict(launch["env"])
        if preset is None:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, devices))
        if "VLLM_NIXL_SIDE_CHANNEL_PORT" in env:
            nixl = int(env["VLLM_NIXL_SIDE_CHANNEL_PORT"]) + i * d
            if nixl > 65535:
                raise LaunchError("NIXL side-channel port out of range")
            env["VLLM_NIXL_SIDE_CHANNEL_PORT"] = str(nixl)
        role_args: list[str] = []
        if (engine == "sglang" and launch.get("role") == "prefill"
                and "--disaggregation-bootstrap-port" not in _flags_in(extra)):  # fmt: skip
            role_args = ["--disaggregation-bootstrap-port", str(SGLANG_BOOTSTRAP_PORT + i)]
        if engine == "vllm":
            head = [engine_bin or "vllm", "serve", model]
        else:
            head = [engine_bin or sys.executable, "-m", "sglang.launch_server"]
            head += ["--model-path", model]
        argv = [*head, *launch["args"], *role_args, "--port", str(base_port + i), *extra]
        out.append(Command(argv, env, i, devices))
    return out


def run(cmd: Command) -> int:
    """Run one engine process in the foreground. On POSIX the launcher is replaced by the engine
    (signals and exit status go straight to it); on Windows it waits and returns the status."""
    exe = cmd.argv[0]
    if shutil.which(exe) is None and not Path(exe).exists():
        raise LaunchError(f"engine executable {exe!r} not found (use --engine-bin)")
    env = {**os.environ, **cmd.env}
    if os.name == "posix":
        os.execvpe(exe, cmd.argv, env)
    return subprocess.call(cmd.argv, env=env)


def describe(cmd: Command) -> str:
    """A copy-pasteable rendering of a command, for --dry-run."""
    env = " ".join(f"{k}={v}" for k, v in sorted(cmd.env.items()))
    args = " ".join(a if re.fullmatch(r"[\w@%+=:,./-]+", a) else json.dumps(a) for a in cmd.argv)
    return f"{env} {args}".strip()
