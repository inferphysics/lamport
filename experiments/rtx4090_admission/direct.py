"""Separate direct CLI check in a loopback-only Linux network namespace."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from closed_loop import HERE, verify_files, write
from design import MODEL, stock
from lamport import bench, serve
from server import ENGINE, EXTRA, check, command, environment, quiet, sample, stop


def verify(data):
    """All CLI output, including bootstrap draws, must reconstruct from the two raw arms."""
    plan = serve.load(HERE / "plan.vllm.json")
    prompt, output, clients, count, seed = stock(1)
    _, info = bench.requests_from(0, seed, prompt_tokens=prompt, output_tokens=output)
    check(data["requests_from"] == info, "CLI workload")
    for name, spec in [("baseline", bench.baseline_launch(plan)), ("plan", plan)]:
        command(spec, 8000)
        arm = data[name]
        check(arm["launch"] == {k: spec[k] for k in ("args", "env", "replicas")}, "CLI launch")
        check(arm["model"] == MODEL and arm["seed"] == seed, "CLI seed")
        check(arm["concurrency"] == arm["warmup"] == clients, "CLI clients")
        raw = [bench.Record(**row) for row in arm["records"]]
        check(
            len(raw) == count - clients
            and all(
                r.ok
                and r.generated == r.output_tokens == output
                and r.prompt_tokens == prompt
                and 0 <= r.start_s <= r.first_s <= r.end_s
                for r in raw
            ),
            "CLI records",
        )
        check(bench.summarise(raw) == arm["summary"], "CLI summary")
    actual = bench.compare(data["baseline"], data["plan"])
    check(actual == data["comparison"] and not actual["warnings"], "CLI comparison")
    return actual


def isolated(out):
    # The CLI has no authentication option in ab mode. Never start this pair on
    # the host network. No changes to the host network or GPU settings.
    inner = (
        "ip link set dev lo up && exec setpriv --ambient-caps=-all --inh-caps=-all "
        '--bounding-set=-all --no-new-privs "$@"'
    )
    launch = [
        "unshare",
        "--user",
        "--map-current-user",
        "--keep-caps",
        "--net",
        "bash",
        "-eu",
        "-c",
        inner,
        "isolated",
        sys.executable,
        str(Path(__file__).resolve()),
        "inside",
        str(out.resolve()),
        os.readlink("/proc/self/ns/net"),
    ]
    env = environment("")
    del env["VLLM_API_KEY"]
    env["PATH"] += ":/usr/sbin:/sbin"
    env["PATH"] = str(Path(sys.executable).parent) + ":" + env["PATH"]
    return launch, env


def run(out):
    verify_files()
    out.mkdir(mode=0o700)
    launch, env = isolated(out)
    audit = {"pre": quiet()}
    with (out / "command.log").open("xb") as log:
        proc = subprocess.Popen(
            launch,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            end = time.monotonic() + 1150
            while proc.poll() is None:
                check(time.monotonic() < end, "CLI timeout")
                sample()
                time.sleep(3)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                stop(proc)
        check(proc.returncode == 0, "CLI process")
    audit["post"] = sample()
    check(audit["post"]["free_mib"] > audit["pre"][-1]["free_mib"] - 1200, "memory after CLI")
    cmp = verify(json.loads((out / "direct.json").read_bytes()))
    write(out / "cli-host.json", audit)
    print(bench.report(cmp))


def inside(out):
    check(os.getuid() != 0 and "VLLM_API_KEY" not in os.environ, "process")
    check([dev for _, dev in socket.if_nameindex()] == ["lo"], "network isolation")
    check(os.readlink("/proc/self/ns/net") != sys.argv[3], "network namespace")
    status = Path("/proc/self/status").read_text().splitlines()
    check(all(int(s.split()[1], 16) == 0 for s in status if s.startswith("Cap")), "privileges")
    p, o, c, n, seed = stock(1)
    args = [
        str(Path(sys.executable).with_name("lamport")),
        "bench",
        "ab",
        str(HERE / "plan.vllm.json"),
        "--model",
        MODEL,
        "--engine-bin",
        str(ENGINE),
        "--prompt-tokens",
        str(p),
        "--output-tokens",
        str(o),
        "--concurrency",
        str(c),
        "--requests",
        str(n - c),
        "--seed",
        str(seed),
        "-o",
        str(out / "direct.json"),
        "--",
        *EXTRA,
    ]
    if sys.argv[4:] == ["check"]:
        print("offline CLI ready", len(args), flush=True)
        args = [args[0], "bench", "ab", "--help"]
    os.execv(args[0], args)


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] == "inside":
        inside(Path(sys.argv[2]))
    elif sys.argv[1:] == ["check"]:
        cmd, env = isolated(Path("."))
        subprocess.run([*cmd, "check"], env=env, check=True)
    elif not sys.argv[1:]:
        run(Path("direct-check"))
    else:
        raise SystemExit("usage: direct.py [check]")
