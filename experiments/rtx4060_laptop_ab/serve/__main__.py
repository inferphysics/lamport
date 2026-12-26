"""Windows entry point for Lamport's --engine-bin python.exe in this directory.

Lamport invokes <engine-bin> serve <model> <flags>. Retain every launch flag.
Keep worker lifetime inside the lifetime of the process that Lamport owns.
"""

import os
import sys
from threading import Thread


def attach():
    import psutil
    import win32api
    import win32job

    parent = psutil.Process().parent()
    if parent is None:
        raise RuntimeError("Missing launcher")
    job = win32job.CreateJobObject(None, "")
    kind = win32job.JobObjectExtendedLimitInformation
    limits = win32job.QueryInformationJobObject(job, kind)
    limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(job, kind, limits)
    win32job.AssignProcessToJobObject(job, win32api.GetCurrentProcess())

    # The venv redirector, not necessarily this process, is Lamport's direct child.
    def on_launcher_exit():
        parent.wait()
        os._exit(0)

    Thread(target=on_launcher_exit, daemon=True).start()
    return job


if __name__ == "__main__":
    if (
        sys.argv.count("--host") != 1
        or sys.argv[sys.argv.index("--host") + 1 :][:1] != ["127.0.0.1"]
        or any(a.startswith("--host=") for a in sys.argv)
    ):
        raise RuntimeError("This benchmark expects --host 127.0.0.1")
    watch = attach()
    sys.argv[0:1] = ["vllm", "serve"]
    from vllm.entrypoints.cli.main import main

    main()
