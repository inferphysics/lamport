"""Offline CPU verifier for the RTX 4060 Laptop Challenge 1 A/B measurements."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from lamport import bench, machine, serve

HERE = Path(__file__).resolve().parent


def check_file(name: str, expected_first_args: list[str], expected_second_args: list[str]) -> dict:
    path = HERE / name
    doc = json.loads(path.read_text(encoding="utf-8"))
    cmp_ = doc["comparison"]
    assert cmp_["schema"] == "bench-compare-v1"
    assert cmp_["warnings"] == [], f"{name}: unexpected warnings {cmp_['warnings']}"
    for arm, want_args in (("baseline", expected_first_args), ("plan", expected_second_args)):
        summary = doc[arm]["summary"]
        assert summary["requests"] == 140, f"{name} {arm}: expected 140 requests"
        assert summary["errors"] == 0, f"{name} {arm}: had errors"
        assert summary["ended_short"] == 0, f"{name} {arm}: ended short"
        assert doc[arm]["launch"]["args"] == want_args, f"{name} {arm}: unexpected args"
    recomputed = bench.compare(doc["baseline"], doc["plan"], seed=0)
    assert math.isclose(
        recomputed["metrics"]["output_tok_s"]["ratio"],
        cmp_["metrics"]["output_tok_s"]["ratio"],
        rel_tol=1e-9,
    )
    return cmp_["metrics"]


def main() -> None:
    chk = machine.check(HERE / "machines" / "rtx4060-laptop-1-host.yaml")
    assert chk.ok, f"machine.check failed: {chk.issues}"
    plan = serve.load(HERE / "plan.vllm.json")
    base = serve.load(HERE / "baseline.vllm.json")
    assert base == bench.baseline_launch(plan), (
        "baseline.vllm.json does not match baseline_launch(plan)"
    )

    dp = check_file("ab-dp.json", base["args"], plan["args"])
    pd = check_file("ab-pd.json", plan["args"], base["args"])
    dd = check_file("ab-dd.json", base["args"], base["args"])

    r_dp = dp["output_tok_s"]["ratio"]
    r_pd_inv = 1.0 / pd["output_tok_s"]["ratio"]
    r_geom = math.sqrt(r_dp * r_pd_inv)
    r_dd = dd["output_tok_s"]["ratio"]

    print(f"Primary DP (plan/default):       {r_dp:.3f}x  CI={dp['output_tok_s']['ci95']}")
    raw_pd = pd["output_tok_s"]["ratio"]
    print(f"Reversed PD (plan/default inv):  {r_pd_inv:.3f}x  (raw default/plan={raw_pd:.3f}x)")
    print(f"Order-corrected geometric mean:  {r_geom:.3f}x")
    print(f"Order control DD (2nd/1st):      {r_dd:.3f}x  CI={dd['output_tok_s']['ci95']}")

    hashes = HERE / "HASHES.txt"
    if hashes.is_file():
        for line in hashes.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel = line.split(None, 1)
            actual = hashlib.sha256((HERE / rel.strip()).read_bytes()).hexdigest()
            assert actual == digest, f"SHA-256 mismatch for {rel}: {actual} != {digest}"
        print("SHA-256 manifest verified OK.")


if __name__ == "__main__":
    main()
