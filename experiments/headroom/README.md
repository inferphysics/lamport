# Headroom test (experiment)

**This is an experiment** (`docs/engineering-principles.md` §6). It answers the questions in
`docs/headroom-test.md` and is then discarded or rewritten. Product code never imports it.

It runs on the NumPy reference model (`lamport.reference`). Results are written to
`results/headroom/` (not committed); the report goes to `docs/headroom-report.md`.

```sh
uv run python experiments/headroom/checks.py          # trust checks A, B, E (headroom-test.md §3)
```

Every result records its inputs: Lamport version, git commit, machine-file and model-config
hashes, and the calibration used (N13).
