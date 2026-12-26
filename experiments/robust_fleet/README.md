# Robust fleet solve (#361)

Two tests on the public TPOT corpus. Every prediction is made by a fit that never saw the model (leave-one-model-out). Decision 0022 records what they found and what shipped.

- `coverage.py`: do brackets built from the calibration's 95% parameter intervals, or from a residual band, cover held-out points? Writes `results.json`. The parameter bracket fails: the corners are 15–42× wide, and the joint band covers 33–69%.
- `regret.py`: the realised regret and missed TPOT targets of the nominal pick, a fixed slow-down quantile, and the minimax-shortfall pick, scored on the measurements (484 decisions, 32 model-machine clusters, cluster-bootstrap intervals). Writes `regret.json`, and the shipped scenarios to `calibrations/public/robust.json`.

Both need `calibrations/public/corpus/inferencemax.yaml` (git-ignored, not redistributed; `experiments/public_calibration/fetch_inferencemax.py`). The JSON outputs hold summaries only, never per-point measurements.

Run them with `python experiments/robust_fleet/coverage.py` and `python experiments/robust_fleet/regret.py`. Together they take a few minutes on 4 cores.
