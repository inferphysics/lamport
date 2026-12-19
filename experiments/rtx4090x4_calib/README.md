# rtx4090x4 vLLM calibration (one RTX 4090, gpt-oss-20b, vLLM 0.34.0)

[Challenge 2](https://github.com/inferphysics/lamport/issues/33). Self-measured on a rented
4x RTX 4090 node (one card used, `tp=1`), by AI agents (Miniswarm); see the pull request for the
full report, deviations and limits.

Recheck from the repository root (no GPU needed):

```sh
python experiments/hackathon/score.py calibration \
  experiments/rtx4090x4_calib/rtx4090x4.vllm.calib.yaml experiments/rtx4090x4_calib/heldout.yaml
# rtx4090x4: 6 held-out points; median |error| 3.1% calibrated, 7.3% uncalibrated
lamport calibrate fit experiments/rtx4090x4_calib/measurements.yaml -o /tmp/refit.calib.yaml
```

- `measurements.yaml`: fit input (10 bandwidth rows from `ch2/transfers.yml`, 4 `steps` rows;
  `layers: []`, `collectives: []`). `rtx4090x4.vllm.calib.yaml`: the fit output. It is kept here
  and not in `calibrations/public/`, so it does not change `--calibration public` for anyone.
- `heldout.yaml`: six closed-loop runs (C = 2, 4, 6, 12, 20, 24) not used in the fit; each point's
  URL is the raw `ch2/heldout-c<C>.json` pinned to commit `dbbad0e712b708160bf1b4e2e7b86fa7f5fce023`.
- `ch2/`: everything the box wrote (`steps-raw.json`, held-out runs, transfer timings, plan,
  logs, `HASHES-ch2.txt`). `*.log` files are stored as `*-log.txt` because the repository ignores
  `*.log`; `steps_collect.py` and `transfer.py` from the hash list are one directory up.
- `*.py.txt`: the scripts exactly as run (stored as text; copy to `.py` to run them).
  `steps_fit.py` turns `ch2/steps-raw.json` into the four step times (overlap window, trials 1-3);
  `predict_device.py` gives `predicted_device_seconds` (bandwidth from `stage1/`, `c0_s = c1_s = 0`,
  matched contexts); `make_heldout.py` / `check_heldout.py` / `check_run_json.py` build and check
  `heldout.yaml`.

Known limit, stated plainly: the fitted host term has a negative slope (`c1_s = -3.8e-5`, interval
includes 0), because the device model over-predicts batches 8-32 at the measured bandwidth. Nothing
was clipped or re-fitted.
