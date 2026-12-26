# Calibration and launch freeze

The first calibration invocation caught a missing unit in the corpus writer.
The saved TPOT means use seconds. This revision makes that unit explicit.
The next invocation exposed the base fitter's restriction to HBM, GDDR and SRAM.
Following the [M1 Max precedent](../m1_max_ab/REPRODUCE.md), apply only
[the LPDDR tier recognition change](https://github.com/inferphysics/lamport/pull/285)
by A2ed in a private copy of the Python package used by the fitter. Keep
the machine type LPDDR throughout. The planner, bench client and scorer
use the unmodified protocol revision. All 18 points enter the fit.
The source processes, shapes, calibration parameter and arms are unchanged.

With the repository at the protocol revision, the extension built in place,
the analysis environment active, the two revisions present locally,
and `repo`, `exp` set to the absolute repository and script directories,
run from the measurement directory with the checkpoint under `models/`.
The three training JSON files go in this directory.

```sh
base=074acfe991d2eb64241f9683c2a6cd9e0b45ecf2
lpddr=cba03668774cec745f3a32f0ccf0ef68eb7fb3fd
raw=31fab03a41aaa271886905e960880ba3f4353625
mkdir -p fit-only machines calibrations/public
cp "$exp/m4-pro-20.yaml" machines/
cp -R "$repo/python/lamport" fit-only/
git -C "$repo" diff "$base...$lpddr" -- python/lamport/public.py >recognize-lpddr.diff
(cd fit-only && git apply -p2 ../recognize-lpddr.diff)
python "$exp/evidence.py" "$raw" >corpus.json
PYTHONPATH=fit-only lamport calibrate public corpus.json --machine m4-pro-20 \
  --engine vllm --params bw --held-out --json \
  -o calibrations/public/m4-pro-20.vllm.calib.yaml >fit.json
lamport plan --model models/qwen3-1.7b-base --machine machines/m4-pro-20.yaml --devices 1 --concurrency 6 --context 160 --max-model-len 2048 --engine vllm --calibration public -o plan.json
python - <<'PY'
from lamport import bench, serve
import json
from pathlib import Path
baseline = bench.baseline_launch(serve.load("plan.vllm.json"))
Path("baseline.vllm.json").write_text(json.dumps(baseline, sort_keys=True, indent=2) + "\n")
PY
"$engine/bin/python" "$exp/scheduler.py" >settings.log
grep '^{"baseline"' settings.log >scheduler.json
```

The fitted effective bandwidth is 243.55 GB/s. Median absolute relative
TPOT error on held-out restarts **rises** from 14.96% to 17.23%. The
protocol keeps this fit regardless. On this single device neither the split
nor the launch arguments change with calibration. The default command
matches every training start. The only difference between the two resolved
scheduler snapshots is the sequence limit, 256 versus 6.
