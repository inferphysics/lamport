# Calibrate the consumer loop too

Should a service reuse a synchronous calibration when it changes how it
delivers tokens? On this host it would have been better to start from
the uncalibrated machine. The synchronous fit applied to the pipelined
loop misses by **28.80%**, compared with **16.01%** for the machine
alone. Fitting on the pipelined loop itself brings that down to **10.30%**.
All three numbers are median absolute relative errors on the same ten
previously unseen measurements.

[Design and off-grid pilot](https://github.com/yonabeya/lamport/blob/1b5f01cb93a15f10afe9d45ade698ecd52b37e01/experiments/metal_kv_growth/DELIVERY.md)
· [Training archive](https://github.com/yonabeya/lamport/blob/27da9ab7f5bc86b04b53140d4a4134df857fb22f/experiments/metal_kv_growth/delivery/fit.json)
· [Predictions published before testing](https://github.com/yonabeya/lamport/blob/dffb6c263ac96fd078a10eca602f68decfd564cf/experiments/metal_kv_growth/delivery/predictions.json)
· [Test archive](https://github.com/yonabeya/lamport/blob/6317c8166a50d7317584af3dd1f2a23c02c57849/experiments/metal_kv_growth/delivery/test.json)

The [original experiment](README.md) asks what happens at a cache
boundary. This one holds capacity fixed. With Qwen3-0.6B-Base BF16,
one M5 Ultra and a rolling KV offset, **S** waits for a batch of token
IDs after every forward pass. **P** submits the next step first.
Both deliver every ID to Python before stopping the timer. Neither
includes a server, detokenization, streaming to a socket or sampling
beyond argmax.

## Paired delivery times

Both orders run in every launch, with separate prompts for the two
orders. All 540 fit and 600 test pairs match on output fingerprints.
Each row below summarizes 30 test launches. Each value per launch
averages both 64-step windows and both orders within a batch. Positive
means P reduced elapsed time, in ms per step. The order-specific columns
are medians across launches for the indicated order alone.

| Batch | Positive | Median S−P | S first | P first | Min | Max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 29/30 | 0.568 | 0.622 | 0.643 | −0.083 | 1.549 |
| 7 | 24/30 | 0.618 | 0.627 | 0.624 | −0.397 | 1.675 |
| 8 | 25/30 | 0.644 | 0.634 | 0.650 | −0.751 | 1.647 |
| 9 | 28/30 | 0.731 | 0.666 | 0.639 | −0.755 | 2.263 |
| 10 | 28/30 | 0.648 | 0.653 | 0.622 | −0.538 | 1.277 |

All five batches meet the [predeclared criterion](DELIVERY.md#a-second-question-with-a-decision-rule).
Every batch also has at least one reversal. A caller requiring a decision
after every token could cancel work already submitted by P. The experiment
does not test that case or isolate the mechanism of the speed difference.

## Calibration error

One fit per policy. Same 336 native GPU intervals, different step
observations. The affine overhead terms in the [P fit](delivery/P.calib.yaml)
and [S fit](delivery/S.calib.yaml) absorb residuals from the device model too.
Do not interpret them as direct CPU timings.

| Measured policy | Predictor | All | B=6,8,10 | B=7,9 | Worst |
| :-- | :-- | --: | --: | --: | --: |
| P | Stock | 16.01% | 15.74% | 16.88% | 19.27% |
| P | S fit | 28.80% | 28.80% | 26.95% | 33.80% |
| P | **P fit, primary** | **10.30%** | 10.30% | 8.71% | 18.78% |
| S | Stock | 29.57% | 28.86% | 30.26% | 31.45% |
| S | S fit | 6.40% | 9.89% | 6.25% | 11.98% |
| S | P fit | 7.50% | 5.19% | 9.10% | 15.99% |

For P the matching fit overpredicts **all ten** points, from +0.52%
at B=6 with 160 live tokens to +18.78% at B=10 with 96. The synchronous
fit also overpredicts all ten synchronous points. In a post hoc check,
P's observed mean rose from 3.107 to 3.683 ms as B went from 6 to 10
in training, but only from 3.091 to 3.136 ms in testing. At B=10,
the six consecutive five-launch training means range from 3.106 to
4.277 ms. The test range is 2.915 to 3.315 ms. The report prints every
batch, each signed residual and the unfiltered group means.

Chronological splits also change prefix lengths and preceding work.
They cannot identify a cause. The system reported 287,516 swapouts
during two training launches, zero during the tests. All 60 launches
completed without retry. The original 6.94% cache-growth result is
unchanged. The primary score for this additional test remains 10.30%
despite the lower error of the synchronous diagnostic.

## Replay on CPU

After the [build](RUN.md#check-the-submission-on-cpu), from the root

~~~sh
e=experiments/metal_kv_growth
a="$e/delivery"
uv run --no-sync python experiments/hackathon/score.py calibration "$a/P.calib.yaml" "$a/P-test.yaml"
o=$(mktemp -d)
uv run --no-sync python "$e/delivery_replay.py" fit --out "$o" --rev 27da9ab7f5bc86b04b53140d4a4134df857fb22f
for p in S P; do
  uv run --no-sync lamport calibrate fit "$o/$p-kit.yaml" -o "$o/$p.calib.yaml"
done
uv run --no-sync python "$e/delivery_replay.py" freeze --out "$o"
uv run --no-sync python "$e/delivery_replay.py" test --out "$o" --rev 6317c8166a50d7317584af3dd1f2a23c02c57849
for f in P.calib.yaml S.calib.yaml predictions.json P-test.yaml S-test.yaml; do
  cmp "$a/$f" "$o/$f" || exit 1
done
uv run --no-sync python "$e/delivery_report.py" "$o"
uv run --no-sync python -m pytest -q "$e"
~~~

The two raw files are JSON arrays, with one process on each data line.
Each stream records a prompt digest and ordered triples of live offset,
wall ns for 64 steps, and output digest. See the [collection commands](DELIVERY.md#collect-on-equivalent-hardware)
to repeat on matching hardware. The exact hardware checks in the
capture code assume the configuration above.
