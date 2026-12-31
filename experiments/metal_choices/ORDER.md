# Which alternatives should a client send first?

This is a new test of the [earlier exploratory finding](EXPLORATION.md).
The [original protocol](PROTOCOL.md), archived requests, exploratory
labels and stock A/B score stand. Nothing from the new runs enters
that score. OpenAI Codex designed this follow-up for @yonabeya.
I have seen all the earlier G4 and U4 data. I am recording the following
design, client, analysis and CPU tests before the first new GPU run.

Splitting the four calls into sixteen in the original experiment
changed HTTP overhead, API grouping and concurrency together. I want
to test whether **order alone is useful when every alternative is a
separate call**. Four callers each request four candidates. If they need
two suggestions to compare, should the client send one suggestion per
caller in turn, two at a time, or all of one caller's choices together?

## Prediction

First imagine that requests leave the queue in order and finish in
batches of four. After j callers have received at least k choices each,
at least jk replies must have arrived. The jth such caller therefore
waits at least until batch `ceil(jk/4)`. For k in {1, 2, 4} one can
hit that bound for **all four callers** by offering k requests at a time
for each caller and rotating. A server with continuous batching,
reordered arrivals and unequal durations need not obey this model.

Take the first through fourth full-set times in each measured G4 wave
on the four-slot server R, average by launch, then take the median over
the original active blocks 1–12. Use these times, **702.587, 1404.161,
2093.494 and 2766.720 ms**, as four batch clocks. On a new wave predict
the finish of write i (numbered from zero) with clock `floor(i/4)`.
For a caller take its kth finish. Average this over the four callers.

| Write order, up to relabeling | 1 ready | 2 ready | 4 ready |
| --- | ---: | ---: | ---: |
| Single · ABCD ABCD ABCD ABCD | **703** | 1404 | 2767 |
| Pair · AABB CCDD AABB CCDD | 1053 | **1053** | 2430 |
| Full · AAAA BBBB CCCC DDDD | 1742 | 1742 | **1742** |

A fourth, shuffled order tests the prediction beyond these three cases.
It is excluded from the comparison of the three client policies. In
particular the prediction for two is new. The original test looked at
first and last choices and made no controlled ordering intervention.

## Decision and controls

* A finish is the client's terminal choice event with a length stop,
  timed from the common release, including pacing. **One observation
  is a server launch.** Within each method first average the four
  caller clocks, then average four measured waves for each k. For each
  k subtract the predicted winner's time from each alternative. Keep
  the **minimum of these six paired differences** on R. Predict that
  its median over twelve launches exceeds 100 ms. A single losing
  contrast makes that launch's minimum negative. The smallest predicted
  difference in the idealized table is 350.787 ms. The threshold exceeds
  the entire planned 60 ms write span.
* Report all twelve minima, how often they exceed 100 ms, and the median
  with the third and tenth order statistics. For independent continuous
  observations of a common distribution these bracket its median with
  96.14% coverage. This one host can drift across runs. The interval is
  descriptive. No treating 16 requests or 4 repetitions as independent
  experiments.
* Compare the same six gaps on D (default) and S (16 slots). Expect
  much smaller effects with the cap slack. Show the largest absolute
  gap in each control and the smallest R gap **after subtracting its
  corresponding control gap**, separately for D and S, within block.
  Also report the time to the very last completion of each wave. No
  prediction that this client policy increases throughput.
* For the shuffled order only on R compare mean absolute prediction
  error on the three k clocks to predicting the mean of the four
  fixed batch times every time. Report the median launch error too.
  Do not refit. Check correspondence between write and finish quartiles,
  breaking tied finishes in write order. A match is consistent with
  ordered service but cannot recover device admission order.

## Collection

Use the exact [launches and engine environment](RUN.md) from the
first experiment. Keep `max_num_seqs` at 4 (R), 16 (S) or the derived
default 1024 (D). Run 12 blocks, each ordering of the three arms twice,
with a fresh server per arm. In each server run a warm-up repetition of
all four methods, then four measured repetitions. A Williams square
balances method position and within-repetition carryover. Rotate the
leading caller of the three structured methods. The [design](order_design.py)
specifies all seeds, orderings and the held-out shuffles.

* Each method in one repetition uses the same 16 prompt and seed pairs
  on every arm. Four distinct 128-token prompts, four different seeds
  each, temperature 0.8, ignoring EOS, exactly 64 generated tokens
  per request. Each call has `n=1`. Use a separate random salt on
  **every request** to inhibit prefix reuse. Verify actual hits.
  Check token fingerprints against Single within each matched set.
  Exact content can still differ across schedules.
* Preconnect sixteen loopback sockets. One writer issues all requests
  in the specified order, targeting 4 ms spacing from a common origin.
  Each stream has its own reader. Include every measured wave even if
  dispatch is late. Report the largest absolute dispatch error, last
  write, number of waves with all writes before the first finish,
  preemptions and prefix hits. Check engine totals after every wave.
* Check all 11,520 calls, including 2,304 warm-ups. Keep the same
  backend, memory, error, token and request count checks. Record and
  disclose interrupted attempts separately. Resume incomplete launches
  from the beginning. Never select on observed speed. Do not log
  generated text, raw server logs, salts or host-specific paths to Git.

From the prepared collection directory with `D`, `E` and `R` as in
[RUN.md](RUN.md), below the original archive commands, use

~~~sh
python "$E/order_collect.py" 1 13
python "$E/order_replay.py" --root .
~~~

To rerun the analysis on a CPU from the repository root use

~~~sh
uv run --no-sync python -m pytest -q experiments/metal_choices/test_order.py
uv run --no-sync python experiments/metal_choices/order_replay.py
~~~

Each JSON file holds one launch with timestamp, memory, engine checks
and metrics snapshots. The rows in each wave are in writer order.
Fields are group, choice index, sampling seed, input fingerprint, start
and return of the write, first token, terminal choice, final stream
marker, input and output counts, and output fingerprint. All five
timestamps are relative microseconds. Warm-ups have repetition −1.
