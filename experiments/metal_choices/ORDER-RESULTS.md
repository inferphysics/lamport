# Send two at a time when people want to compare two

A client has four prompts A–D, four rewrites per prompt and only four
live sequences. Send AABB CCDD AABB CCDD. In this experiment the mean
caller saw two completed answers in **1.08 s**. Sending one per caller
in turn took 1.40 s. Sending each caller's four together took 1.77 s.

Which choice people need changes the result. For a first preview, cycling
one by one was fastest. For a complete set, sending all four of one
prompt together won. In the last case the earlier callers waited much less
than the fourth. If everyone needs all their answers at
once, the sixteen-slot export finished the entire wave in about 1.83 s,
compared with 2.76–2.81 s across the four orderings at four slots.

![For one, two and four needed answers the lowest mean moves from Single to Pair to Full. The last caller can wait much longer.](order.svg)

This is a follow-up to the [original A/B](README.md). It leaves that
score and the unsuccessful original primary test in place. The earlier
[observations](EXPLORATION.md) motivated a [new prediction](https://github.com/yonabeya/lamport/blob/8f7e432ee3e5f785e2ef8a3feadd0c8268c7559c/experiments/metal_choices/ORDER.md)
published with the complete collection and analysis code before these
runs. The graph, last-caller statistics and swap split are subsequent
descriptions. All 36 launches count.

## What changed at the client

In the old grouped vs split comparison both the API call shape and the
arrival pattern changed. Here **every** wave used 16 separate `n=1` HTTP
requests, 16 preconnected sockets, the same target spacing of 4 ms,
and one writer. Within a repetition each policy used the same inputs
and sampling seeds. The client changed which request went next.
Each request had a new random cache salt. The API and client ran on
one shared M5 Ultra. See [ORDER.md](ORDER.md) for the balanced sequences,
and [RUN.md](RUN.md) for launch settings and the model revision.

A caller waits until its kth complete choice, from a common release.
Average across callers, then over four repetitions in the launch.
The table gives medians across 12 launches per server in milliseconds.
The last column times the very last choice of all 16 in each wave,
before averaging waves. Lower times are better.

| Cap | Order | 1 ready | 2 ready | 4 ready | Last of 16 |
|:--|:--|--:|--:|--:|--:|
| R · 4 | Single | **702** | 1,398 | 2,760 | 2,761 |
| | Pair | 1,066 | **1,079** | 2,457 | 2,788 |
| | Full | 1,755 | 1,768 | **1,780** | 2,806 |
| | Shuffled | 909 | 1,430 | 2,602 | 2,780 |
| D · default 1,024 | Single | 1,808 | 1,827 | 1,830 | 1,830 |
| | Pair | 1,792 | 1,801 | 1,811 | 1,811 |
| | Full | 1,800 | 1,807 | 1,808 | 1,811 |
| | Shuffled | 1,798 | 1,811 | 1,815 | 1,815 |
| S · 16 | Single | 1,808 | 1,824 | 1,828 | 1,828 |
| | Pair | 1,819 | 1,829 | 1,837 | 1,837 |
| | Full | 1,816 | 1,823 | 1,826 | 1,828 |
| | Shuffled | 1,814 | 1,825 | 1,831 | 1,831 |

For two, the **last** caller was ready in 1,435 ms with Pair and
1,413 ms with Single. The paired difference was +11 ms in the median,
−127 to +53 ms across launches, positive in eight of twelve.
There is no reliable last-caller advantage here. Moving B's second
request ahead of C's first is also a policy decision. This assumes
one shared dispatcher with all sixteen candidates ready to submit.

## Did the prediction survive?

For each k, compare the order predicted to win with both other structured
orders. A positive difference is time saved by using the prediction.
Each cell below is a median of paired differences. Subtracting medians
in the previous table can give a different answer.

| Need | Pick | Alternative | R (ms) | D (ms) | S (ms) |
|--:|:--|:--|--:|--:|--:|
| 1 | Single | Pair | 357 | −8 | 14 |
| 1 | Single | Full | 1,046 | 6 | 8 |
| 2 | Pair | Single | 324 | 18 | −7 |
| 2 | Pair | Full | 704 | 5 | −2 |
| 4 | Full | Single | 978 | 3 | 6 |
| 4 | Full | Pair | 670 | −1 | 7 |

The test took the **smallest** of the six R differences in each launch.
It exceeded the proposed 100 ms in **12/12**. Median **315.93 ms**,
third and tenth values **296.92 and 332.35 ms**. That order interval
has 96.14% coverage under an independent common continuous distribution.
I treat it as descriptive because restarts on one machine can drift.

For R−D and R−S subtract the corresponding control difference **before**
taking the minimum. The last two columns give the largest absolute
control difference. All five columns are in ms.

| Block | Order | Min R | Min R−D | Min R−S | Max abs D | Max abs S |
|--:|:--|--:|--:|--:|--:|--:|
| 1 | SRD | 332.35 | 322.04 | 331.30 | 46.79 | 76.05 |
| 2 | DRS | 317.16 | 305.34 | 281.09 | 15.56 | 36.07 |
| 3 | RSD | 311.30 | 269.88 | 296.41 | 42.12 | 51.98 |
| 4 | SDR | 312.04 | 322.01 | 301.55 | 92.13 | 10.48 |
| 5 | RDS | 324.66 | 287.34 | 331.94 | 63.80 | 25.11 |
| 6 | DSR | 261.40 | 309.77 | 252.32 | 56.13 | 9.14 |
| 7 | RDS | 353.12 | 310.20 | 327.75 | 42.92 | 27.69 |
| 8 | SDR | 323.93 | 286.38 | 276.43 | 56.72 | 47.50 |
| 9 | DSR | 314.71 | 267.56 | 321.77 | 47.15 | 24.11 |
| 10 | RSD | 332.64 | 327.60 | 337.36 | 25.84 | 17.48 |
| 11 | DRS | 296.92 | 305.45 | 326.54 | 75.55 | 53.17 |
| 12 | SRD | 296.83 | 297.80 | 322.01 | 70.97 | 35.60 |

## Check on unseen orders

Use only the shuffled permutations, excluded from all six contrasts.
Predict a request's finish by its position in the writer's queue.
Use four clocks from the **previous** grouped measurements, with
no refit. They are 703, 1,404, 2,093 and 2,767 ms. For each wave predict
the caller average at each k, then take absolute errors.

| R · 48 waves × 3 targets | Mean error (ms) | Median launch error (ms) |
|:--|--:|--:|
| One constant, the average of those clocks | 649.10 | 652.19 |
| One clock per four consecutive writes | 41.61 | 38.68 |

The constant ignores k. This check asks how well those old times
travel to a new order. It does not compare with a tuned predictor
for each k. Write and finish rank fell into the same group of four
in every R case. Even on D and S ranks usually stayed close, despite
little separation in time. Client timestamps cannot establish queue
admission order inside the engine.

## Checks and limits

| Measured waves | R | D | S |
|:--|--:|--:|--:|
| Write and finish in same quartile / 3,072 | 3,072 | 2,960 | 2,968 |
| Same output as corresponding Single / 2,304 | 1,438 | 1,233 | 1,290 |
| Worst absolute dispatch error (ms) | 1.994 | 2.000 | 1.998 |
| Latest write return (ms) | 61.941 | 61.997 | 62.005 |
| All writes returned before first finish / 192 | 192 | 192 | 192 |
| Host swapout counter increase | 85,868 | 261,412 | 36,456 |

* No interrupted launches. The [archive](order/) spans 21:01:47 to
  21:34:27 UTC on 31 December 2026. The 9,216 scored completions and
  2,304 warm-ups all had 128 input and 64 output tokens. No measured
  prefix hits or preemptions. Every launch had 320 HTTP successes and
  zero logged errors. Each had the same file-limit and sampling warnings
  and two forced-shutdown warnings. The host was shared throughout.
* The host's memory-pressure readings at launch boundaries ranged from 35% to
  75%. The system counters are host-wide. The R minimum gap was
  313.37 ms in the median of the ten launches with no increase and
  324.75 ms in the other two. No exclusions.
* Matching input and seed does **not** guarantee matching generated
  content. Fingerprints compare exact token sequences. The timing
  result says nothing about which answer is better. A fixed number
  of output tokens, local connections and a small model limit generality.
  A service that streams partial text, allows early EOS or sees staggered
  arrivals needs its own measurements.

## Reproduce on CPU

From the prepared checkout in [RUN.md](RUN.md), without an engine
or model weights, run

~~~sh
e=experiments/metal_choices
uv run --no-sync python -m pytest -qs "$e/test_order_archive.py"
uv run --no-sync python "$e/order_replay.py"
uv run --no-sync python "$e/order_plot.py" --check
~~~
