# What if people never say how many choices they need?

Protocol for a new measurement on the same three servers. Keep the
[stock A/B](README.md) and the [experiment with a known goal](ORDER-RESULTS.md)
unchanged. This question arose **after** seeing those results.

Four people A–D each request four candidates. Each wants somewhere
from one to four complete answers before making a decision. Their
requirements can all differ. The dispatcher knows none of them and
sends all 16 requests without cancellations. Randomize the four caller
roles independently of their needs. Draw **one order for the whole
wave**. Can this reduce the worst cost of guessing wrong?

## An offline reference with the same sixteen completion times

Suppose the four requirements, sorted, are 1, 1, 2, 3. Even with perfect
information, the first, second, third and fourth satisfied caller must
wait at least for completion numbers 1, 2, 4 and 7 respectively. In
general the first j satisfied callers need at least the sum of the j
smallest requirements. Assigning slots to the smallest requirement
first, then the next, attains every bound. Send all leftover candidates
last. This proves the reference by counting. For measured data it is an
optimistic reassignment of **observed** finish times. Changing real
requests could change the times themselves.

For a need k let T(k) be mean time to a caller's kth finish across the
four roles, then across repeats. Let C(j) be the corresponding mean
of the jth finish across all requests. Times start at wave release.
Mix both vectors in the policy's proportions. For sorted needs h use

~~~text
gap(h) = mean over i of [T(h_i) − C(h_1 + ... + h_i)]
score  = max gap(h) across the 35 sorted four-tuples
~~~

This averages assignment of users to roles before maximizing. It
measures avoidable mean wait on that clock. It cannot guarantee any
individual user a shorter wait, detect a common slowdown or prioritize
the quality of any answer. The users choose requirements without
observing the assignment. The score changes if they can choose later.

## Why the new order?

In the idealized R queue, each group of four writes finishes together
at unit times 1, 2, 3 and 4. Consider the three groups of needs
1123, 1344 and 2234. Their combined twelve digits contain each of 1–4
three times. Whatever the mix of orders, the sum T(1)+...+T(4) is
(4+8+12+16)/4 = 10. The three reference sums are 5, 7 and 7.
Their average gap is therefore (30−19)/12 = **11/12**. At least one
case must be this bad. This bound also applies to asymmetric randomized
rules by averaging over uniformly permuted requests independent of
their needs. For a fixed template with uniformly rotated roles each
gap is a multiple of 1/16, so its lower bound is **15/16**.

| Rule | Sixteen writes, A–D selected by rotation | T(1), T(2), T(3), T(4) | Worst gap |
| :-- | :-- | :-- | --: |
| Pair | AABB CCDD AABB CCDD | 1.5, 1.5, 3.5, 3.5 | 5/4 |
| Full | AAAA BBBB CCCC DDDD | 2.5, 2.5, 2.5, 2.5 | 3/2 |
| Split | AABC DDDD AABC BBCC | 1.25, 2.25, 3.25, 3.25 | 1 |
| Fixed | AABC BBBC AACC DDDD | 1.75, 2.25, 3, 3 | 15/16 |
| Half | Pair or Full with equal chances | 2, 2, 3, 3 | 1 |
| Mix | Split twice as likely as Full | 5/3, 7/3, 3, 3 | 11/12 |

[Tests](test_decision.py) enumerate all 35 cases, 465 possible sets of
four role histories up to relabeling and 61 distinct mean vectors.
Half is already optimal among mixtures of Single (ABCD four times),
Pair and Full from the previous experiment. For each, the average gap
on 1124 and 1344 is 1. A mixture cannot beat their common lower bound.
Mix and Fixed attain the broader bounds above. Equal service times
and strict submission order are modeling assumptions.

## Numerical forecast and decision rule

Using only the earlier [four-step forecast](ORDER.md), replace the four
unit times by 702.587, 1404.161, 2093.494 and 2766.720 ms. The predicted
scores are Half 694.970, Mix 633.794 and Fixed 646.048 ms. We expect
the Mix advantage over Half to be modest (+61.176 ms on R), and the
advantage over Fixed to be smaller (+12.254 ms). Test **Half minus Mix**
within each launch. Positive favors Mix.

* Primary decision requires a median above 30 ms on R, positive in at
  least 10 of 12 blocks. In addition, absolute median differences on
  D and S must each be below 30 ms and both median paired differences
  R−D and R−S must be positive. Take differences within block before
  reducing. The threshold is about half the predicted effect.
* Report all policies, including the direct comparison to Fixed. Give
  the third and tenth order statistics as descriptive checks, with
  restarts on one shared host. No decision threshold on Fixed.
* Two sensitivity checks for Half minus Mix. First, share a common C
  across policies within each launch by pooling the four physical arms.
  Second, keep caller labels across the four repetitions and maximize
  over all 256 **labeled** needs, without first taking a mean across
  caller positions. These comparisons change one assumption at a time.
* Report the four absolute T(k) values too. Mixture means are computed
  by weighting the matched component observations, with no simulated
  random draw. The maximum comes **after** mixing. The published mixtures
  are never fitted to the new data.

## Captures

Use the [prior setup](RUN.md) with the same model, engine, plan, cache,
API, collector, one writer, 16 preconnected sockets and 4 ms target
spacing. D is the default, R the four-slot plan and S the sixteen-slot
export. Use [the new schedule](decision.py) and [the common wave
routine](order_collect.py). All six server orders twice. Within
each fresh server, run the four physical templates in a warm-up square
row, then four scored rows. Rotate which caller leads for each scored
row and balance every template's queue position and immediate predecessor
within the square. Use disjoint seeds from the previous order study.
Within a repetition the 16 prompt and sample-seed pairs match across
templates and servers. The random cache salts differ. Each input is 128
tokens, each output 64. Content can differ with changing batches.

Keep all completed waves. Record any interruptions separately. Check
request counts, launch order, overlap, timestamps, hits and preemptions
and compare each template's output fingerprints to Pair. No prompt text,
raw server logs or generated IDs go in the archive.

With E set to the absolute path of this directory, run from the prepared
measurement directory, one server at a time

~~~sh
python "$E/decision_collect.py" 1 13
python "$E/decision_replay.py" --pack . --archive ./decision
~~~

The second command creates a new archive directory and then replays
it. Each block file is a JSON array of three launches in run order.
Use the [existing row format](ORDER.md#collection). For CPU replay
from the repository root after building Lamport

~~~sh
uv run --no-sync python -m pytest -q experiments/metal_choices/test_decision.py
uv run --no-sync python experiments/metal_choices/decision_replay.py
~~~
