# How much do we lose when people never say how many answers they need?

[Plan and prediction](https://github.com/yonabeya/lamport/blob/64f72abe1930aff6ec804eb7f2e74f5d929a57fb/experiments/metal_choices/DECISION.md) · [Measurements](decision/) · [CPU replay](decision_replay.py) · [Known needs](ORDER-RESULTS.md)

**The four-slot prediction held.** With four callers each asking for four
answers, the order that best guarded against unknown needs cut the worst
gap by **60.077 ms** on R. We predicted **61.176 ms**. A caller waiting
for a first answer gained about **234 ms** on average over caller roles.
One waiting for a second **lost 227 ms**. If you can ask people how many
they need, ask them.

![The gain on R is positive in all twelve blocks. First answers arrive earlier and second answers later.](decision.svg)

## What the 60 ms buys

Suppose one caller needs two answers to choose and the others need
one, one and three. With foresight, the four decisions could come
at the first, second, fourth and seventh completions. Compute the extra
**mean** time the callers spend waiting relative to this rearrangement
of the same sixteen finish times. Now take the worst of all 35 possible
sets of needs, after averaging over the caller roles. This is the gap.
It measures the cost of the order. A common slowdown cancels out.

- **Half** chooses between sending two per person and four per person
  with equal chances. On an ideal four-slot queue it minimizes this gap
  among mixtures of one, two and four at a time.
- **Mix** uses `AABC DDDD AABC BBCC` with probability 2/3 and
  `AAAA BBBB CCCC DDDD` otherwise. Randomly assign the four people
  to A–D independently of need. Draw once per wave. These uneven batches
  reduce the worst gap from 1 step to 11/12, the [ideal minimum](DECISION.md#why-the-new-order).
- **Fixed** uses one template, `AABC BBBC AACC DDDD`, still rotating
  callers. It attains 15/16 of a step. On the device, Mix beat Fixed by
  **11.716 ms** against a forecast of 12.254 ms. Fixed won blocks 4 and 6.

We sent each physical order four times per launch after warm-up.
Mixture values are expectations over these measurements, with the
probabilities fixed before collection. We did not choose the order
after observing the needs or fit mixture weights to the new runs.

## Did the decision rule pass?

Yes. Twelve fresh blocks on the same host. Each block restarted R
(four slots), D (default) and S (sixteen-slot export) in a balanced
order. Positive values favor Mix. All times below are milliseconds.

| Half gap minus Mix gap | Median | Third, tenth sorted values | Positive | Required |
| :-- | --: | --: | --: | :-- |
| R | 60.077 | 49.847, 65.776 | 12/12 | Median above 30 and at least ten wins |
| D | 0.165 | −0.654, 0.577 | 7/12 | Absolute median below 30 |
| S | 0.837 | −0.478, 2.127 | 8/12 | Absolute median below 30 |
| R minus D | 60.684 | | 12/12 | Positive median |
| R minus S | 57.642 | | 12/12 | Positive median |

Even the smallest R difference was 32.296 ms. Pair within the launch
and block **before** taking medians. The ranks describe the spread on
one shared machine. They are not uncertainty estimates across devices.

Two planned sensitivity checks give the same direction on R.

| How to score Half minus Mix | R | D | S |
| :-- | --: | --: | --: |
| Pool all four templates' finish times for the reference | 63.247 (12/12) | −16.787 (4/12) | −8.685 (4/12) |
| Keep caller identities and maximize across 256 labeled cases | 55.856 (12/12) | 0.148 (6/12) | 0.975 (8/12) |

On D and S, changing to a common clock favors Half. There is no
corresponding reason here to adopt Mix on these less constrained servers.

## What actually arrived

For R the paired median **wait** differences, Half minus Mix, were
+233.963, −227.495, +6.724 and +6.079 ms for the first through fourth
answers. The first two signs held in every block. With equal weight on
the four needs the difference was just +3.330 ms, and for the whole
wave it was +3.120 ms. Each favored Mix in six blocks. These last
summaries are secondary. The experiment supplies no general speedup.

Each k column gives the median across launches of mean time from
wave release to a caller's kth answer. Δ compares **worst gaps** for
the named rule minus Mix within launch. Brackets give ranks 3 and 10.
Wins count launches where Mix had a smaller gap.

| Server | Rule | Gap | k1 | k2 | k3 | k4 | Δ [3, 10] | Wins / 12 |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |
| R | Pair | 865.041 | 1057.154 | 1071.116 | 2444.513 | 2451.572 | 234.623 [218.703, 243.569] | 12 |
| R | Full | 1023.836 | 1714.637 | 1727.276 | 1727.385 | 1737.730 | 381.887 [372.129, 401.462] | 12 |
| R | Split | 689.136 | 879.505 | 1580.683 | 2260.979 | 2267.841 | 58.177 [54.436, 69.544] | 12 |
| R | Fixed | 643.490 | 1223.029 | 1570.670 | 2091.504 | 2097.337 | 11.716 [4.636, 20.993] | 10 |
| R | Half | 694.807 | 1392.084 | 1403.187 | 2089.637 | 2097.943 | 60.077 [49.847, 65.776] | 12 |
| R | Mix | 633.444 | 1165.935 | 1639.551 | 2094.041 | 2100.905 | — | — |
| D | Pair | 9.353 | 1819.376 | 1829.218 | 1835.505 | 1835.557 | 0.432 [-0.635, 1.871] | 8 |
| D | Full | 9.489 | 1817.101 | 1823.443 | 1823.795 | 1825.822 | 0.505 [-1.185, 2.078] | 7 |
| D | Split | 9.758 | 1834.201 | 1853.511 | 1858.840 | 1859.157 | -0.038 [-0.403, 0.752] | 6 |
| D | Fixed | 9.200 | 1836.642 | 1846.302 | 1852.268 | 1852.325 | -0.880 [-2.388, 3.160] | 5 |
| D | Half | 9.196 | 1818.750 | 1828.436 | 1832.914 | 1833.368 | 0.165 [-0.654, 0.577] | 7 |
| D | Mix | 9.707 | 1829.565 | 1840.199 | 1843.723 | 1844.836 | — | — |
| S | Pair | 9.839 | 1809.817 | 1820.782 | 1829.654 | 1829.710 | 1.114 [-0.308, 2.912] | 9 |
| S | Full | 10.956 | 1807.328 | 1813.778 | 1813.856 | 1816.138 | 1.996 [0.509, 3.614] | 11 |
| S | Split | 8.606 | 1841.450 | 1853.232 | 1856.314 | 1856.691 | -0.570 [-1.793, -0.003] | 2 |
| S | Fixed | 9.279 | 1827.493 | 1836.035 | 1841.024 | 1841.241 | 0.047 [-1.036, 1.017] | 7 |
| S | Half | 9.706 | 1817.580 | 1826.268 | 1830.547 | 1832.072 | 0.837 [-0.478, 2.127] | 8 |
| S | Mix | 8.754 | 1831.586 | 1842.205 | 1844.491 | 1845.430 | — | — |

## How much room could another order have?

This is a secondary calculation. It was developed during collection,
after fixing the [decision rule](DECISION.md). It does not enter that rule.

Take the sixteen sorted finish times C of Mix, averaged by rank over
repetitions and over its two orders in their 2:1 proportions. Reassign
those times to four callers with four answers each. Every assignment
still has `T(1) + ... + T(4) = sum(C)/4`. For each of the 70 unordered
triples of need profiles containing exactly three copies of every rank,
let B be the sum of twelve reference waits from C. Then

~~~text
mean gap on these three profiles = (3 × sum(C)/4 − B) / 12
worst gap ≥ maximum of these 70 averages
~~~

This extends the [unit-step witness](DECISION.md#why-the-new-order)
to uneven clocks. A bound still holds after independent randomization
because expectation preserves the sum. On the ideal clock one witness
attains 11/12. On real clocks this is a lower bound and could be loose.
It applies to hypothetical **relabeling on that clock**. Changing the
queue could change both the finish times and the outputs.

On R the median lower bound was **632.365 ms**. In each launch subtract
the bound from the Mix gap. The median room for improvement on these
fixed clocks was **at most 1.440 ms** [1.021, 2.321].
[Code and derivation inputs](decision_limits.py) · [Checks](test_decision_limits.py)

## Audit

No interrupted launches. All 11,520 calls in 720 waves completed,
including 2,304 warm-up calls. Each request had 128 input tokens and
64 output tokens. In all 576 scored waves the last send preceded the
first completion. Maximum deviation from target send timing was under
2 ms. No observed prefix hits or preemptions in these waves.

On R, 3,072 of 3,072 completions stayed in the same group of four as
their send rank. On D and S the counts were 2,972 and 2,974. Across
the three other orders, 1,481 of 2,304 output fingerprints matched
Pair on R, 1,344 on D and 1,278 on S. The same seed can give different
content. Time to a useful answer could depend on that content.

Server warnings covered the open-file limit and sampling parameters
(36 each) and force-killing remaining processes at teardown (72).
System swap-out counters increased during 5 R, 5 D and 4 S launches.
Background activity included light CPU work. Keep every block. As a
secondary check R gained 59.523 ms in the seven launches with no
counter increase and 62.173 in the other five. Only two entire blocks
had zero increases (+56.472 ms median).

## Reproduce

The [plan](DECISION.md), then the [captures](https://github.com/yonabeya/lamport/tree/3f0bec42537a877e1a592871a732757504122a0c/experiments/metal_choices/decision)
were committed before this report. From the [prepared checkout](RUN.md)
run these CPU checks. The first prints the block differences and decision.

~~~sh
e=experiments/metal_choices
uv run --no-sync python "$e/decision_replay.py"
uv run --no-sync python "$e/decision_limits.py"
uv run --no-sync python "$e/decision_plot.py" --check
uv run --no-sync python -m pytest -q "$e"
~~~
