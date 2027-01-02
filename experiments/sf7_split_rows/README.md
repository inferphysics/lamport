# Four logical planes on one dual-deck vertical-bitline wafer over Samsung SF7, no ECC or repair

[Machine](machine.yaml) · [Prices](../../silicon/sf7-split-rows.yaml) ·
[Search result](sizing.json) · [Tests](../../tests/python/test_sf7_split_rows.py) ·
[Registration](https://github.com/inferphysics/lamport/issues/39#issuecomment-8190057052)

**$36.85 per card at 9.627 ms/token**, 0 of 36 silicon figures assumed,
for the [Challenge 8](../../HACKATHON.md#8-design-the-cheapest-chip)
workload: Llama-3.1-70B, FP8 weights/KV/compute, 32 concurrent requests,
4,096-token context. The engine picks TP8, DP1, PP1 with no host spill;
the bottleneck is compute. This is a hypothetical accelerator, not a
shipping product, and the machine file itself is marked `assumed` — the
36 figures are the silicon file's.


## Update: eleven columns per arm (#455 geometry, no SECDED or repair)

#455 by @strongkeep-debug moved to $38.48 with eleven columns per arm
(sixteen 708 x 1248 um ports, site 2.880 x 5.040 mm = 14.5152 mm2,
139 levels per deck, accumulator compute 50.14062 mm2/PFLOP at
0.43 pJ/FLOP, SECDED + shift repair retained, test $0.24, cap 98 W).
This update adopts that geometry and all its process prices with
credit and drops the check and spare groups: taps 1064 -> 1032,
array body 106.4 -> 103.2 um, band 156 -> 152.8 um, port
708 x 1222.4 um, site 2.880 x 4.9376 mm = **14.220288 mm2**,
streams 1056 -> 1028. Fixed ledger rebuilt by #455's rates minus
SECDED blocks, page selectors and shift groups, test logic at this
entry's 0.041 mm2: fixed 5.15199633408 mm2, logic at 14 panels
13.684 mm2 (0.536 mm2 margin; 15 panels also fit). Concurrent
scan/array test kept: (1 + 14/16 + 0.108 - 0.60) x 14.220288 x
6/50 x 0.0382 x 321.943/218.056 = $0.1331, rounded up to **$0.14**;
serial $0.19 gives $37.28 and #455's $0.24 program $37.71, both
under #455. Static keeps #455's full 15 W; total 88.11 W under a
96 W cap (#455's 98 W scaled by area, rounded down; spatial model
not rerun, 25 C inlet fails as #455 does). Result: **$36.85/card**,
0/36 assumed, $1.63 under #455's $38.48. Given up: SECDED
correction/detection and column shift repair; no yield credit was
taken in #455 or here. Process dependence #455 flags (139 levels
vs 87/128 simulated, sequential decks, projected capacitor)
applies unchanged. Sensitivity: bond 95% $38.46, memory wafer at
$7,962 $37.68, defect 2x $37.28, logic wafer $9,576 $38.70, edge
3 mm $37.31, scribe 17.5 um $36.94. History below retained.

## Update: one wafer, two decks (#455 geometry, no SECDED or repair)

#455 by @strongkeep-debug moved to $43.60 by sharing one memory wafer
across two monolithic cell decks (four logical planes, 128 levels,
sixteen 768 x 1248 um ports in a 4 x 4 grid, site 3.120 x 5.040 mm =
15.7248 mm2, one SECDED check group and one shift-repair spare group
per mat, memory wafer $7,962 by disk-area equivalents, test $0.36).
This update adopts that geometry and its process prices with credit
and drops the check and spare groups — the no-ECC stance of this entry
since its seven-plane revision. Taps fall 1064 -> 1032 (eight guards
retained), the array body shrinks 106.4 -> 103.2 um, each band
156 -> 152.8 um (18 um via/contact reserve and both ends unchanged),
port 768 x 1222.4 um, site 3.120 x 4.9376 mm = **15.405312 mm2**;
physical streams per port fall 1056 -> 1028 (1024 data + 4 dummies).
Tile-body fit by #455's own allocation rates is stated in the price
file (4917.499 um2 in a 4953.6 um2 tile body); the fixed ledger is
rebuilt at this site by #455's per-block rates minus the dropped
SECDED blocks, page selectors and static column selectors, test logic
at this entry's all-active 0.041 mm2: fixed 5.32077459968 mm2, logic
at 14 panels 14.996 mm2, a 0.409 mm2 margin (15 panels do not fit, so
the grid winner stays 114.688 TFLOP/s and engine TPOT 9.627 ms). The
memory wafer follows #455's factor-3 dual-deck model (one base plus a
full equipment-intensity increment per deck) but counts whole
reference dies as #460 by @Neutize does (1252 complete sites):
1252 x 2 x 3 = **$7,512**; at #455's own $7,962 this design costs
$40.94, still under #455, so the ranking does not rest on the
conversion. One bond with two via modules: $1,570. The concurrent
scan/array test of this entry (following #460) is kept on this
geometry: (1 + 14/16 + 0.108 - 0.60) x 15.405312 x 6/50 x 0.0382 x
321.943/218.056 = $0.1442, rounded up to **$0.15**; serial fallback
$0.21 gives $40.55, and #455's $0.36 selected program gives $41.84,
both still under #455. Static power keeps #455's full 15 W with no
credit for the dropped groups; total 90.40 W under a 99 W cap (#455's
102 W ceiling scaled by area, rounded down; spatial model not rerun,
25 C inlet fails as #455 does). Result: **$40.03/card**, 0/36 assumed,
$3.57 under #455's $43.60. What is given up: #455's SECDED
correction/detection and column shift repair — a flipped bit in
service is neither corrected nor detected; no yield credit for either
was taken in #455 or here, and the defect charge stays in full. The
process dependence #455 flags (128 levels vs the 87 simulated,
sequential decks, projected capacitor, unquoted extra steps) applies
unchanged. Sensitivity: memory wafer at #455's $7,962 -> $40.94,
bond 95% $41.78, defect 2x $40.54, logic wafer $9,576 $42.05, edge
3 mm $40.53, serial test $40.55, #455 test program $41.84. The
two-wafer history below is retained for provenance.

## Update: narrowed port, concurrent test (#460 geometry and screen, no parity lanes)

#460 by @Neutize moved to $51.29 by narrowing each port from
684 to 678 um (tile 42.375 um, site 2.760 x 6.032 mm =
16.64832 mm2, parity lanes retained) and overlapping 60% of
the logic scan interval with the autonomous array test (test
$0.33 -> $0.16; serial fallback $51.89 on their geometry).
This update adopts both with credit and keeps this entry's
no-parity band (185.4 um, port height 1483.2 um). At 678 um
the combined site would be 2.760 x 5.9808 = 16.507008 mm2,
but the 14-panel logic ledger rebuilt by #460's own per-block
rates totals 16.539 mm2 there and does not fit, so the port
is rounded up to 680 um (tile 42.5 um): site 2.768 x 5.9808
= **16.5548544 mm2**, fixed 6.8739479424 mm2 (no parity
trees; row indexing and the full 0.06 mm2 test logic
retained), logic 16.550 mm2, a 0.005 mm2 margin stated
rather than rounded away (15 panels do not fit, so the grid
winner stays 114.688 TFLOP/s, engine TPOT 9.627 ms, and
#460's explicit 9.876 ms schedule carries over with no
parity traffic added). Tile body 42.5 x 103.2 = 4386 um2
against the 4372.951 um2 allocation of the prior revision;
both ends 2473.5 um2 against #460's 2366.33 um2 use; the
41.888 um column width is unchanged. Test: (1 + 14/16 +
0.108 - 0.60) x 16.5548544 x 6/50 x 0.0382 x 321.943 /
218.056 = $0.1550, rounded up to **$0.16**; the overlap
area proxy on this site is 62.7%, rounded down to 60% as
#460 rounds its 62.31%. Isolated scan chains, tester
bandwidth and probe power are unverified; with no overlap
(serial $0.23 test) this design costs $51.60 against #460's
$51.89 serial figure, so the geometry lead does not rest on
the overlap alone. Static power keeps #460's full 19.25 W;
total 94.65 W under a 97 W cap (area-scaled as #460 scaled
it, spatial model not rerun; 25 C inlet fails as #460/#455
do). Result: **$50.99/card**, 0/36 assumed, $0.30 under
#460's $51.29. What is given up is unchanged: #460's burst
detection — a flipped bit in service is neither corrected
nor detected; no yield credit for parity was taken in #460
or here. The process dependence #460 flags (140 levels vs
the 87 simulated, unquoted extra layers, whole-die wafer
conversion, independent wafer losses) applies unchanged.
Sensitivity: common memory wafer $5,308 -> $52.30, bond 95%
$55.61, defect 2x $51.70, logic wafer $9,576 $53.18, edge
3 mm $51.64, scribe 17.5 um $51.11, serial test $51.60.
Checked and not taken: the unrounded 678 um port (logic
does not fit), overlap above 60% (proxy supports 62.7% and
the cent rounding absorbs it), a 20 um rim, fewer guard
taps, supervisor node scaling, ten columns per arm. The
eleven-column history below is retained for provenance.

## Update: eleven columns, 140 levels (#460 geometry, no parity lanes)

#460 by @Neutize moved to $53.22 by putting eleven columns per arm
on two 140-level memory wafers (port 684 x 1496 um, site 2.784 x
6.032 mm = 16.793088 mm2, four striped parity lanes per 1024
payload bits, test $0.33 rotating-mask screen, cap 98 W) and
repricing the memory wafer to $5,008 by counting 1,252 whole
7.45 x 7.15 mm reference dies on a translated grid instead of
1,327 disk-area equivalents. This update adopts that geometry
and **all of those process prices** with credit, and drops the
parity lanes: the optional 65th group of 16 taps per mat goes,
so taps fall 1048 -> 1032 (eight guards retained), tile body
104.8 -> 103.2 um, band 187 -> 185.4 um (via/contact bays and
both 29.1 um ends unchanged), port 684 x 1483.2 um, site 2.784 x
5.9808 mm = **16.6505472 mm2**; physical streams per port fall
1028 -> 1024. Body fit by #460's own allocation rates: sense
amplifiers 4 x 1032 x 0.50 + I/O 1024 x 1.21 + nine registers
1069.911 = 4372.951 um2 in a 4411.8 um2 tile body. Fixed area is
#460's ledger minus its 0.017 mm2 parity trees: 6.9109412736
mm2 (row indexing and test logic retained); logic at 14 panels
totals 16.587 mm2, a 0.064 mm2 margin (15 panels do not fit, so
the grid winner stays 114.688 TFLOP/s, engine TPOT 9.627 ms, and
#460's explicit 9.876 ms schedule carries over with no parity
traffic added). Test keeps this entry's 16-port broadcast,
keeping #460's 10.8% path allowance: (1 + 14/16 + 0.108) x
16.6505472 x 6/50 x 0.0382 x 321.943/218.056 = $0.2235, rounded
up to $0.23, losing #460's rotating-mask idle-neighbor checks
and parity probes. Static power keeps #460's full 19.25 W
including its 0.5 W parity/indexing provision, so no power
credit is taken for dropping the lanes; total 94.65 W under a
97 W cap (#455's 104 W scaled by area as #460 scaled it, spatial
model not rerun on this rectangle; at a 25 C inlet it fails as
#460/#455 do). Result: **$51.91/card**, 0/36 assumed, $1.31
under #460. What is given up: #460's burst detection — a flipped
bit in service is neither corrected nor detected; no yield credit
was taken for parity in #460 or here, the factory screen rejects
faulty stacks and the defect charge stands in full. The process
dependence #460 flags (140 levels vs the 87 simulated, no quote
for the extra layers, whole-die wafer conversion, independent
wafer losses) applies unchanged. Sensitivity: #460 test $0.33
-> $52.77, #460 site area alone -> $52.35, common memory wafer
$5,308 -> $53.23 (against #460's $54.55 at that same price, so
the lead does not rest on the wafer conversion), bond 95%
$56.61, defect 2x $52.64, logic wafer $9,576 $54.11, edge 3 mm
$52.55, scribe 17.5 um $52.01. Checked and not taken: ten
columns per arm (152 levels with no price source for the extra
layers #460 already flags as unquoted), fewer guard taps, a
cheaper logic node. The two-wafer history below is retained for
provenance.

## Update: two wafers, open bitlines (#455 geometry, no ECC or repair)

#455 by @strongkeep-debug moved to $57.86 by putting two logical
planes on each of two memory wafers (open bitline arms, the idle
arm as sense reference; 128 levels, 122 used, site 3.000 x 5.904
mm = 17.712 mm2, SECDED and shift repair retained, explicit
schedule 9.876 ms), repricing the memory wafer to $5,308 (the 3D
DRAM equipment-intensity ratio 2.0 replacing 1.8) and test to
$0.37 selected-mask, cap 104 W. This update adopts that geometry
and **all of those process prices** with credit, and drops the
check group and the shift-repair spare group: of the 66 groups
of 16 taps per column, 64 carry payload, so taps per column fall
1064 -> 1032 (eight guard positions retained), the array body
shrinks 106.4 -> 103.2 um per band, band height 183 -> 179.8 um
(via/contact bay and both end regions unchanged), port 738 x
1438.4 um, site 3.000 x 5.8016 mm = **17.4048 mm2**; physical
streams per port fall 1056 -> 1028. Body fit at the smaller
size uses #455's own allocation rates (sense amplifiers
4 x 1032 x 0.50 + I/O 1028 x 1.21 + burst registers 1069.911 =
4377.791 um2 in a 4715.827 um2 tile body). Fixed area is #455's
ledger recomputed at this site minus SECDED blocks, page
selectors and shift repair groups: 7.103112 mm2; logic at 14
panels totals 16.779 mm2 (0.626 mm2 margin; 15 panels also fit,
so the grid winner stays 114.688 TFLOP/s, engine TPOT 9.627 ms,
and #455's explicit 9.876 ms schedule carries over with no
check traffic added). Test keeps this entry's 16-port
broadcast: (1 + 14/16 + 4 x 0.018) x 17.4048 x 6/50 x 0.0382
x 321.943/218.056 = $0.2293, rounded up to $0.23, losing #455's
paired-mask idle-neighbor checks and second wire setting.
Static 17.44 W (check/shift terms removed), total 92.84 W under
a 102 W cap (#455's 104 W scaled by area, spatial model not
rerun on this rectangle; without the supply-via heat path or at
25 C inlet it fails as #455 does). Result: **$55.66/card**,
0/36 assumed, $2.20 under #455. What is given up, as before:
in-service correction and column shift repair; no yield credit
was taken for either in #455 or here, defect charge stands in
full, and the process dependence #455 flags (128 levels vs the
87 simulated, memory-wafer price extrapolation, independent
wafer losses) applies unchanged. Sensitivity: #455 test $0.37
-> $56.87, #455 site area alone -> $56.64, bond 95% $60.71
(#455 $63.12 under the same control), defect 2x $56.48, logic
wafer $9,576 $57.96, edge 3 mm $56.35, scribe 17.5 um $55.78
— the lead does not rest on the test figure alone. The
staggered-capacitor history below is retained for provenance.

## Update: staggered capacitors, cheaper DRAM wafer (#455 geometry, no ECC or repair)

#455 by @strongkeep-debug moved to $70.97 with staggered storage
capacitors on a 21 x 24 nm transistor grid (nearest capacitor
spacing stays 24 nm; site 3.072 x 4.848 mm = 14.893056 mm2,
SECDED and repair retained, explicit schedule 9.876 ms), a
sparser 50-bit accumulator (compute area 60.11334 mm2/PFLOP/s,
0.45 pJ/FLOP) and a repriced memory wafer: $4,777.20 from
$2.00 per 16 Gb DDR5 die equivalent (KGI/TrendForce Fig. 13)
over the full disk, scaled by the 1.8 equipment-intensity
ratio, replacing the $7,190.40 proxy; test $0.35 selected-mask,
cap 97 W. This update adopts that geometry and **all of those
process prices** with credit, and drops the check and repair
bitlines (physical bitlines per port 33,792 -> 32,896; spare/
dummy wordlines retained, no height credit). Port array width
738 um = 33,792 x 21 nm + 28.368 um fixed remainder, so the
narrower array is 719.184 um; port width is rounded up to
722 um, retaining 2.816 um per port of the freed width as
routing/growth margin so the logic fits; site 3.008 x 4.848 mm
= **14.582784 mm2**. Fixed area is #455's ledger recomputed at
this site minus SECDED blocks/selectors: 4.882403 mm2; logic at
14 panels totals 14.558 mm2 (0.025 mm2 margin; 15 panels do not
fit, so the grid winner stays 114.688 TFLOP/s, engine TPOT
9.627 ms, and #455's explicit 9.876 ms schedule carries over
with no check traffic added). Test keeps this entry's 16-port
broadcast: (1 + 14/16 + 4 x 0.018) x 14.582784 x 6/50 x 0.0382
x 321.943/218.056 = $0.1922, rounded up to $0.20, losing #455's
paired-mask idle-neighbor checks. Static 11.30 W (check terms
removed), total 86.70 W under a 94 W cap (#455's 97 W scaled
by area, spatial model not rerun on this rectangle; at 25 C
inlet it fails as #455 does). Result: **$68.18/card**, 0/36
assumed, $2.79 under #455. What is given up, as before:
in-service correction and column repair; no yield credit was
taken for either in #455 or here, defect charge stands in
full, and the process dependence #455 flags (capacitor pitch
and charge margin, wafer-price extrapolation, independent
wafer losses) applies unchanged. Sensitivity: #455 test $0.35
-> $69.49, #455 site area alone -> $69.66, bond 95% $81.45
(#455 $84.79 under the same control), defect 2x $69.04, logic
wafer $9,576 $70.11, edge 3 mm $69.06, scribe 17.5 um $68.35,
old DRAM wafer $7,190.40 -> $86.85 (#455 $90.05 at that rate)
— the lead does not rest on the test figure alone. The square
24 nm history below is retained for provenance.

## Update: square 24 nm planes (#455 geometry, no ECC or repair)

#455 by @strongkeep-debug moved to $101.53 with four planes of
square 24 nm cells (circuits under the cells, 1,456 rows per bank,
site 3.456 x 4.848 mm = 16.754688 mm2, SECDED and repair retained,
explicit schedule 9.907 ms), repricing the process honestly:
logic wafer $8,576 (SF7 midpoint plus RDL), DRAM wafer $7,190.40
(4F2 equipment-intensity proxy), bond $1,285 (plus through vias),
test $0.36, links 0.84 mm2, cap 109 W. This update adopts that
geometry and **all of those process prices** with credit, and
drops the check and repair bitlines (physical bitlines per port
33,792 -> 32,896; spare/dummy wordlines retained, no height
credit). Port array width 834 um = 33,792 x 24 nm + 22.992 um
fixed remainder, so the narrower array is 812.496 um; site
3.369984 x 4.848 mm = **16.337682 mm2**. Fixed area is #455's
ledger recomputed at this site minus SECDED blocks/selectors:
5.058588 mm2; logic at 14 panels totals 15.878 mm2 (0.460 mm2
margin; 15 panels no longer fit, so the grid winner stays
114.688 TFLOP/s, engine TPOT 9.627 ms, and #455's explicit
9.907 ms schedule carries over with no check traffic added).
Test keeps this entry's 16-port broadcast: (1 + 14/16 + 4 x 0.018)
x 16.337682 x 6/50 x 0.0382 x 321.943/218.056 = $0.2153, rounded
up to $0.22, losing #455's paired-mask idle-neighbor checks.
Static 11.30 W (check terms removed), total 97.02 W under
#455's 109 W cap transferred unchanged (spatial model not rerun
on this rectangle). Result: **$97.74/card**, 0/36 assumed, $3.79 under
#455. What is given up, as before: in-service correction and
column repair; no yield credit was taken for either in #455 or
here, defect charge stands in full, and the process dependence
#455 flags (25 nm pitch, charge margin, independent wafer losses)
applies unchanged. Sensitivity: #455 test $0.36 -> $98.97,
#455 site area alone -> $100.31, bond 95% $116.95, defect 2x
$99.14, wafer $9,576 $99.92, edge 3 mm $99.03, scribe 17.5 um
$97.97 — the lead does not rest on the test figure alone. The
27 nm history below is retained for provenance.

## Update: four planes at 27 nm (#505 geometry, no ECC or repair)

#505 by @yonabeya moved to $112.62 with four planes at the next
roadmap point (27 nm staggered pitch, F = 9 nm interpolation:
DRAM wafer $7,110, defect 0.0833/cm2, wafer yield 0.97118),
SECDED and one repair group retained, site 3.944 x 4.968 mm =
19.593792 mm2, 15 panels, explicit schedule 9.852 ms. This update
adopts that geometry and process interpolation with credit and
drops the 12 check wires per 1,024 and the 16-column repair group
(four dummy columns and four spare plus four dummy wordlines
retained). By #505's own layout arithmetic bitlines fall
33,792 -> 32,896, array width 960 -> 935 um, height 1,230 ->
1,228 um, site 3.844 x 4.960 mm = **19.06624 mm2**. Fixed area is
#505's ledger recomputed at this site minus its SECDED blocks:
5.304733 mm2; logic at 15 panels totals 17.969 mm2, a 1.097 mm2
margin, so the 15th panel the explicit schedule needs costs
nothing extra (engine TPOT 9.212 ms at 122.88 TFLOP/s; the grid
winner at 14 panels is 9.627 ms at the same $109.34). Test:
(1 + 14/16 + 4 x 0.018) x 19.06624 x 6/50 x 0.0382 x 321.943/218.056
= $0.2512, rounded up to $0.26. Static 11.07 W (check-traffic and
selector terms removed), total 98.46 W at 15 panels; cap scaled
by area from #505's 111.03 W to 108.04 W. Result: **$109.34/card**,
0/36 assumed, $3.28 under #505. What is given up, as before:
in-service correction and column repair; no yield credit was
taken for either in #505 or here, defect charge stands in full.
Sensitivity: bond 95% $130.79, defect 2x $111.16, wafer $9,000
$111.89, edge 3 mm $110.77, eight-port test $110.39. The
five-plane history below is retained for provenance.

## Update: shared pins, no check wires, no repair

#505 by @yonabeya moved to $117.31 by adopting this entry's 16-port
test ($0.26), broadcasting address/strobes with a per-plane select
(one contact column saved) and halving spare wordlines to four per
strip, SECDED retained, site 4.348 x 4.440 mm = 19.30512 mm2. This
update adopts that geometry with credit and drops, in one step, the
12 check wires per 1,024, the one 16-column repair group per mat and
the four spare wordlines per strip (four dummy columns and four
dummy wordlines retained). By #505's own layout arithmetic the site
becomes 4.240 x 4.416 mm = **18.72384 mm2** (32,896 bitlines, width
1,048 um, height 1,092 um). Fixed area is #505's ledger recomputed
at this site minus its SECDED blocks: 5.236519 mm2; logic totals
17.316 mm2, a 1.408 mm2 margin. Test reprices at the smaller area:
(1 + 14/16 + 5 x 0.018) x 18.72384 x 6/50 x 0.0382 x 321.943/218.056
= $0.2490, rounded up to $0.25. Result: **$113.60/card**, TPOT
9.627 ms, 0/36 assumed, $3.71 under #505.

What is given up, stated plainly: in-service error correction and
row/column repair. No yield credit was taken for repair or
correction in #455, #505 or this entry, and none is taken here; the
factory screen rejects faulty stacks and the defect-density charge
stands in full, so the saving is footprint only. A flipped bit in
service is neither corrected nor detected, and a faulty row or
column that repair would have rescued now rejects the stack at
screen. Static power drops the check-traffic and selector terms to
11.30 W; total 94.26 W. #505's concentrated-panel thermal screen
rerun on this rectangle gives a 61.07 C rise at that power (vacant
sites 5 and 10), so the 85 C limit needs inlet at or below 23.9 C;
at a 25 C inlet this design fails that screen by about 1.1 C, as
earlier revisions failed a standard inlet by more. Sensitivity:
bond 95% $142.19, defect 2x $115.46, wafer $9,000 $116.10, edge
3 mm $115.09, eight-port test $114.74. The five-plane history below
is retained for provenance.

## Update: five planes (#505 geometry, no ECC, 16-port test)

#505 by @yonabeya moved the minimum to five planes at $119.24
(4.356 x 4.464 mm site, 19.445184 mm2, staggered 30 nm pitch, one
repair group per mat, shared end mats, SECDED retained, eight-port
screen $0.38). This update adopts that five-plane geometry with
credit, drops the check columns with **no footprint credit taken**
(the site stays 19.445184 mm2, fixed area and static power keep
#505's figures), and keeps this entry's 16-port test broadcast:
(1 + 14/16 + 5 x 0.018) x 19.445184 x 6/50 x 0.0382 x 321.943/218.056
= $0.2586, rounded up to $0.26. That is the whole saving:
$119.24 -> **$118.19/card**, TPOT 9.627 ms, 0/36 assumed, power
95.96 W under #505's 96.26 W cap. At #505's eight-port test the
identical machine is $119.24, so the lead rests on the test width
alone and is stated as such; what is given up is the idle-neighbor
checks and in-service correction. Sensitivity: bond 95% $147.93,
defect 2x $120.20, wafer $9,000 $120.79, edge 3 mm $119.77.
The six-plane history below is retained for provenance.

## Credit and what changed

This entry iterates in the open, as the competing entries have:

- The six-plane wide-mat design — 976 rows per bank, 1,024-bitline mats,
  paired ends, streamed normalization, unequal vector groups, the
  22 µm contact strip and the thermal path — is
  [#455](https://github.com/inferphysics/lamport/pull/455) by
  @strongkeep-debug at $128.84, building on
  [#460](https://github.com/inferphysics/lamport/pull/460) by @Neutize.
  Its explicit finite-queue schedule (9.914 ms at 14 panels) is adopted
  unchanged in structure: peak, topology, capacity and row count are
  identical, so the schedule carries over; only the check columns, the
  test width and the resulting rectangle change. No check-bit traffic
  is carried, so no schedule term grows.
- The shared-boundary geometry — internal end mats shared across four
  ports, separate scale/append stripes, 2 µm sensing bands, 484 logical
  rows (968 half-rows) and the 3.75 MiB scratch — is
  [#505](https://github.com/inferphysics/lamport/pull/505) by @yonabeya
  at $124.24, building on #455/#460 and this entry. This update adopts
  that geometry with credit, drops its SECDED check columns (33,920 vs
  34,304 physical bitlines; array width scales 1,085 → 1,072.85 µm,
  plane 4.411 × 3.936 mm = 17.363 mm², no SECDED blocks in fixed area,
  static power without protection terms) and keeps this entry's
  16-port test broadcast, repriced at the smaller area:
  (1 + 14/16 + 6 × 0.018) × 17.363341 × 6/50 × 0.0382 × 321.943/218.056
  = $0.2330, rounded up to $0.24. Power 93.80 W vs a 95.97 W cap
  (spatial ceiling scaled by area, 17 °C inlet; ~84.7 W at 25 °C, still
  failing a standard inlet as #505/#455 do). Sensitivity: bond 95%
  $159.67, test at 8 ports $122.68, defect 2x $123.66, wafer $9,000
  $124.13, edge 3 mm $123.42, scribe 17.5 µm $122.11 — the lead does
  not rest on the test figure alone.
- The Samsung SF7 logic wafer ($8,000, range [7,000, 9,000], Silicon
  Analysts midpoint), the 12.5 µm scribe midpoint and the all-active
  test stance came from this entry (#474); #455 adopted the first two
  with credit. This update keeps the third and the no-ECC stance of
  this entry's seven-plane revision.

| Figure | #455 | Here |
| --- | ---: | ---: |
| Planes / rows per bank | 6 / 976 | **6 / 976** |
| Physical bitlines per port | 34,304 (with SECDED) | **33,920 (no ECC)** |
| Plane footprint | 4.460 × 3.936 mm (#505) | **4.411 × 3.936 mm** |
| Test program | $0.36 (8 ports/command, #505) | **$0.24 (16 ports/command)** |
| Power per stack | 95.70 W (#505) | **93.80 W** |
| Card cost | $124.24 (#505) | **$121.80** |

### Wide mats without check columns

#455 counts 32 mat columns per port: 24 carry 1,076 physical bitlines
(1,024 data + 16 SECDED check + 32 repair + 4 dummy) and 8 carry
1,060, for 34,304 physical bitlines and a 1,085 × 1,004 µm array.
Dropping the check columns — no in-service error correction, as in
this entry's seven-plane revision and #455's prior revision — leaves
32 × 1,060 = 33,920 bitlines. The cell rectangle narrows from
1,038.23 µm by 33,920/34,304 to 1,026.608 µm; keeping the same
46.77 µm of driver bands (33 bands at the width #455 leaves) gives a
1,073.378 × 1,004 µm array, a 22 µm pad field as in #455, and a
4.429512 × 4.064 mm plane (18.002 mm²). At 0.0008 µm² per cell and
71/83 local array efficiency the array needs 1,030,977 µm² of the
1,077,672 µm² available per port. The factory screen and
reject-on-failure policy are unchanged, and no yield credit is taken
for repair or correction. What is given up is exactly the SECDED
protection #455 proves: a flipped bit in service is not corrected
or detected by this design.

The whole-die DDR5 cross-check in #455, scaled by the same
cell-count ratio, needs 1,110,498 µm² per port — 3.04% over the
available area, the same shortfall #455 discloses for its own
geometry. Growing the plane to that figure gives $130.51/card here
against $132.93 for #455 under the same comparison; the older
LPDDR5X comparison scaled the same way gives $134.12 against
$136.63. At #455's own checked geometry the identical machine is
$127.87, so the ranking does not rest on the narrower rectangle
alone. Fixed area follows the rectangle and the unequal vector
groups (1.25 + 0.67 mm²) #455 sizes for streamed normalization,
without its SECDED blocks, page selectors or optional paired-test
controller; total logic is 17.450 mm² on the 18.002 mm² site, a
0.552 mm² margin, stated rather than rounded away. There is no
full-chip place and route, as in #455. Fifteen panels would need
18.024 mm² and no longer fit inside the footprint, so the grid
step up costs more here where it is free in #455.

### Test: broadcast to all sixteen ports

The $0.36 program budgets the array checks at eight ports per
command in rotating masks, which can exercise an idle neighbor, and
carries the optional bank-selective controller. The sixteen ports
are identical and independent, each with its own comparator in the
BIST budget, so one broadcast command can run all sixteen — the
stance this entry priced at five and seven planes, and the
all-active row in #455's own table ($127.96 at its geometry).
Planes stay serial because they share wires vertically. Same
Taouil et al. tester-second formula:
(1 + 14/16 + 6 × 0.018) × 18.001537 × 6/50 × 0.0382 × 321.943/218.056
= $0.2416, rounded up to $0.25. At eight ports per command the
identical machine is $127.40 (sensitivity table), so the ranking
does not rest on this figure either. What is lost is exactly what
#455 says: the idle-neighbor checks. No shipped defect rate is
inferred.

### SRAM path

The 8,192 GB/s path follows the #455 accounting (2,048 fill +
2,048 FIFO reads + 4,096 local); the narrower right-sizing this
entry tried at seven planes is not taken, since #455 shows a
14-panel drain plus fill would exceed a 4,096 GB/s total. Scratch
capacity stays at this entry's larger 4,456,448 bytes rather than
the 3.75 MiB #455 now budgets, so the adopted schedule keeps its
headroom.

## Thermal constraint

Power is 94.24 W per stack against the modeled 99.49 W cap at a
17 °C inlet (85 °C limit; #455's spatial ceiling of 100.54 W on
its 18.190 mm² site scaled by area to this 18.002 mm² site — the
spatial model was not rerun on this rectangle). The same scaling
at a 25 °C inlet gives about 87.8 W, so this design still fails a
standard inlet, as #455 does. Extra cooling cost is outside the
score, as in #455. Peak stays at 14 panels (114.688 TFLOP/s): 13
panels miss the engine target at 10.208 ms and the explicit
schedule with it, so no half-panel step is taken here.

## Cost breakdown

Per stack (eight per card), from the scorer's cost model:

| Component | USD/stack |
| --- | ---: |
| Logic die, 18.00 mm² at 98.4% yield | 2.217 |
| Bonded memory (6 DRAM planes + bonds + test) | 13.144 |
| Package | 0.455 |
| **Total per stack / per card** | **15.815 / 126.52** |

## Sensitivity

Each row re-prices the identical machine with one silicon figure changed:

| Case | USD/card |
| --- | ---: |
| As submitted (wide mats, no ECC, 16-port test) | **126.52** |
| Test at #455's eight ports per command ($0.35) | 127.40 |
| #455's checked geometry, this test and logic | 127.87 |
| Scribe at 17.5 µm (range [15, 20] midpoint) | 126.82 |
| Edge loss 3 mm (DISCO control) | 128.20 |
| Bond yield 95% (AccelStack control) | 165.85 |
| Logic defect density doubled (0.18/cm²) | 128.52 |
| SF7 wafer at range high end ($9,000) | 128.94 |
| Plane grown to the DDR5 cross-check area | 130.51 |
| Plane grown to the LPDDR5X comparison area | 134.12 |

Checked and not taken: a cheaper logic node, DRAM/bond prices and
yields (already at or beyond the optimistic end of their sources,
as in the previous revisions); plane-parallel test (the planes
share wires vertically, so it is not available on a shared path);
the 4,096 GB/s SRAM path (see above). The 99.5% bond yield remains
an optimistic proxy, as #455 states; at 95% per join the six-plane
designs lose most of their advantage over the five-plane one, this
included. The memory process is a projection — a 1d cell at a
10 nm price proxy with no custom wafer quote — exactly as #455
flags for its own entry.

## Grid

`level.card.devices` in {1, 2, 4, 8} × `peak.fp8` in {81.92,
90.112, 98.304, 106.496, 114.688, 122.88, 131.072, 139.264}
TFLOP/s (panel steps, as #455) — 32 points. The winner is
8 devices at 114.688 TFLOP/s per device. Binding steps: 4
devices misses the target (host-link bound), and the next
compute step down (106.496 TFLOP/s) misses at 10.208 ms; one step
up outgrows the memory footprint and costs more.

Scorer output:

~~~text
cost 52 USD at TPOT 9.63 ms; 0 of 36 silicon figures assumed; 5 published as a range, taken at the midpoint
~~~

## Reproduce

Base `e6535a1`, Lamport 0.5.0 release wheel, Python 3.12, CPU only.

~~~sh
lamport size --model models/llama-3.1-70b \
  --machine experiments/sf7_split_rows/machine.yaml \
  --prices silicon/sf7-split-rows.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute fp8 --mode engine --jobs 1 \
  --vary level.card.devices=1,2,4,8 \
  --vary peak.fp8=81.92e12,90.112e12,98.304e12,106.496e12,114.688e12,122.88e12,131.072e12,139.264e12 \
  -o experiments/sf7_split_rows/sizing.json
python experiments/hackathon/score.py chip \
  experiments/sf7_split_rows/sizing.json silicon/sf7-split-rows.yaml
pytest -q tests/python/test_sf7_split_rows.py
~~~

## Disclosure

Prepared by an AI agent acting on @sdwous's authorization. Per
HACKATHON.md, credit and responsibility go to @sdwous as the
submitting GitHub user. Design credit: @strongkeep-debug (#455), @yonabeya (#505) and
@Neutize (#460).
