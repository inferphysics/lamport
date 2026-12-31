# A follow-up about who waits

This is **exploratory**, added during collection. The [original
analysis](PROTOCOL.md), inputs, collection code, order, sample sizes,
and official score will not change. No new runs.

I inspected early aggregates from blocks 0–2 and the individual clocks
for repetition 1 of block 2. Block 4 was already starting as I wrote this.
The G4 four-slot arm showed substantial queueing, yet the time to a full set
of choices **averaged over prompts** looked close to the default. One trace
suggested why. Several choices for the same prompt finished together but
different prompts finished far apart. In the ungrouped case, the choices
of an individual prompt appeared interleaved with other prompts.

Keep reporting all blocks. Also check the following predictions separately
on blocks **5–12**, whose timing results I have not seen. For each wave take
the maximum finish time per prompt, then the minimum and maximum across
those four maxima. These represent the first complete set and the last
complete set. The latter is also the time until all 16 choices are ready.
Use the same release clock, four measured waves per launch, arithmetic
means within a launch and paired differences by block as in the protocol.

1. Relative to D, R gives the first complete G4 set sooner and the last
   complete set later, even if the average moves little.
2. Moving to S from R brings the last G4 set forward.
3. At R, U4 spreads the alternative finishes of a given prompt out
   more than G4. Use the existing last minus first endpoint within a
   prompt. This does not imply a longer time to finish the whole wave.

Report medians of paired differences and the number of blocks in the
predicted direction. Include the analogous G1 wave finish cost as a
four-sequence check, both sham blocks, and the U4 wave finish difference
vs G4 at R without a directional prediction. There are only eight later
blocks and they use the same host and client. Treat these as diagnostics,
not a second independent study or evidence of the exact scheduler order.
