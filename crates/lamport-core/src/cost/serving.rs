//! Ranking splits by closed-loop serving speed: decode steps plus prompt reading
//! (`docs/design/cost-model.md` §12).
//!
//! [`CostModel::search`] ranks splits by one decode step. A server that also reads its own
//! prompts stops decoding while it reads, and how much that costs depends on the split.

use super::placement::{Mode, Placed};
use super::search::{SearchResult, SplitSpace, group_state};
use super::{CostError, CostModel, Plan, State};
use crate::analysis::TTFT_CHUNK_TOKENS;

/// The mean request of a closed loop: every finished request is replaced by a new prompt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PromptReads {
    /// Mean prompt length, tokens.
    pub prompt_tokens: u64,
    /// Mean output length, tokens.
    pub output_tokens: f64,
    /// Mean images per request, encoded with the first chunk.
    pub images: f64,
}

/// A placed plan with its serving speed.
#[derive(Clone, Debug)]
pub struct Served {
    /// The plan on its TPOT-optimal placement.
    pub placed: Placed,
    /// Time one prompt read adds to a server's steps, seconds.
    pub read_s: f64,
    /// Time per output token with prompt reading counted, seconds.
    pub tpot_s: f64,
}

/// Result of [`CostModel::search_serving`].
#[derive(Clone, Debug)]
pub struct ServingResult {
    /// The plan with the lowest serving time per token, if any fits.
    pub best: Option<Served>,
    /// Other plans within the tie band of it, best first.
    pub ties: Vec<Served>,
    /// The plan a decode step alone would rank first.
    pub decode_choice: Option<Plan>,
    /// Candidate splits.
    pub candidates: usize,
    /// Splits placed in the final search.
    pub placed: usize,
    /// Splits pruned in the final search.
    pub pruned: usize,
}

impl From<SearchResult> for ServingResult {
    /// A decode-only search: no reading, so the serving time is the TPOT.
    fn from(r: SearchResult) -> Self {
        let plain = |placed: Placed| Served {
            read_s: 0.0,
            tpot_s: placed.step.tpot,
            placed,
        };
        Self {
            decode_choice: r.best.as_ref().map(|b| b.plan.clone()),
            best: r.best.map(plain),
            ties: r.ties.into_iter().map(plain).collect(),
            candidates: r.candidates,
            placed: r.placed,
            pruned: r.pruned,
        }
    }
}

impl CostModel<'_> {
    /// Time reading one prompt adds to the steps of a server decoding `state` (one in-flight
    /// group), in `TTFT_CHUNK_TOKENS` chunks beside the decodes.
    ///
    /// # Errors
    /// If the plan is invalid for the model or machine.
    pub fn prompt_read(
        &self,
        plan: &Plan,
        state: &State,
        reads: &PromptReads,
        hal: bool,
    ) -> Result<f64, CostError> {
        let decode = self.step(plan, state, hal)?.cycle;
        let (mut total, mut done) = (0.0, 0);
        while done < reads.prompt_tokens {
            let chunk = TTFT_CHUNK_TOKENS.min(reads.prompt_tokens - done);
            let mixed = State {
                prefill_tokens: chunk,
                prefill_context: done,
                prefill_images: if done == 0 { reads.images } else { 0.0 },
                ..state.clone()
            };
            total += (self.step(plan, &mixed, hal)?.cycle - decode).max(0.0);
            done += chunk;
        }
        Ok(total)
    }

    /// `placed` with prompt reading counted. Decodes wait while their server reads a prompt. A
    /// server with `n` requests finishes `n` of them in `output` tokens' decode steps plus `n`
    /// prompt reads, so a token takes `tpot + n · read / output`.
    ///
    /// The DP ranks of a dense model are independent servers (decision 0012). Those of an MoE
    /// model are one server: the engine aligns their forward passes, so every rank waits for
    /// each rank's reads. Reads of two ranks that share a step are charged as two,
    /// an upper bound that grows with `dp`.
    fn serve(
        &self,
        placed: Placed,
        state: &State,
        reads: &PromptReads,
        hal: bool,
    ) -> Result<Served, CostError> {
        let group = group_state(state, &placed.plan);
        let read_s = self.prompt_read(&placed.plan, &group, reads, hal)?;
        let aligned = self.model.layers.iter().any(|l| l.moe.is_some());
        let servers = if aligned { 1 } else { placed.plan.dp };
        #[allow(clippy::cast_precision_loss)]
        let n = group.batch().div_ceil(servers as usize) as f64;
        let tpot_s = placed.step.tpot + n * read_s / reads.output_tokens;
        Ok(Served {
            placed,
            read_s,
            tpot_s,
        })
    }

    /// As [`CostModel::search_with_ties`], ranked by time per token with prompt reading counted,
    /// each split on its TPOT-optimal placement.
    ///
    /// Reading only adds time, so a plan's serving time is at least its TPOT. The serving time
    /// of any plan already found therefore limits the TPOT of the winner and its ties, and a
    /// second search with a tie band that wide returns all of them.
    ///
    /// # Errors
    /// If the solver fails, or `reads.output_tokens` is not positive.
    pub fn search_serving(
        &self,
        base: &Plan,
        state: &State,
        space: &SplitSpace,
        mode: Mode,
        tie_band: f64,
        reads: &PromptReads,
    ) -> Result<ServingResult, CostError> {
        if !(reads.output_tokens.is_finite() && reads.output_tokens > 0.0) {
            return Err(CostError::State("output_tokens must be > 0".into()));
        }
        let hal = mode == Mode::Hal;
        let mut found = self.search_with_ties(base, state, space, mode, true, tie_band)?;
        let decode_choice = found.best.as_ref().map(|b| b.plan.clone());
        if let Some(b) = &found.best {
            let tpot = b.step.tpot;
            let mut limit = f64::INFINITY;
            for p in found.best.iter().chain(&found.ties) {
                limit = limit.min(self.serve(p.clone(), state, reads, hal)?.tpot_s);
            }
            // Rounding must not drop a plan exactly at the limit.
            let band = (limit * (1.0 + tie_band) / tpot - 1.0) * (1.0 + 1e-9) + 1e-9;
            if band > tie_band {
                found = self.search_with_ties(base, state, space, mode, true, band)?;
            }
        }
        let mut served = found
            .best
            .into_iter()
            .chain(found.ties)
            .map(|p| self.serve(p, state, reads, hal))
            .collect::<Result<Vec<_>, _>>()?;
        // Stable: equal serving times keep the lower TPOT first.
        served.sort_by(|a, b| a.tpot_s.total_cmp(&b.tpot_s));
        let mut served = served.into_iter();
        let best = served.next();
        let limit = best
            .as_ref()
            .map_or(0.0, |b: &Served| b.tpot_s * (1.0 + tie_band));
        Ok(ServingResult {
            best,
            ties: served.take_while(|s| s.tpot_s <= limit).collect(),
            decode_choice,
            candidates: found.candidates,
            placed: found.placed,
            pruned: found.pruned,
        })
    }
}
