//! One completed search per live cost model. The result is returned by
//! value, so callers can edit every part of their copy independently.
//! Retained space is bounded by one request and its owned response.
//! No model, machine or result is kept in the process-wide markers.

use std::sync::{Arc, LazyLock, Mutex};

use super::{
    CostError, CostModel, Inventory, Mode, Plan, SearchResult, SplitSpace, State, TtftLimit,
};
use crate::cost::{Calib, placement};
use crate::machine::Machine;

// An Arc identity cannot repeat while a reader still has the old one.
// A clear invalidates all records. A solve with a gap prevents admission
// by searches overlapping it, including work in scoped helper threads.
// An unrelated gap can only lose an insertion.
#[derive(Clone, Default)]
struct Markers {
    clear: Arc<()>,
    gap: Arc<()>,
}

static MARKERS: LazyLock<Mutex<Markers>> = LazyLock::new(Mutex::default);

pub(in crate::cost) fn invalidate() {
    MARKERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear = Arc::new(());
}

pub(in crate::cost) fn unproven() {
    MARKERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .gap = Arc::new(());
}

#[derive(PartialEq, Eq, Clone, Copy)]
struct Policy {
    mode: Mode,
    prune: bool,
    band: u64,
    deadline: Option<(u64, u64, u64)>,
}

struct Entry {
    generation: Arc<()>,
    calib: Calib,
    base: Plan,
    state: State,
    space: SplitSpace,
    policy: Policy,
    answer: SearchResult,
}

// Derived equality compares all the fields but considers signed zeros
// equal. Compare the floating operands in their original order as well.
// The typed comparison also checks map keys, option tags and lengths.
fn words<'b>(c: &'b Calib, p: &'b Plan, s: &'b State) -> impl Iterator<Item = u64> {
    let rates = [
        c.overhead_layer_s,
        c.c0_s,
        c.c1_s,
        c.rho,
        c.expert_slot_s,
        c.expert_active_s,
        s.prefill_images,
    ];
    let fractions = p
        .placement
        .values()
        .chain(&p.default_placement)
        .chain(p.layer_placement.values().flat_map(|m| m.values()))
        .flat_map(|m| m.values());
    let reserve = s.kv_reserve.iter().flat_map(|r| {
        r.contexts
            .iter()
            .chain(std::iter::once(&r.z))
            .chain(r.moments.iter().flatten())
    });
    rates
        .into_iter()
        .chain(
            c.reserve_fraction
                .values()
                .chain(&p.software_dequant)
                .chain(fractions)
                .chain(&s.contexts)
                .chain(&s.acceptance)
                .chain(s.expert_popularity.iter().flatten())
                .chain(reserve)
                .copied(),
        )
        .map(f64::to_bits)
}

pub(in crate::cost) struct Recent<'a> {
    model: &'a Inventory,
    machine: &'a Machine,
    value: Mutex<Option<Arc<Entry>>>,
}

impl std::fmt::Debug for Recent<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recent").finish_non_exhaustive()
    }
}

impl<'a> Recent<'a> {
    pub(in crate::cost) fn new(model: &'a Inventory, machine: &'a Machine) -> Self {
        Self {
            model,
            machine,
            value: Mutex::default(),
        }
    }
}

impl CostModel<'_> {
    /// As [`CostModel::search_with_ties`], over the plans meeting `ttft` (if given): the
    /// lowest-TPOT plan whose unloaded TTFT is within the limit, each split on its
    /// TPOT-optimal placement. The bounds are TPOT bounds, so pruning stays exact.
    ///
    /// The cost model can retain one previous request and its owned result.
    /// A hit returns an independent copy. A miss runs the ordinary search,
    /// including its placement solves, pruning and error handling.
    ///
    /// # Errors
    /// If the solver fails.
    #[allow(clippy::too_many_arguments)]
    pub fn search_within(
        &self,
        base: &Plan,
        state: &State,
        space: &SplitSpace,
        mode: Mode,
        prune: bool,
        tie_band: f64,
        ttft: Option<TtftLimit>,
    ) -> Result<SearchResult, CostError> {
        let compute = || self.run_search(base, state, space, mode, prune, tie_band, ttft);
        // These roots are public. Guard both the visible machine and
        // the one from which the private index was built. All compared
        // references stay borrowed for the cost model's lifetime.
        if !std::ptr::eq(self.model, self.recent.model)
            || !self.mv.indexes(self.recent.machine)
            || !placement::reuse_enabled()
        {
            return compute();
        }
        let Some(mark) = MARKERS.try_lock().ok().map(|m| m.clone()) else {
            return compute();
        };
        let policy = Policy {
            mode,
            prune,
            band: tie_band.to_bits(),
            deadline: ttft.map(|t| (t.prompt_tokens, t.images.to_bits(), t.target_s.to_bits())),
        };
        let Some(last) = self.recent.value.try_lock().ok().map(|v| v.clone()) else {
            return compute();
        };
        if let Some(entry) = last
            && Arc::ptr_eq(&entry.generation, &mark.clear)
            && entry.policy == policy
            && entry.space == *space
            && entry.base == *base
            && entry.state == *state
            && entry.calib == self.calib
            && words(&entry.calib, &entry.base, &entry.state).eq(words(&self.calib, base, state))
        {
            return Ok(entry.answer.clone());
        }
        let result = compute()?;
        let clean = MARKERS.try_lock().is_ok_and(|now| {
            Arc::ptr_eq(&mark.clear, &now.clear) && Arc::ptr_eq(&mark.gap, &now.gap)
        });
        if clean
            && result
                .best
                .iter()
                .chain(&result.ties)
                .all(|p| p.mip_gap == 0.0)
        {
            let entry = Arc::new(Entry {
                generation: mark.clear,
                calib: self.calib.clone(),
                base: base.clone(),
                state: state.clone(),
                space: space.clone(),
                policy,
                answer: result.clone(),
            });
            // Move only a pointer under the lock. Drop the old result outside.
            let previous = self
                .recent
                .value
                .try_lock()
                .ok()
                .and_then(|mut v| v.replace(entry));
            drop(previous);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::cost::{KvReserve, MachineView};
    use crate::model::ModelSpec;

    #[test]
    fn floating_operands_distinguish_signed_zero() {
        let mut calib = Calib::default();
        calib.reserve_fraction.insert("t".into(), 0.0);
        let mut p = Plan::default();
        p.layer_placement
            .entry("0".into())
            .or_default()
            .insert("weights".into(), [("t".into(), 0.0)].into());
        let mut s = State {
            contexts: vec![0.0],
            kv_reserve: Some(KvReserve {
                contexts: vec![0.0],
                z: 0.0,
                moments: Some([0.0; 4]),
            }),
            ..State::default()
        };
        let original = (calib.clone(), p.clone(), s.clone());
        let expected: Vec<_> = words(&calib, &p, &s).collect();
        for v in [
            calib.reserve_fraction.get_mut("t").unwrap(),
            p.layer_placement
                .get_mut("0")
                .unwrap()
                .get_mut("weights")
                .unwrap()
                .get_mut("t")
                .unwrap(),
            &mut s.contexts[0],
            &mut s.kv_reserve.as_mut().unwrap().moments.as_mut().unwrap()[3],
        ] {
            *v = -0.0;
        }
        assert_eq!((&calib, &p, &s), (&original.0, &original.1, &original.2));
        assert_eq!(
            words(&calib, &p, &s)
                .zip(expected)
                .filter(|(a, b)| a != b)
                .count(),
            4
        );
    }

    #[test]
    fn repeated_search_owns_its_answer_and_follows_public_roots() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let spec =
            ModelSpec::from_hf_config_path(root.join("models/llama-3.1-8b/config.json")).unwrap();
        let inv = Inventory::from_spec(&spec);
        let mut other = inv.clone();
        for layer in &mut other.layers {
            layer.index += 1000;
        }
        let m = Machine::load(root.join("machines/h100x8-nvlink.yaml"))
            .unwrap()
            .machine;
        let mut changed = m.clone();
        changed.device.paths[0].read_bytes_per_s.0 *= 0.5;
        let mut cm = CostModel::new(&inv, &m, Calib::default());
        let p = Plan::default();
        let s = State {
            contexts: vec![512.0; 2],
            ..State::default()
        };
        let x = SplitSpace {
            max_pp: Some(1),
            ..SplitSpace::new(m.device_count)
        };
        let search = |c: &CostModel<'_>| c.search(&p, &s, &x, Mode::Hal, true).unwrap();
        let check = |c: &CostModel<'_>| {
            let reference = c
                .run_search(&p, &s, &x, Mode::Hal, true, 0.0, None)
                .unwrap();
            let actual = search(c);
            assert_eq!(format!("{reference:?}"), format!("{actual:?}"));
            actual.best.unwrap().step
        };
        let mut first = search(&cm);
        let before = first.best.take().unwrap().step;
        first.candidates = usize::MAX;
        assert_eq!(check(&cm), before);
        cm.model = &other;
        assert_ne!(check(&cm).layers[0].index, before.layers[0].index);
        cm.model = &inv;
        cm.calib.c0_s += 0.01;
        assert_ne!(check(&cm).tpot.to_bits(), before.tpot.to_bits());
        cm.calib = Calib::default();
        cm.mv = MachineView::new(&changed);
        cm.mv.m = &m;
        assert!(!cm.mv.indexes(&m));
        check(&cm);
        cm.mv = MachineView::new(&m);
        assert_eq!(check(&cm), before);
    }
}
