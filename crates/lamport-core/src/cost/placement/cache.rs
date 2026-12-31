//! Reuse completed stage solves across searches. A different fabric link or tie
//! band may change the winning split without changing these local problems.
//! Plan reconstruction and scoring always use the caller's machine and state.
//! Packing and hashing cost O(columns + rows + entries + mask metadata).
//! Shards have fixed length and space budgets. A hit copies only the answer.
//! No plans, machine names, prompt text or solver objects are kept.

use std::collections::VecDeque;
use std::hash::{BuildHasher, RandomState};
use std::sync::{Arc, LazyLock, Mutex};

use super::{
    CostError, LpRecord, MaskCols, Milp, solve_canonical, solve_lp_with_duals, solve_mask_counts,
};

type Point = (Vec<f64>, f64, f64);
type Masks<'a> = Option<(&'a [Vec<MaskCols>], &'a [f64])>;

#[derive(Clone)]
enum Answer {
    Bound(f64),
    UniformReads(f64),
    Point(Point),
    Columns(Arc<Columns>),
}

impl Answer {
    fn words(&self) -> usize {
        match self {
            Self::Point((xs, ..)) => xs.capacity() + 2,
            Self::Columns(cols) => cols.words(),
            Self::Bound(_) | Self::UniformReads(_) => 1,
        }
    }
}

// At most 2048 entries and 32 MiB of key/value words, excluding fixed
// bookkeeping. An oversize key or a busy shard is simply a miss.
const SHARDS: usize = 256;
const SLOTS: usize = 8;
const WORDS: usize = 32 * 1024 * 1024 / (8 * SHARDS);
type Bucket = VecDeque<(Box<[u64]>, Answer)>;

struct Table {
    index: RandomState,
    buckets: [Mutex<Bucket>; SHARDS],
}

static TABLE: LazyLock<Table> = LazyLock::new(Table::new);

impl Table {
    fn new() -> Self {
        Self {
            index: RandomState::new(),
            buckets: std::array::from_fn(|_| Mutex::default()),
        }
    }

    fn shard(&self, key: &[u64]) -> usize {
        let i = self.index.hash_one(key) % SHARDS as u64;
        usize::try_from(i).expect("bounded shard index")
    }
    fn bucket(&self, key: &[u64]) -> &Mutex<Bucket> {
        &self.buckets[self.shard(key)]
    }

    // At most SLOTS exact comparisons. No solver call under a guard.
    fn get(&self, key: &[u64]) -> Option<Answer> {
        let bucket = self.bucket(key).try_lock().ok()?;
        bucket
            .iter()
            .find(|(k, _)| k.as_ref() == key)
            .map(|(_, v)| v.clone())
    }

    fn insert(&self, key: Vec<u64>, value: Answer) {
        let size = key.len() + value.words();
        if size > WORDS {
            return;
        }
        let Ok(mut bucket) = self.bucket(&key).try_lock() else {
            return;
        };
        if bucket.iter().any(|(k, _)| k.as_ref() == key.as_slice()) {
            return;
        }
        let mut used: usize = bucket.iter().map(|(k, v)| k.len() + v.words()).sum();
        while used + size > WORDS || bucket.len() >= SLOTS {
            let Some((k, v)) = bucket.pop_front() else {
                break;
            };
            used -= k.len() + v.words();
        }
        bucket.push_back((key.into_boxed_slice(), value));
    }
    fn clear(&self) {
        for bucket in &self.buckets {
            bucket
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
        }
    }
}

/// Discard reusable placement solutions. In-flight searches may refill the table.
/// Set `LAMPORT_PLAN_CACHE=0` to bypass both lookups and inserts.
pub fn clear_stage_cache() {
    TABLE.clear();
}

pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if super::TEST_SOLVER_PATH.with(std::cell::Cell::get) != (false, 0) {
        return false;
    }
    std::env::var_os("LAMPORT_PLAN_CACHE").is_none_or(|v| v != "0")
}

// Store the integral for two ordered groups in the same fixed budget as stage
// solves. The local map is still the fast path within a search. This second
// lookup is only on an integral the current search has not seen before.
pub(in crate::cost) fn uniform_reads(
    moments: [(u64, u64, i32); 2],
    evaluate: impl FnOnce() -> f64,
) -> f64 {
    if !enabled() {
        return evaluate();
    }
    TABLE.integral(moments, evaluate)
}

impl Table {
    fn integral(
        &self,
        [(m, v, n), (p, w, k)]: [(u64, u64, i32); 2],
        evaluate: impl FnOnce() -> f64,
    ) -> f64 {
        let key = [
            2,
            m,
            v,
            u64::from(n.cast_unsigned()),
            p,
            w,
            u64::from(k.cast_unsigned()),
        ];
        if let Some(Answer::UniformReads(value)) = self.get(&key) {
            return value;
        }
        let value = evaluate();
        if value.is_finite() {
            self.insert(key.to_vec(), Answer::UniformReads(value));
        }
        value
    }
}

// The HAL builder uses the type counts in order. It doesn't see their positions
// within the stage. Cache its numeric answer and the map from masks to columns,
// not layer placements. Tier names, actual layer order and tied embeddings are
// resolved by the caller even on a hit.
pub(super) struct Columns {
    pub(super) masks: Vec<Vec<MaskCols>>,
    pub(super) head: usize,
    pub(super) embedding: usize,
    pub(super) draft: usize,
    pub(super) point: Point,
}

impl Columns {
    fn words(&self) -> usize {
        // Charge the allocation behind the Arc, including both counters,
        // and every nested Vec's capacity. Use the target's layout.
        fn storage<T>(v: &Vec<T>) -> usize {
            v.capacity() * std::mem::size_of::<T>().div_ceil(8)
        }
        let mut size = 2
            + std::mem::size_of::<Self>().div_ceil(8)
            + storage(&self.point.0)
            + storage(&self.masks);
        for group in &self.masks {
            size += storage(group);
            for m in group {
                size += storage(&m.x_cols);
                for row in &m.x_cols {
                    size += storage(row);
                }
            }
        }
        size
    }
}

pub(super) fn known(key: &[u64]) -> Option<f64> {
    if let Some(Answer::Bound(v)) = TABLE.get(key) {
        Some(v)
    } else {
        None
    }
}

pub(super) fn remember(key: Vec<u64>, v: f64) {
    if v.is_finite() {
        TABLE.insert(key, Answer::Bound(v));
    }
}

impl super::PlacementContext<'_, '_> {
    // Preserve every boundary and addition, even for a homogeneous model.
    fn partition_key(&self, tag: u64, sizes: &[u32], extra: usize) -> Option<Vec<u64>> {
        let extra = extra + 5 + sizes.len() + self.layer_types.len() + 8 * self.type_terms.len();
        let mut k = self.geometry_key(tag, extra)?;
        k.extend([
            u64::from(self.tied_shared),
            self.norms.embedding.to_bits(),
            self.norms.head.to_bits(),
            self.type_terms.len() as u64,
            sizes.len() as u64,
        ]);
        for lt in &self.type_terms {
            k.extend([lt.t_comp.to_bits(), lt.t_const.to_bits()]);
            k.extend(lt.stored.map(f64::to_bits));
            k.extend(lt.read.map(f64::to_bits));
        }
        k.extend(sizes.iter().copied().map(u64::from));
        k.extend(self.layer_types.iter().map(|&id| id as u64));
        Some(k)
    }

    pub(super) fn capacity_key(
        &self,
        sizes: &[u32],
        path_bw: &[f64],
        all_bw: f64,
        weights_bound: bool,
    ) -> Option<Vec<u64>> {
        let mut k = self.partition_key(4, sizes, 3 + path_bw.len())?;
        k.extend([
            all_bw.to_bits(),
            u64::from(weights_bound),
            path_bw.len() as u64,
        ]);
        k.extend(path_bw.iter().map(|bw| bw.to_bits()));
        Some(k)
    }

    pub(super) fn continuous_key(&self, sizes: &[u32]) -> Option<Vec<u64>> {
        self.partition_key(5, sizes, 0)
    }

    // Numeric inputs shared by a relaxation and the corresponding integer
    // program. The suffix defines the roles, shape and ordered type data.
    fn geometry_key(&self, tag: u64, extra: usize) -> Option<Vec<u64>> {
        let n = 7
            + extra
            + 9 * self.tier_path.len()
            + self.path_lat_us.len()
            + self
                .node_tiers
                .iter()
                .map(|tiers| 2 + tiers.len())
                .sum::<usize>();
        if n >= WORDS {
            return None;
        }
        let mut k = Vec::with_capacity(n);
        k.extend([
            tag,
            self.head_bytes.to_bits(),
            self.emb_bytes.to_bits(),
            self.head_comp.to_bits(),
            self.tier_path.len() as u64,
            self.path_lat_us.len() as u64,
            self.node_tiers.len() as u64,
        ]);
        for (t, &p) in self.tier_path.iter().enumerate() {
            k.extend([
                p as u64,
                self.tier_limits[t].to_bits(),
                self.weight_hi[t].to_bits(),
            ]);
            k.extend(self.tier_hi[t].map(f64::to_bits));
            k.extend(self.tier_read_cost[t].map(f64::to_bits));
        }
        k.extend(self.path_lat_us.iter().map(|v| v.to_bits()));
        for (i, tiers) in self.node_tiers.iter().enumerate() {
            k.extend([self.node_k_us[i].to_bits(), tiers.len() as u64]);
            k.extend(tiers.iter().map(|&n| n as u64));
        }
        Some(k)
    }

    // Encode the inputs of build_pb and mask_time_floor, including
    // the class lists, latency bits and subset order.
    // A speculative drafter stays on the full matrix key path.
    pub(super) fn mask_key(
        &self,
        types: &[super::TypeMaskInfo],
        head: bool,
        emb: bool,
    ) -> Option<Vec<u64>> {
        if self.drafter.is_some() {
            return None;
        }
        let extra = 3 + types
            .iter()
            .map(|info| 11 + info.lat_paths.len() + info.active_classes.len() + info.masks.len())
            .sum::<usize>();
        let mut k = self.geometry_key(3, extra)?;
        k.extend([u64::from(head), u64::from(emb), types.len() as u64]);
        for info in types {
            let lt = &self.type_terms[info.tid];
            k.extend([
                info.cnt as u64,
                lt.t_comp.to_bits(),
                info.active_classes.len() as u64,
                info.lat_paths.len() as u64,
                info.masks.len() as u64,
            ]);
            k.extend(info.active_classes.iter().map(|&c| c as u64));
            k.extend(info.lat_paths.iter().map(|&p| p as u64));
            k.extend(info.masks.iter().copied().map(u64::from));
            k.extend(lt.stored.map(f64::to_bits));
            k.extend(lt.read.map(f64::to_bits));
        }
        Some(k)
    }

    pub(super) fn columns(
        &self,
        types: &[super::TypeMaskInfo],
        head: bool,
        emb: bool,
        build: impl FnOnce() -> Result<Option<Columns>, CostError>,
    ) -> Result<Option<Arc<Columns>>, CostError> {
        let key = if enabled() {
            self.mask_key(types, head, emb)
        } else {
            None
        };
        if let Some(Answer::Columns(cols)) = key.as_ref().and_then(|k| TABLE.get(k)) {
            return Ok(Some(cols));
        }
        let Some(cols) = build()? else {
            return Ok(None);
        };
        let cols = Arc::new(cols);
        let (xs, obj, gap) = &cols.point;
        if let Some(k) = key
            && *gap == 0.0
            && obj.is_finite()
            && xs.iter().all(|v| v.is_finite())
        {
            TABLE.insert(k, Answer::Columns(Arc::clone(&cols)));
        }
        Ok(Some(cols))
    }
}

// The row record is also the certificate input. The capacity products
// need their actual HiGHS coefficient as well as the outward-rounded pair.
// All lower column bounds in this relaxation are zero.
impl LpRecord {
    fn bound_key(&self) -> Option<Vec<u64>> {
        let n = 3
            + 2 * self.col_cost.len()
            + 3 * self.row_entries.len()
            + 4 * self.row_entries.iter().map(Vec::len).sum::<usize>();
        if n + 1 > WORDS {
            return None;
        }
        let mut k = Vec::with_capacity(n);
        k.extend([0, self.col_cost.len() as u64, self.row_entries.len() as u64]);
        for a in [&self.col_cost, &self.col_ub] {
            k.extend(a.iter().map(|v| v.to_bits()));
        }
        for (i, row) in self.row_entries.iter().enumerate() {
            k.extend([
                self.row_lo[i].to_bits(),
                self.row_hi[i].to_bits(),
                row.len() as u64,
            ]);
            for &(j, v, lo, hi) in row {
                k.extend([j as u64, v.to_bits(), lo.to_bits(), hi.to_bits()]);
            }
        }
        Some(k)
    }
}

pub(super) fn bound(rec: &LpRecord) -> Result<Option<f64>, CostError> {
    let key = if enabled() { rec.bound_key() } else { None };
    if let Some(Answer::Bound(v)) = key.as_ref().and_then(|k| TABLE.get(k)) {
        return Ok(Some(v));
    }
    let Some((dual_rows, raw_obj)) = solve_lp_with_duals(&rec.problem())? else {
        return Ok(None);
    };
    let certified = rec.certify_dual_lower_bound(&dual_rows);
    // Keep the original cap by the primal objective.
    let value = certified.min(raw_obj.max(0.0));
    if let Some(k) = key
        && value.is_finite()
    {
        TABLE.insert(k, Answer::Bound(value));
    }
    Ok(Some(value))
}

pub(super) fn point(m: &Milp, masks: Masks<'_>) -> Result<Option<Point>, CostError> {
    let key = if enabled() { m.point_key(masks) } else { None };
    if let Some(Answer::Point(p)) = key.as_ref().and_then(|k| TABLE.get(k)) {
        return Ok(Some(p));
    }
    // The full-mask shortcut uses only LPs, so its gap is zero (#416).
    let result = if let Some((groups, floors)) = masks
        && let Ok(Some((x, obj))) = solve_mask_counts(m, groups, floors)
    {
        Some((x, obj, 0.0))
    } else {
        solve_canonical(m, None)?
    };
    if let Some(k) = key
        && let Some((xs, objective, gap)) = &result
        && *gap == 0.0
        && objective.is_finite()
        && xs.iter().all(|v| v.is_finite())
    {
        TABLE.insert(k, Answer::Point((xs.clone(), *objective, *gap)));
    }
    Ok(result)
}

// Both objectives, bounds, integrality, ordered sparse rows and all
// metadata for the optional mask shortcut. No decimal rounding or sorting.
impl Milp {
    fn point_key(&self, masks: Masks<'_>) -> Option<Vec<u64>> {
        let n = 3
            + 5 * self.time.len()
            + 3 * self.rows.len()
            + 2 * self.rows.iter().map(|r| r.coefs.len()).sum::<usize>();
        if n + self.time.len() + 2 > WORDS {
            return None;
        }
        let mut k = Vec::with_capacity(n);
        k.extend([1, self.time.len() as u64, self.rows.len() as u64]);

        for a in [&self.time, &self.canon, &self.lo, &self.hi] {
            k.extend(a.iter().map(|v| v.to_bits()));
        }
        k.extend(self.int.iter().map(|v| u64::from(*v)));
        for row in &self.rows {
            let flag = u64::from(row.symmetry) << 63;
            k.extend([
                row.lo.to_bits(),
                row.hi.to_bits(),
                row.coefs.len() as u64 | flag,
            ]);
            for &(j, a) in &row.coefs {
                k.extend([j as u64, a.to_bits()]);
            }
        }
        if let Some((groups, floors)) = masks {
            assert_eq!(groups.len(), floors.len());
            k.push(groups.len() as u64);
            for (group, floor) in groups.iter().zip(floors) {
                if k.len() + 2 > WORDS {
                    return None;
                }
                k.extend([floor.to_bits(), group.len() as u64]);
                for mc in group {
                    if k.len() + 4 > WORDS {
                        return None;
                    }
                    k.extend([
                        u64::from(mc.mask),
                        mc.m_idx as u64,
                        mc.z_idx as u64,
                        mc.x_cols.len() as u64,
                    ]);
                    for cols in &mc.x_cols {
                        if k.len() + 1 + 2 * cols.len() > WORDS {
                            return None;
                        }
                        k.push(cols.len() as u64);
                        for &(t, j) in cols {
                            k.extend([t as u64, j as u64]);
                        }
                    }
                }
            }
        }
        (k.len() + self.time.len() + 2 <= WORDS).then_some(k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_key_preserves_group_order_counts_and_bits() {
        let table = Table::new();
        let key = [(0, 1, 2), (3, 4, 5)];
        let mut calls = 0_u32;
        let mut run = |k| {
            table
                .integral(k, || {
                    calls += 1;
                    f64::from(calls)
                })
                .to_bits()
        };
        let first = run(key);
        assert_eq!(run(key), first);
        assert_ne!(run([key[1], key[0]]), first);
        assert_ne!(run([key[0], (3, 4, 6)]), first);
        assert_ne!(run([((-0.0_f64).to_bits(), 1, 2), key[1]]), first);
        table.clear();
        assert_ne!(run(key), first);
    }

    fn sample() -> Milp {
        let mut m = Milp::default();
        let x = m.add_column(1.0, 0.0..=1.0);
        let y = m.add_column(1.0, 0.0..=1.0);
        m.add_row(1.0..=1.0, [(x, 1.0), (y, 1.0)]);
        m.set_canon(x, 1.0);
        m
    }

    #[test]
    fn either_objective_and_even_one_bit_of_one_coefficient_matter() {
        let m = sample();
        let key = m.point_key(None);
        let mut other = m.clone();
        other.set_canon(0, 2.0);
        assert_ne!(key, other.point_key(None));
        let mut other = m.clone();
        other.time[0] = 1.0_f64.next_up();
        assert_ne!(key, other.point_key(None));
        let mut other = m.clone();
        other.rows[0].coefs[0].1 = 1.0_f64.next_down();
        assert_ne!(key, other.point_key(None));
        let mut other = m.clone();
        other.int[0] = true;
        assert_ne!(key, other.point_key(None));
        let mut other = m.clone();
        other.lo[0] = -0.0;
        assert_ne!(key, other.point_key(None));
        let mask = MaskCols {
            mask: 1,
            m_idx: 0,
            z_idx: 1,
            x_cols: vec![vec![(0, 1)]],
        };
        let mut groups = [vec![mask]];
        let with = m.point_key(Some((&groups, &[1.0])));
        assert_ne!(key, with);
        assert_ne!(with, m.point_key(Some((&groups, &[1.0_f64.next_up()]))));
        groups[0][0].x_cols[0][0].0 = 1;
        assert_ne!(with, m.point_key(Some((&groups, &[1.0]))));
    }

    #[test]
    fn bound_includes_both_solver_and_certificate_coefficients() {
        let mut rec = LpRecord::new(1, 1);
        let col = rec.add_col(1.0, 1.0);
        let right = 1.0_f64.next_up();
        rec.add_row(0.0, 1.0, vec![(col, 1.0, 1.0, right)]);
        let key = rec.bound_key();
        rec.row_entries[0][0].1 = right;
        assert_ne!(key, rec.bound_key());
        rec.row_entries[0][0].1 = 1.0;
        rec.row_entries[0][0].3 = 1.0;
        assert_ne!(key, rec.bound_key());
        assert_ne!(key, sample().point_key(None));
    }

    #[test]
    fn collision_and_contention_are_misses_and_eviction_is_fifo() {
        let table = Table::new();
        // Pigeonhole principle. No assumptions about the random hash seed.
        let mut grouped: [Vec<u64>; SHARDS] = std::array::from_fn(|_| Vec::new());
        for i in 0..=(SHARDS * SLOTS) as u64 {
            grouped[table.shard(&[i])].push(i);
        }
        let keys = grouped.iter().find(|v| v.len() > SLOTS).unwrap();
        table.insert(vec![keys[0]], Answer::Bound(7.0));
        assert!(matches!(table.get(&[keys[0]]), Some(Answer::Bound(7.0))));
        assert!(table.get(&[keys[1]]).is_none());
        let guard = table.bucket(&[keys[0]]).lock().unwrap();
        assert!(table.get(&[keys[0]]).is_none());
        table.insert(vec![keys[1]], Answer::Bound(3.0));
        drop(guard);
        assert!(table.get(&[keys[1]]).is_none());
        for &key in &keys[1..=SLOTS] {
            table.insert(vec![key], Answer::Bound(4.0));
        }
        assert!(table.get(&[keys[0]]).is_none());
        assert!(matches!(table.get(&[keys[1]]), Some(Answer::Bound(4.0))));
        table.insert(vec![keys[1]], Answer::Bound(5.0));
        assert!(matches!(table.get(&[keys[1]]), Some(Answer::Bound(4.0))));
        table.clear();
        assert!(table.get(&[keys[1]]).is_none());
        assert!(table.get(&[keys[SLOTS]]).is_none());
    }

    #[test]
    fn both_keys_and_copied_points_count_towards_capacity() {
        let table = Table::new();
        let key = vec![42];
        table.insert(key.clone(), Answer::Point((vec![0.0; WORDS], 0.0, 0.0)));
        assert!(table.get(&key).is_none());
        table.insert(vec![0; WORDS], Answer::Bound(5.0));
        assert!(table.get(&vec![0; WORDS]).is_none());
        table.insert(key.clone(), Answer::Point((vec![1.0], 0.0, 0.0)));
        let Some(Answer::Point((mut xs, ..))) = table.get(&key) else {
            panic!()
        };
        xs[0] = 0.0;
        let Some(Answer::Point((again, ..))) = table.get(&key) else {
            panic!()
        };
        assert_ne!(again, xs);
    }
}
