//! A fixed, pot-conserving latent showdown game for 3+ live players.
//!
//! Classes share a random deck ordering, but each removes its own sampled hole
//! cards before taking the board. This couples hand strengths without the old
//! independent heads-up product. It is NOT exact compatible-card dealing:
//! overlapping narrow ranges remain a material source of card-removal error.
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use super::equity::{class_index, NUM_CLASSES};
use super::removal;
use crate::evaluator::evaluate7;

pub const SAMPLES: usize = 1024;
pub const MODEL: &str = "coupled_deck_v1";
pub const QUAD_T: [f64; 5] = [
    0.046910077030668,
    0.230765344947158,
    0.5,
    0.769234655052842,
    0.953089922969332,
];
pub const QUAD_W: [f64; 5] = [
    0.118463442528095,
    0.239314335249683,
    0.284444444444444,
    0.239314335249683,
    0.118463442528095,
];

// Q-point Gauss-Legendre integrates through polynomial degree 2Q-1.
// These are the same two-/three-/four-point constants used by the GPU,
// retained as f64 here; zero or one opponent needs only the midpoint rule.
const QUAD_T2: [f64; 2] = [0.211324865405187, 0.788675134594813];
const QUAD_W2: [f64; 2] = [0.5, 0.5];
const QUAD_T3: [f64; 3] = [0.112701665379258, 0.5, 0.887298334620742];
const QUAD_W3: [f64; 3] = [0.277777777777778, 0.444444444444444, 0.277777777777778];
const QUAD_T4: [f64; 4] = [
    0.069431844202974,
    0.330009478207572,
    0.669990521792428,
    0.930568155797026,
];
const QUAD_W4: [f64; 4] = [
    0.173927422568727,
    0.326072577431273,
    0.326072577431273,
    0.173927422568727,
];

const SAMPLE_BLOCKS: usize = SAMPLES / 4;
const MAX_SEATS: usize = 9;
const SEAT_CDF_SLOTS: usize = 2;
const ONE_TWELFTH: f64 = 1.0 / 12.0;

pub struct CoupledDeck {
    /// Particle-major ascending class order and strict/inclusive CDF indices.
    pub order: Vec<u32>,
    pub lower: Vec<u32>,
    pub upper: Vec<u32>,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
}

/// 32-byte aligned 4-sample `f64` lane vector for exact AVX2 / portable SIMD.
#[repr(align(32))]
#[derive(Clone, Copy, Default)]
struct Vec4(pub [f64; 4]);

/// Compact 4-sample `f64` rank-group representation of a [`CoupledDeck`]:
/// particles are sorted by distinct rank-group count and packed four at a time
/// so each [`Vec4`] holds four particles simultaneously with <0.5% padding.
pub(crate) struct PackedDeck {
    block_groups: [u16; SAMPLE_BLOCKS],
    block_off: [u32; SAMPLE_BLOCKS + 1],
    pub(crate) total_vecs: usize,
    /// `[b * NUM_CLASSES + h]` holds `[g0, g1, g2, g3]` for the four particles
    /// in block `b`.
    block_map: Vec<[u8; 4]>,
}

/// One opponent's `(less, equal)` rank-group CDFs across all 1024 particles,
/// packed in 4-particle `f64` [`Vec4`] vectors.
struct SeatCdf {
    less: Vec<Vec4>,
    equal: Vec<Vec4>,
}

impl SeatCdf {
    fn new(total_vecs: usize) -> Self {
        Self {
            less: vec![Vec4::default(); total_vecs],
            equal: vec![Vec4::default(); total_vecs],
        }
    }
}

/// Process-wide unique identity of a seat's reach vector during one traversal
/// pass: `(pass, node)` where `node == 0` is the initial root reach and
/// `node == child + 1` is the child node entered when that seat acted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ReachKey {
    pub(crate) pass: u64,
    pub(crate) node: u32,
}

/// Lightweight stack-copied per-seat reach provenance carried down traversals.
/// Tracks raw reach (`reach_key`) separately from normalized distribution (`norm_key`),
/// so exact power-of-two uniform actions (which leave normalized `f32` bits invariant)
/// reuse cached normalized distributions, `BAL * norm`, `SeatCdf`, and `PrefixPool`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReachKeys {
    pub(crate) reach_key: [ReachKey; MAX_SEATS],
    pub(crate) norm_key: [ReachKey; MAX_SEATS],
    pub(crate) depth: [u16; MAX_SEATS],
}

static NEXT_PASS_ID: AtomicU64 = AtomicU64::new(1);

impl ReachKeys {
    pub(crate) fn new_pass(n: usize) -> Self {
        let pass = NEXT_PASS_ID.fetch_add(1, Ordering::Relaxed);
        let mut reach_key = [ReachKey::default(); MAX_SEATS];
        let mut norm_key = [ReachKey::default(); MAX_SEATS];
        for q in 0..n {
            let k = ReachKey { pass, node: 0 };
            reach_key[q] = k;
            norm_key[q] = k;
        }
        Self {
            reach_key,
            norm_key,
            depth: [0; MAX_SEATS],
        }
    }

    #[inline]
    pub(crate) fn child_key(pass: u64, child_node: usize) -> ReachKey {
        ReachKey {
            pass,
            node: (child_node as u32) + 1,
        }
    }

    #[inline]
    pub(crate) fn pass_id(&self) -> u64 {
        self.reach_key[0].pass
    }

    #[inline]
    pub(crate) fn set_child(
        &mut self,
        seat: usize,
        child_node: usize,
        next_depth: u16,
        preserve_norm: bool,
    ) {
        let k = Self::child_key(self.pass_id(), child_node);
        self.reach_key[seat] = k;
        if !preserve_norm {
            self.norm_key[seat] = k;
            self.depth[seat] = next_depth;
        }
    }
}

struct PrefixLevel<const Q: usize> {
    prod: [Vec<Vec4>; Q],
    c0: Vec<Vec4>,
    c1: Vec<Vec4>,
    lin_ready: bool,
}

impl<const Q: usize> PrefixLevel<Q> {
    fn new(total_vecs: usize) -> Self {
        Self {
            prod: std::array::from_fn(|_| vec![Vec4::default(); total_vecs]),
            c0: vec![Vec4::default(); total_vecs],
            c1: vec![Vec4::default(); total_vecs],
            lin_ready: false,
        }
    }
}

/// Exact `f64` prefix-product cache with cached `(c0, c1)` linear reduction for
/// the last opponent. Because
/// `sum_k w_k P_k (l + t_k e) = (sum_k w_k P_k) l + (sum_k w_k t_k P_k) e`,
/// every terminal hitting the prefix finishes in 3 AVX2 ops regardless of `Q`.
struct PrefixPool<const Q: usize> {
    keys: [(usize, ReachKey); 7],
    len: usize,
    levels: Vec<PrefixLevel<Q>>,
}

impl<const Q: usize> PrefixPool<Q> {
    fn new() -> Self {
        Self {
            keys: [(0, ReachKey::default()); 7],
            len: 0,
            levels: Vec::new(),
        }
    }

    fn ensure_levels(&mut self, levels: usize, total_vecs: usize) {
        while self.levels.len() < levels {
            self.levels.push(PrefixLevel::new(total_vecs));
        }
    }

    /// Ensure `levels[need - 2]` holds the product of `opps[0..need]` and its
    /// linear reduction `(c0, c1)`, returning `(&c0, &c1)`.
    fn linear_for(
        &mut self,
        opps: &[(usize, ReachKey)],
        slots: &[usize],
        cdfs: &[SeatCdf],
        points: [f64; Q],
        weights: [f64; Q],
        total_vecs: usize,
    ) -> (&[Vec4], &[Vec4]) {
        let need = opps.len();
        debug_assert!((2..=7).contains(&need));
        self.ensure_levels(need - 1, total_vecs);
        let matched = (0..self.len.min(need))
            .take_while(|&i| self.keys[i] == opps[i])
            .count();
        if matched < need {
            let mut filled = if matched >= 2 {
                matched
            } else {
                let c0 = &cdfs[slots[0]];
                let c1 = &cdfs[slots[1]];
                init_prefix_pair::<Q>(c0, c1, &mut self.levels[0].prod, points, total_vecs);
                self.levels[0].lin_ready = false;
                2
            };
            while filled < need {
                let (prev_slice, next_slice) = self.levels.split_at_mut(filled - 1);
                let src = &prev_slice[filled - 2].prod;
                let dst = &mut next_slice[0];
                let c = &cdfs[slots[filled]];
                mul_prefix_step::<Q>(src, c, &mut dst.prod, points, total_vecs);
                dst.lin_ready = false;
                filled += 1;
            }
            self.keys[..need].copy_from_slice(opps);
            self.len = need;
        }
        let lvl = &mut self.levels[need - 2];
        if !lvl.lin_ready {
            reduce_prefix_linear::<Q>(
                &lvl.prod,
                &mut lvl.c0,
                &mut lvl.c1,
                points,
                weights,
                total_vecs,
            );
            lvl.lin_ready = true;
        }
        (&lvl.c0, &lvl.c1)
    }
}

/// Per-thread scratch & lazy DFS cache borrowed ONLY inside `terminal_value_cached`
/// (never across recursive calls or Rayon fan-outs).
pub(crate) struct TraverseScratch {
    deck_ptr: usize,
    total_vecs: usize,
    sum_key: [ReachKey; MAX_SEATS],
    seat_sum: [f64; MAX_SEATS],
    norm_key: [ReachKey; MAX_SEATS],
    seat_norm: [[f32; NUM_CLASSES]; MAX_SEATS],
    cond_key: [ReachKey; MAX_SEATS],
    seat_cond: [[f64; NUM_CLASSES]; MAX_SEATS],
    bal_key: [ReachKey; MAX_SEATS],
    seat_bal: [[f32; NUM_CLASSES]; MAX_SEATS],
    /// 2-way per-seat `SeatCdf` cache so deeper re-raise subtrees do not evict
    /// the ancestor reach of an earlier-acting seat.
    cdf_keys: [[ReachKey; SEAT_CDF_SLOTS]; MAX_SEATS],
    cdf_next: [u8; MAX_SEATS],
    seat_cdfs: Vec<SeatCdf>,
    prefix_q2: PrefixPool<2>,
    prefix_q3: PrefixPool<3>,
    prefix_q4: PrefixPool<4>,
    prefix_q5: PrefixPool<5>,
}

impl TraverseScratch {
    fn new() -> Self {
        Self {
            deck_ptr: 0,
            total_vecs: 0,
            sum_key: [ReachKey::default(); MAX_SEATS],
            seat_sum: [0.0; MAX_SEATS],
            norm_key: [ReachKey::default(); MAX_SEATS],
            seat_norm: [[0.0; NUM_CLASSES]; MAX_SEATS],
            cond_key: [ReachKey::default(); MAX_SEATS],
            seat_cond: [[0.0; NUM_CLASSES]; MAX_SEATS],
            bal_key: [ReachKey::default(); MAX_SEATS],
            seat_bal: [[0.0; NUM_CLASSES]; MAX_SEATS],
            cdf_keys: [[ReachKey::default(); SEAT_CDF_SLOTS]; MAX_SEATS],
            cdf_next: [0; MAX_SEATS],
            seat_cdfs: Vec::new(),
            prefix_q2: PrefixPool::new(),
            prefix_q3: PrefixPool::new(),
            prefix_q4: PrefixPool::new(),
            prefix_q5: PrefixPool::new(),
        }
    }

    fn bind_deck(&mut self, packed: &PackedDeck) {
        let ptr = packed as *const PackedDeck as usize;
        if self.deck_ptr != ptr || self.total_vecs != packed.total_vecs {
            self.deck_ptr = ptr;
            self.total_vecs = packed.total_vecs;
            self.cdf_keys = [[ReachKey::default(); SEAT_CDF_SLOTS]; MAX_SEATS];
            self.cdf_next = [0; MAX_SEATS];
            self.seat_cdfs.clear();
            self.prefix_q2 = PrefixPool::new();
            self.prefix_q3 = PrefixPool::new();
            self.prefix_q4 = PrefixPool::new();
            self.prefix_q5 = PrefixPool::new();
        }
    }

    #[inline]
    pub(crate) fn reach_sum(&mut self, q: usize, reach: &[f32], key: ReachKey) -> f64 {
        if self.sum_key[q] != key {
            let s: f32 = reach.iter().sum();
            self.seat_sum[q] = s as f64;
            self.sum_key[q] = key;
        }
        self.seat_sum[q]
    }

    #[inline]
    pub(crate) fn ensure_norm(
        &mut self,
        q: usize,
        reach: &[f32],
        keys: &ReachKeys,
    ) -> (f64, &[f32; NUM_CLASSES]) {
        let s = self.reach_sum(q, reach, keys.reach_key[q]);
        let nk = keys.norm_key[q];
        if self.norm_key[q] != nk {
            let sf = s as f32;
            if sf > 0.0 {
                let dst = &mut self.seat_norm[q];
                for (d, &r) in dst.iter_mut().zip(reach) {
                    *d = r / sf;
                }
                self.norm_key[q] = nk;
            } else {
                self.seat_norm[q].fill(0.0);
                self.norm_key[q] = ReachKey::default();
            }
        }
        (s, &self.seat_norm[q])
    }

    #[inline]
    pub(crate) fn norm_dist(&self, q: usize) -> &[f32; NUM_CLASSES] {
        &self.seat_norm[q]
    }

    #[inline]
    pub(crate) fn seat_has_mass(&self, q: usize) -> bool {
        self.seat_sum[q] > 0.0
    }

    #[inline]
    fn ensure_seat_cdf(
        &mut self,
        packed: &PackedDeck,
        q: usize,
        reach: &[f32],
        keys: &ReachKeys,
    ) -> usize {
        self.ensure_norm(q, reach, keys);
        let key = keys.norm_key[q];
        let base = q * SEAT_CDF_SLOTS;
        if self.cdf_keys[q][0] == key {
            self.cdf_next[q] = 1;
            return base;
        }
        if self.cdf_keys[q][1] == key {
            self.cdf_next[q] = 0;
            return base + 1;
        }
        let sub = self.cdf_next[q] as usize;
        self.cdf_next[q] = (sub ^ 1) as u8;
        self.cdf_keys[q][sub] = key;
        let idx = base + sub;
        packed.fill_seat_cdf(&self.seat_norm[q], &mut self.seat_cdfs[idx]);
        idx
    }

    /// Cached per-seat `removal::conditioned_mass` + exact `reach_chances` product.
    pub(crate) fn reach_chances(
        &mut self,
        p: usize,
        reaches: &[Vec<f32>],
        keys: &ReachKeys,
        chance: &mut [f64; NUM_CLASSES],
    ) -> f64 {
        chance.fill(1.0);
        let mut plain = 1.0f64;
        for (q, reach) in reaches.iter().enumerate() {
            if q == p {
                continue;
            }
            let key = keys.reach_key[q];
            let s = self.reach_sum(q, reach, key);
            plain *= s;
            if self.cond_key[q] != key {
                removal::conditioned_mass(reach, &mut self.seat_cond[q]);
                self.cond_key[q] = key;
            }
            let cm = &self.seat_cond[q];
            for (c, &m) in chance.iter_mut().zip(cm) {
                *c *= m;
            }
        }
        plain
    }

    /// Cached `u[j] = dot(bal[j], norm[q])`, making `icm_pair_odds(q, other)` O(169)
    /// and bit-identical to the uncached O(169^2) formula.
    #[inline]
    pub(crate) fn icm_pair_odds(
        &mut self,
        bal: &[f32],
        w: usize,
        x: usize,
        keys: &ReachKeys,
        reaches: &[Vec<f32>],
    ) -> f64 {
        self.ensure_norm(w, &reaches[w], keys);
        self.ensure_norm(x, &reaches[x], keys);
        let kw = keys.norm_key[w];
        if self.bal_key[w] != kw {
            let a = &self.seat_norm[w];
            let dst = &mut self.seat_bal[w];
            for (j, slot) in dst.iter_mut().enumerate() {
                *slot = dot_f32(&bal[j * NUM_CLASSES..(j + 1) * NUM_CLASSES], a);
            }
            self.bal_key[w] = kw;
        }
        let u = &self.seat_bal[w];
        let b = &self.seat_norm[x];
        let mut total = 0.0f32;
        for j in 0..NUM_CLASSES {
            let db = b[j];
            if db == 0.0 {
                continue;
            }
            total += db * u[j];
        }
        total as f64
    }

    /// Cached exact `f64` multiway equities for the given live opponent seats.
    /// Reuses 2-slot per-seat `SeatCdf`s and depth-ordered `PrefixPool` linear reductions.
    pub(crate) fn multiway_equities(
        &mut self,
        packed: &PackedDeck,
        opp_seats: &[usize],
        reaches: &[Vec<f32>],
        keys: &ReachKeys,
    ) -> [f64; NUM_CLASSES] {
        let m = opp_seats.len();
        debug_assert!(m <= 8);
        if m == 0 {
            return [1.0; NUM_CLASSES];
        }
        self.bind_deck(packed);
        if self.seat_cdfs.len() < MAX_SEATS * SEAT_CDF_SLOTS {
            self.seat_cdfs.resize_with(MAX_SEATS * SEAT_CDF_SLOTS, || {
                SeatCdf::new(packed.total_vecs)
            });
        }

        // Order opponents by (depth_last_modified, seat) so the longest prefix
        // matches adjacent DFS siblings.
        let mut ordered = [(0usize, ReachKey::default(), 0u16, 0usize); 8];
        for (i, &q) in opp_seats.iter().enumerate() {
            let slot = self.ensure_seat_cdf(packed, q, &reaches[q], keys);
            ordered[i] = (q, keys.norm_key[q], keys.depth[q], slot);
        }
        for i in 1..m {
            let mut j = i;
            while j > 0 && (ordered[j].2, ordered[j].0) < (ordered[j - 1].2, ordered[j - 1].0) {
                ordered.swap(j, j - 1);
                j -= 1;
            }
        }
        let mut key_list = [(0usize, ReachKey::default()); 8];
        let mut slot_list = [0usize; 8];
        for i in 0..m {
            key_list[i] = (ordered[i].0, ordered[i].1);
            slot_list[i] = ordered[i].3;
        }

        match m {
            1 => packed.equities_1(&self.seat_cdfs[slot_list[0]]),
            2 => packed.equities_2(&self.seat_cdfs[slot_list[0]], &self.seat_cdfs[slot_list[1]]),
            3 => {
                let (c0, c1) = self.prefix_q2.linear_for(
                    &key_list[..2],
                    &slot_list[..2],
                    &self.seat_cdfs,
                    QUAD_T2,
                    QUAD_W2,
                    packed.total_vecs,
                );
                packed.finish_linear(c0, c1, &self.seat_cdfs[slot_list[2]])
            }
            4..=5 => {
                let (c0, c1) = self.prefix_q3.linear_for(
                    &key_list[..m - 1],
                    &slot_list[..m - 1],
                    &self.seat_cdfs,
                    QUAD_T3,
                    QUAD_W3,
                    packed.total_vecs,
                );
                packed.finish_linear(c0, c1, &self.seat_cdfs[slot_list[m - 1]])
            }
            6..=7 => {
                let (c0, c1) = self.prefix_q4.linear_for(
                    &key_list[..m - 1],
                    &slot_list[..m - 1],
                    &self.seat_cdfs,
                    QUAD_T4,
                    QUAD_W4,
                    packed.total_vecs,
                );
                packed.finish_linear(c0, c1, &self.seat_cdfs[slot_list[m - 1]])
            }
            _ => {
                let (c0, c1) = self.prefix_q5.linear_for(
                    &key_list[..m - 1],
                    &slot_list[..m - 1],
                    &self.seat_cdfs,
                    QUAD_T,
                    QUAD_W,
                    packed.total_vecs,
                );
                packed.finish_linear(c0, c1, &self.seat_cdfs[slot_list[m - 1]])
            }
        }
    }
}

thread_local! {
    static TRAVERSE_SCRATCH: RefCell<TraverseScratch> = RefCell::new(TraverseScratch::new());
}

pub(crate) fn with_traverse_scratch<R>(f: impl FnOnce(&mut TraverseScratch) -> R) -> R {
    TRAVERSE_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        f(&mut guard)
    })
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

impl PackedDeck {
    pub(crate) fn shared() -> Arc<Self> {
        static PACKED: OnceLock<Arc<PackedDeck>> = OnceLock::new();
        PACKED
            .get_or_init(|| Arc::new(Self::from_deck(&CoupledDeck::shared())))
            .clone()
    }

    pub(crate) fn from_deck(deck: &CoupledDeck) -> Self {
        assert_eq!(deck.order.len(), SAMPLES * NUM_CLASSES);
        assert_eq!(deck.lower.len(), SAMPLES * NUM_CLASSES);
        assert_eq!(deck.upper.len(), SAMPLES * NUM_CLASSES);

        let mut samples: Vec<(u16, usize, [u8; NUM_CLASSES])> = Vec::with_capacity(SAMPLES);
        for s in 0..SAMPLES {
            let base = s * NUM_CLASSES;
            let mut map = [0u8; NUM_CLASSES];
            let mut lo = 0usize;
            let mut g = 0usize;
            while lo < NUM_CLASSES {
                let h0 = deck.order[base + lo] as usize;
                let hi = deck.upper[base + h0] as usize;
                for i in lo..hi {
                    let h = deck.order[base + i] as usize;
                    map[h] = g as u8;
                }
                g += 1;
                lo = hi;
            }
            samples.push((g as u16, s, map));
        }
        samples.sort_by_key(|&(g, s, _)| (g, s));

        let mut block_groups = [0u16; SAMPLE_BLOCKS];
        let mut block_off = [0u32; SAMPLE_BLOCKS + 1];
        let mut block_map = vec![[0u8; 4]; SAMPLE_BLOCKS * NUM_CLASSES];
        let mut cursor = 0u32;
        for b in 0..SAMPLE_BLOCKS {
            let s0 = &samples[b * 4];
            let s1 = &samples[b * 4 + 1];
            let s2 = &samples[b * 4 + 2];
            let s3 = &samples[b * 4 + 3];
            let g_max = s0.0.max(s1.0).max(s2.0).max(s3.0);
            block_groups[b] = g_max;
            block_off[b] = cursor;
            cursor += g_max as u32;
            let dst = &mut block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES];
            for (h, slot) in dst.iter_mut().enumerate() {
                *slot = [s0.2[h], s1.2[h], s2.2[h], s3.2[h]];
            }
        }
        block_off[SAMPLE_BLOCKS] = cursor;

        Self {
            block_groups,
            block_off,
            total_vecs: cursor as usize,
            block_map,
        }
    }

    fn fill_seat_cdf(&self, dist: &[f32], out: &mut SeatCdf) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available.
            unsafe { self.fill_seat_cdf_avx2(dist, out) };
            return;
        }
        self.fill_seat_cdf_portable(dist, out);
    }

    fn fill_seat_cdf_portable(&self, dist: &[f32], out: &mut SeatCdf) {
        debug_assert_eq!(out.less.len(), self.total_vecs);
        debug_assert_eq!(out.equal.len(), self.total_vecs);
        let mut nz = [(0u8, 0.0f64); NUM_CLASSES];
        let mut nnz = 0usize;
        for (h, &v) in dist.iter().enumerate().take(NUM_CLASSES) {
            if v != 0.0 {
                nz[nnz] = (h as u8, v as f64);
                nnz += 1;
            }
        }
        let nz = &nz[..nnz];
        let mut eq = [Vec4::default(); NUM_CLASSES];
        for b in 0..SAMPLE_BLOCKS {
            let g_cnt = self.block_groups[b] as usize;
            let off = self.block_off[b] as usize;
            eq[..g_cnt].fill(Vec4::default());
            let map = &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES];
            for &(h, d) in nz {
                // SAFETY: h < NUM_CLASSES and every lane in map[h] < g_cnt <= NUM_CLASSES.
                unsafe {
                    let g = *map.get_unchecked(h as usize);
                    eq.get_unchecked_mut(g[0] as usize).0[0] += d;
                    eq.get_unchecked_mut(g[1] as usize).0[1] += d;
                    eq.get_unchecked_mut(g[2] as usize).0[2] += d;
                    eq.get_unchecked_mut(g[3] as usize).0[3] += d;
                }
            }
            let mut r = [0.0f64; 4];
            for g in 0..g_cnt {
                // SAFETY: g < g_cnt <= NUM_CLASSES and off + g < total_vecs.
                unsafe {
                    let e = eq.get_unchecked(g).0;
                    *out.less.get_unchecked_mut(off + g) = Vec4(r);
                    *out.equal.get_unchecked_mut(off + g) = Vec4(e);
                    for lane in 0..4 {
                        r[lane] += e[lane];
                    }
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn fill_seat_cdf_avx2(&self, dist: &[f32], out: &mut SeatCdf) {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let mut nz = [(0u8, 0.0f64); NUM_CLASSES];
        let mut nnz = 0usize;
        for (h, &v) in dist.iter().enumerate().take(NUM_CLASSES) {
            if v != 0.0 {
                nz[nnz] = (h as u8, v as f64);
                nnz += 1;
            }
        }
        let nz = &nz[..nnz];
        let mut eq = [Vec4::default(); NUM_CLASSES];
        let zero = _mm256_setzero_pd();
        for b in 0..SAMPLE_BLOCKS {
            let g_cnt = self.block_groups[b] as usize;
            let off = self.block_off[b] as usize;
            for g in 0..g_cnt {
                _mm256_store_pd(eq.get_unchecked_mut(g).0.as_mut_ptr(), zero);
            }
            let map = &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES];
            for &(h, d) in nz {
                let g = *map.get_unchecked(h as usize);
                eq.get_unchecked_mut(g[0] as usize).0[0] += d;
                eq.get_unchecked_mut(g[1] as usize).0[1] += d;
                eq.get_unchecked_mut(g[2] as usize).0[2] += d;
                eq.get_unchecked_mut(g[3] as usize).0[3] += d;
            }
            let mut run = zero;
            for g in 0..g_cnt {
                let ev = _mm256_load_pd(eq.get_unchecked(g).0.as_ptr());
                _mm256_store_pd(out.less.get_unchecked_mut(off + g).0.as_mut_ptr(), run);
                _mm256_store_pd(out.equal.get_unchecked_mut(off + g).0.as_mut_ptr(), ev);
                run = _mm256_add_pd(run, ev);
            }
        }
    }

    fn equities_1(&self, c0: &SeatCdf) -> [f64; NUM_CLASSES] {
        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        for b in 0..SAMPLE_BLOCKS {
            let g_cnt = self.block_groups[b] as usize;
            let off = self.block_off[b] as usize;
            for g in 0..g_cnt {
                let l = c0.less[off + g].0;
                let e = c0.equal[off + g].0;
                gv[g] = Vec4([
                    l[0] + 0.5 * e[0],
                    l[1] + 0.5 * e[1],
                    l[2] + 0.5 * e[2],
                    l[3] + 0.5 * e[3],
                ]);
            }
            scatter_block_vec4(
                &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES],
                &gv,
                &mut sums,
            );
        }
        scale_sums(&mut sums);
        sums
    }

    fn equities_2(&self, c0: &SeatCdf, c1: &SeatCdf) -> [f64; NUM_CLASSES] {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available.
            return unsafe { self.equities_2_avx2(c0, c1) };
        }
        self.equities_2_portable(c0, c1)
    }

    fn equities_2_portable(&self, c0: &SeatCdf, c1: &SeatCdf) -> [f64; NUM_CLASSES] {
        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        for b in 0..SAMPLE_BLOCKS {
            let g_cnt = self.block_groups[b] as usize;
            let off = self.block_off[b] as usize;
            for g in 0..g_cnt {
                let l0 = c0.less[off + g].0;
                let e0 = c0.equal[off + g].0;
                let l1 = c1.less[off + g].0;
                let e1 = c1.equal[off + g].0;
                gv[g] = Vec4([
                    (l0[0] + 0.5 * e0[0]) * (l1[0] + 0.5 * e1[0]) + ONE_TWELFTH * (e0[0] * e1[0]),
                    (l0[1] + 0.5 * e0[1]) * (l1[1] + 0.5 * e1[1]) + ONE_TWELFTH * (e0[1] * e1[1]),
                    (l0[2] + 0.5 * e0[2]) * (l1[2] + 0.5 * e1[2]) + ONE_TWELFTH * (e0[2] * e1[2]),
                    (l0[3] + 0.5 * e0[3]) * (l1[3] + 0.5 * e1[3]) + ONE_TWELFTH * (e0[3] * e1[3]),
                ]);
            }
            scatter_block_vec4(
                &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES],
                &gv,
                &mut sums,
            );
        }
        scale_sums(&mut sums);
        sums
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn equities_2_avx2(&self, c0: &SeatCdf, c1: &SeatCdf) -> [f64; NUM_CLASSES] {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        let half = _mm256_set1_pd(0.5);
        let c12 = _mm256_set1_pd(ONE_TWELFTH);
        for b in 0..SAMPLE_BLOCKS {
            let g_cnt = self.block_groups[b] as usize;
            let off = self.block_off[b] as usize;
            for g in 0..g_cnt {
                let idx = off + g;
                let l0 = _mm256_load_pd(c0.less.get_unchecked(idx).0.as_ptr());
                let e0 = _mm256_load_pd(c0.equal.get_unchecked(idx).0.as_ptr());
                let l1 = _mm256_load_pd(c1.less.get_unchecked(idx).0.as_ptr());
                let e1 = _mm256_load_pd(c1.equal.get_unchecked(idx).0.as_ptr());
                let m0 = _mm256_add_pd(l0, _mm256_mul_pd(half, e0));
                let m1 = _mm256_add_pd(l1, _mm256_mul_pd(half, e1));
                let v = _mm256_add_pd(
                    _mm256_mul_pd(m0, m1),
                    _mm256_mul_pd(c12, _mm256_mul_pd(e0, e1)),
                );
                _mm256_store_pd(gv.get_unchecked_mut(g).0.as_mut_ptr(), v);
            }
            scatter_block_vec4_avx2(
                &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES],
                &gv,
                &mut sums,
            );
        }
        scale_sums(&mut sums);
        sums
    }

    fn finish_linear(&self, c0: &[Vec4], c1: &[Vec4], last: &SeatCdf) -> [f64; NUM_CLASSES] {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available.
            return unsafe { self.finish_linear_avx2(c0, c1, last) };
        }
        self.finish_linear_portable(c0, c1, last)
    }

    fn finish_linear_portable(
        &self,
        c0: &[Vec4],
        c1: &[Vec4],
        last: &SeatCdf,
    ) -> [f64; NUM_CLASSES] {
        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        for b in 0..SAMPLE_BLOCKS {
            let g_cnt = self.block_groups[b] as usize;
            let off = self.block_off[b] as usize;
            for (g, slot) in gv.iter_mut().enumerate().take(g_cnt) {
                let idx = off + g;
                let a0 = c0[idx].0;
                let a1 = c1[idx].0;
                let ll = last.less[idx].0;
                let le = last.equal[idx].0;
                *slot = Vec4([
                    a0[0] * ll[0] + a1[0] * le[0],
                    a0[1] * ll[1] + a1[1] * le[1],
                    a0[2] * ll[2] + a1[2] * le[2],
                    a0[3] * ll[3] + a1[3] * le[3],
                ]);
            }
            scatter_block_vec4(
                &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES],
                &gv,
                &mut sums,
            );
        }
        scale_sums(&mut sums);
        sums
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn finish_linear_avx2(
        &self,
        c0: &[Vec4],
        c1: &[Vec4],
        last: &SeatCdf,
    ) -> [f64; NUM_CLASSES] {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        for b in 0..SAMPLE_BLOCKS {
            let g_cnt = self.block_groups[b] as usize;
            let off = self.block_off[b] as usize;
            for g in 0..g_cnt {
                let idx = off + g;
                let a0 = _mm256_load_pd(c0.get_unchecked(idx).0.as_ptr());
                let a1 = _mm256_load_pd(c1.get_unchecked(idx).0.as_ptr());
                let ll = _mm256_load_pd(last.less.get_unchecked(idx).0.as_ptr());
                let le = _mm256_load_pd(last.equal.get_unchecked(idx).0.as_ptr());
                let v = _mm256_add_pd(_mm256_mul_pd(a0, ll), _mm256_mul_pd(a1, le));
                _mm256_store_pd(gv.get_unchecked_mut(g).0.as_mut_ptr(), v);
            }
            scatter_block_vec4_avx2(
                &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES],
                &gv,
                &mut sums,
            );
        }
        scale_sums(&mut sums);
        sums
    }

    fn equities_uncached(&self, opponents: &[Vec<f32>]) -> [f64; NUM_CLASSES] {
        let m = opponents.len();
        assert!(m <= 8);
        if m == 0 {
            return [1.0; NUM_CLASSES];
        }
        let mut cdfs: Vec<SeatCdf> = Vec::with_capacity(m);
        for dist in opponents {
            let mut c = SeatCdf::new(self.total_vecs);
            self.fill_seat_cdf(dist, &mut c);
            cdfs.push(c);
        }
        match m {
            1 => self.equities_1(&cdfs[0]),
            2 => self.equities_2(&cdfs[0], &cdfs[1]),
            3 => self.equities_slice::<2>(&cdfs, QUAD_T2, QUAD_W2),
            4..=5 => self.equities_slice::<3>(&cdfs, QUAD_T3, QUAD_W3),
            6..=7 => self.equities_slice::<4>(&cdfs, QUAD_T4, QUAD_W4),
            _ => self.equities_slice::<5>(&cdfs, QUAD_T, QUAD_W),
        }
    }

    fn equities_slice<const Q: usize>(
        &self,
        cdfs: &[SeatCdf],
        points: [f64; Q],
        weights: [f64; Q],
    ) -> [f64; NUM_CLASSES] {
        let mut prefix: [Vec<Vec4>; Q] =
            std::array::from_fn(|_| vec![Vec4::default(); self.total_vecs]);
        init_prefix_pair::<Q>(&cdfs[0], &cdfs[1], &mut prefix, points, self.total_vecs);
        for c in &cdfs[2..cdfs.len() - 1] {
            mul_prefix_in_place::<Q>(&mut prefix, c, points, self.total_vecs);
        }
        let mut c0 = vec![Vec4::default(); self.total_vecs];
        let mut c1 = vec![Vec4::default(); self.total_vecs];
        reduce_prefix_linear::<Q>(&prefix, &mut c0, &mut c1, points, weights, self.total_vecs);
        self.finish_linear(&c0, &c1, &cdfs[cdfs.len() - 1])
    }
}

#[inline(always)]
fn scatter_block_vec4(map: &[[u8; 4]], gv: &[Vec4; NUM_CLASSES], sums: &mut [f64; NUM_CLASSES]) {
    for h in 0..NUM_CLASSES {
        // SAFETY: h < NUM_CLASSES and every lane in map[h] < NUM_CLASSES.
        unsafe {
            let g = *map.get_unchecked(h);
            let s01 = gv.get_unchecked(g[0] as usize).0[0] + gv.get_unchecked(g[1] as usize).0[1];
            let s23 = gv.get_unchecked(g[2] as usize).0[2] + gv.get_unchecked(g[3] as usize).0[3];
            *sums.get_unchecked_mut(h) += s01 + s23;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn scatter_block_vec4_avx2(
    map: &[[u8; 4]],
    gv: &[Vec4; NUM_CLASSES],
    sums: &mut [f64; NUM_CLASSES],
) {
    for h in 0..NUM_CLASSES {
        let g = *map.get_unchecked(h);
        let s01 = gv.get_unchecked(g[0] as usize).0[0] + gv.get_unchecked(g[1] as usize).0[1];
        let s23 = gv.get_unchecked(g[2] as usize).0[2] + gv.get_unchecked(g[3] as usize).0[3];
        *sums.get_unchecked_mut(h) += s01 + s23;
    }
}

#[inline]
fn scale_sums(sums: &mut [f64; NUM_CLASSES]) {
    let inv = 1.0 / (SAMPLES as f64);
    for x in sums.iter_mut() {
        *x *= inv;
    }
}

fn init_prefix_pair<const Q: usize>(
    c0: &SeatCdf,
    c1: &SeatCdf,
    dst: &mut [Vec<Vec4>; Q],
    points: [f64; Q],
    len: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available.
        unsafe { init_prefix_pair_avx2::<Q>(c0, c1, dst, points, len) };
        return;
    }
    for i in 0..len {
        let l0 = c0.less[i].0;
        let e0 = c0.equal[i].0;
        let l1 = c1.less[i].0;
        let e1 = c1.equal[i].0;
        for k in 0..Q {
            let t = points[k];
            let mut out = [0.0f64; 4];
            for lane in 0..4 {
                out[lane] = (l0[lane] + t * e0[lane]) * (l1[lane] + t * e1[lane]);
            }
            dst[k][i] = Vec4(out);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn init_prefix_pair_avx2<const Q: usize>(
    c0: &SeatCdf,
    c1: &SeatCdf,
    dst: &mut [Vec<Vec4>; Q],
    points: [f64; Q],
    len: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut vt = [_mm256_setzero_pd(); Q];
    for k in 0..Q {
        vt[k] = _mm256_set1_pd(points[k]);
    }
    for i in 0..len {
        let l0 = _mm256_load_pd(c0.less.get_unchecked(i).0.as_ptr());
        let e0 = _mm256_load_pd(c0.equal.get_unchecked(i).0.as_ptr());
        let l1 = _mm256_load_pd(c1.less.get_unchecked(i).0.as_ptr());
        let e1 = _mm256_load_pd(c1.equal.get_unchecked(i).0.as_ptr());
        for k in 0..Q {
            let f0 = _mm256_add_pd(l0, _mm256_mul_pd(vt[k], e0));
            let f1 = _mm256_add_pd(l1, _mm256_mul_pd(vt[k], e1));
            _mm256_store_pd(
                dst[k].get_unchecked_mut(i).0.as_mut_ptr(),
                _mm256_mul_pd(f0, f1),
            );
        }
    }
}

fn mul_prefix_step<const Q: usize>(
    src: &[Vec<Vec4>; Q],
    c: &SeatCdf,
    dst: &mut [Vec<Vec4>; Q],
    points: [f64; Q],
    len: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available.
        unsafe { mul_prefix_step_avx2::<Q>(src, c, dst, points, len) };
        return;
    }
    for i in 0..len {
        let l = c.less[i].0;
        let e = c.equal[i].0;
        for k in 0..Q {
            let t = points[k];
            let sv = src[k][i].0;
            let mut out = [0.0f64; 4];
            for lane in 0..4 {
                out[lane] = sv[lane] * (l[lane] + t * e[lane]);
            }
            dst[k][i] = Vec4(out);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn mul_prefix_step_avx2<const Q: usize>(
    src: &[Vec<Vec4>; Q],
    c: &SeatCdf,
    dst: &mut [Vec<Vec4>; Q],
    points: [f64; Q],
    len: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut vt = [_mm256_setzero_pd(); Q];
    for k in 0..Q {
        vt[k] = _mm256_set1_pd(points[k]);
    }
    for i in 0..len {
        let l = _mm256_load_pd(c.less.get_unchecked(i).0.as_ptr());
        let e = _mm256_load_pd(c.equal.get_unchecked(i).0.as_ptr());
        for k in 0..Q {
            let sv = _mm256_load_pd(src[k].get_unchecked(i).0.as_ptr());
            let f = _mm256_add_pd(l, _mm256_mul_pd(vt[k], e));
            _mm256_store_pd(
                dst[k].get_unchecked_mut(i).0.as_mut_ptr(),
                _mm256_mul_pd(sv, f),
            );
        }
    }
}

fn mul_prefix_in_place<const Q: usize>(
    buf: &mut [Vec<Vec4>; Q],
    c: &SeatCdf,
    points: [f64; Q],
    len: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available.
        unsafe { mul_prefix_in_place_avx2::<Q>(buf, c, points, len) };
        return;
    }
    for i in 0..len {
        let l = c.less[i].0;
        let e = c.equal[i].0;
        for k in 0..Q {
            let t = points[k];
            let slot = &mut buf[k][i].0;
            for lane in 0..4 {
                slot[lane] *= l[lane] + t * e[lane];
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn mul_prefix_in_place_avx2<const Q: usize>(
    buf: &mut [Vec<Vec4>; Q],
    c: &SeatCdf,
    points: [f64; Q],
    len: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut vt = [_mm256_setzero_pd(); Q];
    for k in 0..Q {
        vt[k] = _mm256_set1_pd(points[k]);
    }
    for i in 0..len {
        let l = _mm256_load_pd(c.less.get_unchecked(i).0.as_ptr());
        let e = _mm256_load_pd(c.equal.get_unchecked(i).0.as_ptr());
        for k in 0..Q {
            let ptr = buf[k].get_unchecked_mut(i).0.as_mut_ptr();
            let sv = _mm256_load_pd(ptr);
            let f = _mm256_add_pd(l, _mm256_mul_pd(vt[k], e));
            _mm256_store_pd(ptr, _mm256_mul_pd(sv, f));
        }
    }
}

fn reduce_prefix_linear<const Q: usize>(
    prod: &[Vec<Vec4>; Q],
    c0: &mut [Vec4],
    c1: &mut [Vec4],
    points: [f64; Q],
    weights: [f64; Q],
    len: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available.
        unsafe { reduce_prefix_linear_avx2::<Q>(prod, c0, c1, points, weights, len) };
        return;
    }
    for i in 0..len {
        let mut a0 = [0.0f64; 4];
        let mut a1 = [0.0f64; 4];
        for k in 0..Q {
            let wk = weights[k];
            let wtk = wk * points[k];
            let pv = prod[k][i].0;
            for lane in 0..4 {
                a0[lane] += wk * pv[lane];
                a1[lane] += wtk * pv[lane];
            }
        }
        c0[i] = Vec4(a0);
        c1[i] = Vec4(a1);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn reduce_prefix_linear_avx2<const Q: usize>(
    prod: &[Vec<Vec4>; Q],
    c0: &mut [Vec4],
    c1: &mut [Vec4],
    points: [f64; Q],
    weights: [f64; Q],
    len: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut vw = [_mm256_setzero_pd(); Q];
    let mut vwt = [_mm256_setzero_pd(); Q];
    for k in 0..Q {
        vw[k] = _mm256_set1_pd(weights[k]);
        vwt[k] = _mm256_set1_pd(weights[k] * points[k]);
    }
    for i in 0..len {
        let mut a0 = _mm256_setzero_pd();
        let mut a1 = _mm256_setzero_pd();
        for k in 0..Q {
            let pv = _mm256_load_pd(prod[k].get_unchecked(i).0.as_ptr());
            a0 = _mm256_add_pd(a0, _mm256_mul_pd(vw[k], pv));
            a1 = _mm256_add_pd(a1, _mm256_mul_pd(vwt[k], pv));
        }
        _mm256_store_pd(c0.get_unchecked_mut(i).0.as_mut_ptr(), a0);
        _mm256_store_pd(c1.get_unchecked_mut(i).0.as_mut_ptr(), a1);
    }
}

impl CoupledDeck {
    pub fn shared() -> Arc<Self> {
        static TABLE: OnceLock<Arc<CoupledDeck>> = OnceLock::new();
        TABLE.get_or_init(|| Arc::new(Self::build())).clone()
    }

    fn build() -> Self {
        let mut combos = vec![Vec::new(); NUM_CLASSES];
        for a in 0..52u8 {
            for b in a + 1..52u8 {
                combos[class_index(a / 4, b / 4, a % 4 == b % 4)].push([a, b]);
            }
        }
        let mut rng = Rng(90210);
        let mut out = Self {
            order: vec![],
            lower: vec![0; SAMPLES * NUM_CLASSES],
            upper: vec![0; SAMPLES * NUM_CLASSES],
        };
        for sample in 0..SAMPLES {
            let mut deck: Vec<u8> = (0..52).collect();
            for i in (1..52).rev() {
                let j = rng.next() as usize % (i + 1);
                deck.swap(i, j);
            }
            let mut ranks = [0u32; NUM_CLASSES];
            for h in 0..NUM_CLASSES {
                let c = combos[h][rng.next() as usize % combos[h].len()];
                let mut cards = [c[0], c[1], 0, 0, 0, 0, 0];
                let mut i = 2;
                for &card in &deck {
                    if card != c[0] && card != c[1] {
                        cards[i] = card;
                        i += 1;
                        if i == 7 {
                            break;
                        }
                    }
                }
                ranks[h] = evaluate7(&cards);
            }
            let mut order: Vec<usize> = (0..NUM_CLASSES).collect();
            order.sort_by_key(|&h| (ranks[h], h));
            let mut lo = 0;
            while lo < NUM_CLASSES {
                let mut hi = lo + 1;
                while hi < NUM_CLASSES && ranks[order[hi]] == ranks[order[lo]] {
                    hi += 1;
                }
                for &h in &order[lo..hi] {
                    out.lower[sample * NUM_CLASSES + h] = lo as u32;
                    out.upper[sample * NUM_CLASSES + h] = hi as u32;
                }
                lo = hi;
            }
            out.order.extend(order.into_iter().map(|h| h as u32));
        }
        out
    }

    /// All hero classes against normalized independent opponent class weights.
    /// Integrating product(less + t*equal) splits any tied pot exactly.
    /// Use the smallest Gauss rule exact for the number of opponents. This
    /// preserves the latent game and f64 arithmetic, not bitwise rounding.
    pub fn equities(&self, opponents: &[Vec<f32>]) -> [f64; NUM_CLASSES] {
        assert!(opponents.len() <= 8);
        let shared = Self::shared();
        if std::ptr::eq(self, &*shared) {
            PackedDeck::shared().equities_uncached(opponents)
        } else {
            PackedDeck::from_deck(self).equities_uncached(opponents)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preflop::{
        equity::{class_prob, EquityTable},
        PreflopConfig, PreflopSolver,
    };

    impl CoupledDeck {
        /// All hero classes against normalized independent opponent class weights.
        /// Integrating product(less + t*equal) splits any tied pot exactly. Five
        /// Gauss points integrate degree <=8 (up to nine seats), without sampling ties.
        fn old_five_point_equities(&self, opponents: &[Vec<f32>]) -> [f64; NUM_CLASSES] {
            assert!(opponents.len() <= 8);
            let mut sums = [0.0; NUM_CLASSES];
            let mut cdfs = [[0.0f64; NUM_CLASSES + 1]; 8];
            for sample in 0..SAMPLES {
                let base = sample * NUM_CLASSES;
                for (q, dist) in opponents.iter().enumerate() {
                    for i in 0..NUM_CLASSES {
                        cdfs[q][i + 1] = cdfs[q][i] + dist[self.order[base + i] as usize] as f64;
                    }
                }
                for h in 0..NUM_CLASSES {
                    let lo = self.lower[base + h] as usize;
                    let hi = self.upper[base + h] as usize;
                    let mut values = [1.0; 5];
                    for cdf in &cdfs[..opponents.len()] {
                        let less = cdf[lo];
                        let equal = cdf[hi] - less;
                        for k in 0..5 {
                            values[k] *= less + QUAD_T[k] * equal;
                        }
                    }
                    sums[h] += values.iter().zip(QUAD_W).map(|(v, w)| v * w).sum::<f64>();
                }
            }
            for x in &mut sums {
                *x /= SAMPLES as f64;
            }
            sums
        }
    }

    fn assert_rule_matches_old(table: &CoupledDeck, opponents: &[Vec<f32>], label: &str) {
        let actual = table.equities(opponents);
        let expected = table.old_five_point_equities(opponents);
        for h in 0..NUM_CLASSES {
            assert!(
                actual[h].is_finite() && (actual[h] - expected[h]).abs() < 2e-12,
                "{label}, opponents {}, hand {h}: {} vs {}",
                opponents.len(),
                actual[h],
                expected[h]
            );
        }
    }

    // Exact dyadic normalization avoids f32 normalization error obscuring the
    // quadrature comparison. Every dense hand has positive probability.
    fn quadrature_test_range(q: usize, sparse: bool) -> Vec<f32> {
        let mut dist = vec![0.0; NUM_CLASSES];
        if sparse {
            dist[(q * 17) % NUM_CLASSES] = 0.5;
            dist[(q * 17 + 53) % NUM_CLASSES] = 0.25;
            dist[(q * 17 + 107) % NUM_CLASSES] = 0.25;
        } else {
            for i in 0..NUM_CLASSES {
                dist[(i + q * 17) % NUM_CLASSES] = if i < 87 { 2.0 / 256.0 } else { 1.0 / 256.0 };
            }
        }
        dist
    }

    #[test]
    fn smallest_quadrature_matches_original_five_points_for_all_counts() {
        let table = CoupledDeck::shared();
        for n in 0..=8 {
            for sparse in [false, true] {
                let opponents: Vec<Vec<f32>> =
                    (0..n).map(|q| quadrature_test_range(q, sparse)).collect();
                assert_rule_matches_old(
                    &table,
                    &opponents,
                    if sparse { "sparse" } else { "dense" },
                );
            }
            // Every opponent holds the same class; its corresponding hero
            // class ties on every particle and must receive 1/(n+1).
            let mut same = vec![0.0; NUM_CLASSES];
            same[168] = 1.0;
            let opponents = vec![same; n];
            assert_rule_matches_old(&table, &opponents, "same-class ties");
            assert!((table.equities(&opponents)[168] - 1.0 / (n + 1) as f64).abs() < 2e-12);
        }
    }

    #[test]
    fn smallest_quadrature_handles_all_tied_and_grouped_rank_particles() {
        // Synthetic rank tables isolate tie splitting from card generation.
        // Keep all 1024 particles and all169 hero classes; do not use a reduced
        // sample test that might conceal a final averaging regression.
        for group_width in [NUM_CLASSES, 13] {
            let mut table = CoupledDeck {
                order: vec![],
                lower: vec![],
                upper: vec![],
            };
            for _ in 0..SAMPLES {
                for h in 0..NUM_CLASSES {
                    table.order.push(h as u32);
                    table.lower.push((h / group_width * group_width) as u32);
                    table
                        .upper
                        .push(((h / group_width + 1) * group_width).min(NUM_CLASSES) as u32);
                }
            }
            for n in 0..=8 {
                let opponents: Vec<Vec<f32>> = (0..n)
                    .map(|q| quadrature_test_range(q, q % 2 == 0))
                    .collect();
                assert_rule_matches_old(&table, &opponents, "synthetic tie groups");
                if group_width == NUM_CLASSES {
                    let expected = 1.0 / (n + 1) as f64;
                    assert!(table
                        .equities(&opponents)
                        .iter()
                        .all(|&x| (x - expected).abs() < 2e-12));
                }
            }
        }
    }

    #[test]
    fn coupled_payoffs_flow_through_cfr_and_charge_rake_once() {
        let cfg = PreflopConfig {
            bb_ante: 0.0,
            splash: 0.0,
            leaf_net: None,
            leaf_net_3p: None,
            leaf_net_icm: None,
            card_removal: false,
            limper_extra: 0.0,
            caller_extra: 0.0,
            raise_mults_oop: None,
            fourbet_mults_oop: None,
            utg_straddle: false,
            straddle: None,
            positions: vec!["BTN".into(), "SB".into(), "BB".into()],
            stack: 4.0,
            stacks: None,
            posts: vec![0.0, 0.5, 1.0],
            ante: 0.0,
            limp: true,
            open_raises: vec![],
            raise_mults: vec![],
            max_raises: 1,
            add_allin: true,
            allin_threshold: 0.85,
            rake_pct: 5.0,
            rake_cap: 1.0,
            no_flop_no_drop: true,
            rake_threebet: false,
            realization: "raw".into(),
            call_only_seats: vec![],
            open_raises_by_seat: None,
            fourbet_mults: None,
            fourbet_mults_by_seat: None,
            raise_mults_by_seat: None,
            icm: None,
        };
        let mut s = PreflopSolver::new(cfg, Arc::new(EquityTable::build(8))).unwrap();
        assert_eq!(s.multiway_equity_model(), MODEL);
        let weights: Vec<Vec<f32>> = (0..3)
            .map(|p| {
                (0..169)
                    .map(|h| class_prob(h) * ((h + p * 17) % 23 + 1) as f32 / 25.0)
                    .collect()
            })
            .collect();
        let probability: f64 = weights
            .iter()
            .map(|w| w.iter().sum::<f32>() as f64)
            .product();
        for (node, nd) in
            s.nodes.iter().enumerate().filter(|(_, nd)| {
                nd.kind == super::super::KIND_POT_SHARE && nd.live.count_ones() == 3
            })
        {
            let mut total = 0.0;
            for p in 0..3 {
                let mut values = [0.0; 169];
                s.terminal_value(node, p, &weights, &mut values);
                total += values
                    .iter()
                    .zip(&weights[p])
                    .map(|(v, w)| *v as f64 * *w as f64)
                    .sum::<f64>();
            }
            assert!(
                (total + probability * s.rake_of(nd.pot)).abs() < 1e-6,
                "{total}"
            );
        }
        for _ in 0..30 {
            s.iterate();
        }
        assert!(s.set_multiway_equity_model("legacy_product").is_err());
        let evs = s.evs();
        assert!(evs.iter().all(|v| v.is_finite()));
        assert!(evs.iter().sum::<f64>() <= 1e-5);
        assert!(s.br_gaps().iter().all(|g| g.is_finite() && *g >= -1e-6));
    }

    #[test]
    fn joint_pot_conservation_and_ties() {
        let table = CoupledDeck::shared();
        for n in [3, 4, 9] {
            let weights: Vec<Vec<f32>> = (0..n)
                .map(|p| {
                    let mut w: Vec<f32> = (0..NUM_CLASSES)
                        .map(|h| ((h * (p + 3) + 17) % 59) as f32)
                        .collect();
                    let total: f32 = w.iter().sum();
                    for x in &mut w {
                        *x /= total;
                    }
                    w
                })
                .collect();
            let pot: f64 = (0..n)
                .map(|p| {
                    let others = weights
                        .iter()
                        .enumerate()
                        .filter(|(q, _)| *q != p)
                        .map(|(_, w)| w.clone())
                        .collect::<Vec<_>>();
                    table
                        .equities(&others)
                        .iter()
                        .zip(&weights[p])
                        .map(|(e, w)| e * *w as f64)
                        .sum::<f64>()
                })
                .sum();
            assert!((pot - 1.0).abs() < 1e-6, "{n} players: {pot}");
            let mut same = vec![0.0; NUM_CLASSES];
            same[168] = 1.0;
            assert!((table.equities(&vec![same; n - 1])[168] - 1.0 / n as f64).abs() < 1e-12);
        }
    }
}

#[cfg(all(test, feature = "preflop-research"))]
mod sampled_rank_inventory {
    use std::collections::BTreeSet;

    use super::*;
    fn count(keys: &[(u32, u32)], width: usize) -> usize {
        keys.chunks(width)
            .map(|chunk| chunk.iter().copied().collect::<BTreeSet<_>>().len())
            .sum()
    }
    #[test]
    #[ignore = "D13 immutable sampled-rank export"]
    fn export_fixed_rank_groups() {
        let distinct: Vec<_> = (0..169).map(|i| (i, i + 1)).collect();
        assert_eq!(count(&distinct, 169), 169);
        assert_eq!(count(&distinct, 32), 169);
        let equal = vec![(0, 169); 169];
        assert_eq!(count(&equal, 169), 1);
        assert_eq!(count(&equal, 32), 6);
        let boundary: Vec<_> = (0..169)
            .map(|i| {
                if (30..35).contains(&i) {
                    (30, 35)
                } else {
                    (i, i + 1)
                }
            })
            .collect();
        assert_eq!(count(&boundary, 169), 165);
        assert_eq!(count(&boundary, 32), 166);
        let deck = CoupledDeck::shared();
        let mut rows = Vec::new();
        for sample in 0..SAMPLES {
            let base = sample * NUM_CLASSES;
            let order = &deck.order[base..base + NUM_CLASSES];
            assert_eq!(
                order.iter().copied().collect::<BTreeSet<_>>(),
                (0..169).collect()
            );
            let keys: Vec<_> = (0..NUM_CLASSES)
                .map(|h| (deck.lower[base + h], deck.upper[base + h]))
                .collect();
            let mut at = 0usize;
            while at < NUM_CLASSES {
                let h = order[at] as usize;
                let (lo, hi) = keys[h];
                assert_eq!(lo as usize, at);
                assert!(hi > lo && hi <= 169);
                for &h in &order[lo as usize..hi as usize] {
                    assert_eq!(keys[h as usize], (lo, hi));
                }
                at = hi as usize;
            }
            rows.push(serde_json::json!({"sample":sample,"global_groups":count(&keys,169),"warp_groups":count(&keys,32)}));
        }
        let path = std::env::var("PREFLOP_GPU_RANK_INVENTORY_OUTPUT").unwrap();
        assert!(!std::path::Path::new(&path).exists());
        let out = serde_json::json!({"model":MODEL,"samples":SAMPLES,"classes":NUM_CLASSES,
            "order":deck.order,"lower":deck.lower,"upper":deck.upper,"rows":rows});
        std::fs::write(&path, serde_json::to_vec(&out).unwrap()).unwrap();
        println!("D13 static table exported: {path}");
    }
}
