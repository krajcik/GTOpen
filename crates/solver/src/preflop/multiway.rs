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
const SEAT_CDF_SLOTS: usize = 4;
const SHALLOW_PREFIX_DEPTH: u16 = 5;
pub const ROTATION_WINDOW_STEP: usize = 32;
pub const ROTATION_WINDOWS: usize = SAMPLES / ROTATION_WINDOW_STEP;
const BLOCKS_PER_WINDOW_STEP: usize = ROTATION_WINDOW_STEP / 4;

/// Contiguous (modulo `SAMPLE_BLOCKS`) window of 4-sample blocks used during a
/// traversal pass. `SampleWindow::FULL` covers all 1,024 canonical deals;
/// rotating windows match `gpu/sample_rotation.rs` (`WINDOW_STEP = 32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SampleWindow {
    pub(crate) start_block: u16,
    pub(crate) num_blocks: u16,
}

impl SampleWindow {
    pub(crate) const FULL: Self = Self {
        start_block: 0,
        num_blocks: SAMPLE_BLOCKS as u16,
    };

    /// Same SplitMix64 window schedule as `gpu/sample_rotation.rs::window_index`.
    #[inline]
    pub(crate) fn from_rotation(seed: u64, round: u32, seat: usize, samples: u32) -> Self {
        let mut z = seed
            .wrapping_add(
                ((round as u64) << 8 | (seat as u64 & 0xff)).wrapping_mul(0x9e3779b97f4a7c15),
            )
            .wrapping_add(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        let w = ((z ^ (z >> 31)) % ROTATION_WINDOWS as u64) as usize;
        Self::from_window_index(w, samples)
    }

    #[inline]
    pub(crate) fn from_window_index(window_idx: usize, samples: u32) -> Self {
        debug_assert!(window_idx < ROTATION_WINDOWS);
        debug_assert!(
            samples > 0
                && (samples as usize) <= SAMPLES
                && (samples as usize).is_multiple_of(ROTATION_WINDOW_STEP)
        );
        Self {
            start_block: (window_idx * BLOCKS_PER_WINDOW_STEP) as u16,
            num_blocks: (samples as usize / 4) as u16,
        }
    }

    #[inline]
    pub(crate) fn samples(self) -> usize {
        self.num_blocks as usize * 4
    }

    #[inline]
    pub(crate) fn block_ranges(self) -> [std::ops::Range<usize>; 2] {
        let s = self.start_block as usize;
        let n = self.num_blocks as usize;
        if s + n <= SAMPLE_BLOCKS {
            [s..s + n, 0..0]
        } else {
            [s..SAMPLE_BLOCKS, 0..(s + n - SAMPLE_BLOCKS)]
        }
    }
}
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
    id: u64,
    block_groups: [u16; SAMPLE_BLOCKS],
    block_off: [u32; SAMPLE_BLOCKS + 1],
    pub(crate) total_vecs: usize,
    /// `[b * NUM_CLASSES + h]` holds `[g0, g1, g2, g3]` for the four particles
    /// in block `b`.
    block_map: Vec<[u8; 4]>,
}

/// Cache-line-aligned `(less, equal)` pair for one rank group across 4 particles
/// (exactly 64 bytes = 1 cache line so both vectors stream in a single fetch).
#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct CdfPair {
    less: Vec4,
    equal: Vec4,
}

/// Cache-line-aligned linear reduction coefficients `(c0, c1)` for `finish_linear`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct LinPair {
    c0: Vec4,
    c1: Vec4,
}

/// One opponent's `(less, equal)` rank-group CDFs across all 1024 particles,
/// packed in 64-byte cache-line [`CdfPair`] entries with exact per-block
/// `first_nz` zero-prefix bounds (for `g < first_nz[b]`, both `less` and `equal`
/// are identically `+0.0` across all 4 lanes).
struct SeatCdf {
    pairs: Vec<CdfPair>,
    first_nz: [u8; SAMPLE_BLOCKS],
}

impl SeatCdf {
    fn new(total_vecs: usize) -> Self {
        Self {
            pairs: vec![CdfPair::default(); total_vecs],
            first_nz: [0; SAMPLE_BLOCKS],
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
    pub(super) seat_pass: [u64; MAX_SEATS],
    pub(crate) reach_key: [ReachKey; MAX_SEATS],
    pub(crate) norm_key: [ReachKey; MAX_SEATS],
    pub(crate) depth: [u16; MAX_SEATS],
    pub(crate) sample_window: SampleWindow,
}

static NEXT_PASS_ID: AtomicU64 = AtomicU64::new(1);

impl ReachKeys {
    pub(crate) fn new_pass(n: usize) -> Self {
        let pass = NEXT_PASS_ID.fetch_add(1, Ordering::Relaxed);
        let mut seat_pass = [0u64; MAX_SEATS];
        let mut reach_key = [ReachKey::default(); MAX_SEATS];
        let mut norm_key = [ReachKey::default(); MAX_SEATS];
        for q in 0..n {
            seat_pass[q] = pass;
            let k = ReachKey { pass, node: 0 };
            reach_key[q] = k;
            norm_key[q] = k;
        }
        Self {
            seat_pass,
            reach_key,
            norm_key,
            depth: [0; MAX_SEATS],
            sample_window: SampleWindow::FULL,
        }
    }

    /// Allocate one fresh pass ID per seat so unaffected seats keep their
    /// cached normalized distributions, `SeatCdf`, `BAL * norm`, and
    /// `PrefixPool` entries across alternating traversers in one iteration.
    pub(crate) fn next_seat_passes(n: usize) -> [u64; MAX_SEATS] {
        let base = NEXT_PASS_ID.fetch_add(n as u64, Ordering::Relaxed);
        let mut passes = [0u64; MAX_SEATS];
        for (q, slot) in passes.iter_mut().enumerate().take(n) {
            *slot = base + q as u64;
        }
        passes
    }

    #[cfg(test)]
    pub(crate) fn from_seat_passes(n: usize, passes: &[u64; MAX_SEATS]) -> Self {
        let mut reach_key = [ReachKey::default(); MAX_SEATS];
        let mut norm_key = [ReachKey::default(); MAX_SEATS];
        for q in 0..n {
            let k = ReachKey {
                pass: passes[q],
                node: 0,
            };
            reach_key[q] = k;
            norm_key[q] = k;
        }
        Self {
            seat_pass: *passes,
            reach_key,
            norm_key,
            depth: [0; MAX_SEATS],
            sample_window: SampleWindow::FULL,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn bump_seat_pass(passes: &mut [u64; MAX_SEATS], seat: usize) {
        passes[seat] = NEXT_PASS_ID.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn child_key(pass: u64, child_node: usize) -> ReachKey {
        ReachKey {
            pass,
            node: (child_node as u32) + 1,
        }
    }

    #[inline]
    pub(crate) fn set_child(
        &mut self,
        seat: usize,
        child_node: usize,
        next_depth: u16,
        preserve_norm: bool,
    ) {
        let k = Self::child_key(self.seat_pass[seat], child_node);
        self.reach_key[seat] = k;
        if !preserve_norm {
            self.norm_key[seat] = k;
            self.depth[seat] = next_depth;
        }
    }
}

struct PrefixLevel<const Q: usize> {
    prod: Vec<[Vec4; Q]>,
    lin: Vec<LinPair>,
    first_nz: [u8; SAMPLE_BLOCKS],
    lin_ready: bool,
}

impl<const Q: usize> PrefixLevel<Q> {
    fn new(total_vecs: usize) -> Self {
        Self {
            prod: vec![[Vec4::default(); Q]; total_vecs],
            lin: Vec::new(),
            first_nz: [0; SAMPLE_BLOCKS],
            lin_ready: false,
        }
    }

    #[inline]
    fn ensure_lin(&mut self, total_vecs: usize) {
        if self.lin.len() < total_vecs {
            self.lin.resize(total_vecs, LinPair::default());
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

    /// Evaluate multiway equities with shallow-prefix caching (`depth <= SHALLOW_PREFIX_DEPTH`)
    /// and zero-write L1-fused tail multiplication for deep opponent seats.
    #[allow(clippy::too_many_arguments)]
    fn eval(
        &mut self,
        packed: &PackedDeck,
        opps: &[(usize, ReachKey)],
        depths: &[u16],
        slots: &[usize],
        cdfs: &[SeatCdf],
        points: [f64; Q],
        weights: [f64; Q],
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        let m = opps.len();
        debug_assert!((3..=8).contains(&m));
        let prefix_max = m - 1;
        let matched = (0..self.len.min(prefix_max))
            .take_while(|&i| self.keys[i] == opps[i])
            .count();

        if matched == prefix_max {
            let lvl = &mut self.levels[prefix_max - 2];
            if !lvl.lin_ready {
                lvl.ensure_lin(packed.total_vecs);
                reduce_prefix_linear::<Q>(
                    packed,
                    &lvl.prod,
                    &lvl.first_nz,
                    &mut lvl.lin,
                    points,
                    weights,
                    window,
                );
                lvl.lin_ready = true;
            }
            return packed.finish_linear(&lvl.lin, &lvl.first_nz, &cdfs[slots[m - 1]], window);
        }

        let shallow_end = (0..prefix_max)
            .take_while(|&i| depths[i] <= SHALLOW_PREFIX_DEPTH)
            .count();

        let base = if shallow_end >= 2 && shallow_end > matched {
            self.ensure_levels(shallow_end - 1, packed.total_vecs);
            let mut filled = if matched >= 2 {
                matched
            } else {
                let lvl0 = &mut self.levels[0];
                init_prefix_pair::<Q>(
                    packed,
                    &cdfs[slots[0]],
                    &cdfs[slots[1]],
                    &mut lvl0.prod,
                    &mut lvl0.first_nz,
                    points,
                    window,
                );
                lvl0.lin_ready = false;
                2
            };
            while filled < shallow_end {
                let (prev_slice, next_slice) = self.levels.split_at_mut(filled - 1);
                let prev = &prev_slice[filled - 2];
                let dst = &mut next_slice[0];
                mul_prefix_step::<Q>(
                    packed,
                    &prev.prod,
                    &prev.first_nz,
                    &cdfs[slots[filled]],
                    &mut dst.prod,
                    &mut dst.first_nz,
                    points,
                    window,
                );
                dst.lin_ready = false;
                filled += 1;
            }
            self.keys[..shallow_end].copy_from_slice(&opps[..shallow_end]);
            self.len = shallow_end;
            shallow_end
        } else if matched >= 2 {
            matched
        } else {
            0
        };

        if base == prefix_max {
            let lvl = &mut self.levels[prefix_max - 2];
            if !lvl.lin_ready {
                lvl.ensure_lin(packed.total_vecs);
                reduce_prefix_linear::<Q>(
                    packed,
                    &lvl.prod,
                    &lvl.first_nz,
                    &mut lvl.lin,
                    points,
                    weights,
                    window,
                );
                lvl.lin_ready = true;
            }
            return packed.finish_linear(&lvl.lin, &lvl.first_nz, &cdfs[slots[m - 1]], window);
        }

        if base >= 2 {
            let mut tail: [&SeatCdf; 8] = [&cdfs[slots[0]]; 8];
            let tail_len = m - base;
            for i in 0..tail_len {
                tail[i] = &cdfs[slots[base + i]];
            }
            let lvl = &self.levels[base - 2];
            return packed.finish_from_prod::<Q>(
                &lvl.prod,
                &lvl.first_nz,
                &tail[..tail_len],
                points,
                weights,
                window,
            );
        }

        if m == 3 && Q == 2 {
            return packed.equities_3_fused(
                &cdfs[slots[0]],
                &cdfs[slots[1]],
                &cdfs[slots[2]],
                window,
            );
        }
        let mut all: [&SeatCdf; 8] = [&cdfs[slots[0]]; 8];
        for i in 0..m {
            all[i] = &cdfs[slots[i]];
        }
        packed.equities_direct::<Q>(&all[..m], points, weights, window)
    }
}

/// Per-thread scratch & lazy DFS cache borrowed ONLY inside `terminal_value_cached`
/// (never across recursive calls or Rayon fan-outs).
pub(crate) struct TraverseScratch {
    deck_id: u64,
    // A bounded ring per opponent count and reduction path. A-B-A ranges
    // recur across different betting histories, including after seat updates.
    equities: [EquityRing; 16],
    active_window: SampleWindow,
    sum_key: [ReachKey; MAX_SEATS],
    seat_sum: [f64; MAX_SEATS],
    norm_key: [ReachKey; MAX_SEATS],
    seat_norm: [[f32; NUM_CLASSES]; MAX_SEATS],
    cond_keys: [[ReachKey; SEAT_CDF_SLOTS]; MAX_SEATS],
    cond_next: [u8; MAX_SEATS],
    seat_cond: Box<[[[f64; NUM_CLASSES]; SEAT_CDF_SLOTS]; MAX_SEATS]>,
    bal_keys: [[ReachKey; SEAT_CDF_SLOTS]; MAX_SEATS],
    bal_next: [u8; MAX_SEATS],
    pair_odds: [[PairOdds; MAX_SEATS]; MAX_SEATS],
    seat_bal: Box<[[[f32; NUM_CLASSES]; SEAT_CDF_SLOTS]; MAX_SEATS]>,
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

#[derive(Default)]
struct PairOdds {
    keys: [ReachKey; 2],
    value: f64,
}

#[derive(Default)]
struct EquityRing {
    entries: Vec<EquityMemo>,
    next: usize,
}

struct EquityMemo {
    ranges: Vec<[f32; NUM_CLASSES]>,
    value: [f64; NUM_CLASSES],
}

impl TraverseScratch {
    fn new() -> Self {
        Self {
            deck_id: 0,
            equities: Default::default(),
            active_window: SampleWindow::FULL,
            sum_key: [ReachKey::default(); MAX_SEATS],
            seat_sum: [0.0; MAX_SEATS],
            norm_key: [ReachKey::default(); MAX_SEATS],
            seat_norm: [[0.0; NUM_CLASSES]; MAX_SEATS],
            cond_keys: [[ReachKey::default(); SEAT_CDF_SLOTS]; MAX_SEATS],
            cond_next: [0; MAX_SEATS],
            seat_cond: Box::new([[[0.0; NUM_CLASSES]; SEAT_CDF_SLOTS]; MAX_SEATS]),
            bal_keys: [[ReachKey::default(); SEAT_CDF_SLOTS]; MAX_SEATS],
            bal_next: [0; MAX_SEATS],
            pair_odds: Default::default(),
            seat_bal: Box::new([[[0.0; NUM_CLASSES]; SEAT_CDF_SLOTS]; MAX_SEATS]),
            cdf_keys: [[ReachKey::default(); SEAT_CDF_SLOTS]; MAX_SEATS],
            cdf_next: [0; MAX_SEATS],
            seat_cdfs: Vec::new(),
            prefix_q2: PrefixPool::new(),
            prefix_q3: PrefixPool::new(),
            prefix_q4: PrefixPool::new(),
            prefix_q5: PrefixPool::new(),
        }
    }

    fn bind_deck(&mut self, packed: &PackedDeck, window: SampleWindow) {
        // A newly allocated deck can reuse the previous deck's address.
        if self.deck_id != packed.id || self.active_window != window {
            self.equities = Default::default();
        }
        if self.deck_id != packed.id {
            self.deck_id = packed.id;
            self.cdf_keys = [[ReachKey::default(); SEAT_CDF_SLOTS]; MAX_SEATS];
            self.cdf_next = [0; MAX_SEATS];
            self.seat_cdfs.clear();
            self.prefix_q2 = PrefixPool::new();
            self.prefix_q3 = PrefixPool::new();
            self.prefix_q4 = PrefixPool::new();
            self.prefix_q5 = PrefixPool::new();
            self.active_window = window;
        } else if self.active_window != window {
            self.cdf_keys = [[ReachKey::default(); SEAT_CDF_SLOTS]; MAX_SEATS];
            self.cdf_next = [0; MAX_SEATS];
            self.prefix_q2.len = 0;
            self.prefix_q3.len = 0;
            self.prefix_q4.len = 0;
            self.prefix_q5.len = 0;
            self.active_window = window;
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
    fn ensure_seat_cdf(&mut self, packed: &PackedDeck, q: usize, keys: &ReachKeys) -> usize {
        let key = keys.norm_key[q];
        let base = q * SEAT_CDF_SLOTS;
        if let Some(sub) = self.cdf_keys[q].iter().position(|&k| k == key) {
            return base + sub;
        }
        let sub = self.cdf_next[q] as usize;
        self.cdf_next[q] = ((sub + 1) % SEAT_CDF_SLOTS) as u8;
        self.cdf_keys[q][sub] = key;
        let idx = base + sub;
        packed.fill_seat_cdf(
            &self.seat_norm[q],
            keys.sample_window,
            &mut self.seat_cdfs[idx],
        );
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
            let sub = match self.cond_keys[q].iter().position(|&k| k == key) {
                Some(s) => s,
                None => {
                    let s = self.cond_next[q] as usize;
                    self.cond_next[q] = ((s + 1) % SEAT_CDF_SLOTS) as u8;
                    self.cond_keys[q][s] = key;
                    removal::conditioned_mass(reach, &mut self.seat_cond[q][s]);
                    s
                }
            };
            let cm = &self.seat_cond[q][sub];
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
        // Cache directed pairs only: reversing the dot product need not
        // round like 1 - r. Pass IDs also isolate different ICM tables.
        let pair = [keys.norm_key[w], keys.norm_key[x]];
        let hit = &self.pair_odds[w][x];
        if hit.keys == pair {
            return hit.value;
        }
        self.ensure_norm(w, &reaches[w], keys);
        self.ensure_norm(x, &reaches[x], keys);
        let kw = keys.norm_key[w];
        let sub = match self.bal_keys[w].iter().position(|&k| k == kw) {
            Some(s) => s,
            None => {
                let s = self.bal_next[w] as usize;
                self.bal_next[w] = ((s + 1) % SEAT_CDF_SLOTS) as u8;
                self.bal_keys[w][s] = kw;
                let a = &self.seat_norm[w];
                let dst = &mut self.seat_bal[w][s];
                for (j, entry) in dst.iter_mut().enumerate() {
                    *entry = dot_f32(&bal[j * NUM_CLASSES..(j + 1) * NUM_CLASSES], a);
                }
                s
            }
        };
        let u = &self.seat_bal[w][sub];
        let b = &self.seat_norm[x];
        let mut total = 0.0f32;
        for j in 0..NUM_CLASSES {
            let db = b[j];
            if db == 0.0 {
                continue;
            }
            total += db * u[j];
        }
        let value = total as f64;
        self.pair_odds[w][x] = PairOdds { keys: pair, value };
        value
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
        let window = keys.sample_window;
        self.bind_deck(packed, window);
        if self.seat_cdfs.len() < MAX_SEATS * SEAT_CDF_SLOTS {
            self.seat_cdfs.resize_with(MAX_SEATS * SEAT_CDF_SLOTS, || {
                SeatCdf::new(packed.total_vecs)
            });
        }

        // Order opponents by (depth_last_modified, seat) so the longest prefix
        // matches adjacent DFS siblings.
        let mut ordered = [(0usize, ReachKey::default(), 0u16); 8];
        for (i, &q) in opp_seats.iter().enumerate() {
            self.ensure_norm(q, &reaches[q], keys);
            ordered[i] = (q, keys.norm_key[q], keys.depth[q]);
        }
        for i in 1..m {
            let mut j = i;
            while j > 0 && (ordered[j].2, ordered[j].0) < (ordered[j - 1].2, ordered[j - 1].0) {
                ordered.swap(j, j - 1);
                j -= 1;
            }
        }
        // Keep the linear prefix reduction separate from the direct tail:
        // even equivalent products need the same floating-point order.
        let linear = m >= 3 && ordered[m - 2].2 <= SHALLOW_PREFIX_DEPTH;
        let index = 2 * (m - 1) + usize::from(linear);
        let ranges = || ordered[..m].iter().map(|&(q, _, _)| &self.seat_norm[q]);
        for hit in &self.equities[index].entries {
            if hit.ranges.iter().eq(ranges()) {
                return hit.value;
            }
        }
        #[cfg(test)]
        super::checkpoint_tests::observe_equity();
        let mut key_list = [(0usize, ReachKey::default()); 8];
        let mut depth_list = [0u16; 8];
        let mut slot_list = [0usize; 8];
        for i in 0..m {
            key_list[i] = (ordered[i].0, ordered[i].1);
            depth_list[i] = ordered[i].2;
            slot_list[i] = self.ensure_seat_cdf(packed, ordered[i].0, keys);
        }

        let value = match m {
            1 => packed.equities_1(&self.seat_cdfs[slot_list[0]], window),
            2 => packed.equities_2(
                &self.seat_cdfs[slot_list[0]],
                &self.seat_cdfs[slot_list[1]],
                window,
            ),
            3 => self.prefix_q2.eval(
                packed,
                &key_list[..3],
                &depth_list[..3],
                &slot_list[..3],
                &self.seat_cdfs,
                QUAD_T2,
                QUAD_W2,
                window,
            ),
            4..=5 => self.prefix_q3.eval(
                packed,
                &key_list[..m],
                &depth_list[..m],
                &slot_list[..m],
                &self.seat_cdfs,
                QUAD_T3,
                QUAD_W3,
                window,
            ),
            6..=7 => self.prefix_q4.eval(
                packed,
                &key_list[..m],
                &depth_list[..m],
                &slot_list[..m],
                &self.seat_cdfs,
                QUAD_T4,
                QUAD_W4,
                window,
            ),
            _ => self.prefix_q5.eval(
                packed,
                &key_list[..m],
                &depth_list[..m],
                &slot_list[..m],
                &self.seat_cdfs,
                QUAD_T,
                QUAD_W,
                window,
            ),
        };
        // Reuse the range buffers after filling the ring. Never reuse an
        // equity on reach keys alone or reorder a floating-point product.
        const SLOTS: usize = 8;
        let ring = &mut self.equities[index];
        if ring.entries.len() < SLOTS {
            ring.entries.push(EquityMemo {
                ranges: Vec::with_capacity(m),
                value,
            });
        }
        let memo = &mut ring.entries[ring.next];
        ring.next = (ring.next + 1) % SLOTS;
        memo.ranges.clear();
        memo.ranges
            .extend(ordered[..m].iter().map(|&(q, _, _)| self.seat_norm[q]));
        memo.value = value;
        value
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
    pub(crate) fn shared_ref() -> &'static Self {
        static PACKED: OnceLock<PackedDeck> = OnceLock::new();
        PACKED.get_or_init(|| Self::from_deck(&CoupledDeck::shared()))
    }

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
        // Sort within each 32-sample rotation step so every 32-sample window
        // preserves the exact canonical deal set of `gpu/sample_rotation.rs`
        // while keeping dense 4-sample packing (<2% padding).
        for chunk in samples.as_chunks_mut::<ROTATION_WINDOW_STEP>().0 {
            chunk.sort_by_key(|&(g, s, _)| (g, s));
        }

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

        static NEXT_DECK: AtomicU64 = AtomicU64::new(1);
        Self {
            id: NEXT_DECK.fetch_add(1, Ordering::Relaxed),
            block_groups,
            block_off,
            total_vecs: cursor as usize,
            block_map,
        }
    }

    fn fill_seat_cdf(&self, dist: &[f32], window: SampleWindow, out: &mut SeatCdf) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available.
            unsafe { self.fill_seat_cdf_avx2(dist, window, out) };
            return;
        }
        self.fill_seat_cdf_portable(dist, window, out);
    }

    fn fill_seat_cdf_portable(&self, dist: &[f32], window: SampleWindow, out: &mut SeatCdf) {
        debug_assert_eq!(out.pairs.len(), self.total_vecs);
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
        for range in window.block_ranges() {
            for b in range {
                let g_cnt = self.block_groups[b] as usize;
                let off = self.block_off[b] as usize;
                eq[..g_cnt].fill(Vec4::default());
                let map = &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES];
                let mut first = g_cnt;
                for &(h, d) in nz {
                    // SAFETY: h < NUM_CLASSES and every lane in map[h] < g_cnt <= NUM_CLASSES.
                    unsafe {
                        let g = *map.get_unchecked(h as usize);
                        let g0 = g[0] as usize;
                        let g1 = g[1] as usize;
                        let g2 = g[2] as usize;
                        let g3 = g[3] as usize;
                        first = first.min(g0.min(g1).min(g2.min(g3)));
                        eq.get_unchecked_mut(g0).0[0] += d;
                        eq.get_unchecked_mut(g1).0[1] += d;
                        eq.get_unchecked_mut(g2).0[2] += d;
                        eq.get_unchecked_mut(g3).0[3] += d;
                    }
                }
                out.first_nz[b] = first as u8;
                let mut r = [0.0f64; 4];
                for g in first..g_cnt {
                    // SAFETY: g < g_cnt <= NUM_CLASSES and off + g < total_vecs.
                    unsafe {
                        let e = eq.get_unchecked(g).0;
                        *out.pairs.get_unchecked_mut(off + g) = CdfPair {
                            less: Vec4(r),
                            equal: Vec4(e),
                        };
                        for lane in 0..4 {
                            r[lane] += e[lane];
                        }
                    }
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn fill_seat_cdf_avx2(&self, dist: &[f32], window: SampleWindow, out: &mut SeatCdf) {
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
        for range in window.block_ranges() {
            for b in range {
                let g_cnt = self.block_groups[b] as usize;
                let off = self.block_off[b] as usize;
                for g in 0..g_cnt {
                    _mm256_store_pd(eq.get_unchecked_mut(g).0.as_mut_ptr(), zero);
                }
                let map = &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES];
                let mut first = g_cnt;
                for &(h, d) in nz {
                    let g = *map.get_unchecked(h as usize);
                    let g0 = g[0] as usize;
                    let g1 = g[1] as usize;
                    let g2 = g[2] as usize;
                    let g3 = g[3] as usize;
                    first = first.min(g0.min(g1).min(g2.min(g3)));
                    eq.get_unchecked_mut(g0).0[0] += d;
                    eq.get_unchecked_mut(g1).0[1] += d;
                    eq.get_unchecked_mut(g2).0[2] += d;
                    eq.get_unchecked_mut(g3).0[3] += d;
                }
                out.first_nz[b] = first as u8;
                let mut run = zero;
                for g in first..g_cnt {
                    let ev = _mm256_load_pd(eq.get_unchecked(g).0.as_ptr());
                    let dst = out.pairs.get_unchecked_mut(off + g);
                    _mm256_store_pd(dst.less.0.as_mut_ptr(), run);
                    _mm256_store_pd(dst.equal.0.as_mut_ptr(), ev);
                    run = _mm256_add_pd(run, ev);
                }
            }
        }
    }

    fn equities_1(&self, c0: &SeatCdf, window: SampleWindow) -> [f64; NUM_CLASSES] {
        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        for range in window.block_ranges() {
            for b in range {
                let g_cnt = self.block_groups[b] as usize;
                let g_start = c0.first_nz[b] as usize;
                if g_start >= g_cnt {
                    continue;
                }
                if g_start > 0 {
                    gv[..g_start].fill(Vec4::default());
                }
                let off = self.block_off[b] as usize;
                for g in g_start..g_cnt {
                    let p0 = &c0.pairs[off + g];
                    let l = p0.less.0;
                    let e = p0.equal.0;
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
        }
        scale_sums(&mut sums, window.samples());
        sums
    }

    fn equities_2(&self, c0: &SeatCdf, c1: &SeatCdf, window: SampleWindow) -> [f64; NUM_CLASSES] {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA are available.
            return unsafe { self.equities_2_avx2_fma(c0, c1, window) };
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available.
            return unsafe { self.equities_2_avx2(c0, c1, window) };
        }
        self.equities_2_portable(c0, c1, window)
    }

    fn equities_2_portable(
        &self,
        c0: &SeatCdf,
        c1: &SeatCdf,
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        for range in window.block_ranges() {
            for b in range {
                let g_cnt = self.block_groups[b] as usize;
                let g_start = c0.first_nz[b].max(c1.first_nz[b]) as usize;
                if g_start >= g_cnt {
                    continue;
                }
                if g_start > 0 {
                    gv[..g_start].fill(Vec4::default());
                }
                let off = self.block_off[b] as usize;
                for g in g_start..g_cnt {
                    let p0 = &c0.pairs[off + g];
                    let p1 = &c1.pairs[off + g];
                    let l0 = p0.less.0;
                    let e0 = p0.equal.0;
                    let l1 = p1.less.0;
                    let e1 = p1.equal.0;
                    gv[g] = Vec4([
                        (l0[0] + 0.5 * e0[0]) * (l1[0] + 0.5 * e1[0])
                            + ONE_TWELFTH * (e0[0] * e1[0]),
                        (l0[1] + 0.5 * e0[1]) * (l1[1] + 0.5 * e1[1])
                            + ONE_TWELFTH * (e0[1] * e1[1]),
                        (l0[2] + 0.5 * e0[2]) * (l1[2] + 0.5 * e1[2])
                            + ONE_TWELFTH * (e0[2] * e1[2]),
                        (l0[3] + 0.5 * e0[3]) * (l1[3] + 0.5 * e1[3])
                            + ONE_TWELFTH * (e0[3] * e1[3]),
                    ]);
                }
                scatter_block_vec4(
                    &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES],
                    &gv,
                    &mut sums,
                );
            }
        }
        scale_sums(&mut sums, window.samples());
        sums
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn equities_2_avx2(
        &self,
        c0: &SeatCdf,
        c1: &SeatCdf,
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        let zero = _mm256_setzero_pd();
        let half = _mm256_set1_pd(0.5);
        let c12 = _mm256_set1_pd(ONE_TWELFTH);
        for range in window.block_ranges() {
            for b in range {
                let g_cnt = self.block_groups[b] as usize;
                let g_start = c0.first_nz[b].max(c1.first_nz[b]) as usize;
                if g_start >= g_cnt {
                    continue;
                }
                for g in 0..g_start {
                    _mm256_store_pd(gv.get_unchecked_mut(g).0.as_mut_ptr(), zero);
                }
                let off = self.block_off[b] as usize;
                for g in g_start..g_cnt {
                    let idx = off + g;
                    let p0 = c0.pairs.get_unchecked(idx);
                    let p1 = c1.pairs.get_unchecked(idx);
                    let l0 = _mm256_load_pd(p0.less.0.as_ptr());
                    let e0 = _mm256_load_pd(p0.equal.0.as_ptr());
                    let l1 = _mm256_load_pd(p1.less.0.as_ptr());
                    let e1 = _mm256_load_pd(p1.equal.0.as_ptr());
                    let a0 = _mm256_add_pd(l0, _mm256_mul_pd(half, e0));
                    let a1 = _mm256_add_pd(l1, _mm256_mul_pd(half, e1));
                    let v = _mm256_add_pd(
                        _mm256_mul_pd(a0, a1),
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
        }
        scale_sums(&mut sums, window.samples());
        sums
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn equities_2_avx2_fma(
        &self,
        c0: &SeatCdf,
        c1: &SeatCdf,
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        let zero = _mm256_setzero_pd();
        let half = _mm256_set1_pd(0.5);
        let c12 = _mm256_set1_pd(ONE_TWELFTH);
        for range in window.block_ranges() {
            for b in range {
                let g_cnt = self.block_groups[b] as usize;
                let g_start = c0.first_nz[b].max(c1.first_nz[b]) as usize;
                if g_start >= g_cnt {
                    continue;
                }
                for g in 0..g_start {
                    _mm256_store_pd(gv.get_unchecked_mut(g).0.as_mut_ptr(), zero);
                }
                let off = self.block_off[b] as usize;
                for g in g_start..g_cnt {
                    let idx = off + g;
                    let p0 = c0.pairs.get_unchecked(idx);
                    let p1 = c1.pairs.get_unchecked(idx);
                    let l0 = _mm256_load_pd(p0.less.0.as_ptr());
                    let e0 = _mm256_load_pd(p0.equal.0.as_ptr());
                    let l1 = _mm256_load_pd(p1.less.0.as_ptr());
                    let e1 = _mm256_load_pd(p1.equal.0.as_ptr());
                    let a0 = _mm256_fmadd_pd(half, e0, l0);
                    let a1 = _mm256_fmadd_pd(half, e1, l1);
                    let v = _mm256_fmadd_pd(c12, _mm256_mul_pd(e0, e1), _mm256_mul_pd(a0, a1));
                    _mm256_store_pd(gv.get_unchecked_mut(g).0.as_mut_ptr(), v);
                }
                scatter_block_vec4_avx2(
                    &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES],
                    &gv,
                    &mut sums,
                );
            }
        }
        scale_sums(&mut sums, window.samples());
        sums
    }

    fn finish_linear(
        &self,
        lin: &[LinPair],
        lin_fnz: &[u8; SAMPLE_BLOCKS],
        last: &SeatCdf,
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA are available.
            return unsafe { self.finish_linear_avx2_fma(lin, lin_fnz, last, window) };
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available.
            return unsafe { self.finish_linear_avx2(lin, lin_fnz, last, window) };
        }
        self.finish_linear_portable(lin, lin_fnz, last, window)
    }

    fn finish_linear_portable(
        &self,
        lin: &[LinPair],
        lin_fnz: &[u8; SAMPLE_BLOCKS],
        last: &SeatCdf,
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        for range in window.block_ranges() {
            for b in range {
                let g_cnt = self.block_groups[b] as usize;
                let g_start = lin_fnz[b].max(last.first_nz[b]) as usize;
                if g_start >= g_cnt {
                    continue;
                }
                if g_start > 0 {
                    gv[..g_start].fill(Vec4::default());
                }
                let off = self.block_off[b] as usize;
                for (g, slot) in gv.iter_mut().enumerate().take(g_cnt).skip(g_start) {
                    let idx = off + g;
                    let lp = &lin[idx];
                    let cp = &last.pairs[idx];
                    let a0 = lp.c0.0;
                    let a1 = lp.c1.0;
                    let ll = cp.less.0;
                    let le = cp.equal.0;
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
        }
        scale_sums(&mut sums, window.samples());
        sums
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn finish_linear_avx2(
        &self,
        lin: &[LinPair],
        lin_fnz: &[u8; SAMPLE_BLOCKS],
        last: &SeatCdf,
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        let zero = _mm256_setzero_pd();
        for range in window.block_ranges() {
            for b in range {
                let g_cnt = self.block_groups[b] as usize;
                let g_start = lin_fnz[b].max(last.first_nz[b]) as usize;
                if g_start >= g_cnt {
                    continue;
                }
                for g in 0..g_start {
                    _mm256_store_pd(gv.get_unchecked_mut(g).0.as_mut_ptr(), zero);
                }
                let off = self.block_off[b] as usize;
                for g in g_start..g_cnt {
                    let idx = off + g;
                    let lp = lin.get_unchecked(idx);
                    let cp = last.pairs.get_unchecked(idx);
                    let a0 = _mm256_load_pd(lp.c0.0.as_ptr());
                    let a1 = _mm256_load_pd(lp.c1.0.as_ptr());
                    let ll = _mm256_load_pd(cp.less.0.as_ptr());
                    let le = _mm256_load_pd(cp.equal.0.as_ptr());
                    let v = _mm256_add_pd(_mm256_mul_pd(a0, ll), _mm256_mul_pd(a1, le));
                    _mm256_store_pd(gv.get_unchecked_mut(g).0.as_mut_ptr(), v);
                }
                scatter_block_vec4_avx2(
                    &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES],
                    &gv,
                    &mut sums,
                );
            }
        }
        scale_sums(&mut sums, window.samples());
        sums
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn finish_linear_avx2_fma(
        &self,
        lin: &[LinPair],
        lin_fnz: &[u8; SAMPLE_BLOCKS],
        last: &SeatCdf,
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        let zero = _mm256_setzero_pd();
        for range in window.block_ranges() {
            for b in range {
                let g_cnt = self.block_groups[b] as usize;
                let g_start = lin_fnz[b].max(last.first_nz[b]) as usize;
                if g_start >= g_cnt {
                    continue;
                }
                for g in 0..g_start {
                    _mm256_store_pd(gv.get_unchecked_mut(g).0.as_mut_ptr(), zero);
                }
                let off = self.block_off[b] as usize;
                for g in g_start..g_cnt {
                    let idx = off + g;
                    let lp = lin.get_unchecked(idx);
                    let cp = last.pairs.get_unchecked(idx);
                    let a0 = _mm256_load_pd(lp.c0.0.as_ptr());
                    let a1 = _mm256_load_pd(lp.c1.0.as_ptr());
                    let ll = _mm256_load_pd(cp.less.0.as_ptr());
                    let le = _mm256_load_pd(cp.equal.0.as_ptr());
                    let v = _mm256_fmadd_pd(a1, le, _mm256_mul_pd(a0, ll));
                    _mm256_store_pd(gv.get_unchecked_mut(g).0.as_mut_ptr(), v);
                }
                scatter_block_vec4_avx2(
                    &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES],
                    &gv,
                    &mut sums,
                );
            }
        }
        scale_sums(&mut sums, window.samples());
        sums
    }

    fn equities_3_fused(
        &self,
        c0: &SeatCdf,
        c1: &SeatCdf,
        c2: &SeatCdf,
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA are available.
            return unsafe { self.equities_3_fused_avx2_fma(c0, c1, c2, window) };
        }
        self.equities_direct::<2>(&[c0, c1, c2], QUAD_T2, QUAD_W2, window)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn equities_3_fused_avx2_fma(
        &self,
        c0: &SeatCdf,
        c1: &SeatCdf,
        c2: &SeatCdf,
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        let zero = _mm256_setzero_pd();
        let t0 = _mm256_set1_pd(QUAD_T2[0]);
        let t1 = _mm256_set1_pd(QUAD_T2[1]);
        let half = _mm256_set1_pd(0.5);
        for range in window.block_ranges() {
            for b in range {
                let g_cnt = self.block_groups[b] as usize;
                let g_start = c0.first_nz[b].max(c1.first_nz[b]).max(c2.first_nz[b]) as usize;
                if g_start >= g_cnt {
                    continue;
                }
                for g in 0..g_start {
                    _mm256_store_pd(gv.get_unchecked_mut(g).0.as_mut_ptr(), zero);
                }
                let off = self.block_off[b] as usize;
                for g in g_start..g_cnt {
                    let idx = off + g;
                    let cp0 = c0.pairs.get_unchecked(idx);
                    let cp1 = c1.pairs.get_unchecked(idx);
                    let cp2 = c2.pairs.get_unchecked(idx);
                    let l0 = _mm256_load_pd(cp0.less.0.as_ptr());
                    let e0 = _mm256_load_pd(cp0.equal.0.as_ptr());
                    let l1 = _mm256_load_pd(cp1.less.0.as_ptr());
                    let e1 = _mm256_load_pd(cp1.equal.0.as_ptr());
                    let l2 = _mm256_load_pd(cp2.less.0.as_ptr());
                    let e2 = _mm256_load_pd(cp2.equal.0.as_ptr());
                    let p0 = _mm256_mul_pd(
                        _mm256_mul_pd(_mm256_fmadd_pd(t0, e0, l0), _mm256_fmadd_pd(t0, e1, l1)),
                        _mm256_fmadd_pd(t0, e2, l2),
                    );
                    let p1 = _mm256_mul_pd(
                        _mm256_mul_pd(_mm256_fmadd_pd(t1, e0, l0), _mm256_fmadd_pd(t1, e1, l1)),
                        _mm256_fmadd_pd(t1, e2, l2),
                    );
                    let v = _mm256_mul_pd(half, _mm256_add_pd(p0, p1));
                    _mm256_store_pd(gv.get_unchecked_mut(g).0.as_mut_ptr(), v);
                }
                scatter_block_vec4_avx2(
                    &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES],
                    &gv,
                    &mut sums,
                );
            }
        }
        scale_sums(&mut sums, window.samples());
        sums
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_from_prod<const Q: usize>(
        &self,
        prod: &[[Vec4; Q]],
        prod_fnz: &[u8; SAMPLE_BLOCKS],
        tail: &[&SeatCdf],
        points: [f64; Q],
        weights: [f64; Q],
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA are available.
            return unsafe {
                self.finish_from_prod_avx2_fma::<Q>(prod, prod_fnz, tail, points, weights, window)
            };
        }
        self.finish_from_prod_portable::<Q>(prod, prod_fnz, tail, points, weights, window)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_from_prod_portable<const Q: usize>(
        &self,
        prod: &[[Vec4; Q]],
        prod_fnz: &[u8; SAMPLE_BLOCKS],
        tail: &[&SeatCdf],
        points: [f64; Q],
        weights: [f64; Q],
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        for range in window.block_ranges() {
            for b in range {
                let g_cnt = self.block_groups[b] as usize;
                let mut g_start = prod_fnz[b];
                for c in tail {
                    g_start = g_start.max(c.first_nz[b]);
                }
                let g_start = g_start as usize;
                if g_start >= g_cnt {
                    continue;
                }
                if g_start > 0 {
                    gv[..g_start].fill(Vec4::default());
                }
                let off = self.block_off[b] as usize;
                for (g, slot) in gv.iter_mut().enumerate().take(g_cnt).skip(g_start) {
                    let idx = off + g;
                    let pr = &prod[idx];
                    let mut p = [[0.0f64; 4]; Q];
                    for k in 0..Q {
                        p[k] = pr[k].0;
                    }
                    for c in tail {
                        let cp = &c.pairs[idx];
                        let l = cp.less.0;
                        let e = cp.equal.0;
                        for k in 0..Q {
                            let t = points[k];
                            for lane in 0..4 {
                                p[k][lane] *= l[lane] + t * e[lane];
                            }
                        }
                    }
                    let mut acc = [0.0f64; 4];
                    for k in 0..Q {
                        let w = weights[k];
                        for lane in 0..4 {
                            acc[lane] += w * p[k][lane];
                        }
                    }
                    *slot = Vec4(acc);
                }
                scatter_block_vec4(
                    &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES],
                    &gv,
                    &mut sums,
                );
            }
        }
        scale_sums(&mut sums, window.samples());
        sums
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn finish_from_prod_avx2_fma<const Q: usize>(
        &self,
        prod: &[[Vec4; Q]],
        prod_fnz: &[u8; SAMPLE_BLOCKS],
        tail: &[&SeatCdf],
        points: [f64; Q],
        weights: [f64; Q],
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        let zero = _mm256_setzero_pd();
        let mut vt = [zero; Q];
        let mut vw = [zero; Q];
        for k in 0..Q {
            vt[k] = _mm256_set1_pd(points[k]);
            vw[k] = _mm256_set1_pd(weights[k]);
        }
        for range in window.block_ranges() {
            for b in range {
                let g_cnt = self.block_groups[b] as usize;
                let mut g_start = prod_fnz[b];
                for c in tail {
                    g_start = g_start.max(c.first_nz[b]);
                }
                let g_start = g_start as usize;
                if g_start >= g_cnt {
                    continue;
                }
                for g in 0..g_start {
                    _mm256_store_pd(gv.get_unchecked_mut(g).0.as_mut_ptr(), zero);
                }
                let off = self.block_off[b] as usize;
                for g in g_start..g_cnt {
                    let idx = off + g;
                    let pr = prod.get_unchecked(idx);
                    let mut p = [zero; Q];
                    for (k, slot) in p.iter_mut().enumerate() {
                        *slot = _mm256_load_pd(pr.get_unchecked(k).0.as_ptr());
                    }
                    for c in tail {
                        let cp = c.pairs.get_unchecked(idx);
                        let l = _mm256_load_pd(cp.less.0.as_ptr());
                        let e = _mm256_load_pd(cp.equal.0.as_ptr());
                        for k in 0..Q {
                            p[k] = _mm256_mul_pd(p[k], _mm256_fmadd_pd(vt[k], e, l));
                        }
                    }
                    let mut acc = _mm256_mul_pd(vw[0], p[0]);
                    for k in 1..Q {
                        acc = _mm256_fmadd_pd(vw[k], p[k], acc);
                    }
                    _mm256_store_pd(gv.get_unchecked_mut(g).0.as_mut_ptr(), acc);
                }
                scatter_block_vec4_avx2(
                    &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES],
                    &gv,
                    &mut sums,
                );
            }
        }
        scale_sums(&mut sums, window.samples());
        sums
    }

    fn equities_direct<const Q: usize>(
        &self,
        cdfs: &[&SeatCdf],
        points: [f64; Q],
        weights: [f64; Q],
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA are available.
            return unsafe { self.equities_direct_avx2_fma::<Q>(cdfs, points, weights, window) };
        }
        self.equities_direct_portable::<Q>(cdfs, points, weights, window)
    }

    fn equities_direct_portable<const Q: usize>(
        &self,
        cdfs: &[&SeatCdf],
        points: [f64; Q],
        weights: [f64; Q],
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        for range in window.block_ranges() {
            for b in range {
                let g_cnt = self.block_groups[b] as usize;
                let mut g_start = 0u8;
                for c in cdfs {
                    g_start = g_start.max(c.first_nz[b]);
                }
                let g_start = g_start as usize;
                if g_start >= g_cnt {
                    continue;
                }
                if g_start > 0 {
                    gv[..g_start].fill(Vec4::default());
                }
                let off = self.block_off[b] as usize;
                for (g, slot) in gv.iter_mut().enumerate().take(g_cnt).skip(g_start) {
                    let idx = off + g;
                    let cp0 = &cdfs[0].pairs[idx];
                    let l0 = cp0.less.0;
                    let e0 = cp0.equal.0;
                    let mut p = [[0.0f64; 4]; Q];
                    for k in 0..Q {
                        let t = points[k];
                        for lane in 0..4 {
                            p[k][lane] = l0[lane] + t * e0[lane];
                        }
                    }
                    for c in &cdfs[1..] {
                        let cp = &c.pairs[idx];
                        let l = cp.less.0;
                        let e = cp.equal.0;
                        for k in 0..Q {
                            let t = points[k];
                            for lane in 0..4 {
                                p[k][lane] *= l[lane] + t * e[lane];
                            }
                        }
                    }
                    let mut acc = [0.0f64; 4];
                    for k in 0..Q {
                        let w = weights[k];
                        for lane in 0..4 {
                            acc[lane] += w * p[k][lane];
                        }
                    }
                    *slot = Vec4(acc);
                }
                scatter_block_vec4(
                    &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES],
                    &gv,
                    &mut sums,
                );
            }
        }
        scale_sums(&mut sums, window.samples());
        sums
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn equities_direct_avx2_fma<const Q: usize>(
        &self,
        cdfs: &[&SeatCdf],
        points: [f64; Q],
        weights: [f64; Q],
        window: SampleWindow,
    ) -> [f64; NUM_CLASSES] {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let mut sums = [0.0f64; NUM_CLASSES];
        let mut gv = [Vec4::default(); NUM_CLASSES];
        let zero = _mm256_setzero_pd();
        let mut vt = [zero; Q];
        let mut vw = [zero; Q];
        for k in 0..Q {
            vt[k] = _mm256_set1_pd(points[k]);
            vw[k] = _mm256_set1_pd(weights[k]);
        }
        let first = cdfs[0];
        let rest = &cdfs[1..];
        for range in window.block_ranges() {
            for b in range {
                let g_cnt = self.block_groups[b] as usize;
                let mut g_start = first.first_nz[b];
                for c in rest {
                    g_start = g_start.max(c.first_nz[b]);
                }
                let g_start = g_start as usize;
                if g_start >= g_cnt {
                    continue;
                }
                for g in 0..g_start {
                    _mm256_store_pd(gv.get_unchecked_mut(g).0.as_mut_ptr(), zero);
                }
                let off = self.block_off[b] as usize;
                for g in g_start..g_cnt {
                    let idx = off + g;
                    let cp0 = first.pairs.get_unchecked(idx);
                    let l0 = _mm256_load_pd(cp0.less.0.as_ptr());
                    let e0 = _mm256_load_pd(cp0.equal.0.as_ptr());
                    let mut p = [zero; Q];
                    for k in 0..Q {
                        p[k] = _mm256_fmadd_pd(vt[k], e0, l0);
                    }
                    for c in rest {
                        let cp = c.pairs.get_unchecked(idx);
                        let l = _mm256_load_pd(cp.less.0.as_ptr());
                        let e = _mm256_load_pd(cp.equal.0.as_ptr());
                        for k in 0..Q {
                            p[k] = _mm256_mul_pd(p[k], _mm256_fmadd_pd(vt[k], e, l));
                        }
                    }
                    let mut acc = _mm256_mul_pd(vw[0], p[0]);
                    for k in 1..Q {
                        acc = _mm256_fmadd_pd(vw[k], p[k], acc);
                    }
                    _mm256_store_pd(gv.get_unchecked_mut(g).0.as_mut_ptr(), acc);
                }
                scatter_block_vec4_avx2(
                    &self.block_map[b * NUM_CLASSES..(b + 1) * NUM_CLASSES],
                    &gv,
                    &mut sums,
                );
            }
        }
        scale_sums(&mut sums, window.samples());
        sums
    }

    fn equities_uncached(&self, opponents: &[Vec<f32>]) -> [f64; NUM_CLASSES] {
        let m = opponents.len();
        assert!(m <= 8);
        if m == 0 {
            return [1.0; NUM_CLASSES];
        }
        #[cfg(test)]
        super::checkpoint_tests::observe_equity();
        let mut cdfs: Vec<SeatCdf> = Vec::with_capacity(m);
        for dist in opponents {
            let mut c = SeatCdf::new(self.total_vecs);
            self.fill_seat_cdf(dist, SampleWindow::FULL, &mut c);
            cdfs.push(c);
        }
        let refs: Vec<&SeatCdf> = cdfs.iter().collect();
        match m {
            1 => self.equities_1(refs[0], SampleWindow::FULL),
            2 => self.equities_2(refs[0], refs[1], SampleWindow::FULL),
            3 => self.equities_3_fused(refs[0], refs[1], refs[2], SampleWindow::FULL),
            4..=5 => self.equities_direct::<3>(&refs, QUAD_T3, QUAD_W3, SampleWindow::FULL),
            6..=7 => self.equities_direct::<4>(&refs, QUAD_T4, QUAD_W4, SampleWindow::FULL),
            _ => self.equities_direct::<5>(&refs, QUAD_T, QUAD_W, SampleWindow::FULL),
        }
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
fn scale_sums(sums: &mut [f64; NUM_CLASSES], samples: usize) {
    let inv = 1.0 / (samples as f64);
    for x in sums.iter_mut() {
        *x *= inv;
    }
}

fn init_prefix_pair<const Q: usize>(
    packed: &PackedDeck,
    c0: &SeatCdf,
    c1: &SeatCdf,
    dst: &mut [[Vec4; Q]],
    dst_fnz: &mut [u8; SAMPLE_BLOCKS],
    points: [f64; Q],
    window: SampleWindow,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA are available.
        unsafe { init_prefix_pair_avx2_fma::<Q>(packed, c0, c1, dst, dst_fnz, points, window) };
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available.
        unsafe { init_prefix_pair_avx2::<Q>(packed, c0, c1, dst, dst_fnz, points, window) };
        return;
    }
    for range in window.block_ranges() {
        for b in range {
            let g_cnt = packed.block_groups[b] as usize;
            let g_start = c0.first_nz[b].max(c1.first_nz[b]);
            dst_fnz[b] = g_start;
            let off = packed.block_off[b] as usize;
            for g in g_start as usize..g_cnt {
                let i = off + g;
                let l0 = c0.pairs[i].less.0;
                let e0 = c0.pairs[i].equal.0;
                let l1 = c1.pairs[i].less.0;
                let e1 = c1.pairs[i].equal.0;
                for k in 0..Q {
                    let t = points[k];
                    let mut out = [0.0f64; 4];
                    for lane in 0..4 {
                        out[lane] = (l0[lane] + t * e0[lane]) * (l1[lane] + t * e1[lane]);
                    }
                    dst[i][k] = Vec4(out);
                }
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn init_prefix_pair_avx2<const Q: usize>(
    packed: &PackedDeck,
    c0: &SeatCdf,
    c1: &SeatCdf,
    dst: &mut [[Vec4; Q]],
    dst_fnz: &mut [u8; SAMPLE_BLOCKS],
    points: [f64; Q],
    window: SampleWindow,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut vt = [_mm256_setzero_pd(); Q];
    for k in 0..Q {
        vt[k] = _mm256_set1_pd(points[k]);
    }
    for range in window.block_ranges() {
        for b in range {
            let g_cnt = packed.block_groups[b] as usize;
            let g_start = c0.first_nz[b].max(c1.first_nz[b]);
            dst_fnz[b] = g_start;
            let off = packed.block_off[b] as usize;
            for g in g_start as usize..g_cnt {
                let i = off + g;
                let cp0 = c0.pairs.get_unchecked(i);
                let cp1 = c1.pairs.get_unchecked(i);
                let l0 = _mm256_load_pd(cp0.less.0.as_ptr());
                let e0 = _mm256_load_pd(cp0.equal.0.as_ptr());
                let l1 = _mm256_load_pd(cp1.less.0.as_ptr());
                let e1 = _mm256_load_pd(cp1.equal.0.as_ptr());
                let out = dst.get_unchecked_mut(i);
                for (k, &vtk) in vt.iter().enumerate() {
                    let f0 = _mm256_add_pd(l0, _mm256_mul_pd(vtk, e0));
                    let f1 = _mm256_add_pd(l1, _mm256_mul_pd(vtk, e1));
                    _mm256_store_pd(
                        out.get_unchecked_mut(k).0.as_mut_ptr(),
                        _mm256_mul_pd(f0, f1),
                    );
                }
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn init_prefix_pair_avx2_fma<const Q: usize>(
    packed: &PackedDeck,
    c0: &SeatCdf,
    c1: &SeatCdf,
    dst: &mut [[Vec4; Q]],
    dst_fnz: &mut [u8; SAMPLE_BLOCKS],
    points: [f64; Q],
    window: SampleWindow,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut vt = [_mm256_setzero_pd(); Q];
    for k in 0..Q {
        vt[k] = _mm256_set1_pd(points[k]);
    }
    for range in window.block_ranges() {
        for b in range {
            let g_cnt = packed.block_groups[b] as usize;
            let g_start = c0.first_nz[b].max(c1.first_nz[b]);
            dst_fnz[b] = g_start;
            let off = packed.block_off[b] as usize;
            for g in g_start as usize..g_cnt {
                let i = off + g;
                let cp0 = c0.pairs.get_unchecked(i);
                let cp1 = c1.pairs.get_unchecked(i);
                let l0 = _mm256_load_pd(cp0.less.0.as_ptr());
                let e0 = _mm256_load_pd(cp0.equal.0.as_ptr());
                let l1 = _mm256_load_pd(cp1.less.0.as_ptr());
                let e1 = _mm256_load_pd(cp1.equal.0.as_ptr());
                let out = dst.get_unchecked_mut(i);
                for (k, &vtk) in vt.iter().enumerate() {
                    let f0 = _mm256_fmadd_pd(vtk, e0, l0);
                    let f1 = _mm256_fmadd_pd(vtk, e1, l1);
                    _mm256_store_pd(
                        out.get_unchecked_mut(k).0.as_mut_ptr(),
                        _mm256_mul_pd(f0, f1),
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mul_prefix_step<const Q: usize>(
    packed: &PackedDeck,
    src: &[[Vec4; Q]],
    src_fnz: &[u8; SAMPLE_BLOCKS],
    c: &SeatCdf,
    dst: &mut [[Vec4; Q]],
    dst_fnz: &mut [u8; SAMPLE_BLOCKS],
    points: [f64; Q],
    window: SampleWindow,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA are available.
        unsafe {
            mul_prefix_step_avx2_fma::<Q>(packed, src, src_fnz, c, dst, dst_fnz, points, window)
        };
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available.
        unsafe { mul_prefix_step_avx2::<Q>(packed, src, src_fnz, c, dst, dst_fnz, points, window) };
        return;
    }
    for range in window.block_ranges() {
        for b in range {
            let g_cnt = packed.block_groups[b] as usize;
            let g_start = src_fnz[b].max(c.first_nz[b]);
            dst_fnz[b] = g_start;
            let off = packed.block_off[b] as usize;
            for g in g_start as usize..g_cnt {
                let i = off + g;
                let l = c.pairs[i].less.0;
                let e = c.pairs[i].equal.0;
                for k in 0..Q {
                    let t = points[k];
                    let sv = src[i][k].0;
                    let mut out = [0.0f64; 4];
                    for lane in 0..4 {
                        out[lane] = sv[lane] * (l[lane] + t * e[lane]);
                    }
                    dst[i][k] = Vec4(out);
                }
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn mul_prefix_step_avx2<const Q: usize>(
    packed: &PackedDeck,
    src: &[[Vec4; Q]],
    src_fnz: &[u8; SAMPLE_BLOCKS],
    c: &SeatCdf,
    dst: &mut [[Vec4; Q]],
    dst_fnz: &mut [u8; SAMPLE_BLOCKS],
    points: [f64; Q],
    window: SampleWindow,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut vt = [_mm256_setzero_pd(); Q];
    for k in 0..Q {
        vt[k] = _mm256_set1_pd(points[k]);
    }
    for range in window.block_ranges() {
        for b in range {
            let g_cnt = packed.block_groups[b] as usize;
            let g_start = src_fnz[b].max(c.first_nz[b]);
            dst_fnz[b] = g_start;
            let off = packed.block_off[b] as usize;
            for g in g_start as usize..g_cnt {
                let i = off + g;
                let cp = c.pairs.get_unchecked(i);
                let l = _mm256_load_pd(cp.less.0.as_ptr());
                let e = _mm256_load_pd(cp.equal.0.as_ptr());
                let sp = src.get_unchecked(i);
                let dp = dst.get_unchecked_mut(i);
                for (k, &vtk) in vt.iter().enumerate() {
                    let sv = _mm256_load_pd(sp.get_unchecked(k).0.as_ptr());
                    let f = _mm256_add_pd(l, _mm256_mul_pd(vtk, e));
                    _mm256_store_pd(dp.get_unchecked_mut(k).0.as_mut_ptr(), _mm256_mul_pd(sv, f));
                }
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn mul_prefix_step_avx2_fma<const Q: usize>(
    packed: &PackedDeck,
    src: &[[Vec4; Q]],
    src_fnz: &[u8; SAMPLE_BLOCKS],
    c: &SeatCdf,
    dst: &mut [[Vec4; Q]],
    dst_fnz: &mut [u8; SAMPLE_BLOCKS],
    points: [f64; Q],
    window: SampleWindow,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut vt = [_mm256_setzero_pd(); Q];
    for k in 0..Q {
        vt[k] = _mm256_set1_pd(points[k]);
    }
    for range in window.block_ranges() {
        for b in range {
            let g_cnt = packed.block_groups[b] as usize;
            let g_start = src_fnz[b].max(c.first_nz[b]);
            dst_fnz[b] = g_start;
            let off = packed.block_off[b] as usize;
            for g in g_start as usize..g_cnt {
                let i = off + g;
                let cp = c.pairs.get_unchecked(i);
                let l = _mm256_load_pd(cp.less.0.as_ptr());
                let e = _mm256_load_pd(cp.equal.0.as_ptr());
                let sp = src.get_unchecked(i);
                let dp = dst.get_unchecked_mut(i);
                for (k, &vtk) in vt.iter().enumerate() {
                    let sv = _mm256_load_pd(sp.get_unchecked(k).0.as_ptr());
                    let f = _mm256_fmadd_pd(vtk, e, l);
                    _mm256_store_pd(dp.get_unchecked_mut(k).0.as_mut_ptr(), _mm256_mul_pd(sv, f));
                }
            }
        }
    }
}

fn reduce_prefix_linear<const Q: usize>(
    packed: &PackedDeck,
    prod: &[[Vec4; Q]],
    prod_fnz: &[u8; SAMPLE_BLOCKS],
    lin: &mut [LinPair],
    points: [f64; Q],
    weights: [f64; Q],
    window: SampleWindow,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA are available.
        unsafe {
            reduce_prefix_linear_avx2_fma::<Q>(packed, prod, prod_fnz, lin, points, weights, window)
        };
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available.
        unsafe {
            reduce_prefix_linear_avx2::<Q>(packed, prod, prod_fnz, lin, points, weights, window)
        };
        return;
    }
    for range in window.block_ranges() {
        for b in range {
            let g_cnt = packed.block_groups[b] as usize;
            let g_start = prod_fnz[b] as usize;
            let off = packed.block_off[b] as usize;
            for g in g_start..g_cnt {
                let i = off + g;
                let pr = &prod[i];
                let mut a0 = [0.0f64; 4];
                let mut a1 = [0.0f64; 4];
                for k in 0..Q {
                    let wk = weights[k];
                    let wtk = wk * points[k];
                    let pv = pr[k].0;
                    for lane in 0..4 {
                        a0[lane] += wk * pv[lane];
                        a1[lane] += wtk * pv[lane];
                    }
                }
                lin[i] = LinPair {
                    c0: Vec4(a0),
                    c1: Vec4(a1),
                };
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn reduce_prefix_linear_avx2<const Q: usize>(
    packed: &PackedDeck,
    prod: &[[Vec4; Q]],
    prod_fnz: &[u8; SAMPLE_BLOCKS],
    lin: &mut [LinPair],
    points: [f64; Q],
    weights: [f64; Q],
    window: SampleWindow,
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
    for range in window.block_ranges() {
        for b in range {
            let g_cnt = packed.block_groups[b] as usize;
            let g_start = prod_fnz[b] as usize;
            let off = packed.block_off[b] as usize;
            for g in g_start..g_cnt {
                let i = off + g;
                let pr = prod.get_unchecked(i);
                let mut a0 = _mm256_setzero_pd();
                let mut a1 = _mm256_setzero_pd();
                for k in 0..Q {
                    let pv = _mm256_load_pd(pr.get_unchecked(k).0.as_ptr());
                    a0 = _mm256_add_pd(a0, _mm256_mul_pd(vw[k], pv));
                    a1 = _mm256_add_pd(a1, _mm256_mul_pd(vwt[k], pv));
                }
                let dst = lin.get_unchecked_mut(i);
                _mm256_store_pd(dst.c0.0.as_mut_ptr(), a0);
                _mm256_store_pd(dst.c1.0.as_mut_ptr(), a1);
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn reduce_prefix_linear_avx2_fma<const Q: usize>(
    packed: &PackedDeck,
    prod: &[[Vec4; Q]],
    prod_fnz: &[u8; SAMPLE_BLOCKS],
    lin: &mut [LinPair],
    points: [f64; Q],
    weights: [f64; Q],
    window: SampleWindow,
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
    for range in window.block_ranges() {
        for b in range {
            let g_cnt = packed.block_groups[b] as usize;
            let g_start = prod_fnz[b] as usize;
            let off = packed.block_off[b] as usize;
            for g in g_start..g_cnt {
                let i = off + g;
                let pr = prod.get_unchecked(i);
                let pv0 = _mm256_load_pd(pr.get_unchecked(0).0.as_ptr());
                let mut a0 = _mm256_mul_pd(vw[0], pv0);
                let mut a1 = _mm256_mul_pd(vwt[0], pv0);
                for k in 1..Q {
                    let pv = _mm256_load_pd(pr.get_unchecked(k).0.as_ptr());
                    a0 = _mm256_fmadd_pd(vw[k], pv, a0);
                    a1 = _mm256_fmadd_pd(vwt[k], pv, a1);
                }
                let dst = lin.get_unchecked_mut(i);
                _mm256_store_pd(dst.c0.0.as_mut_ptr(), a0);
                _mm256_store_pd(dst.c1.0.as_mut_ptr(), a1);
            }
        }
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

    #[test]
    fn per_seat_reach_keys_and_fused_prefix_match_exact_f64() {
        let deck = CoupledDeck::shared();
        let packed = PackedDeck::shared_ref();

        // 1) Per-seat pass bumps isolate only the mutated seat while preserving
        // unaffected seats' norm_key/reach_key across alternating passes.
        let mut passes = ReachKeys::next_seat_passes(4);
        let mut k0 = ReachKeys::from_seat_passes(4, &passes);
        k0.set_child(0, 10, 1, false);
        k0.set_child(2, 20, 2, false);
        ReachKeys::bump_seat_pass(&mut passes, 0);
        let mut k1 = ReachKeys::from_seat_passes(4, &passes);
        k1.set_child(0, 10, 1, false);
        k1.set_child(2, 20, 2, false);
        assert_ne!(
            k0.reach_key[0], k1.reach_key[0],
            "bumped seat must change pass"
        );
        assert_ne!(
            k0.norm_key[0], k1.norm_key[0],
            "bumped seat must change norm_key"
        );
        assert_eq!(
            k0.reach_key[2], k1.reach_key[2],
            "unaffected seat must reuse reach_key"
        );
        assert_eq!(
            k0.norm_key[2], k1.norm_key[2],
            "unaffected seat must reuse norm_key"
        );

        // Different traversers, identical normalized opponents: reuse the
        // complete result without even building CDFs for the new seats.
        let mut sc = TraverseScratch::new();
        let mut equal = vec![quadrature_test_range(0, false); 4];
        let first = sc.multiway_equities(packed, &[0, 1], &equal, &k0);
        let before = sc.cdf_keys;
        assert_eq!(first, sc.multiway_equities(packed, &[2, 3], &equal, &k1));
        assert_eq!(before, sc.cdf_keys);
        equal[3] = quadrature_test_range(3, true);
        k1.set_child(3, 30, 3, false);
        assert_ne!(first, sc.multiway_equities(packed, &[2, 3], &equal, &k1));
        // A-B-A with fresh seat keys must not rebuild A after evaluating B.
        let before = sc.cdf_keys;
        let fresh = ReachKeys::new_pass(4);
        assert_eq!(first, sc.multiway_equities(packed, &[0, 1], &equal, &fresh));
        assert_eq!(before, sc.cdf_keys);

        // 2) Fused deep-tail / shallow-prefix evaluation matches exact CoupledDeck::equities
        // across m = 1..=8 with mixed shallow (<=5) and deep (>5) opponent depths.
        let reaches: Vec<Vec<f32>> = (0..8)
            .map(|q| quadrature_test_range(q, q % 2 == 1))
            .collect();
        for m in 1..=8 {
            let opp_seats: Vec<usize> = (0..m).collect();
            let opp_dists: Vec<Vec<f32>> = opp_seats.iter().map(|&q| reaches[q].clone()).collect();
            let expected = deck.equities(&opp_dists);

            for deep_shift in [0u16, 4, 7] {
                let mut keys = ReachKeys::new_pass(8);
                for &q in &opp_seats {
                    keys.set_child(q, 100 + q, deep_shift + q as u16, false);
                }
                let actual = with_traverse_scratch(|sc| {
                    sc.multiway_equities(packed, &opp_seats, &reaches, &keys)
                });
                for h in 0..NUM_CLASSES {
                    assert!(
                        (actual[h] - expected[h]).abs() < 2e-12,
                        "m={m} deep_shift={deep_shift} h={h}: {} vs {}",
                        actual[h],
                        expected[h]
                    );
                }
            }
        }
    }

    #[test]
    fn sample_rotation_windows_average_to_full_1024_and_conserve_pot() {
        let deck = CoupledDeck::shared();
        let packed = PackedDeck::shared_ref();
        let reaches: Vec<Vec<f32>> = (0..5).map(|q| quadrature_test_range(q, q == 2)).collect();

        // Mean over all 32 windows (including wrap-around window 31 for 64 samples)
        // must equal the full 1,024-sample exact equity to f64 precision.
        for samples in [32u32, 64u32] {
            for m in [2usize, 3, 4] {
                let opp_seats: Vec<usize> = (0..m).collect();
                let opp_dists: Vec<Vec<f32>> =
                    opp_seats.iter().map(|&q| reaches[q].clone()).collect();
                let full = deck.equities(&opp_dists);
                let mut mean = [0.0f64; NUM_CLASSES];
                let mut max_win_shift = 0.0f64;
                for w in 0..ROTATION_WINDOWS {
                    let mut keys = ReachKeys::new_pass(5);
                    keys.sample_window = SampleWindow::from_window_index(w, samples);
                    for &q in &opp_seats {
                        keys.set_child(q, 50 + q, 2 + q as u16, false);
                    }
                    let eq = with_traverse_scratch(|sc| {
                        sc.multiway_equities(packed, &opp_seats, &reaches, &keys)
                    });
                    for h in 0..NUM_CLASSES {
                        mean[h] += eq[h] / ROTATION_WINDOWS as f64;
                        max_win_shift = max_win_shift.max((eq[h] - full[h]).abs());
                    }
                }
                assert!(
                    max_win_shift > 1e-3,
                    "windows must actually vary (samples={samples} m={m})"
                );
                for h in 0..NUM_CLASSES {
                    assert!(
                        (mean[h] - full[h]).abs() < 2e-12,
                        "samples={samples} m={m} h={h}: window mean {} vs full {}",
                        mean[h],
                        full[h]
                    );
                }
            }
        }

        // Every individual window (including wrap-around w=31 at 64 samples) conserves pot = 1.0.
        for w in [0usize, 15, ROTATION_WINDOWS - 1] {
            let mut pot = 0.0f64;
            for p in 0..4 {
                let opp_seats: Vec<usize> = (0..4).filter(|&q| q != p).collect();
                let mut keys = ReachKeys::new_pass(4);
                keys.sample_window = SampleWindow::from_window_index(w, 64);
                for &q in &opp_seats {
                    keys.set_child(q, 70 + q, 3 + q as u16, false);
                }
                let eq = with_traverse_scratch(|sc| {
                    sc.multiway_equities(packed, &opp_seats, &reaches[..4], &keys)
                });
                pot += eq
                    .iter()
                    .zip(&reaches[p])
                    .map(|(e, &r)| e * r as f64)
                    .sum::<f64>();
            }
            assert!(
                (pot - 1.0).abs() < 1e-6,
                "window {w} pot conservation: {pot}"
            );
        }
    }

    #[test]
    fn first_nz_zero_prefix_and_sparse_ranges_match_exact_f64() {
        let deck = CoupledDeck::shared();
        let packed = PackedDeck::shared_ref();

        // Build tight sparse ranges (1, 2, 4, or 8 active classes with exact dyadic
        // weights summing to 1.0 so f32 re-normalization in `ensure_norm` is exact)
        // that push `first_nz[b] > 0` across most sample blocks, plus one dense range.
        let mut sparse_reaches: Vec<Vec<f32>> = (0..8)
            .map(|q| {
                let mut r = vec![0.0f32; NUM_CLASSES];
                let count = 1usize << (q % 4);
                let w = 1.0f32 / count as f32;
                for k in 0..count {
                    let h = (q * 19 + k * 7) % NUM_CLASSES;
                    r[h] = w;
                }
                debug_assert_eq!(r.iter().sum::<f32>(), 1.0);
                r
            })
            .collect();

        // Confirm that `first_nz` actually skips non-trivial zero prefixes on sparse ranges.
        let mut probe = SeatCdf::new(packed.total_vecs);
        packed.fill_seat_cdf(&sparse_reaches[0], SampleWindow::FULL, &mut probe);
        assert!(
            probe.first_nz.iter().any(|&v| v > 0),
            "tight sparse range must produce non-zero first_nz bounds"
        );

        // Exactness across m = 1..=8 for both shallow PrefixPool hits (finish_linear,
        // finish_from_prod) and deep fused/direct paths, including mixed dense + sparse.
        let dense = quadrature_test_range(0, false);
        sparse_reaches[7] = dense;
        for m in 1..=8 {
            let opp_seats: Vec<usize> = (0..m).collect();
            let opp_dists: Vec<Vec<f32>> = opp_seats
                .iter()
                .map(|&q| sparse_reaches[q].clone())
                .collect();
            let expected = deck.old_five_point_equities(&opp_dists);

            for deep_shift in [0u16, 4, 7] {
                let mut keys = ReachKeys::new_pass(8);
                for &q in &opp_seats {
                    keys.set_child(q, 200 + q, deep_shift + q as u16, false);
                }
                let actual = with_traverse_scratch(|sc| {
                    sc.multiway_equities(packed, &opp_seats, &sparse_reaches, &keys)
                });
                for h in 0..NUM_CLASSES {
                    assert!(
                        (actual[h] - expected[h]).abs() < 2e-12,
                        "sparse first_nz mismatch m={m} deep_shift={deep_shift} h={h}: {} vs {}",
                        actual[h],
                        expected[h]
                    );
                }
            }
        }

        // All-zero opponent edge case (`first_nz[b] == g_cnt` for every block) must
        // cleanly skip all blocks and return exact zeros without stale buffer bleed.
        let mut zero_cdf = SeatCdf::new(packed.total_vecs);
        packed.fill_seat_cdf(
            &vec![0.0f32; NUM_CLASSES],
            SampleWindow::FULL,
            &mut zero_cdf,
        );
        for b in 0..SAMPLE_BLOCKS {
            assert_eq!(
                zero_cdf.first_nz[b] as usize,
                packed.block_groups[b] as usize
            );
        }
        assert_eq!(
            packed.equities_1(&zero_cdf, SampleWindow::FULL),
            [0.0; NUM_CLASSES]
        );
        assert_eq!(
            packed.equities_2(&probe, &zero_cdf, SampleWindow::FULL),
            [0.0; NUM_CLASSES]
        );
        assert_eq!(
            packed.equities_3_fused(&probe, &probe, &zero_cdf, SampleWindow::FULL),
            [0.0; NUM_CLASSES]
        );
        assert_eq!(
            packed.equities_direct::<3>(
                &[&probe, &probe, &probe, &zero_cdf],
                QUAD_T3,
                QUAD_W3,
                SampleWindow::from_window_index(ROTATION_WINDOWS - 1, 64),
            ),
            [0.0; NUM_CLASSES]
        );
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
