//! Terminal counterfactual values for three players.
//!
//! For traverser hand h and opponents q, r every terminal needs
//!
//!   cfv(h) = sum over compatible (hq, hr) of pi_q(hq) pi_r(hr) u(h, hq, hr)
//!
//! where u depends only on how each opponent's hand compares with h (weaker,
//! tied, stronger) — see `payoff_table`. Partitioning each opponent's hands
//! into the three disjoint classes (weaker, tied, stronger) gives exact pair
//! masses via inclusion-exclusion over shared cards:
//!
//!   M(X, Y)(h) = T'x T'y - sum_{c not in h} S'x[c] S'y[c] + K'xy
//!
//! with T the set's total reach, S[c] its reach through card c, primes
//! meaning "restricted to hands avoiding h" and K the reach of combos both
//! opponents hold. Pushing the linear payoff sum into incrementally updated
//! per-card vectors eliminates per-group 52-card sweeps and collapses the
//! per-hand inner loop to sparse iteration over each card's active combos.

use std::cell::RefCell;

use super::{
    game::{MwRiverEval, MwSpot, NO_HAND},
    tree::{others, MwNode, KIND_TERM_SHOWDOWN, NP},
};

/// Category (weaker / tied / stronger) indicator in the (L, Q, A) basis.
const B: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]];

/// Coefficients C[X][Y] with cfv(h) = sum C[X][Y] M(X, Y)(h).
pub fn basis_coeffs(pay: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for x in 0..3 {
        for y in 0..3 {
            let mut v = 0.0;
            for cq in 0..3 {
                for cr in 0..3 {
                    v += pay[cq][cr] * B[cq][x] * B[cr][y];
                }
            }
            c[x][y] = if v.abs() < 1e-12 { 0.0 } else { v };
        }
    }
    c
}

/// Running card sums for one opponent set.
#[derive(Clone)]
struct SetSums {
    t: f64,
    s: [f64; 52],
}

impl SetSums {
    #[inline]
    fn new() -> Self {
        SetSums {
            t: 0.0,
            s: [0.0; 52],
        }
    }
    #[inline]
    fn add(&mut self, c1: u8, c2: u8, w: f64) {
        self.t += w;
        self.s[c1 as usize] += w;
        self.s[c2 as usize] += w;
    }
    #[inline]
    fn sub(&mut self, c1: u8, c2: u8, w: f64) {
        self.t -= w;
        self.s[c1 as usize] -= w;
        self.s[c2 as usize] -= w;
    }
}

#[derive(Clone, Copy, Default)]
struct NzHand {
    rank: u32,
    w: f64,
    hand_idx: u16,
    c1: u8,
    c2: u8,
}

#[derive(Clone, Copy, Default)]
struct AdjEntry {
    rank: u32,
    w: f64,
    card: u8,
}

#[derive(Clone, Copy, Default)]
struct AdjQOrder {
    ta: u32,
    wa: f64,
    x: u8,
    r_all_below: f64,
    r_all_eq: f64,
    r_hj_below: f64,
    r_hj_eq: f64,
    r_x_below: f64,
    r_x_eq: f64,
}

/// Reusable per-thread terminal evaluation workspace.
///
/// `pq` and `pr` maintain a zero-invariant: only entries recorded in `nz_q`/`nz_r`
/// may be non-zero, and `ScratchGuard::drop` clears them in O(nh).
struct EvalScratch {
    pq: Box<[f64; 52 * 52]>,
    pr: Box<[f64; 52 * 52]>,
    nz_q: Vec<NzHand>,
    nz_r: Vec<NzHand>,
    counts_q: [u16; 52],
    counts_r: [u16; 52],
    adj_q_off: [u16; 53],
    adj_q: Vec<AdjEntry>,
    adj_r_off: [u16; 53],
    adj_r: Vec<AdjEntry>,
    // ICM order-terms scratch (high-water-mark buffers, never zeroed on reuse)
    u: Vec<f64>,
    ut: Vec<f64>,
    order_q_off: [u16; 53],
    order_q: Vec<AdjQOrder>,
}

impl EvalScratch {
    fn new() -> Self {
        Self {
            pq: vec![0.0f64; 52 * 52].into_boxed_slice().try_into().unwrap(),
            pr: vec![0.0f64; 52 * 52].into_boxed_slice().try_into().unwrap(),
            nz_q: Vec::with_capacity(256),
            nz_r: Vec::with_capacity(256),
            counts_q: [0; 52],
            counts_r: [0; 52],
            adj_q_off: [0; 53],
            adj_q: vec![AdjEntry::default(); 512],
            adj_r_off: [0; 53],
            adj_r: vec![AdjEntry::default(); 512],
            u: vec![0.0; 256],
            ut: vec![0.0; 256],
            order_q_off: [0; 53],
            order_q: vec![AdjQOrder::default(); 512],
        }
    }

    #[inline]
    fn clear_dense(&mut self) {
        let pq = &mut self.pq[..];
        for h in &self.nz_q {
            let (a, b) = (h.c1 as usize, h.c2 as usize);
            pq[a * 52 + b] = 0.0;
            pq[b * 52 + a] = 0.0;
        }
        self.nz_q.clear();
        let pr = &mut self.pr[..];
        for h in &self.nz_r {
            let (a, b) = (h.c1 as usize, h.c2 as usize);
            pr[a * 52 + b] = 0.0;
            pr[b * 52 + a] = 0.0;
        }
        self.nz_r.clear();
    }

    fn load_q_all(&mut self, spot: &MwSpot, o: usize, reach: &[f32]) -> SetSums {
        self.nz_q.clear();
        self.nz_q.reserve(reach.len());
        self.counts_q = [0; 52];
        let mut sums = SetSums::new();
        let hands = &spot.hands[o];
        let pq = &mut self.pq[..];
        for (j, &wf_raw) in reach.iter().enumerate() {
            let wf = wf_raw as f64;
            if wf != 0.0 {
                let h = &hands[j];
                let (a, b) = (h.c1 as usize, h.c2 as usize);
                pq[a * 52 + b] = wf;
                pq[b * 52 + a] = wf;
                self.counts_q[a] += 1;
                self.counts_q[b] += 1;
                sums.add(h.c1, h.c2, wf);
                self.nz_q.push(NzHand {
                    rank: 0,
                    w: wf,
                    hand_idx: j as u16,
                    c1: h.c1,
                    c2: h.c2,
                });
            }
        }
        sums
    }

    fn load_r_all(&mut self, spot: &MwSpot, o: usize, reach: &[f32]) -> SetSums {
        self.nz_r.clear();
        self.nz_r.reserve(reach.len());
        self.counts_r = [0; 52];
        let mut sums = SetSums::new();
        let hands = &spot.hands[o];
        let pr = &mut self.pr[..];
        for (j, &wf_raw) in reach.iter().enumerate() {
            let wf = wf_raw as f64;
            if wf != 0.0 {
                let h = &hands[j];
                let (a, b) = (h.c1 as usize, h.c2 as usize);
                pr[a * 52 + b] = wf;
                pr[b * 52 + a] = wf;
                self.counts_r[a] += 1;
                self.counts_r[b] += 1;
                sums.add(h.c1, h.c2, wf);
                self.nz_r.push(NzHand {
                    rank: 0,
                    w: wf,
                    hand_idx: j as u16,
                    c1: h.c1,
                    c2: h.c2,
                });
            }
        }
        sums
    }

    fn load_q_sorted(
        &mut self,
        spot: &MwSpot,
        o: usize,
        reach: &[f32],
        sorted: &[(u32, u16)],
    ) -> SetSums {
        self.nz_q.clear();
        self.nz_q.reserve(sorted.len());
        self.counts_q = [0; 52];
        let mut sums = SetSums::new();
        let hands = &spot.hands[o];
        let pq = &mut self.pq[..];
        for &(rank, j_u16) in sorted {
            let wf = reach[j_u16 as usize] as f64;
            if wf != 0.0 {
                let h = &hands[j_u16 as usize];
                let (a, b) = (h.c1 as usize, h.c2 as usize);
                pq[a * 52 + b] = wf;
                pq[b * 52 + a] = wf;
                self.counts_q[a] += 1;
                self.counts_q[b] += 1;
                sums.add(h.c1, h.c2, wf);
                self.nz_q.push(NzHand {
                    rank,
                    w: wf,
                    hand_idx: j_u16,
                    c1: h.c1,
                    c2: h.c2,
                });
            }
        }
        sums
    }

    fn load_r_sorted(
        &mut self,
        spot: &MwSpot,
        o: usize,
        reach: &[f32],
        sorted: &[(u32, u16)],
    ) -> SetSums {
        self.nz_r.clear();
        self.nz_r.reserve(sorted.len());
        self.counts_r = [0; 52];
        let mut sums = SetSums::new();
        let hands = &spot.hands[o];
        let pr = &mut self.pr[..];
        for &(rank, j_u16) in sorted {
            let wf = reach[j_u16 as usize] as f64;
            if wf != 0.0 {
                let h = &hands[j_u16 as usize];
                let (a, b) = (h.c1 as usize, h.c2 as usize);
                pr[a * 52 + b] = wf;
                pr[b * 52 + a] = wf;
                self.counts_r[a] += 1;
                self.counts_r[b] += 1;
                sums.add(h.c1, h.c2, wf);
                self.nz_r.push(NzHand {
                    rank,
                    w: wf,
                    hand_idx: j_u16,
                    c1: h.c1,
                    c2: h.c2,
                });
            }
        }
        sums
    }

    fn build_adj(nz: &[NzHand], counts: &[u16; 52], off: &mut [u16; 53], adj: &mut Vec<AdjEntry>) {
        let mut acc = 0u16;
        for c in 0..52 {
            off[c] = acc;
            acc += counts[c];
        }
        off[52] = acc;
        if adj.len() < acc as usize {
            adj.resize(acc as usize, AdjEntry::default());
        }
        let mut cur = [0u16; 52];
        cur.copy_from_slice(&off[..52]);
        let dst = &mut adj[..acc as usize];
        for h in nz {
            let c1 = h.c1 as usize;
            let c2 = h.c2 as usize;
            let p1 = cur[c1] as usize;
            cur[c1] += 1;
            dst[p1] = AdjEntry {
                rank: h.rank,
                w: h.w,
                card: h.c2,
            };
            let p2 = cur[c2] as usize;
            cur[c2] += 1;
            dst[p2] = AdjEntry {
                rank: h.rank,
                w: h.w,
                card: h.c1,
            };
        }
    }

    #[inline]
    fn build_adj_q(&mut self) {
        Self::build_adj(
            &self.nz_q,
            &self.counts_q,
            &mut self.adj_q_off,
            &mut self.adj_q,
        );
    }

    #[inline]
    fn build_adj_r(&mut self) {
        Self::build_adj(
            &self.nz_r,
            &self.counts_r,
            &mut self.adj_r_off,
            &mut self.adj_r,
        );
    }
}

const MAX_POOLED_SCRATCH: usize = 8;

thread_local! {
    static EVAL_POOL: RefCell<Vec<EvalScratch>> = const { RefCell::new(Vec::new()) };
}

struct ScratchGuard(Option<EvalScratch>);

impl ScratchGuard {
    #[inline]
    fn acquire() -> Self {
        let b = EVAL_POOL
            .with(|p| p.borrow_mut().pop())
            .unwrap_or_else(EvalScratch::new);
        ScratchGuard(Some(b))
    }
}

impl std::ops::Deref for ScratchGuard {
    type Target = EvalScratch;
    #[inline(always)]
    fn deref(&self) -> &EvalScratch {
        self.0.as_ref().unwrap()
    }
}

impl std::ops::DerefMut for ScratchGuard {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut EvalScratch {
        self.0.as_mut().unwrap()
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        if let Some(mut b) = self.0.take() {
            b.clear_dense();
            EVAL_POOL.with(|p| {
                let mut pool = p.borrow_mut();
                if pool.len() < MAX_POOLED_SCRATCH {
                    pool.push(b);
                }
            });
        }
    }
}

/// Counterfactual values for player `p` at a terminal. `dealt` lists the
/// cards dealt below the root board (needed for showdowns). `out` is fully
/// overwritten; hands that cannot reach this terminal get 0 or values the
/// caller masks.
pub fn terminal_cfv(
    spot: &MwSpot,
    node: &MwNode,
    dealt: &[u8],
    p: usize,
    reach: [&[f32]; NP],
    out: &mut [f32],
) {
    let pay = spot.payoff_table(node, p);
    let (q, r) = others(p);
    let p00 = pay[0][0];
    let only_all = pay
        .iter()
        .all(|row| row.iter().all(|&v| (v - p00).abs() < 1e-12));
    let icm_order = match (&spot.icm, node.kind) {
        (Some(icm), KIND_TERM_SHOWDOWN) => {
            let ord = icm.order(node, p);
            if ord != [0.0; 4] {
                Some(ord)
            } else {
                None
            }
        }
        _ => None,
    };

    if node.kind != KIND_TERM_SHOWDOWN || (only_all && icm_order.is_none()) {
        all_mass(spot, p, q, r, reach[q], reach[r], p00, out);
        return;
    }

    let eval = spot.river.get(dealt);
    let mut sc = ScratchGuard::acquire();
    let all_q = sc.load_q_sorted(spot, q, reach[q], &eval.sorted[q]);
    if all_q.t == 0.0 {
        out.fill(0.0);
        return;
    }
    let all_r = sc.load_r_sorted(spot, r, reach[r], &eval.sorted[r]);
    if all_r.t == 0.0 {
        out.fill(0.0);
        return;
    }
    sc.build_adj_r();
    if !only_all || sc.nz_q.len() <= sc.nz_r.len() {
        sc.build_adj_q();
    }

    if only_all {
        all_mass_loaded(spot, p, &sc, &all_q, &all_r, p00, out);
    } else {
        showdown_loaded(spot, eval, p, &sc, &all_q, &all_r, &pay, out);
    }

    if let Some(order) = icm_order {
        icm_order_terms_loaded(spot, order, node, eval, p, r, &mut sc, &all_q, out);
    }
}

/// Dense 52x52 reach matrix of one opponent (P[a*52+b] = reach of combo ab)
/// plus its total and per-card sums. (Used by `order_masses`.)
fn dense(
    spot: &MwSpot,
    o: usize,
    reach: &[f32],
    only: Option<&[(u32, u16)]>,
) -> (Vec<f64>, SetSums) {
    let mut m = vec![0f64; 52 * 52];
    let mut sums = SetSums::new();
    let mut put = |j: usize| {
        let w = reach[j] as f64;
        if w != 0.0 {
            let h = &spot.hands[o][j];
            let (a, b) = (h.c1 as usize, h.c2 as usize);
            m[a * 52 + b] = w;
            m[b * 52 + a] = w;
            sums.add(h.c1, h.c2, w);
        }
    };
    match only {
        Some(list) => list.iter().for_each(|&(_, j)| put(j as usize)),
        None => (0..reach.len()).for_each(put),
    }
    (m, sums)
}

const PAR_CHUNK: usize = 32;

#[inline]
fn should_par_hands(len: usize) -> bool {
    len > 2 * PAR_CHUNK && rayon::current_thread_index().is_none()
}

fn run_hands(out: &mut [f32], work: impl Fn(usize, &mut f32) + Sync) {
    use rayon::prelude::*;
    if should_par_hands(out.len()) {
        out.par_chunks_mut(PAR_CHUNK)
            .enumerate()
            .for_each(|(ci, ch)| {
                for (k, o) in ch.iter_mut().enumerate() {
                    work(ci * PAR_CHUNK + k, o);
                }
            });
    } else {
        for (i, o) in out.iter_mut().enumerate() {
            work(i, o);
        }
    }
}

/// Reach mass of the opponents' compatible hand pairs for each of p's hands
/// (the normalizer that turns counterfactual values into per-hand EVs).
pub fn compatible_mass(spot: &MwSpot, p: usize, reach: [&[f32]; NP], out: &mut [f32]) {
    let (q, r) = others(p);
    all_mass(spot, p, q, r, reach[q], reach[r], 1.0, out);
}

/// Fold terminals and anything else whose payoff ignores hand strength:
/// cfv(h) = amount * M(A, A)(h).
#[allow(clippy::too_many_arguments)]
fn all_mass(
    spot: &MwSpot,
    p: usize,
    q: usize,
    r: usize,
    reach_q: &[f32],
    reach_r: &[f32],
    amount: f64,
    out: &mut [f32],
) {
    if amount == 0.0 {
        out.fill(0.0);
        return;
    }
    let mut sc = ScratchGuard::acquire();
    let sq = sc.load_q_all(spot, q, reach_q);
    if sq.t == 0.0 {
        out.fill(0.0);
        return;
    }
    let sr = sc.load_r_all(spot, r, reach_r);
    if sr.t == 0.0 {
        out.fill(0.0);
        return;
    }
    let iter_q = sc.nz_q.len() <= sc.nz_r.len();
    if iter_q {
        sc.build_adj_q();
    } else {
        sc.build_adj_r();
    }
    all_mass_core(spot, p, &sc, &sq, &sr, iter_q, amount, out);
}

#[allow(clippy::too_many_arguments)]
fn all_mass_loaded(
    spot: &MwSpot,
    p: usize,
    sc: &EvalScratch,
    sq: &SetSums,
    sr: &SetSums,
    amount: f64,
    out: &mut [f32],
) {
    if amount == 0.0 {
        out.fill(0.0);
        return;
    }
    let iter_q = sc.nz_q.len() <= sc.nz_r.len();
    all_mass_core(spot, p, sc, sq, sr, iter_q, amount, out);
}

#[allow(clippy::too_many_arguments)]
fn all_mass_core(
    spot: &MwSpot,
    p: usize,
    sc: &EvalScratch,
    sq: &SetSums,
    sr: &SetSums,
    iter_q: bool,
    amount: f64,
    out: &mut [f32],
) {
    let pq = &sc.pq[..];
    let pr = &sc.pr[..];
    let mut dot_base = 0.0f64;
    for c in 0..52 {
        dot_base += sq.s[c] * sr.s[c];
    }
    let mut card_term = [0.0f64; 52];
    let mut k = 0.0f64;
    for h in &sc.nz_q {
        let (c1, c2, w) = (h.c1 as usize, h.c2 as usize, h.w);
        card_term[c1] += w * sr.s[c2];
        card_term[c2] += w * sr.s[c1];
        let wr = pr[c1 * 52 + c2];
        if wr != 0.0 {
            let prod = w * wr;
            k += prod;
            card_term[c1] -= 2.0 * prod;
            card_term[c2] -= 2.0 * prod;
        }
    }
    for h in &sc.nz_r {
        let (c1, c2, w) = (h.c1 as usize, h.c2 as usize, h.w);
        card_term[c1] += w * sq.s[c2];
        card_term[c2] += w * sq.s[c1];
    }
    let base_const = k - dot_base;
    let hands = &spot.hands[p];
    let (adj_off, adj, other_dense) = if iter_q {
        (&sc.adj_q_off, &sc.adj_q[..], pr)
    } else {
        (&sc.adj_r_off, &sc.adj_r[..], pq)
    };
    let work = |i: usize, o: &mut f32| {
        let h = &hands[i];
        let (a, b) = (h.c1 as usize, h.c2 as usize);
        let pxab = pq[a * 52 + b];
        let pyab = pr[a * 52 + b];
        let tq = sq.t - sq.s[a] - sq.s[b] + pxab;
        let tr = sr.t - sr.s[a] - sr.s[b] + pyab;
        let ua = sq.s[a] - pxab;
        let va = sr.s[a] - pyab;
        let ub = sq.s[b] - pxab;
        let vb = sr.s[b] - pyab;
        let mut cross = 0.0f64;
        let ob = &other_dense[b * 52..b * 52 + 52];
        for e in &adj[adj_off[a] as usize..adj_off[a + 1] as usize] {
            cross += e.w * ob[e.card as usize];
        }
        let oa = &other_dense[a * 52..a * 52 + 52];
        for e in &adj[adj_off[b] as usize..adj_off[b + 1] as usize] {
            cross += e.w * oa[e.card as usize];
        }
        let val = tq * tr + base_const + card_term[a] + card_term[b] - cross
            + ua * va
            + ub * vb
            + pxab * pyab;
        *o = (amount * val) as f32;
    };
    run_hands(out, work);
}

/// River showdown using preloaded sparse opponent structures in `EvalScratch`.
/// Maintains `wq_cat`, `wr_cat`, `diag_card` and `g_base` incrementally as
/// opponent hands cross from category 2 (stronger) -> 1 (tied) -> 0 (weaker),
/// eliminating all per-group 52-card sweeps and `memmove` copies.
#[allow(clippy::too_many_arguments)]
fn showdown_loaded(
    spot: &MwSpot,
    eval: &MwRiverEval,
    p: usize,
    sc: &EvalScratch,
    all_q: &SetSums,
    all_r: &SetSums,
    pay: &[[f64; 3]; 3],
    out: &mut [f32],
) {
    out.fill(0.0);
    let spp = &eval.sorted[p];
    if spp.is_empty() {
        return;
    }
    let pq = &sc.pq[..];
    let pr = &sc.pr[..];
    let nz_q = &sc.nz_q[..];
    let nz_r = &sc.nz_r[..];
    let adj_q_off = &sc.adj_q_off;
    let adj_q = &sc.adj_q[..];
    let adj_r_off = &sc.adj_r_off;
    let adj_r = &sc.adj_r[..];

    let p00 = pay[0][0];
    let p01 = pay[0][1];
    let p02 = pay[0][2];
    let p10 = pay[1][0];
    let p11 = pay[1][1];
    let p12 = pay[1][2];
    let p20 = pay[2][0];
    let p21 = pay[2][1];
    let p22 = pay[2][2];

    let zero_top = p20 == 0.0 && p21 == 0.0 && p22 == 0.0 && p02 == 0.0 && p12 == 0.0;

    // Incremental per-card state starting with every opponent hand in category 2 (> s).
    let mut q_cat = [SetSums::new(), SetSums::new(), all_q.clone()];
    let mut r_cat = [SetSums::new(), SetSums::new(), all_r.clone()];
    let mut wq_cat = [[0.0f64; 52]; 3];
    let mut wr_cat = [[0.0f64; 52]; 3];
    let mut diag_card = [0.0f64; 52];
    let mut g_base = 0.0f64;

    if !zero_top {
        for c in 0..52 {
            let qs = all_q.s[c];
            let rs = all_r.s[c];
            wq_cat[0][c] = p20 * qs;
            wq_cat[1][c] = p21 * qs;
            wq_cat[2][c] = p22 * qs;
            wr_cat[0][c] = p02 * rs;
            wr_cat[1][c] = p12 * rs;
            wr_cat[2][c] = p22 * rs;
            g_base -= p22 * qs * rs;
        }
        if p22 != 0.0 {
            for h in nz_q {
                let (c1, c2) = (h.c1 as usize, h.c2 as usize);
                let wr = pr[c1 * 52 + c2];
                if wr != 0.0 {
                    let prod = h.w * wr;
                    g_base += p22 * prod;
                    let d = 2.0 * p22 * prod;
                    diag_card[c1] += d;
                    diag_card[c2] += d;
                }
            }
        }
    }

    macro_rules! move_q {
        ($h:expr, $old:expr, $new:expr) => {{
            let h = $h;
            let (c1, c2, w) = (h.c1 as usize, h.c2 as usize, h.w);
            q_cat[$old].t -= w;
            q_cat[$old].s[c1] -= w;
            q_cat[$old].s[c2] -= w;
            q_cat[$new].t += w;
            q_cat[$new].s[c1] += w;
            q_cat[$new].s[c2] += w;

            let dp0 = pay[$new][0] - pay[$old][0];
            let dp1 = pay[$new][1] - pay[$old][1];
            let dp2 = pay[$new][2] - pay[$old][2];
            wq_cat[0][c1] += dp0 * w;
            wq_cat[1][c1] += dp1 * w;
            wq_cat[2][c1] += dp2 * w;
            wq_cat[0][c2] += dp0 * w;
            wq_cat[1][c2] += dp1 * w;
            wq_cat[2][c2] += dp2 * w;
            g_base -=
                w * ((wr_cat[$new][c1] - wr_cat[$old][c1]) + (wr_cat[$new][c2] - wr_cat[$old][c2]));

            let wr = pr[c1 * 52 + c2];
            if wr != 0.0 {
                let d_diag = pay[$new][$new] - pay[$old][$old];
                if d_diag != 0.0 {
                    let dp = d_diag * (w * wr);
                    g_base += dp;
                    diag_card[c1] += 2.0 * dp;
                    diag_card[c2] += 2.0 * dp;
                }
            }
        }};
    }

    macro_rules! move_r {
        ($h:expr, $old:expr, $new:expr) => {{
            let h = $h;
            let (c1, c2, w) = (h.c1 as usize, h.c2 as usize, h.w);
            r_cat[$old].t -= w;
            r_cat[$old].s[c1] -= w;
            r_cat[$old].s[c2] -= w;
            r_cat[$new].t += w;
            r_cat[$new].s[c1] += w;
            r_cat[$new].s[c2] += w;

            let dp0 = pay[0][$new] - pay[0][$old];
            let dp1 = pay[1][$new] - pay[1][$old];
            let dp2 = pay[2][$new] - pay[2][$old];
            wr_cat[0][c1] += dp0 * w;
            wr_cat[1][c1] += dp1 * w;
            wr_cat[2][c1] += dp2 * w;
            wr_cat[0][c2] += dp0 * w;
            wr_cat[1][c2] += dp1 * w;
            wr_cat[2][c2] += dp2 * w;
            g_base -=
                w * ((wq_cat[$new][c1] - wq_cat[$old][c1]) + (wq_cat[$new][c2] - wq_cat[$old][c2]));
        }};
    }

    let hands = &spot.hands[p];
    let rp = &eval.rank_pair[..];
    let (mut iq, mut ir, mut ip) = (0usize, 0usize, 0usize);
    let (mut iq_eq0, mut iq_eq1) = (0usize, 0usize);
    let (mut ir_eq0, mut ir_eq1) = (0usize, 0usize);

    while ip < spp.len() {
        let s = spp[ip].0;

        for h in &nz_q[iq_eq0..iq_eq1] {
            move_q!(h, 1, 0);
        }
        for h in &nz_r[ir_eq0..ir_eq1] {
            move_r!(h, 1, 0);
        }

        while iq < nz_q.len() && nz_q[iq].rank < s {
            move_q!(&nz_q[iq], 2, 0);
            iq += 1;
        }
        while ir < nz_r.len() && nz_r[ir].rank < s {
            move_r!(&nz_r[ir], 2, 0);
            ir += 1;
        }

        iq_eq0 = iq;
        while iq < nz_q.len() && nz_q[iq].rank == s {
            move_q!(&nz_q[iq], 2, 1);
            iq += 1;
        }
        iq_eq1 = iq;

        ir_eq0 = ir;
        while ir < nz_r.len() && nz_r[ir].rank == s {
            move_r!(&nz_r[ir], 2, 1);
            ir += 1;
        }
        ir_eq1 = ir;

        let (wq0, wq1, wq2) = (&wq_cat[0], &wq_cat[1], &wq_cat[2]);
        let (wr0, wr1, wr2) = (&wr_cat[0], &wr_cat[1], &wr_cat[2]);

        while ip < spp.len() && spp[ip].0 == s {
            let hi = spp[ip].1 as usize;
            let h = &hands[hi];
            let (a, b) = (h.c1 as usize, h.c2 as usize);
            let pxab = pq[a * 52 + b];
            let pyab = pr[a * 52 + b];

            let q0_t = q_cat[0].t - q_cat[0].s[a] - q_cat[0].s[b];
            let q1_t = q_cat[1].t - q_cat[1].s[a] - q_cat[1].s[b] + pxab;
            let r0_t = r_cat[0].t - r_cat[0].s[a] - r_cat[0].s[b];
            let r1_t = r_cat[1].t - r_cat[1].s[a] - r_cat[1].s[b] + pyab;

            let mut v = g_base - diag_card[a] - diag_card[b] + p11 * pxab * pyab;
            if zero_top {
                v += (p00 * q0_t + p10 * q1_t) * r0_t + (p01 * q0_t + p11 * q1_t) * r1_t;
                v += (wq0[a] - p10 * pxab) * r_cat[0].s[a]
                    + (wq1[a] - p11 * pxab) * (r_cat[1].s[a] - pyab);
                v += (wq0[b] - p10 * pxab) * r_cat[0].s[b]
                    + (wq1[b] - p11 * pxab) * (r_cat[1].s[b] - pyab);

                for e in &adj_r[adj_r_off[a] as usize..adj_r_off[a + 1] as usize] {
                    if e.rank > s {
                        break;
                    }
                    let row = if e.rank < s { wq0 } else { wq1 };
                    v += row[e.card as usize] * e.w;
                }
                for e in &adj_r[adj_r_off[b] as usize..adj_r_off[b + 1] as usize] {
                    if e.rank > s {
                        break;
                    }
                    let row = if e.rank < s { wq0 } else { wq1 };
                    v += row[e.card as usize] * e.w;
                }

                let pr_b = &pr[b * 52..b * 52 + 52];
                let rp_b = &rp[b * 52..b * 52 + 52];
                for e in &adj_q[adj_q_off[a] as usize..adj_q_off[a + 1] as usize] {
                    if e.rank > s {
                        break;
                    }
                    let c = e.card as usize;
                    let ew = e.w;
                    let (row, p_row) = if e.rank < s {
                        (wr0, &pay[0])
                    } else {
                        (wr1, &pay[1])
                    };
                    v += row[c] * ew;
                    let wr = pr_b[c];
                    if wr != 0.0 {
                        let rkb = rp_b[c];
                        if rkb <= s {
                            let pval = if rkb < s { p_row[0] } else { p_row[1] };
                            v -= pval * ew * wr;
                        }
                    }
                }
                let pr_a = &pr[a * 52..a * 52 + 52];
                let rp_a = &rp[a * 52..a * 52 + 52];
                for e in &adj_q[adj_q_off[b] as usize..adj_q_off[b + 1] as usize] {
                    if e.rank > s {
                        break;
                    }
                    let c = e.card as usize;
                    let ew = e.w;
                    let (row, p_row) = if e.rank < s {
                        (wr0, &pay[0])
                    } else {
                        (wr1, &pay[1])
                    };
                    v += row[c] * ew;
                    let wr = pr_a[c];
                    if wr != 0.0 {
                        let rka = rp_a[c];
                        if rka <= s {
                            let pval = if rka < s { p_row[0] } else { p_row[1] };
                            v -= pval * ew * wr;
                        }
                    }
                }
            } else {
                let q2_t = q_cat[2].t - q_cat[2].s[a] - q_cat[2].s[b];
                let r2_t = r_cat[2].t - r_cat[2].s[a] - r_cat[2].s[b];
                v += (p00 * q0_t + p10 * q1_t + p20 * q2_t) * r0_t
                    + (p01 * q0_t + p11 * q1_t + p21 * q2_t) * r1_t
                    + (p02 * q0_t + p12 * q1_t + p22 * q2_t) * r2_t;

                v += (wq0[a] - p10 * pxab) * r_cat[0].s[a]
                    + (wq1[a] - p11 * pxab) * (r_cat[1].s[a] - pyab)
                    + (wq2[a] - p12 * pxab) * r_cat[2].s[a];
                v += (wq0[b] - p10 * pxab) * r_cat[0].s[b]
                    + (wq1[b] - p11 * pxab) * (r_cat[1].s[b] - pyab)
                    + (wq2[b] - p12 * pxab) * r_cat[2].s[b];

                for e in &adj_r[adj_r_off[a] as usize..adj_r_off[a + 1] as usize] {
                    let row = if e.rank < s {
                        wq0
                    } else if e.rank == s {
                        wq1
                    } else {
                        wq2
                    };
                    v += row[e.card as usize] * e.w;
                }
                for e in &adj_r[adj_r_off[b] as usize..adj_r_off[b + 1] as usize] {
                    let row = if e.rank < s {
                        wq0
                    } else if e.rank == s {
                        wq1
                    } else {
                        wq2
                    };
                    v += row[e.card as usize] * e.w;
                }

                let pr_b = &pr[b * 52..b * 52 + 52];
                let rp_b = &rp[b * 52..b * 52 + 52];
                for e in &adj_q[adj_q_off[a] as usize..adj_q_off[a + 1] as usize] {
                    let c = e.card as usize;
                    let ew = e.w;
                    let (row, p_row) = if e.rank < s {
                        (wr0, &pay[0])
                    } else if e.rank == s {
                        (wr1, &pay[1])
                    } else {
                        (wr2, &pay[2])
                    };
                    v += row[c] * ew;
                    let wr = pr_b[c];
                    if wr != 0.0 {
                        let rkb = rp_b[c];
                        let pval = if rkb < s {
                            p_row[0]
                        } else if rkb == s {
                            p_row[1]
                        } else {
                            p_row[2]
                        };
                        v -= pval * ew * wr;
                    }
                }
                let pr_a = &pr[a * 52..a * 52 + 52];
                let rp_a = &rp[a * 52..a * 52 + 52];
                for e in &adj_q[adj_q_off[b] as usize..adj_q_off[b + 1] as usize] {
                    let c = e.card as usize;
                    let ew = e.w;
                    let (row, p_row) = if e.rank < s {
                        (wr0, &pay[0])
                    } else if e.rank == s {
                        (wr1, &pay[1])
                    } else {
                        (wr2, &pay[2])
                    };
                    v += row[c] * ew;
                    let wr = pr_a[c];
                    if wr != 0.0 {
                        let rka = rp_a[c];
                        let pval = if rka < s {
                            p_row[0]
                        } else if rka == s {
                            p_row[1]
                        } else {
                            p_row[2]
                        };
                        v -= pval * ew * wr;
                    }
                }
            }

            out[hi] = v as f32;
            ip += 1;
        }
    }
}

/// Adds the ICM corrections for the opponents' order (see `multiway::icm`)
/// using the already-loaded sparse structures in `EvalScratch`. Computes both
/// above-`h` and below-`h` bounds in a single incremental strength sweep with
/// zero binary searches, zero per-group 52-card sweeps, and zero heap allocs.
#[allow(clippy::too_many_arguments)]
fn icm_order_terms_loaded(
    spot: &MwSpot,
    order: [f64; 4],
    node: &MwNode,
    eval: &MwRiverEval,
    p: usize,
    r: usize,
    sc: &mut EvalScratch,
    all_q: &SetSums,
    out: &mut [f32],
) {
    let p_folded = node.live & (1 << p) == 0;
    let need_hi = order[0] != 0.0 || order[1] != 0.0;
    let need_lo = !p_folded && (order[2] != 0.0 || order[3] != 0.0);
    if !need_hi && !need_lo {
        return;
    }
    let spp = &eval.sorted[p];
    if spp.is_empty() {
        return;
    }

    // Step 1: Single linear sweep over nz_q and nz_r with O(group_size) clears.
    let nq_nz = sc.nz_q.len();
    let nr_nz = sc.nz_r.len();
    if sc.u.len() < nr_nz {
        sc.u.resize(nr_nz, 0.0);
    }
    if sc.ut.len() < nr_nz {
        sc.ut.resize(nr_nz, 0.0);
    }

    let mut acc = 0u16;
    for c in 0..52 {
        sc.order_q_off[c] = acc;
        acc += sc.counts_q[c];
    }
    sc.order_q_off[52] = acc;
    if sc.order_q.len() < acc as usize {
        sc.order_q.resize(acc as usize, AdjQOrder::default());
    }
    let mut q_cur = [0u16; 52];
    q_cur.copy_from_slice(&sc.order_q_off[..52]);

    let mut q_above = all_q.clone();
    let mut q_eq = SetSums::new();
    let mut r_low = SetSums::new();
    let mut r_eq = SetSums::new();
    let mut u_all = SetSums::new();
    let mut ut_all = SetSums::new();
    let (mut iq, mut ir) = (0usize, 0usize);

    while iq < nq_nz || ir < nr_nz {
        let s = match (iq < nq_nz, ir < nr_nz) {
            (true, true) => sc.nz_q[iq].rank.min(sc.nz_r[ir].rank),
            (true, false) => sc.nz_q[iq].rank,
            (false, true) => sc.nz_r[ir].rank,
            (false, false) => break,
        };
        let iq0 = iq;
        while iq < nq_nz && sc.nz_q[iq].rank == s {
            let h = sc.nz_q[iq];
            let hw = h.w;
            q_eq.add(h.c1, h.c2, hw);
            q_above.sub(h.c1, h.c2, hw);
            iq += 1;
        }
        let ir0 = ir;
        while ir < nr_nz && sc.nz_r[ir].rank == s {
            let h = sc.nz_r[ir];
            r_eq.add(h.c1, h.c2, h.w);
            ir += 1;
        }

        if ir0 < ir {
            for k in ir0..ir {
                let h = sc.nz_r[k];
                let (b1, b2, hw) = (h.c1 as usize, h.c2 as usize, h.w);
                let uk = hw * (q_above.t - q_above.s[b1] - q_above.s[b2]);
                let utk = hw * (q_eq.t - q_eq.s[b1] - q_eq.s[b2] + sc.pq[b1 * 52 + b2]);
                sc.u[k] = uk;
                sc.ut[k] = utk;
                u_all.add(h.c1, h.c2, uk);
                ut_all.add(h.c1, h.c2, utk);
            }
        }

        for k in iq0..iq {
            let h = sc.nz_q[k];
            let (c1, c2) = (h.c1 as usize, h.c2 as usize);
            let p1 = q_cur[c1] as usize;
            q_cur[c1] += 1;
            sc.order_q[p1] = AdjQOrder {
                ta: s,
                wa: h.w,
                x: h.c2,
                r_all_below: r_low.t,
                r_all_eq: r_eq.t,
                r_hj_below: r_low.s[c1],
                r_hj_eq: r_eq.s[c1],
                r_x_below: r_low.s[c2],
                r_x_eq: r_eq.s[c2],
            };
            let p2 = q_cur[c2] as usize;
            q_cur[c2] += 1;
            sc.order_q[p2] = AdjQOrder {
                ta: s,
                wa: h.w,
                x: h.c1,
                r_all_below: r_low.t,
                r_all_eq: r_eq.t,
                r_hj_below: r_low.s[c2],
                r_hj_eq: r_eq.s[c2],
                r_x_below: r_low.s[c1],
                r_x_eq: r_eq.s[c1],
            };
        }

        if iq0 < iq {
            q_eq.t = 0.0;
            for h in &sc.nz_q[iq0..iq] {
                q_eq.s[h.c1 as usize] = 0.0;
                q_eq.s[h.c2 as usize] = 0.0;
            }
        }
        if ir0 < ir {
            r_low.t += r_eq.t;
            r_eq.t = 0.0;
            for h in &sc.nz_r[ir0..ir] {
                let hw = h.w;
                r_low.s[h.c1 as usize] += hw;
                r_low.s[h.c2 as usize] += hw;
                r_eq.s[h.c1 as usize] = 0.0;
                r_eq.s[h.c2 as usize] = 0.0;
            }
        }
    }

    // Step 2: Sweep p's hands in ascending strength order.
    let pq = &sc.pq[..];
    let pr = &sc.pr[..];
    let nz_q = &sc.nz_q[..];
    let nz_r = &sc.nz_r[..];
    let adj_r_off = &sc.adj_r_off;
    let adj_r = &sc.adj_r[..];
    let order_q_off = &sc.order_q_off;
    let order_q = &sc.order_q[..];
    let u = &sc.u[..];
    let ut = &sc.ut[..];
    let hands = &spot.hands[p];
    let rk = &eval.rank_pair[..];

    if p_folded {
        let mut r_low = SetSums::new();
        let mut r_eq = SetSums::new();
        let (mut ir, mut ip) = (0usize, 0usize);
        let (dw, dt) = (order[0], order[1]);
        while ip < spp.len() {
            let sh = spp[ip].0;
            while ir < nr_nz && nz_r[ir].rank < sh {
                let h = nz_r[ir];
                r_low.add(h.c1, h.c2, h.w);
                ir += 1;
            }
            let ir_eq0 = ir;
            while ir < nr_nz && nz_r[ir].rank == sh {
                let h = nz_r[ir];
                r_eq.add(h.c1, h.c2, h.w);
                ir += 1;
            }

            while ip < spp.len() && spp[ip].0 == sh {
                let hi = spp[ip].1 as usize;
                let h = &hands[hi];
                let (h1, h2) = (h.c1 as usize, h.c2 as usize);
                let pr_h = pr[h1 * 52 + h2];
                let pq_h = pq[h1 * 52 + h2];

                let (mut u_h, mut ut_h) = (0.0f64, 0.0f64);
                if pr_h != 0.0 {
                    let jr_hand = spot.combo_hand[r][spot.pair_combo[h1 * 52 + h2] as usize];
                    if jr_hand != NO_HAND {
                        for k in ir_eq0..ir {
                            if nz_r[k].hand_idx == jr_hand {
                                u_h = u[k];
                                ut_h = ut[k];
                                break;
                            }
                        }
                    }
                }

                let mut w = u_all.t - u_all.s[h1] - u_all.s[h2] + u_h;
                let mut t = ut_all.t - ut_all.s[h1] - ut_all.s[h2] + ut_h;

                for (hj, hk) in [(h1, h2), (h2, h1)] {
                    let oq = &order_q[order_q_off[hj] as usize..order_q_off[hj + 1] as usize];
                    let ar = &adj_r[adj_r_off[hk] as usize..adj_r_off[hk + 1] as usize];
                    let mut ir_e = 0usize;
                    let mut r_hk_below = 0.0f64;
                    let mut r_hk_eq = 0.0f64;
                    let mut prev_ta = 0u32;
                    for e in oq {
                        let ta = e.ta;
                        if ta != prev_ta {
                            r_hk_below += r_hk_eq;
                            r_hk_eq = 0.0;
                            let mut ir_b = ir_e;
                            while ir_b < ar.len() && ar[ir_b].rank < ta {
                                r_hk_below += ar[ir_b].w;
                                ir_b += 1;
                            }
                            ir_e = ir_b;
                            while ir_e < ar.len() && ar[ir_e].rank == ta {
                                r_hk_eq += ar[ir_e].w;
                                ir_e += 1;
                            }
                            prev_ta = ta;
                        }
                        let mut rh_range = e.r_all_below - e.r_hj_below - r_hk_below;
                        let mut rh_eq = e.r_all_eq - e.r_hj_eq - r_hk_eq;
                        if sh < ta {
                            rh_range += pr_h;
                        } else if sh == ta {
                            rh_eq += pr_h;
                        }
                        let ewa = e.wa;
                        w -= ewa * rh_range;
                        t -= ewa * rh_eq;

                        let x = e.x as usize;
                        if x != hk {
                            let mut rb = e.r_x_below;
                            let mut re = e.r_x_eq - pr[x * 52 + hj];
                            let w_xhk = pr[x * 52 + hk];
                            if w_xhk != 0.0 {
                                let tb = rk[x * 52 + hk];
                                if tb < ta {
                                    rb -= w_xhk;
                                } else if tb == ta {
                                    re -= w_xhk;
                                }
                            }
                            w += ewa * rb;
                            t += ewa * re;
                        }
                    }
                }

                if pq_h != 0.0 {
                    let rh_range = r_low.t - r_low.s[h1] - r_low.s[h2];
                    let rh_eq = r_eq.t - r_eq.s[h1] - r_eq.s[h2] + pr_h;
                    w += pq_h * rh_range;
                    t += pq_h * rh_eq;
                }

                out[hi] += (dw * w + dt * t) as f32;
                ip += 1;
            }

            if ir_eq0 < ir {
                r_low.t += r_eq.t;
                r_eq.t = 0.0;
                for h in &nz_r[ir_eq0..ir] {
                    let hw = h.w;
                    r_low.s[h.c1 as usize] += hw;
                    r_low.s[h.c2 as usize] += hw;
                    r_eq.s[h.c1 as usize] = 0.0;
                    r_eq.s[h.c2 as usize] = 0.0;
                }
            }
        }
        return;
    }

    // Live p: incremental maintenance of only the sets actually needed (`need_hi` / `need_lo`).
    let mut u_low = SetSums::new();
    let mut ut_low = SetSums::new();
    let mut u_above = u_all;
    let mut ut_above = ut_all;
    let mut q_from = if need_lo {
        all_q.clone()
    } else {
        SetSums::new()
    };
    let mut r_low = SetSums::new();
    let mut r_leq = SetSums::new();
    let mut base_hi_dot = 0.0f64;

    let (mut iq, mut ir_lt, mut ir_le, mut ip) = (0usize, 0usize, 0usize, 0usize);

    while ip < spp.len() {
        let sh = spp[ip].0;

        if need_lo {
            while iq < nq_nz && nz_q[iq].rank < sh {
                let h = nz_q[iq];
                let hw = h.w;
                q_from.sub(h.c1, h.c2, hw);
                base_hi_dot -= hw * (r_low.s[h.c1 as usize] + r_low.s[h.c2 as usize]);
                iq += 1;
            }
            while ir_lt < nr_nz && nz_r[ir_lt].rank < sh {
                let h = nz_r[ir_lt];
                let hw = h.w;
                r_low.add(h.c1, h.c2, hw);
                base_hi_dot += hw * (q_from.s[h.c1 as usize] + q_from.s[h.c2 as usize]);
                u_low.add(h.c1, h.c2, u[ir_lt]);
                ut_low.add(h.c1, h.c2, ut[ir_lt]);
                ir_lt += 1;
            }
        }
        if need_hi {
            while ir_le < nr_nz && nz_r[ir_le].rank <= sh {
                let h = nz_r[ir_le];
                r_leq.add(h.c1, h.c2, h.w);
                u_above.sub(h.c1, h.c2, u[ir_le]);
                ut_above.sub(h.c1, h.c2, ut[ir_le]);
                ir_le += 1;
            }
        }

        while ip < spp.len() && spp[ip].0 == sh {
            let hi = spp[ip].1 as usize;
            let h = &hands[hi];
            let (h1, h2) = (h.c1 as usize, h.c2 as usize);

            let mut w_hi = if need_hi {
                u_above.t - u_above.s[h1] - u_above.s[h2]
            } else {
                0.0
            };
            let mut t_hi = if need_hi {
                ut_above.t - ut_above.s[h1] - ut_above.s[h2]
            } else {
                0.0
            };
            let mut w_lo = if need_lo {
                let rh_lo = r_low.t - r_low.s[h1] - r_low.s[h2];
                let mut wl = u_low.t - u_low.s[h1] - u_low.s[h2] - q_from.t * rh_lo + base_hi_dot
                    - q_from.s[h1] * r_low.s[h1]
                    - q_from.s[h2] * r_low.s[h2];
                for e in &adj_r[adj_r_off[h1] as usize..adj_r_off[h1 + 1] as usize] {
                    if e.rank >= sh {
                        break;
                    }
                    if e.card as usize != h2 {
                        wl -= q_from.s[e.card as usize] * e.w;
                    }
                }
                for e in &adj_r[adj_r_off[h2] as usize..adj_r_off[h2 + 1] as usize] {
                    if e.rank >= sh {
                        break;
                    }
                    if e.card as usize != h1 {
                        wl -= q_from.s[e.card as usize] * e.w;
                    }
                }
                wl
            } else {
                0.0
            };
            let mut t_lo = if need_lo {
                ut_low.t - ut_low.s[h1] - ut_low.s[h2]
            } else {
                0.0
            };

            for (hj, hk) in [(h1, h2), (h2, h1)] {
                let oq = &order_q[order_q_off[hj] as usize..order_q_off[hj + 1] as usize];
                let ar = &adj_r[adj_r_off[hk] as usize..adj_r_off[hk + 1] as usize];
                let mut ir_e = 0usize;
                let mut r_hk_below = 0.0f64;
                let mut r_hk_eq = 0.0f64;
                let mut prev_ta = 0u32;

                for e in oq {
                    let ta = e.ta;
                    if ta == sh {
                        continue;
                    }
                    if ta < sh {
                        if !need_lo {
                            continue;
                        }
                    } else if !need_hi {
                        break;
                    }

                    if ta != prev_ta {
                        r_hk_below += r_hk_eq;
                        r_hk_eq = 0.0;
                        let mut ir_b = ir_e;
                        while ir_b < ar.len() && ar[ir_b].rank < ta {
                            r_hk_below += ar[ir_b].w;
                            ir_b += 1;
                        }
                        ir_e = ir_b;
                        while ir_e < ar.len() && ar[ir_e].rank == ta {
                            r_hk_eq += ar[ir_e].w;
                            ir_e += 1;
                        }
                        prev_ta = ta;
                    }

                    let x = e.x as usize;
                    let ewa = e.wa;
                    if ta < sh {
                        let rh_range = e.r_all_below - e.r_hj_below - r_hk_below;
                        let rh_eq = e.r_all_eq - e.r_hj_eq - r_hk_eq;
                        w_lo -= ewa * rh_range;
                        t_lo -= ewa * rh_eq;
                        if x != hk {
                            let mut rb = e.r_x_below;
                            let mut re = e.r_x_eq - pr[x * 52 + hj];
                            let w_xhk = pr[x * 52 + hk];
                            if w_xhk != 0.0 {
                                let tb = rk[x * 52 + hk];
                                if tb < ta {
                                    rb -= w_xhk;
                                } else if tb == ta {
                                    re -= w_xhk;
                                }
                            }
                            w_lo += ewa * rb;
                            t_lo += ewa * re;
                        }
                    } else {
                        let rh_range = (e.r_all_below - r_leq.t)
                            - (e.r_hj_below - r_leq.s[hj])
                            - (r_hk_below - r_leq.s[hk]);
                        let rh_eq = e.r_all_eq - e.r_hj_eq - r_hk_eq;
                        w_hi -= ewa * rh_range;
                        t_hi -= ewa * rh_eq;
                        if x != hk {
                            let mut rb = e.r_x_below - r_leq.s[x];
                            let mut re = e.r_x_eq - pr[x * 52 + hj];
                            let w_xhk = pr[x * 52 + hk];
                            if w_xhk != 0.0 {
                                let tb = rk[x * 52 + hk];
                                if tb > sh && tb < ta {
                                    rb -= w_xhk;
                                } else if tb == ta {
                                    re -= w_xhk;
                                }
                            }
                            w_hi += ewa * rb;
                            t_hi += ewa * re;
                        }
                    }
                }
            }

            let mut corr = 0.0f32;
            if need_hi {
                corr += (order[0] * w_hi + order[1] * t_hi) as f32;
            }
            if need_lo {
                corr += (order[2] * w_lo + order[3] * t_lo) as f32;
            }
            out[hi] += corr;
            ip += 1;
        }
    }
}

/// Showdown equity of each of p's hands: the share of one pot p wins when
/// the hand is checked down from here against the players still in, over
/// the other players' reach (card removal exact, a folded player's cards
/// included) and every runout still to come. NaN for a hand no opponent
/// holding is compatible with, and for every hand of a player who folded.
///
/// `mass` is `compatible_mass` for p (the reach of compatible opponent hand
/// pairs). Every such pair leaves the same number of runouts, so the sum of
/// the per-runout masses is `mass` times that count.
pub fn showdown_equity(
    spot: &MwSpot,
    live: u8,
    dealt: &[u8],
    p: usize,
    reach: [&[f32]; NP],
    mass: &[f32],
) -> Vec<f32> {
    use rayon::prelude::*;
    let nh = spot.hands[p].len();
    if live & (1 << p) == 0 {
        return vec![f32::NAN; nh];
    }
    let (q, r) = others(p);
    let in_q = live & (1 << q) != 0;
    let in_r = live & (1 << r) != 0;
    if !in_q && !in_r {
        return mass
            .iter()
            .map(|&m| if m > 0.0 { 1.0 } else { f32::NAN })
            .collect();
    }
    let mut pay = [[0.0f64; 3]; 3];
    for (cq, row) in pay.iter_mut().enumerate() {
        for (cr, v) in row.iter_mut().enumerate() {
            let mut ties = 1.0;
            let mut best = true;
            for (alive, c) in [(in_q, cq), (in_r, cr)] {
                if alive {
                    match c {
                        0 => {}
                        1 => ties += 1.0,
                        _ => best = false,
                    }
                }
            }
            *v = if best { 1.0 / ties } else { 0.0 };
        }
    }
    let board_len = spot.board.len() + dealt.len();
    let dead = dealt.iter().fold(spot.board_mask, |m, &c| m | (1u64 << c));
    let free: Vec<u8> = (0..52u8).filter(|&c| dead & (1u64 << c) == 0).collect();
    let mut runouts: Vec<Vec<u8>> = Vec::new();
    match 5 - board_len {
        0 => runouts.push(dealt.to_vec()),
        1 => {
            for &c in &free {
                let mut d = dealt.to_vec();
                d.push(c);
                runouts.push(d);
            }
        }
        _ => {
            for (i, &a) in free.iter().enumerate() {
                for &b in &free[i + 1..] {
                    runouts.push(vec![a, b]);
                }
            }
        }
    }
    let left = (52 - board_len - 6) as f64;
    let count = match 5 - board_len {
        0 => 1.0,
        1 => left,
        _ => left * (left - 1.0) / 2.0,
    };
    let won: Vec<f64> = runouts
        .par_iter()
        .fold(
            || (vec![0f64; nh], vec![0f32; nh]),
            |(mut acc, mut buf), d| {
                let eval = spot.river.get(d);
                let mut sc = ScratchGuard::acquire();
                let all_q = sc.load_q_sorted(spot, q, reach[q], &eval.sorted[q]);
                if all_q.t != 0.0 {
                    let all_r = sc.load_r_sorted(spot, r, reach[r], &eval.sorted[r]);
                    if all_r.t != 0.0 {
                        sc.build_adj_q();
                        sc.build_adj_r();
                        showdown_loaded(spot, eval, p, &sc, &all_q, &all_r, &pay, &mut buf);
                        for (a, &b) in acc.iter_mut().zip(buf.iter()) {
                            *a += b as f64;
                        }
                    }
                }
                (acc, buf)
            },
        )
        .map(|(acc, _)| acc)
        .reduce(
            || vec![0f64; nh],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        );
    won.iter()
        .zip(mass)
        .map(|(&w, &m)| {
            if m > 0.0 {
                (w / (m as f64 * count)).clamp(0.0, 1.0) as f32
            } else {
                f32::NAN
            }
        })
        .collect()
}

/// O(n^3) reference used by tests.
pub fn terminal_cfv_brute(
    spot: &MwSpot,
    node: &MwNode,
    dealt: &[u8],
    p: usize,
    reach: [&[f32]; NP],
) -> Vec<f64> {
    let pay = spot.payoff_table(node, p);
    let (q, r) = others(p);
    let showdown = node.kind == super::tree::KIND_TERM_SHOWDOWN;
    let eval = if showdown {
        Some(spot.river.get(dealt))
    } else {
        None
    };
    let mut dmask = 0u64;
    for &c in dealt {
        dmask |= 1u64 << c;
    }
    let rank = |o: usize, j: usize| -> u32 {
        let h = &spot.hands[o][j];
        eval.unwrap().rank[crate::cards::combo_index(h.c1, h.c2)]
    };
    let cat = |mine: u32, theirs: u32| {
        if theirs < mine {
            0
        } else if theirs == mine {
            1
        } else {
            2
        }
    };
    let cache = std::sync::Mutex::new(std::collections::HashMap::new());
    spot.hands[p]
        .iter()
        .enumerate()
        .map(|(i, h)| {
            if h.mask & dmask != 0 {
                return 0.0;
            }
            let mut v = 0f64;
            for (jq, hq) in spot.hands[q].iter().enumerate() {
                if hq.mask & (h.mask | dmask) != 0 {
                    continue;
                }
                for (jr, hr) in spot.hands[r].iter().enumerate() {
                    if hr.mask & (h.mask | hq.mask | dmask) != 0 {
                        continue;
                    }
                    let w = reach[q][jq] as f64 * reach[r][jr] as f64;
                    if w == 0.0 {
                        continue;
                    }
                    let u = match (&spot.icm, showdown) {
                        // Exact: every player's hand strength.
                        (Some(icm), true) => {
                            let mut st = [0i32; NP];
                            st[p] = rank(p, i) as i32;
                            st[q] = rank(q, jq) as i32;
                            st[r] = rank(r, jr) as i32;
                            icm.values(node, st, &mut cache.lock().unwrap())[p]
                        }
                        (_, true) => {
                            let s = rank(p, i);
                            pay[cat(s, rank(q, jq))][cat(s, rank(r, jr))]
                        }
                        _ => pay[0][0],
                    };
                    v += w * u;
                }
            }
            v
        })
        .collect()
}

// --- Ordered pair masses (ICM) -------------------------------------------

/// Running sums over one player's hands in strength order.
struct Cum {
    s: Vec<u32>,
    w: Vec<f64>,
    /// c[k] = sum of w[..k].
    c: Vec<f64>,
}

impl Cum {
    fn new(entries: impl Iterator<Item = (u32, f64)>) -> Cum {
        let (mut s, mut w, mut c) = (Vec::new(), Vec::new(), vec![0f64]);
        for (st, x) in entries {
            s.push(st);
            w.push(x);
            c.push(c[c.len() - 1] + x);
        }
        Cum { s, w, c }
    }
    /// Sum over strengths < t.
    #[inline]
    fn below(&self, t: i64) -> f64 {
        self.c[self.s.partition_point(|&x| (x as i64) < t)]
    }
    /// Sum over lo < strength < hi.
    #[inline]
    fn range(&self, lo: i64, hi: i64) -> f64 {
        if hi <= lo + 1 {
            0.0
        } else {
            self.below(hi) - self.below(lo + 1)
        }
    }
    #[inline]
    fn eq(&self, t: i64) -> f64 {
        self.below(t + 1) - self.below(t)
    }
    /// Sum over strengths >= t.
    #[inline]
    fn from(&self, t: i64) -> f64 {
        self.c[self.c.len() - 1] - self.below(t)
    }
}

/// One opponent's sums: all hands and, per card, the hands holding it.
struct OppCum {
    all: Cum,
    card: Vec<Cum>,
}

impl OppCum {
    fn new(
        spot: &MwSpot,
        o: usize,
        sorted: &[(u32, u16)],
        weight: impl Fn(usize) -> f64,
    ) -> OppCum {
        let mut per: Vec<Vec<(u32, f64)>> = vec![Vec::new(); 52];
        let mut all = Vec::with_capacity(sorted.len());
        for &(st, j) in sorted {
            let w = weight(j as usize);
            all.push((st, w));
            let h = &spot.hands[o][j as usize];
            per[h.c1 as usize].push((st, w));
            per[h.c2 as usize].push((st, w));
        }
        OppCum {
            all: Cum::new(all.into_iter()),
            card: per.into_iter().map(|v| Cum::new(v.into_iter())).collect(),
        }
    }
}

pub const NEG_INF: i64 = -1;
pub const POS_INF: i64 = u32::MAX as i64 + 1;

/// Ordered pair masses for each of p's hands h: the reach of opponent hand
/// pairs (a for q, b for r), pairwise disjoint with h, whose strengths lie
/// strictly inside `bounds(h)` = (lo, hi), with a stronger than b (`.0`) and
/// tied with b (`.1`). Exact via inclusion-exclusion over the four cards of
/// b and h, the same way the 3x3 classes are.
#[allow(clippy::too_many_arguments)]
pub fn order_masses(
    spot: &MwSpot,
    eval: &MwRiverEval,
    p: usize,
    q: usize,
    r: usize,
    reach_q: &[f32],
    reach_r: &[f32],
    bounds: impl Fn(u32) -> (i64, i64) + Sync,
    out: &mut [(f64, f64)],
) {
    let (sq, sr) = (&eval.sorted[q], &eval.sorted[r]);
    let (pq, _) = dense(spot, q, reach_q, Some(sq));
    let (pr, _) = dense(spot, r, reach_r, Some(sr));
    let rk = &eval.rank_pair;
    let qc = OppCum::new(spot, q, sq, |j| reach_q[j] as f64);
    let rc = OppCum::new(spot, r, sr, |j| reach_r[j] as f64);
    // Per r hand b: reach times the q mass above b (u) and tied with b
    // (ut), both avoiding b's cards.
    let rank_of = |o: usize, j: usize| {
        let h = &spot.hands[o][j];
        rk[h.c1 as usize * 52 + h.c2 as usize]
    };
    let u_of = |j: usize| {
        let h = &spot.hands[r][j];
        let s = rank_of(r, j) as i64;
        let (b1, b2) = (h.c1 as usize, h.c2 as usize);
        reach_r[j] as f64
            * (qc.all.range(s, POS_INF)
                - qc.card[b1].range(s, POS_INF)
                - qc.card[b2].range(s, POS_INF))
    };
    let ut_of = |j: usize| {
        let h = &spot.hands[r][j];
        let s = rank_of(r, j) as i64;
        let (b1, b2) = (h.c1 as usize, h.c2 as usize);
        reach_r[j] as f64
            * (qc.all.eq(s) - qc.card[b1].eq(s) - qc.card[b2].eq(s) + pq[b1 * 52 + b2])
    };
    let mut u = vec![0f64; reach_r.len()];
    let mut ut = vec![0f64; reach_r.len()];
    for &(_, j) in sr {
        u[j as usize] = u_of(j as usize);
        ut[j as usize] = ut_of(j as usize);
    }
    let uc = OppCum::new(spot, r, sr, |j| u[j]);
    let utc = OppCum::new(spot, r, sr, |j| ut[j]);
    let hands = &spot.hands[p];
    let work = |i: usize, o: &mut (f64, f64)| {
        let h = &hands[i];
        let (h1, h2) = (h.c1 as usize, h.c2 as usize);
        let sh = rk[h1 * 52 + h2] as i64;
        if sh == 0 {
            *o = (0.0, 0.0);
            return;
        }
        let (lo, hi) = bounds(sh as u32);
        let inside = |t: i64| lo < t && t < hi;
        let pr_h = pr[h1 * 52 + h2];
        let pq_h = pq[h1 * 52 + h2];
        // r mass avoiding h, strictly between lo and t / exactly at t.
        let rh_range = |t: i64| {
            rc.all.range(lo, t) - rc.card[h1].range(lo, t) - rc.card[h2].range(lo, t)
                + if lo < sh && sh < t { pr_h } else { 0.0 }
        };
        let rh_eq = |t: i64| {
            rc.all.eq(t) - rc.card[h1].eq(t) - rc.card[h2].eq(t) + if sh == t { pr_h } else { 0.0 }
        };
        // r's own copy of the combo h, if inside.
        let jr = spot.combo_hand[r][spot.pair_combo[h1 * 52 + h2] as usize];
        let (u_h, ut_h) = if jr != NO_HAND && inside(sh) {
            (u[jr as usize], ut[jr as usize])
        } else {
            (0.0, 0.0)
        };
        // Singles and pairs of b's cards (u, ut).
        let mut w =
            uc.all.range(lo, hi) - uc.card[h1].range(lo, hi) - uc.card[h2].range(lo, hi) + u_h;
        let mut t =
            utc.all.range(lo, hi) - utc.card[h1].range(lo, hi) - utc.card[h2].range(lo, hi) + ut_h;
        // a strictly between b and hi, not just above b.
        if hi < POS_INF {
            w -= qc.all.from(hi) * rh_range(hi);
            for c in 0..52 {
                if c == h1 || c == h2 {
                    continue;
                }
                let qa = qc.card[c].from(hi);
                if qa == 0.0 {
                    continue;
                }
                let mut rb = rc.card[c].range(lo, hi);
                for hj in [h1, h2] {
                    if inside(rk[c * 52 + hj] as i64) {
                        rb -= pr[c * 52 + hj];
                    }
                }
                w += qa * rb;
            }
        }
        // a holds a card of h.
        for hj in [h1, h2] {
            let list = &qc.card[hj];
            for k in 0..list.s.len() {
                let sa = list.s[k] as i64;
                if !inside(sa) || list.w[k] == 0.0 {
                    continue;
                }
                w -= list.w[k] * rh_range(sa);
                t -= list.w[k] * rh_eq(sa);
            }
        }
        // a is h itself.
        if pq_h != 0.0 && inside(sh) {
            w += pq_h * rh_range(sh);
            t += pq_h * rh_eq(sh);
        }
        // a pairs a card x of b with a card of h.
        for hj in [h1, h2] {
            for x in 0..52 {
                if x == h1 || x == h2 {
                    continue;
                }
                let wa = pq[x * 52 + hj];
                if wa == 0.0 {
                    continue;
                }
                let ta = rk[x * 52 + hj] as i64;
                if !inside(ta) {
                    continue;
                }
                let mut rb = rc.card[x].range(lo, ta);
                let mut re = rc.card[x].eq(ta);
                for hk in [h1, h2] {
                    let tb = rk[x * 52 + hk] as i64;
                    if lo < tb && tb < ta {
                        rb -= pr[x * 52 + hk];
                    }
                    if tb == ta {
                        re -= pr[x * 52 + hk];
                    }
                }
                w += wa * rb;
                t += wa * re;
            }
        }
        *o = (w, t);
    };
    use rayon::prelude::*;
    out.par_iter_mut().enumerate().for_each(|(i, o)| work(i, o));
}

// --- Single-hand zero-allocation terminal evaluation ---------------------

/// Reach mass of the opponents' compatible hand pairs for a single hand
/// `hand_idx` of player `p`. Matches `compatible_mass(...)[hand_idx]`.
pub fn compatible_mass_for_hand(
    spot: &MwSpot,
    p: usize,
    hand_idx: usize,
    reach: [&[f32]; NP],
) -> f32 {
    let (q, r) = others(p);
    let h_mask = spot.hands[p][hand_idx].mask;
    all_mass_for_hand(spot, q, r, h_mask, reach[q], reach[r], 1.0) as f32
}

/// Counterfactual value for a single hand `hand_idx` of player `p` at a
/// terminal node. Matches `terminal_cfv(...)[hand_idx]` without allocating or
/// sweeping the rest of `p`'s range.
pub fn terminal_cfv_for_hand(
    spot: &MwSpot,
    node: &MwNode,
    dealt: &[u8],
    p: usize,
    hand_idx: usize,
    reach: [&[f32]; NP],
) -> f32 {
    let mut dealt_mask = 0u64;
    for &c in dealt {
        dealt_mask |= 1u64 << c;
    }
    terminal_cfv_for_hand_f64(spot, node, dealt, dealt_mask, p, hand_idx, reach) as f32
}

/// Internal `f64` single-hand terminal evaluator accepting a precomputed
/// `dealt_mask` so chance nodes never need to copy or zero opponent reaches.
pub(crate) fn terminal_cfv_for_hand_f64(
    spot: &MwSpot,
    node: &MwNode,
    dealt: &[u8],
    dealt_mask: u64,
    p: usize,
    hand_idx: usize,
    reach: [&[f32]; NP],
) -> f64 {
    let h = &spot.hands[p][hand_idx];
    if h.mask & dealt_mask != 0 {
        return 0.0;
    }
    let pay = spot.payoff_table(node, p);
    let (q, r) = others(p);
    let p00 = pay[0][0];
    let only_all = pay
        .iter()
        .all(|row| row.iter().all(|&v| (v - p00).abs() < 1e-12));
    let mut val = if only_all || node.kind != super::tree::KIND_TERM_SHOWDOWN {
        all_mass_for_hand(spot, q, r, h.mask | dealt_mask, reach[q], reach[r], p00)
    } else {
        let eval = spot.river.get(dealt);
        showdown_for_hand(spot, eval, p, q, r, hand_idx, reach[q], reach[r], &pay)
    };
    if let (Some(icm), super::tree::KIND_TERM_SHOWDOWN) = (&spot.icm, node.kind) {
        let order = icm.order(node, p);
        if order != [0.0; 4] {
            val += icm_order_terms_for_hand(
                spot,
                order,
                node,
                spot.river.get(dealt),
                p,
                q,
                r,
                hand_idx,
                reach,
            );
        }
    }
    val
}

#[allow(clippy::too_many_arguments)]
fn all_mass_for_hand(
    spot: &MwSpot,
    q: usize,
    r: usize,
    forbid_mask: u64,
    reach_q: &[f32],
    reach_r: &[f32],
    amount: f64,
) -> f64 {
    if amount == 0.0 {
        return 0.0;
    }
    let hands_q = &spot.hands[q];
    let hands_r = &spot.hands[r];
    let hc_q = &spot.hand_combo[q];
    let ch_r = &spot.combo_hand[r];
    let mut sq = SetSums::new();
    let mut k = 0.0f64;
    for (j, &w_f32) in reach_q.iter().enumerate() {
        let w = w_f32 as f64;
        if w == 0.0 {
            continue;
        }
        let hq = &hands_q[j];
        if hq.mask & forbid_mask != 0 {
            continue;
        }
        sq.add(hq.c1, hq.c2, w);
        let jr = ch_r[hc_q[j] as usize];
        if jr != NO_HAND {
            k += w * reach_r[jr as usize] as f64;
        }
    }
    if sq.t == 0.0 {
        return 0.0;
    }
    let mut sr = SetSums::new();
    for (j, &w_f32) in reach_r.iter().enumerate() {
        let w = w_f32 as f64;
        if w == 0.0 {
            continue;
        }
        let hr = &hands_r[j];
        if hr.mask & forbid_mask != 0 {
            continue;
        }
        sr.add(hr.c1, hr.c2, w);
    }
    if sr.t == 0.0 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    for c in 0..52 {
        dot += sq.s[c] * sr.s[c];
    }
    amount * (sq.t * sr.t - dot + k)
}

#[allow(clippy::too_many_arguments)]
fn showdown_for_hand(
    spot: &MwSpot,
    eval: &MwRiverEval,
    p: usize,
    q: usize,
    r: usize,
    hand_idx: usize,
    reach_q: &[f32],
    reach_r: &[f32],
    pay: &[[f64; 3]; 3],
) -> f64 {
    let h = &spot.hands[p][hand_idx];
    let sh = eval.rank_pair[h.c1 as usize * 52 + h.c2 as usize];
    if sh == 0 {
        return 0.0;
    }
    let h_mask = h.mask;
    let hands_q = &spot.hands[q];
    let hands_r = &spot.hands[r];
    let hc_q = &spot.hand_combo[q];
    let ch_r = &spot.combo_hand[r];

    let mut bq = [SetSums::new(), SetSums::new(), SetSums::new()];
    let mut br = [SetSums::new(), SetSums::new(), SetSums::new()];
    let mut k_same = [0.0f64; 3];

    for &(rank, j_u16) in &eval.sorted[q] {
        let j = j_u16 as usize;
        let w = reach_q[j] as f64;
        if w == 0.0 {
            continue;
        }
        let hq = &hands_q[j];
        if hq.mask & h_mask != 0 {
            continue;
        }
        let cat = if rank < sh {
            0
        } else if rank == sh {
            1
        } else {
            2
        };
        bq[cat].add(hq.c1, hq.c2, w);
        let jr = ch_r[hc_q[j] as usize];
        if jr != NO_HAND {
            k_same[cat] += w * reach_r[jr as usize] as f64;
        }
    }
    if bq[0].t == 0.0 && bq[1].t == 0.0 && bq[2].t == 0.0 {
        return 0.0;
    }
    for &(rank, j_u16) in &eval.sorted[r] {
        let j = j_u16 as usize;
        let w = reach_r[j] as f64;
        if w == 0.0 {
            continue;
        }
        let hr = &hands_r[j];
        if hr.mask & h_mask != 0 {
            continue;
        }
        let cat = if rank < sh {
            0
        } else if rank == sh {
            1
        } else {
            2
        };
        br[cat].add(hr.c1, hr.c2, w);
    }
    if br[0].t == 0.0 && br[1].t == 0.0 && br[2].t == 0.0 {
        return 0.0;
    }

    let mut v = 0.0f64;
    for cq in 0..3 {
        if bq[cq].t == 0.0 {
            continue;
        }
        for cr in 0..3 {
            let pval = pay[cq][cr];
            if pval == 0.0 || br[cr].t == 0.0 {
                continue;
            }
            let mut dot = 0.0f64;
            for c in 0..52 {
                dot += bq[cq].s[c] * br[cr].s[c];
            }
            let k = if cq == cr { k_same[cq] } else { 0.0 };
            v += pval * (bq[cq].t * br[cr].t - dot + k);
        }
    }
    v
}

#[allow(clippy::too_many_arguments)]
fn icm_order_terms_for_hand(
    spot: &MwSpot,
    order: [f64; 4],
    node: &MwNode,
    eval: &MwRiverEval,
    p: usize,
    q: usize,
    r: usize,
    hand_idx: usize,
    reach: [&[f32]; NP],
) -> f64 {
    let h = &spot.hands[p][hand_idx];
    let sh = eval.rank_pair[h.c1 as usize * 52 + h.c2 as usize];
    if sh == 0 {
        return 0.0;
    }
    let h_mask = h.mask;
    let mut corr = 0.0f64;
    if node.live & (1 << p) == 0 {
        if order[0] != 0.0 || order[1] != 0.0 {
            let (w, t) = order_mass_for_hand(
                spot, eval, q, r, h_mask, reach[q], reach[r], NEG_INF, POS_INF,
            );
            corr += order[0] * w + order[1] * t;
        }
    } else {
        if order[0] != 0.0 || order[1] != 0.0 {
            let (w, t) = order_mass_for_hand(
                spot, eval, q, r, h_mask, reach[q], reach[r], sh as i64, POS_INF,
            );
            corr += order[0] * w + order[1] * t;
        }
        if order[2] != 0.0 || order[3] != 0.0 {
            let (w, t) = order_mass_for_hand(
                spot, eval, q, r, h_mask, reach[q], reach[r], NEG_INF, sh as i64,
            );
            corr += order[2] * w + order[3] * t;
        }
    }
    corr
}

#[allow(clippy::too_many_arguments)]
fn order_mass_for_hand(
    spot: &MwSpot,
    eval: &MwRiverEval,
    q: usize,
    r: usize,
    h_mask: u64,
    reach_q: &[f32],
    reach_r: &[f32],
    lo: i64,
    hi: i64,
) -> (f64, f64) {
    let sq = &eval.sorted[q];
    let sr = &eval.sorted[r];
    let hands_q = &spot.hands[q];
    let hands_r = &spot.hands[r];
    let hc_q = &spot.hand_combo[q];
    let ch_r = &spot.combo_hand[r];

    let mut iq = sq.partition_point(|&(s, _)| (s as i64) <= lo);
    let mut ir = sr.partition_point(|&(s, _)| (s as i64) <= lo);
    let mut below_r = SetSums::new();
    let mut w = 0.0f64;
    let mut t = 0.0f64;

    while iq < sq.len() && (sq[iq].0 as i64) < hi {
        let s = sq[iq].0;
        while ir < sr.len() && sr[ir].0 < s {
            let j = sr[ir].1 as usize;
            let wr = reach_r[j] as f64;
            if wr != 0.0 {
                let hr = &hands_r[j];
                if hr.mask & h_mask == 0 {
                    below_r.add(hr.c1, hr.c2, wr);
                }
            }
            ir += 1;
        }
        let mut iq_end = iq + 1;
        while iq_end < sq.len() && sq[iq_end].0 == s {
            iq_end += 1;
        }
        let mut ir_end = ir;
        while ir_end < sr.len() && sr[ir_end].0 == s {
            ir_end += 1;
        }

        if below_r.t != 0.0 {
            for &(_, j_u16) in &sq[iq..iq_end] {
                let j = j_u16 as usize;
                let wq = reach_q[j] as f64;
                if wq == 0.0 {
                    continue;
                }
                let hq = &hands_q[j];
                if hq.mask & h_mask != 0 {
                    continue;
                }
                w += wq * (below_r.t - below_r.s[hq.c1 as usize] - below_r.s[hq.c2 as usize]);
            }
        }

        if ir < ir_end {
            let nq = iq_end - iq;
            let nr = ir_end - ir;
            if nq * nr <= 32 {
                for &(_, jq_u16) in &sq[iq..iq_end] {
                    let jq = jq_u16 as usize;
                    let wq = reach_q[jq] as f64;
                    if wq == 0.0 {
                        continue;
                    }
                    let hq = &hands_q[jq];
                    if hq.mask & h_mask != 0 {
                        continue;
                    }
                    let forbid = h_mask | hq.mask;
                    for &(_, jr_u16) in &sr[ir..ir_end] {
                        let jr = jr_u16 as usize;
                        let wr = reach_r[jr] as f64;
                        if wr != 0.0 && hands_r[jr].mask & forbid == 0 {
                            t += wq * wr;
                        }
                    }
                }
            } else {
                let mut eq_q = SetSums::new();
                let mut eq_r = SetSums::new();
                let mut k_eq = 0.0f64;
                for &(_, jq_u16) in &sq[iq..iq_end] {
                    let jq = jq_u16 as usize;
                    let wq = reach_q[jq] as f64;
                    if wq == 0.0 {
                        continue;
                    }
                    let hq = &hands_q[jq];
                    if hq.mask & h_mask != 0 {
                        continue;
                    }
                    eq_q.add(hq.c1, hq.c2, wq);
                    let jr = ch_r[hc_q[jq] as usize];
                    if jr != NO_HAND {
                        k_eq += wq * reach_r[jr as usize] as f64;
                    }
                }
                if eq_q.t != 0.0 {
                    for &(_, jr_u16) in &sr[ir..ir_end] {
                        let jr = jr_u16 as usize;
                        let wr = reach_r[jr] as f64;
                        if wr == 0.0 {
                            continue;
                        }
                        let hr = &hands_r[jr];
                        if hr.mask & h_mask != 0 {
                            continue;
                        }
                        eq_r.add(hr.c1, hr.c2, wr);
                    }
                    if eq_r.t != 0.0 {
                        let mut dot = 0.0f64;
                        for c in 0..52 {
                            dot += eq_q.s[c] * eq_r.s[c];
                        }
                        t += eq_q.t * eq_r.t - dot + k_eq;
                    }
                }
            }
            for &(_, jr_u16) in &sr[ir..ir_end] {
                let jr = jr_u16 as usize;
                let wr = reach_r[jr] as f64;
                if wr != 0.0 {
                    let hr = &hands_r[jr];
                    if hr.mask & h_mask == 0 {
                        below_r.add(hr.c1, hr.c2, wr);
                    }
                }
            }
            ir = ir_end;
        }
        iq = iq_end;
    }

    (w, t)
}
