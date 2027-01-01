//! Vectorized CFR for three-player postflop trees (CPU).
//!
//! Alternating updates: each iteration runs one traversal per player. A
//! traversal carries the traverser's reach and both opponents' reaches;
//! terminals use the exact three-player evaluators in `eval`. Chance nodes
//! parallelize over cards and fold suit-isomorphic cards onto one
//! representative, as the heads-up solver does.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use rayon::prelude::*;
use serde::Serialize;

use super::{
    eval::{terminal_cfv, terminal_cfv_for_hand_f64},
    game::MwSpot,
    tree::{MwNode, KIND_ACTION, KIND_CHANCE, KIND_TERM_FOLD, KIND_TERM_SHOWDOWN, NP},
};
use crate::{
    cfr::{regret_match, regret_match_inplace, regret_match_q, Algorithm, Discounts, RunOptions},
    scratch::Buf,
    store::{Storage, Store},
    tree::SENTINEL,
};

/// Cards dealt below the root board.
#[derive(Debug, Copy, Clone, Default)]
pub struct Dealt {
    pub cards: [u8; 2],
    pub len: u8,
}

impl Dealt {
    pub fn push(mut self, c: u8) -> Self {
        self.cards[self.len as usize] = c;
        self.len += 1;
        self
    }
    pub fn contains(&self, c: u8) -> bool {
        self.as_slice().contains(&c)
    }
    pub fn as_slice(&self) -> &[u8] {
        &self.cards[..self.len as usize]
    }
}

impl From<Dealt> for crate::game::Dealt {
    fn from(d: Dealt) -> Self {
        crate::game::Dealt {
            cards: d.cards,
            len: d.len,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct MwProgress {
    pub iteration: u32,
    /// Each player's best-response gain over its current EV, in chips.
    pub gaps: [f64; NP],
    /// Each player's EV under the average profile, in chips.
    pub evs: [f64; NP],
    /// Mean gap (NashConv / 3), in chips and in % of the starting pot.
    pub exploit_chips: f64,
    pub exploit_pct_pot: f64,
    pub elapsed_secs: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EvalMode {
    BestResponse,
    Average,
}

pub struct MwSolver {
    pub spot: Arc<MwSpot>,
    pub storage: Storage,
    pub regrets: [Store; NP],
    pub strat: [Store; NP],
    pub preds: Option<Box<[Store; NP]>>,
    pub iteration: u32,
    /// Iterations the regrets have behind them beyond `iteration`
    /// (`Discounts::regrets_ahead`); not saved.
    pub(crate) regrets_ahead: u32,
    pub algo: Algorithm,
    pub use_isomorphism: bool,
    /// Fixed strategies by node (na*nh, action-major).
    pub locks: std::collections::HashMap<u32, Vec<f32>>,
    sym_dirty: bool,
}

impl MwSolver {
    pub fn new(spot: Arc<MwSpot>, storage: Storage) -> MwSolver {
        let nn = spot.tree.nodes.len();
        let ds = spot.tree.data_size;
        let signed = |len: u64| match storage {
            Storage::F32 => Store::f32(len),
            Storage::Compressed => Store::i16(len, nn),
        };
        let unsigned = |len: u64| match storage {
            Storage::F32 => Store::f32(len),
            Storage::Compressed => Store::u16(len, nn),
        };
        MwSolver {
            regrets: std::array::from_fn(|p| signed(ds[p])),
            strat: std::array::from_fn(|p| unsigned(ds[p])),
            preds: None,
            spot,
            storage,
            iteration: 0,
            regrets_ahead: 0,
            algo: Algorithm::Dcfr,
            use_isomorphism: true,
            locks: Default::default(),
            sym_dirty: false,
        }
    }

    pub fn arena_bytes(&self) -> u64 {
        let mut t: u64 = self
            .regrets
            .iter()
            .chain(self.strat.iter())
            .map(Store::bytes)
            .sum();
        if let Some(p) = &self.preds {
            t += p.iter().map(Store::bytes).sum::<u64>();
        }
        t
    }

    fn ensure_preds(&mut self) {
        if self.preds.is_some() {
            return;
        }
        let nn = self.spot.tree.nodes.len();
        let ds = self.spot.tree.data_size;
        let mk = |len: u64| match self.storage {
            Storage::F32 => Store::f32(len),
            Storage::Compressed => Store::i16(len, nn),
        };
        self.preds = Some(Box::new(std::array::from_fn(|p| mk(ds[p]))));
    }

    #[inline]
    fn node(&self, idx: u32) -> &MwNode {
        &self.spot.tree.nodes[idx as usize]
    }

    pub fn iterate(&mut self) {
        if self.algo == Algorithm::PcfrPlus {
            self.ensure_preds();
        }
        self.sym_dirty = true;
        self.iteration += 1;
        let disc = Discounts::for_solve(self.algo, self.spot.board.len(), self.iteration)
            .regrets_ahead(self.algo, self.iteration, self.regrets_ahead);
        for p in 0..NP {
            let mut out = Buf::zeroed(self.spot.hands[p].len());
            let w = &self.spot.weights;
            self.cfr(
                0,
                p,
                [&w[0], &w[1], &w[2]],
                Dealt::default(),
                &disc,
                &mut out,
            );
        }
    }

    pub fn current_strategy(&self, node_idx: u32, node: &MwNode, sigma: &mut [f32]) {
        if let Some(lock) = self.locks.get(&node_idx) {
            sigma.copy_from_slice(lock);
            return;
        }
        let p = node.player as usize;
        let nh = self.spot.hands[p].len();
        let na = node.num_children as usize;
        let n = na * nh;
        let off = node.data_offset;
        let preds = if self.algo == Algorithm::PcfrPlus {
            self.preds.as_deref()
        } else {
            None
        };
        match (&self.regrets[p], preds) {
            (Store::F32(rb), None) => regret_match(unsafe { rb.slice(off, n) }, na, nh, sigma),
            (Store::F32(rb), Some(pr)) => {
                let r = unsafe { rb.slice(off, n) };
                let Store::F32(pb) = &pr[p] else {
                    unreachable!()
                };
                let pv = unsafe { pb.slice(off, n) };
                for i in 0..n {
                    sigma[i] = r[i].max(0.0) + pv[i];
                }
                regret_match_inplace(sigma, na, nh);
            }
            (Store::I16 { q, .. }, None) => {
                regret_match_q(unsafe { q.slice(off, n) }, na, nh, sigma)
            }
            (Store::I16 { q, scale }, Some(pr)) => {
                let qr = unsafe { q.slice(off, n) };
                let kr = unsafe { scale.read_at(node_idx as usize) } / 32767.0;
                let Store::I16 { q: pq, scale: ps } = &pr[p] else {
                    unreachable!()
                };
                let qp = unsafe { pq.slice(off, n) };
                let kp = unsafe { ps.read_at(node_idx as usize) } / 32767.0;
                for i in 0..n {
                    sigma[i] = qr[i].max(0) as f32 * kr + qp[i] as f32 * kp;
                }
                regret_match_inplace(sigma, na, nh);
            }
            _ => unreachable!("regret store mismatch"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_node(
        &self,
        node_idx: u32,
        node: &MwNode,
        p: usize,
        sigma: &[f32],
        vals: &[f32],
        out: &[f32],
        reach_p: &[f32],
        disc: &Discounts,
    ) {
        let nh = self.spot.hands[p].len();
        let na = node.num_children as usize;
        let n = na * nh;
        let off = node.data_offset;
        let preds = if self.algo == Algorithm::PcfrPlus {
            self.preds.as_deref()
        } else {
            None
        };
        match self.storage {
            Storage::F32 => {
                let Store::F32(rb) = &self.regrets[p] else {
                    unreachable!()
                };
                let Store::F32(sb) = &self.strat[p] else {
                    unreachable!()
                };
                let regrets = unsafe { rb.slice(off, n) };
                let strat = unsafe { sb.slice(off, n) };
                for a in 0..na {
                    let base = a * nh;
                    for i in 0..nh {
                        let r = regrets[base + i];
                        let d = if r > 0.0 { disc.pos } else { disc.neg };
                        regrets[base + i] = r * d + (vals[base + i] - out[i]);
                        strat[base + i] =
                            strat[base + i] * disc.strat + reach_p[i] * sigma[base + i];
                    }
                }
                if let Some(pr) = preds {
                    let Store::F32(pb) = &pr[p] else {
                        unreachable!()
                    };
                    let pv = unsafe { pb.slice(off, n) };
                    for a in 0..na {
                        for i in 0..nh {
                            pv[a * nh + i] = vals[a * nh + i] - out[i];
                        }
                    }
                }
            }
            Storage::Compressed => {
                let Store::I16 {
                    q: rq,
                    scale: rscale,
                } = &self.regrets[p]
                else {
                    unreachable!()
                };
                let Store::U16 {
                    q: sq,
                    scale: sscale,
                } = &self.strat[p]
                else {
                    unreachable!()
                };
                let rq = unsafe { rq.slice(off, n) };
                let sq = unsafe { sq.slice(off, n) };
                let kr = unsafe { rscale.read_at(node_idx as usize) } / 32767.0;
                let kss = unsafe { sscale.read_at(node_idx as usize) } / 65535.0 * disc.strat;
                let mut rbuf = Buf::for_overwrite(n);
                let mut sbuf = Buf::for_overwrite(n);
                let (mut rmax, mut smax) = (0f32, 0f32);
                for a in 0..na {
                    let base = a * nh;
                    for i in 0..nh {
                        let qv = rq[base + i];
                        let d = if qv > 0 { disc.pos } else { disc.neg };
                        let nr = qv as f32 * kr * d + (vals[base + i] - out[i]);
                        rbuf[base + i] = nr;
                        rmax = rmax.max(nr.abs());
                        let s = sq[base + i] as f32 * kss + reach_p[i] * sigma[base + i];
                        sbuf[base + i] = s;
                        smax = smax.max(s);
                    }
                }
                unsafe {
                    let seed = ((self.iteration as u64) << 32) | node_idx as u64;
                    rscale.write_at(
                        node_idx as usize,
                        crate::store::quantize_i16_unbiased(&rbuf, rmax, rq, seed),
                    );
                    sscale.write_at(
                        node_idx as usize,
                        crate::store::quantize_u16_unbiased(
                            &sbuf,
                            smax,
                            sq,
                            seed ^ 0xD1B5_4A32_D192_ED03,
                        ),
                    );
                }
                if let Some(pr) = preds {
                    let mut pmax = 0f32;
                    for a in 0..na {
                        for i in 0..nh {
                            let d = vals[a * nh + i] - out[i];
                            rbuf[a * nh + i] = d;
                            pmax = pmax.max(d.abs());
                        }
                    }
                    let Store::I16 { q: pq, scale: ps } = &pr[p] else {
                        unreachable!()
                    };
                    unsafe {
                        ps.write_at(
                            node_idx as usize,
                            crate::store::quantize_i16(&rbuf, pmax, pq.slice(off, n)),
                        );
                    }
                }
            }
        }
    }

    /// Vector CFR traversal for traverser `p`; `out` must be zeroed.
    #[allow(clippy::too_many_arguments)]
    fn cfr(
        &self,
        node_idx: u32,
        p: usize,
        reach: [&[f32]; NP],
        dealt: Dealt,
        disc: &Discounts,
        out: &mut [f32],
    ) {
        let node = self.node(node_idx);
        let spot = &*self.spot;
        match node.kind {
            KIND_TERM_FOLD | KIND_TERM_SHOWDOWN => {
                if opponents_dead(p, &reach) {
                    return;
                }
                terminal_cfv(spot, node, dealt.as_slice(), p, reach, out);
            }
            KIND_CHANCE => {
                self.chance_node(node, p, reach, dealt, out, &|s, c, r, d, o| {
                    s.cfr(c, p, r, d, disc, o)
                });
            }
            KIND_ACTION => {
                let na = node.num_children as usize;
                let actor = node.player as usize;
                let nh_a = spot.hands[actor].len();
                let mut sigma = Buf::for_overwrite(na * nh_a);
                self.current_strategy(node_idx, node, &mut sigma);
                let mut rbuf = Buf::for_overwrite(nh_a);
                if actor == p {
                    let nh = nh_a;
                    let mut vals = Buf::zeroed(na * nh);
                    for a in 0..na {
                        let sig = &sigma[a * nh..(a + 1) * nh];
                        for i in 0..nh {
                            rbuf[i] = reach[p][i] * sig[i];
                        }
                        let mut r = reach;
                        r[p] = &rbuf;
                        self.cfr(
                            spot.tree.child(node, a),
                            p,
                            r,
                            dealt,
                            disc,
                            &mut vals[a * nh..(a + 1) * nh],
                        );
                    }
                    for a in 0..na {
                        let sig = &sigma[a * nh..(a + 1) * nh];
                        let v = &vals[a * nh..(a + 1) * nh];
                        for i in 0..nh {
                            out[i] += sig[i] * v[i];
                        }
                    }
                    if !self.locks.contains_key(&node_idx) {
                        self.update_node(node_idx, node, p, &sigma, &vals, out, reach[p], disc);
                    }
                } else {
                    let nh = spot.hands[p].len();
                    let mut child_out = Buf::for_overwrite(nh);
                    for a in 0..na {
                        let sig = &sigma[a * nh_a..(a + 1) * nh_a];
                        for j in 0..nh_a {
                            rbuf[j] = reach[actor][j] * sig[j];
                        }
                        let mut r = reach;
                        r[actor] = &rbuf;
                        child_out.fill(0.0);
                        self.cfr(spot.tree.child(node, a), p, r, dealt, disc, &mut child_out);
                        for i in 0..nh {
                            out[i] += child_out[i];
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    /// Chance node shared by all traversals: zero hands holding the dealt
    /// card, recurse once per suit orbit, synthesize the rest by permuting
    /// hand indices, then divide by the number of possible cards.
    #[allow(clippy::type_complexity)]
    fn chance_node(
        &self,
        node: &MwNode,
        p: usize,
        reach: [&[f32]; NP],
        dealt: Dealt,
        out: &mut [f32],
        recurse: &(dyn Fn(&Self, u32, [&[f32]; NP], Dealt, &mut [f32]) + Sync),
    ) {
        let spot = &*self.spot;
        let nh = spot.hands[p].len();
        // 52 - board - 6 hole cards: turn 43, river 42.
        let divisor = (44 - node.street as i32) as f32;
        let cards: Vec<u8> = (0..52u8)
            .filter(|&c| {
                spot.tree.children[node.children_start as usize + c as usize] != SENTINEL
                    && !dealt.contains(c)
            })
            .collect();
        let mut rep_of = [255u8; 52];
        let mut perm_of = [0usize; 52];
        if self.use_isomorphism && spot.suit_perms.len() > 1 {
            let valid = spot.perms_fixing(dealt.as_slice());
            for &c in &cards {
                (rep_of[c as usize], perm_of[c as usize]) = spot.card_rep(c, &valid);
            }
        } else {
            for &c in &cards {
                rep_of[c as usize] = c;
            }
        }
        let reps: Vec<u8> = cards
            .iter()
            .copied()
            .filter(|&c| rep_of[c as usize] == c)
            .collect();
        let run = |c: u8| -> (u8, Buf) {
            let child = spot.tree.children[node.children_start as usize + c as usize];
            let cm = 1u64 << c;
            let bufs: [Buf; NP] = std::array::from_fn(|o| {
                let mut b = Buf::for_overwrite(spot.hands[o].len());
                for (j, h) in spot.hands[o].iter().enumerate() {
                    b[j] = if h.mask & cm != 0 { 0.0 } else { reach[o][j] };
                }
                b
            });
            let mut co = Buf::zeroed(nh);
            recurse(
                self,
                child,
                [&bufs[0], &bufs[1], &bufs[2]],
                dealt.push(c),
                &mut co,
            );
            (c, co)
        };
        let results: Vec<(u8, Buf)> = reps.par_iter().map(|&c| run(c)).collect();
        let mut by_card: [Option<&[f32]>; 52] = [None; 52];
        for (c, v) in &results {
            by_card[*c as usize] = Some(&v[..]);
        }
        for &c in &cards {
            let rep = rep_of[c as usize];
            let co = by_card[rep as usize].expect("orbit representative traversed");
            let cm = 1u64 << c;
            if c == rep {
                for (i, h) in spot.hands[p].iter().enumerate() {
                    if h.mask & cm == 0 {
                        out[i] += co[i];
                    }
                }
            } else {
                let tbl = &spot.hand_perm[p][perm_of[c as usize]];
                for (i, h) in spot.hands[p].iter().enumerate() {
                    if h.mask & cm == 0 {
                        out[i] += co[tbl[i] as usize];
                    }
                }
            }
        }
        let inv = 1.0 / divisor;
        for x in out.iter_mut() {
            *x *= inv;
        }
    }

    /// Normalized cumulative strategy (or the lock) for an action node.
    pub fn average_strategy_into(&self, node_idx: u32, node: &MwNode, sigma: &mut [f32]) {
        if let Some(lock) = self.locks.get(&node_idx) {
            sigma.copy_from_slice(lock);
            return;
        }
        let p = node.player as usize;
        let nh = self.spot.hands[p].len();
        let na = node.num_children as usize;
        unsafe { self.strat[p].read_f32(node_idx, node.data_offset, na * nh, sigma) };
        for i in 0..nh {
            let s: f32 = (0..na).map(|a| sigma[a * nh + i]).sum();
            if s > 0.0 {
                for a in 0..na {
                    sigma[a * nh + i] /= s;
                }
            } else {
                let u = 1.0 / na as f32;
                for a in 0..na {
                    sigma[a * nh + i] = u;
                }
            }
        }
    }

    pub fn average_strategy(&self, node_idx: u32) -> Vec<f32> {
        let node = self.node(node_idx);
        let n = node.num_children as usize * self.spot.hands[node.player as usize].len();
        let mut v = vec![0f32; n];
        self.average_strategy_into(node_idx, node, &mut v);
        v
    }

    /// Read-only traversal: player `p` plays a best response (or the
    /// average strategy); the others play their average strategies.
    fn eval_into(
        &self,
        node_idx: u32,
        p: usize,
        reach: [&[f32]; NP],
        dealt: Dealt,
        mode: EvalMode,
        out: &mut [f32],
    ) {
        if opponents_dead(p, &reach) {
            return;
        }
        let node = self.node(node_idx);
        let spot = &*self.spot;
        match node.kind {
            KIND_TERM_FOLD | KIND_TERM_SHOWDOWN => {
                terminal_cfv(spot, node, dealt.as_slice(), p, reach, out)
            }
            KIND_CHANCE => self.chance_node(node, p, reach, dealt, out, &|s, c, r, d, o| {
                s.eval_into(c, p, r, d, mode, o)
            }),
            KIND_ACTION => {
                let na = node.num_children as usize;
                let actor = node.player as usize;
                let nh_a = spot.hands[actor].len();
                let nh = spot.hands[p].len();
                let mut sigma = Buf::for_overwrite(na * nh_a);
                self.average_strategy_into(node_idx, node, &mut sigma);
                let mut vals = Buf::for_overwrite(nh);
                if actor == p {
                    let free =
                        mode == EvalMode::BestResponse && !self.locks.contains_key(&node_idx);
                    for a in 0..na {
                        vals.fill(0.0);
                        self.eval_into(spot.tree.child(node, a), p, reach, dealt, mode, &mut vals);
                        if free {
                            if a == 0 {
                                out.copy_from_slice(&vals);
                            } else {
                                for i in 0..nh {
                                    out[i] = out[i].max(vals[i]);
                                }
                            }
                        } else {
                            let sig = &sigma[a * nh..(a + 1) * nh];
                            for i in 0..nh {
                                out[i] += sig[i] * vals[i];
                            }
                        }
                    }
                } else {
                    let mut rbuf = Buf::for_overwrite(nh_a);
                    for a in 0..na {
                        let sig = &sigma[a * nh_a..(a + 1) * nh_a];
                        for j in 0..nh_a {
                            rbuf[j] = reach[actor][j] * sig[j];
                        }
                        let mut r = reach;
                        r[actor] = &rbuf;
                        vals.fill(0.0);
                        self.eval_into(spot.tree.child(node, a), p, r, dealt, mode, &mut vals);
                        for i in 0..nh {
                            out[i] += vals[i];
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    /// Per-hand counterfactual values for `p` from `node_idx` given reaches.
    pub fn node_values(
        &self,
        node_idx: u32,
        p: usize,
        reach: [&[f32]; NP],
        dealt: Dealt,
        best_response: bool,
    ) -> Vec<f32> {
        let mut out = vec![0f32; self.spot.hands[p].len()];
        let mode = if best_response {
            EvalMode::BestResponse
        } else {
            EvalMode::Average
        };
        self.eval_into(node_idx, p, reach, dealt, mode, &mut out);
        out
    }

    /// Normalized cumulative strategy (or lock) for a single hand `hand_idx` at `node_idx`.
    /// `out` must have length `node.num_children as usize`.
    pub fn average_strategy_for_hand(
        &self,
        node_idx: u32,
        node: &MwNode,
        hand_idx: usize,
        out: &mut [f32],
    ) {
        let p = node.player as usize;
        let nh = self.spot.hands[p].len();
        let na = node.num_children as usize;
        debug_assert_eq!(out.len(), na);
        if let Some(lock) = self.locks.get(&node_idx) {
            for (a, dst) in out.iter_mut().enumerate() {
                *dst = lock[a * nh + hand_idx];
            }
            return;
        }
        let mut s = 0.0f32;
        for (a, dst) in out.iter_mut().enumerate() {
            let v =
                unsafe { self.strat[p].read_f32_at(node_idx, node.data_offset, a * nh + hand_idx) };
            *dst = v;
            s += v;
        }
        if s > 0.0 {
            let inv = 1.0 / s;
            for dst in out.iter_mut() {
                *dst *= inv;
            }
        } else {
            let u = 1.0 / na as f32;
            out.fill(u);
        }
    }

    /// Counterfactual value of a single hand `hand_idx` of player `p` at `node_idx`.
    /// Matches `self.node_values(node_idx, p, reach, dealt, best_response)[hand_idx]`
    /// within floating-point rounding while traversing only the target hand.
    pub fn node_value_for_hand(
        &self,
        node_idx: u32,
        p: usize,
        hand_idx: usize,
        reach: [&[f32]; NP],
        dealt: Dealt,
        best_response: bool,
    ) -> f32 {
        let mode = if best_response {
            EvalMode::BestResponse
        } else {
            EvalMode::Average
        };
        let mut dealt_mask = 0u64;
        for &c in dealt.as_slice() {
            dealt_mask |= 1u64 << c;
        }
        self.eval_hand(node_idx, p, hand_idx, reach, dealt, dealt_mask, mode, true) as f32
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_hand(
        &self,
        mut node_idx: u32,
        p: usize,
        hand_idx: usize,
        reach: [&[f32]; NP],
        dealt: Dealt,
        dealt_mask: u64,
        mode: EvalMode,
        allow_par: bool,
    ) -> f64 {
        let spot = &*self.spot;
        // Fast-forward forced single-action chains (e.g. turn/river check-downs)
        // without touching strategy storage or allocating reach buffers.
        let mut node = self.node(node_idx);
        while node.kind == KIND_ACTION
            && node.num_children == 1
            && !self.locks.contains_key(&node_idx)
        {
            node_idx = spot.tree.child(node, 0);
            node = self.node(node_idx);
        }
        match node.kind {
            KIND_TERM_FOLD | KIND_TERM_SHOWDOWN => terminal_cfv_for_hand_f64(
                spot,
                node,
                dealt.as_slice(),
                dealt_mask,
                p,
                hand_idx,
                reach,
            ),
            KIND_CHANCE => {
                if opponents_dead(p, &reach) {
                    return 0.0;
                }
                self.chance_node_for_hand(
                    node, p, hand_idx, reach, dealt, dealt_mask, mode, allow_par,
                )
            }
            KIND_ACTION => {
                if opponents_dead(p, &reach) {
                    return 0.0;
                }
                let na = node.num_children as usize;
                let actor = node.player as usize;
                if actor == p {
                    let free =
                        mode == EvalMode::BestResponse && !self.locks.contains_key(&node_idx);
                    if free {
                        let mut best = f64::NEG_INFINITY;
                        for a in 0..na {
                            let v = self.eval_hand(
                                spot.tree.child(node, a),
                                p,
                                hand_idx,
                                reach,
                                dealt,
                                dealt_mask,
                                mode,
                                allow_par,
                            );
                            if a == 0 || v > best {
                                best = v;
                            }
                        }
                        if na == 0 {
                            0.0
                        } else {
                            best
                        }
                    } else {
                        let mut sig_stack = [0f32; 16];
                        let mut sig_heap;
                        let sig: &mut [f32] = if na <= sig_stack.len() {
                            &mut sig_stack[..na]
                        } else {
                            sig_heap = vec![0f32; na];
                            &mut sig_heap
                        };
                        self.average_strategy_for_hand(node_idx, node, hand_idx, sig);
                        let mut acc = 0.0f64;
                        for (a, &prob) in sig.iter().enumerate() {
                            if prob == 0.0 {
                                continue;
                            }
                            acc += prob as f64
                                * self.eval_hand(
                                    spot.tree.child(node, a),
                                    p,
                                    hand_idx,
                                    reach,
                                    dealt,
                                    dealt_mask,
                                    mode,
                                    allow_par,
                                );
                        }
                        acc
                    }
                } else {
                    let nh_a = spot.hands[actor].len();
                    let ra = reach[actor];
                    let filter_mask = dealt_mask
                        | if node.street == 2 {
                            spot.hands[p][hand_idx].mask
                        } else {
                            0u64
                        };
                    let mut child_reaches = Buf::zeroed(na * nh_a);
                    let mut has_mass = [false; 16];
                    let mut has_mass_heap;
                    let nonzero: &mut [bool] = if na <= has_mass.len() {
                        &mut has_mass[..na]
                    } else {
                        has_mass_heap = vec![false; na];
                        &mut has_mass_heap
                    };
                    let hands_a = &spot.hands[actor];
                    let lock = self.locks.get(&node_idx);
                    let uniform = 1.0 / na as f32;
                    let mut tmp = [0f32; 16];
                    let mut tmp_heap;
                    let probs: &mut [f32] = if na <= tmp.len() {
                        &mut tmp[..na]
                    } else {
                        tmp_heap = vec![0f32; na];
                        &mut tmp_heap
                    };
                    for (j, &rj) in ra.iter().enumerate() {
                        if rj == 0.0 || (filter_mask != 0 && hands_a[j].mask & filter_mask != 0) {
                            continue;
                        }
                        if let Some(lk) = lock {
                            for (a, dst) in probs.iter_mut().enumerate() {
                                *dst = lk[a * nh_a + j];
                            }
                        } else {
                            let mut s = 0.0f32;
                            for (a, dst) in probs.iter_mut().enumerate() {
                                let v = unsafe {
                                    self.strat[actor].read_f32_at(
                                        node_idx,
                                        node.data_offset,
                                        a * nh_a + j,
                                    )
                                };
                                *dst = v;
                                s += v;
                            }
                            if s > 0.0 {
                                let inv = 1.0 / s;
                                for dst in probs.iter_mut() {
                                    *dst *= inv;
                                }
                            } else {
                                probs.fill(uniform);
                            }
                        }
                        for (a, &pa) in probs.iter().enumerate() {
                            let v = rj * pa;
                            if v != 0.0 {
                                child_reaches[a * nh_a + j] = v;
                                nonzero[a] = true;
                            }
                        }
                    }
                    let mut acc = 0.0f64;
                    for (a, &nz) in nonzero.iter().enumerate() {
                        if !nz {
                            continue;
                        }
                        let mut cr = reach;
                        cr[actor] = &child_reaches[a * nh_a..(a + 1) * nh_a];
                        acc += self.eval_hand(
                            spot.tree.child(node, a),
                            p,
                            hand_idx,
                            cr,
                            dealt,
                            dealt_mask,
                            mode,
                            allow_par,
                        );
                    }
                    acc
                }
            }
            _ => unreachable!(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn chance_node_for_hand(
        &self,
        node: &MwNode,
        p: usize,
        hand_idx: usize,
        reach: [&[f32]; NP],
        dealt: Dealt,
        dealt_mask: u64,
        mode: EvalMode,
        allow_par: bool,
    ) -> f64 {
        let spot = &*self.spot;
        let h_mask = spot.hands[p][hand_idx].mask;
        let divisor = (44 - node.street as i32) as f64;
        let use_iso = self.use_isomorphism && spot.suit_perms.len() > 1;
        let mut valid_buf = [0usize; 24];
        let mut valid_len = 0usize;
        if use_iso {
            let dealt_s = dealt.as_slice();
            for (k, pm) in spot.suit_perms.iter().enumerate() {
                if dealt_s
                    .iter()
                    .all(|&c| crate::cards::permute_card(c, pm) == c)
                {
                    valid_buf[valid_len] = k;
                    valid_len += 1;
                }
            }
        }
        let valid = &valid_buf[..valid_len];

        // Stack-allocated orbit grouping: zero heap allocations per chance node.
        // For a single hand, at most 4 suit-equivalent cards map onto any `rep`.
        #[derive(Clone, Copy)]
        struct RepTask {
            rep: u8,
            len: u8,
            targets: [(u16, u8); 4],
        }
        let mut tasks = [RepTask {
            rep: 0,
            len: 0,
            targets: [(0, 0); 4],
        }; 52];
        let mut n_tasks = 0usize;
        let mut rep_slot = [u8::MAX; 52];
        let children_base = node.children_start as usize;
        for c in 0..52u8 {
            let cm = 1u64 << c;
            if spot.tree.children[children_base + c as usize] == SENTINEL
                || (dealt_mask & cm) != 0
                || (h_mask & cm) != 0
            {
                continue;
            }
            let (rep, h_mapped) = if use_iso {
                let (rep, perm) = spot.card_rep(c, valid);
                let hm = if c == rep {
                    hand_idx as u16
                } else {
                    spot.hand_perm[p][perm][hand_idx]
                };
                (rep, hm)
            } else {
                (c, hand_idx as u16)
            };
            let slot = rep_slot[rep as usize];
            if slot == u8::MAX {
                rep_slot[rep as usize] = n_tasks as u8;
                let t = &mut tasks[n_tasks];
                t.rep = rep;
                t.len = 1;
                t.targets[0] = (h_mapped, 1);
                n_tasks += 1;
            } else {
                let t = &mut tasks[slot as usize];
                let mut found = false;
                for entry in &mut t.targets[..t.len as usize] {
                    if entry.0 == h_mapped {
                        entry.1 += 1;
                        found = true;
                        break;
                    }
                }
                if !found {
                    t.targets[t.len as usize] = (h_mapped, 1);
                    t.len += 1;
                }
            }
        }
        if n_tasks == 0 {
            return 0.0;
        }
        let active_tasks = &tasks[..n_tasks];
        let run = |t: &RepTask| -> f64 {
            let child = spot.tree.children[children_base + t.rep as usize];
            let next_dealt = dealt.push(t.rep);
            let next_mask = dealt_mask | (1u64 << t.rep);
            let mut sum = 0.0f64;
            for &(hm, count) in &t.targets[..t.len as usize] {
                sum += count as f64
                    * self.eval_hand(
                        child,
                        p,
                        hm as usize,
                        reach,
                        next_dealt,
                        next_mask,
                        mode,
                        false,
                    );
            }
            sum
        };
        let total: f64 = if allow_par && n_tasks > 1 {
            active_tasks.par_iter().map(run).sum()
        } else {
            active_tasks.iter().map(run).sum()
        };
        total / divisor
    }

    /// Root EVs and best-response gaps for all three players, in chips.
    pub fn exploitability(&self) -> ([f64; NP], [f64; NP]) {
        let w = &self.spot.weights;
        let reach = [&w[0][..], &w[1][..], &w[2][..]];
        let denom = self.spot.root_triple_mass();
        let mut evs = [0f64; NP];
        let mut gaps = [0f64; NP];
        for p in 0..NP {
            let dot = |v: &[f32]| {
                w[p].iter()
                    .zip(v)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>()
                    / denom
            };
            let br = dot(&self.node_values(0, p, reach, Dealt::default(), true));
            let ev = dot(&self.node_values(0, p, reach, Dealt::default(), false));
            evs[p] = ev;
            gaps[p] = (br - ev).max(0.0);
        }
        (evs, gaps)
    }

    pub fn progress(&self, elapsed: f64) -> MwProgress {
        let (evs, gaps) = self.exploitability();
        let mean = gaps.iter().sum::<f64>() / NP as f64;
        MwProgress {
            iteration: self.iteration,
            gaps,
            evs,
            exploit_chips: mean,
            exploit_pct_pot: mean / self.spot.tree.config.starting_pot * 100.0,
            elapsed_secs: elapsed,
        }
    }

    pub fn run(
        &mut self,
        opts: &RunOptions,
        stop: &AtomicBool,
        mut on_progress: impl FnMut(&MwProgress),
    ) -> Option<MwProgress> {
        let start = std::time::Instant::now();
        let mut last = None;
        while self.iteration < opts.max_iterations && !stop.load(Ordering::Relaxed) {
            self.iterate();
            if self.iteration.is_multiple_of(opts.check_every.max(1))
                || self.iteration >= opts.max_iterations
            {
                let pr = self.progress(start.elapsed().as_secs_f64());
                on_progress(&pr);
                let done = pr.exploit_pct_pot <= opts.target_exploit_pct;
                last = Some(pr);
                if done {
                    break;
                }
            }
        }
        last
    }

    /// Copy representative branches onto their suit-isomorphic siblings so
    /// every node holds its own data (needed before queries and saves).
    pub fn ensure_symmetric(&mut self) {
        if !self.sym_dirty || !self.use_isomorphism || self.spot.suit_perms.len() <= 1 {
            self.sym_dirty = false;
            return;
        }
        self.symmetrize(0, Dealt::default());
        self.sym_dirty = false;
    }

    pub fn mark_sym_dirty(&mut self) {
        self.sym_dirty = true;
    }

    fn symmetrize(&self, node_idx: u32, dealt: Dealt) {
        let spot = &*self.spot;
        let node = &spot.tree.nodes[node_idx as usize];
        match node.kind {
            KIND_ACTION => {
                for a in 0..node.num_children as usize {
                    self.symmetrize(spot.tree.child(node, a), dealt);
                }
            }
            KIND_CHANCE => {
                let valid = spot.perms_fixing(dealt.as_slice());
                let child = |c: u8| spot.tree.children[node.children_start as usize + c as usize];
                let (mut reps, mut copies) = (Vec::new(), Vec::new());
                for c in 0..52u8 {
                    if child(c) == SENTINEL || dealt.contains(c) {
                        continue;
                    }
                    let (rep, k) = spot.card_rep(c, &valid);
                    if c == rep {
                        reps.push(c);
                    } else {
                        copies.push((c, rep, k));
                    }
                }
                // First finish the representatives' own subtrees, then copy
                // them onto their twins. Branches below different cards share
                // no node and no arena range, so either step runs in parallel.
                reps.par_iter()
                    .for_each(|&c| self.symmetrize(child(c), dealt.push(c)));
                copies
                    .par_iter()
                    .for_each(|&(c, rep, k)| self.copy_branch(child(rep), child(c), k));
            }
            _ => {}
        }
    }

    /// Permutes one node's block in its own storage: permuting hands keeps
    /// the node's scale, so compressed blocks move without re-encoding.
    ///
    /// # Safety
    /// Source and destination are different nodes, and no other thread
    /// touches either (see `ArenaBuf`).
    unsafe fn permute_store(
        store: &Store,
        (src_idx, src_off): (u32, u64),
        (dst_idx, dst_off): (u32, u64),
        n: usize,
        tbl: &[u16],
    ) {
        fn permute<T: Copy>(src: &[T], dst: &mut [T], tbl: &[u16]) {
            let nh = tbl.len();
            for (s, d) in src.chunks_exact(nh).zip(dst.chunks_exact_mut(nh)) {
                for (x, &j) in d.iter_mut().zip(tbl) {
                    *x = s[j as usize];
                }
            }
        }
        match store {
            Store::F32(b) => permute(b.slice(src_off, n), b.slice(dst_off, n), tbl),
            Store::I16 { q, scale } => {
                permute(q.slice(src_off, n), q.slice(dst_off, n), tbl);
                scale.write_at(dst_idx as usize, scale.read_at(src_idx as usize));
            }
            Store::U16 { q, scale } => {
                permute(q.slice(src_off, n), q.slice(dst_off, n), tbl);
                scale.write_at(dst_idx as usize, scale.read_at(src_idx as usize));
            }
        }
    }

    fn copy_branch(&self, src_idx: u32, dst_idx: u32, k: usize) {
        let spot = &*self.spot;
        let src = &spot.tree.nodes[src_idx as usize];
        let dst = &spot.tree.nodes[dst_idx as usize];
        match src.kind {
            KIND_ACTION => {
                let p = src.player as usize;
                let na = src.num_children as usize;
                let tbl = &spot.hand_perm[p][k];
                let nh = tbl.len();
                let n = na * nh;
                let (from, to) = ((src_idx, src.data_offset), (dst_idx, dst.data_offset));
                unsafe {
                    Self::permute_store(&self.regrets[p], from, to, n, tbl);
                    match self.locks.get(&src_idx) {
                        // A locked source holds no sums of its own: write
                        // the lock, so the twin's average reads the same.
                        Some(l) => {
                            let mut ds = Buf::for_overwrite(n);
                            for a in 0..na {
                                for i in 0..nh {
                                    ds[a * nh + i] = l[a * nh + tbl[i] as usize];
                                }
                            }
                            self.strat[p].write_f32(dst_idx, dst.data_offset, n, &ds);
                        }
                        None => Self::permute_store(&self.strat[p], from, to, n, tbl),
                    }
                }
                for a in 0..na {
                    self.copy_branch(spot.tree.child(src, a), spot.tree.child(dst, a), k);
                }
            }
            KIND_CHANCE => {
                for x in 0..52u8 {
                    let dc = spot.tree.children[dst.children_start as usize + x as usize];
                    if dc == SENTINEL {
                        continue;
                    }
                    let sx = crate::cards::permute_card(x, &spot.suit_perms[k]);
                    let sc = spot.tree.children[src.children_start as usize + sx as usize];
                    if sc != SENTINEL {
                        self.copy_branch(sc, dc, k);
                    }
                }
            }
            _ => {}
        }
    }
}

#[inline]
fn opponents_dead(p: usize, reach: &[&[f32]; NP]) -> bool {
    (0..NP).any(|o| o != p && reach[o].iter().all(|&x| x <= 0.0))
}
