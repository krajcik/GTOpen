//! Discounted CFR engine with alternating updates, vectorized over hands and
//! parallelized over chance-node branches.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    game::{
        fold_and_showdown_cfv_spot, fold_cfv_add_spot, fold_cfv_spot, showdown_cfv,
        showdown_cfv_add, Dealt, Spot,
    },
    scratch::Buf,
    store::{Storage, Store},
    tree::{Node, KIND_ACTION, KIND_CHANCE, KIND_TERM_FOLD, KIND_TERM_SHOWDOWN, SENTINEL},
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum Algorithm {
    /// Discounted CFR (Brown & Sandholm): alpha=1.5, beta=0, gamma=4 (the
    /// paper's 2 needs about a tenth more iterations here, see `Discounts`).
    Dcfr,
    /// CFR+ style: regrets floored at zero, quadratic strategy averaging.
    CfrPlus,
    /// Predictive CFR+ (Farina, Kroer & Sandholm): CFR+ regret flooring, with
    /// the last instantaneous regret added as a prediction when computing the
    /// current strategy.
    PcfrPlus,
}

impl Algorithm {
    /// Canonical tag for save headers; [`Algorithm::parse`] accepts it back.
    pub fn name(self) -> &'static str {
        match self {
            Algorithm::Dcfr => "dcfr",
            Algorithm::CfrPlus => "cfr+",
            Algorithm::PcfrPlus => "pcfr+",
        }
    }

    pub fn parse(s: &str) -> Result<Algorithm, String> {
        match s.to_ascii_lowercase().replace(['-', '_', '+'], "").as_str() {
            "dcfr" => Ok(Algorithm::Dcfr),
            "cfr" | "cfrplus" => Ok(Algorithm::CfrPlus),
            "pcfr" | "pcfrplus" => Ok(Algorithm::PcfrPlus),
            _ => Err(format!("unknown algorithm {s:?} (use dcfr, cfr+ or pcfr+)")),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Discounts {
    pub pos: f32,
    pub neg: f32,
    pub strat: f32,
}

impl Discounts {
    /// Iteration `t` of a solve that starts with `board_cards` cards dealt.
    /// One that starts on the river counts iteration t as t^2, as the paper
    /// does. A few kinds of hands against bluff catchers there trade the same
    /// mistakes back and forth, and an average that leans on the latest
    /// iterations keeps more of them: with t^4 such rivers took up to four
    /// times the iterations, and ordinary rivers, solved in a moment, only
    /// gained a tenth. Turns and flops with such ranges break even.
    pub fn for_solve(algo: Algorithm, board_cards: usize, t: u32) -> Discounts {
        let mut d = Self::for_iteration(algo, t);
        if algo == Algorithm::Dcfr && board_cards == 5 {
            let t = t as f64;
            d.strat = (t / (t + 1.0)).powi(2) as f32;
        }
        d
    }

    /// The same when the regrets have `ahead` more iterations behind them than
    /// the average (after a first pass, `first_pass.rs`): they keep fading at
    /// the pace they had. Set back to the average's clock they lose a percent
    /// an iteration, more than a solve near its end adds, and the smaller they
    /// get the further each iteration moves the strategy. Then the play of a
    /// line can start to swing, a little more every iteration: 6 of 16 flops
    /// slipped back after 60 to 170 iterations, to as much as three times the
    /// gap they had reached (5090, 2026-12-23).
    pub fn regrets_ahead(mut self, algo: Algorithm, t: u32, ahead: u32) -> Discounts {
        if ahead > 0 {
            self.pos = Self::for_iteration(algo, t + ahead).pos;
        }
        self
    }

    /// Iteration `t` of a solve from the flop or the turn. The engines go
    /// through `for_solve`.
    pub fn for_iteration(algo: Algorithm, t: u32) -> Discounts {
        let t = t as f64;
        match algo {
            Algorithm::Dcfr => {
                let ta = t.powf(1.5);
                Discounts {
                    pos: (ta / (ta + 1.0)) as f32,
                    neg: 0.5,
                    // Iteration t counts t^4 in the average strategy. Measured
                    // against t^2 (2026-12-23, issue #78): 7 to 15% fewer
                    // iterations to 0.3% of the pot on flops and turns, two
                    // and three players, and hand EVs no further from a long
                    // solve's; t^3 gains a little less, t^6 no more.
                    strat: (t / (t + 1.0)).powi(4) as f32,
                }
            }
            // RM+ flooring: multiplying a negative cumulative regret by 0
            // before adding the new delta equals max(R + r, 0) over time.
            Algorithm::CfrPlus | Algorithm::PcfrPlus => Discounts {
                pos: 1.0,
                neg: 0.0,
                strat: (t / (t + 1.0)).powi(2) as f32,
            },
        }
    }
}

pub struct Solver {
    pub spot: Arc<Spot>,
    /// Arena storage mode (f32 or 16-bit compressed with per-node scaling).
    pub storage: Storage,
    /// Cumulative regrets per player (indexed by node data_offset).
    pub regrets: [Store; 2],
    /// Cumulative (weighted) strategy per player.
    pub strat: [Store; 2],
    /// PCFR+ prediction arenas (last instantaneous regrets), lazily allocated
    /// on the first PCFR+ iteration.
    pub preds: Option<Box<[Store; 2]>>,
    pub iteration: u32,
    pub algo: Algorithm,
    /// Locked strategies: node index -> fixed sigma (na*nh). Locked nodes are
    /// excluded from regret/strategy updates and play the fixed strategy.
    pub locks: std::collections::HashMap<u32, Vec<f32>>,
    /// Display labels for locked nodes (path descriptions), node index keyed.
    pub lock_labels: std::collections::HashMap<u32, String>,
    /// The two players' position names, first to act first (e.g. BB, BTN).
    /// Labels only: nothing in the solve reads them. Kept in saves.
    pub positions: Option<[String; 2]>,
    /// Undo/redo history of lock edits (session only, never saved).
    pub(crate) lock_history: crate::lock_history::LockHistory,
    /// Running least-exploitable fits (node index keyed; session only).
    /// A fitted node keeps learning, steered by a bounty; see `fit.rs`.
    pub(crate) fits: std::collections::HashMap<u32, crate::fit::FitConstraint>,
    /// "Trust the read" (Restricted Nash Response, see `rnr.rs`): with
    /// probability `trust` the profiled villain plays his profile locks,
    /// otherwise he plays freely. `None` (or 1.0) = today's full exploit.
    pub(crate) trust: Option<f32>,
    /// The free villain's own arenas while the dial is on (`rnr.rs`); the
    /// main arenas stay the read villain's (today's locked solve).
    pub(crate) free_arenas: Option<Box<crate::rnr::FreeArenas>>,
    /// Bumped by every restart (`restart_averages`, `restart_after_locks`), so
    /// a GPU solve holding its own arenas can restart too
    /// (`GpuSolver::update_locks`).
    pub average_epoch: u32,
    /// What the latest restart left of the solve.
    pub(crate) kept: crate::rnr::Kept,
    /// A lock was set, changed or removed since the last solve step: what the
    /// averages hold answers another game (`warm.rs`).
    pub(crate) locks_moved: bool,
    /// The regrets of this unsolved solver come from another solve
    /// (`carry_regrets`); `begin_carried` starts the clock to match.
    pub(crate) carried: bool,
    /// Iterations the regrets have behind them beyond `iteration`
    /// (`Discounts::regrets_ahead`). Not saved: it no longer matters by the
    /// time a solve is.
    pub(crate) regrets_ahead: u32,
    /// Exploit suit symmetries by traversing one chance branch per orbit.
    pub use_isomorphism: bool,
    /// Non-representative branches hold stale data until symmetrize() runs.
    sym_dirty: bool,
    #[cfg(test)]
    traversal_visits: std::sync::atomic::AtomicUsize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Progress {
    pub iteration: u32,
    pub exploit_chips: f64,
    pub exploit_pct_pot: f64,
    pub elapsed_secs: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RunOptions {
    pub max_iterations: u32,
    /// Target exploitability as a percentage of the starting pot (e.g. 0.3).
    pub target_exploit_pct: f64,
    /// How often (in iterations) to measure exploitability.
    pub check_every: u32,
}

impl Default for RunOptions {
    fn default() -> Self {
        RunOptions {
            max_iterations: 1000,
            target_exploit_pct: 0.3,
            check_every: 25,
        }
    }
}

impl Solver {
    /// One externally reached continuation sweep for an integrated research game.
    /// Returns unnormalized counterfactual values BEFORE this player's updates.
    /// The caller owns alternating-player order, iteration numbers, chance
    /// weights and the conversion from the postflop half-pot utility convention.
    /// No per-leaf range normalization is performed. Disable suit isomorphism:
    /// arbitrary external reaches need not preserve the original suit orbits.
    #[cfg(feature = "preflop-research")]
    pub fn research_continuation_sweep(
        &mut self,
        p: usize,
        t: u32,
        own: &[f32],
        opponent: &[f32],
    ) -> Result<Vec<f32>, String> {
        if p > 1 || t == 0 || self.use_isomorphism || self.algo != Algorithm::CfrPlus {
            return Err(
                "research continuation requires p=0/1, t>0, CFR+ and no isomorphism".into(),
            );
        }
        if own.len() != self.spot.hands[p].len()
            || opponent.len() != self.spot.hands[1 - p].len()
            || own
                .iter()
                .chain(opponent)
                .any(|x| !x.is_finite() || *x < 0.)
        {
            return Err("invalid continuation reaches".into());
        }
        self.iteration = t;
        let mut out = vec![0.; own.len()];
        self.cfr(
            0,
            p,
            own,
            opponent,
            Dealt::default(),
            &Discounts::for_solve(self.algo, self.spot.board.len(), t),
            false,
            &mut out,
        );
        Ok(out)
    }

    pub fn new(spot: Arc<Spot>) -> Solver {
        Solver::with_storage(spot, Storage::F32)
    }

    pub fn with_storage(spot: Arc<Spot>, storage: Storage) -> Solver {
        let num_nodes = spot.tree.nodes.len();
        let ds = spot.tree.data_size;
        let signed = |len: u64| match storage {
            Storage::F32 => Store::f32(len),
            Storage::Compressed => Store::i16(len, num_nodes),
        };
        let unsigned = |len: u64| match storage {
            Storage::F32 => Store::f32(len),
            Storage::Compressed => Store::u16(len, num_nodes),
        };
        Solver {
            spot,
            storage,
            regrets: [signed(ds[0]), signed(ds[1])],
            strat: [unsigned(ds[0]), unsigned(ds[1])],
            preds: None,
            iteration: 0,
            algo: Algorithm::Dcfr,
            locks: std::collections::HashMap::new(),
            lock_labels: std::collections::HashMap::new(),
            positions: None,
            lock_history: Default::default(),
            fits: std::collections::HashMap::new(),
            trust: None,
            free_arenas: None,
            average_epoch: 0,
            kept: Default::default(),
            locks_moved: false,
            carried: false,
            regrets_ahead: 0,
            use_isomorphism: true,
            sym_dirty: false,
            #[cfg(test)]
            traversal_visits: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// A private copy of the solve: the same tree (shared), arenas, iteration
    /// and locks, with no edit history. What is done to the copy (a lock, more
    /// iterations) leaves this solver as it is. Refused while a fit is being
    /// steered or the "trust the read" dial is on: those keep state of their
    /// own that a copy would not carry.
    pub fn fork(&self) -> Result<Solver, String> {
        if !self.fits.is_empty() {
            return Err("a least-exploitable fit is still being steered".to_string());
        }
        if self.trust.is_some() || self.free_arenas.is_some() {
            return Err("the \"trust the read\" dial is on".to_string());
        }
        Ok(Solver {
            spot: self.spot.clone(),
            storage: self.storage,
            regrets: [self.regrets[0].duplicate(), self.regrets[1].duplicate()],
            strat: [self.strat[0].duplicate(), self.strat[1].duplicate()],
            preds: self
                .preds
                .as_ref()
                .map(|p| Box::new([p[0].duplicate(), p[1].duplicate()])),
            iteration: self.iteration,
            algo: self.algo,
            locks: self.locks.clone(),
            lock_labels: self.lock_labels.clone(),
            positions: self.positions.clone(),
            lock_history: Default::default(),
            fits: std::collections::HashMap::new(),
            trust: None,
            free_arenas: None,
            average_epoch: self.average_epoch,
            kept: self.kept,
            locks_moved: self.locks_moved,
            carried: self.carried,
            regrets_ahead: self.regrets_ahead,
            use_isomorphism: self.use_isomorphism,
            sym_dirty: self.sym_dirty,
            #[cfg(test)]
            traversal_visits: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Forget what was learned at every decision from `node_idx` down (the
    /// sums behind the average strategies, and with `regrets` the regrets
    /// too), as if those decisions had never been visited. Locked decisions
    /// keep their lock. For a line that was hardly ever played: what little
    /// was gathered there answers play that is no longer made, and left in
    /// the sums it would weigh on the average for hundreds of rounds.
    pub fn forget_below(&mut self, node_idx: u32, regrets: bool) {
        let spot = self.spot.clone();
        let mut todo = vec![node_idx];
        while let Some(idx) = todo.pop() {
            let node = &spot.tree.nodes[idx as usize];
            let slots = match node.kind {
                KIND_ACTION => node.num_children as usize,
                KIND_CHANCE => 52,
                _ => continue,
            };
            let first = node.children_start as usize;
            todo.extend(
                spot.tree.children[first..first + slots]
                    .iter()
                    .filter(|&&c| c != crate::tree::SENTINEL),
            );
            if node.kind != KIND_ACTION || self.locks.contains_key(&idx) {
                continue;
            }
            let p = node.player as usize;
            let n = node.num_children as usize * spot.hands[p].len();
            let zero = vec![0f32; n];
            unsafe {
                self.strat[p].write_f32(idx, node.data_offset, n, &zero);
                if regrets {
                    self.regrets[p].write_f32(idx, node.data_offset, n, &zero);
                    if let Some(preds) = &self.preds {
                        preds[p].write_f32(idx, node.data_offset, n, &zero);
                    }
                }
            }
        }
        self.mark_sym_dirty();
    }

    /// Actual bytes held by the solver data arenas.
    pub fn arena_bytes(&self) -> u64 {
        let mut total: u64 = self
            .regrets
            .iter()
            .chain(self.strat.iter())
            .map(Store::bytes)
            .sum();
        if let Some(preds) = &self.preds {
            total += preds.iter().map(Store::bytes).sum::<u64>();
        }
        if let Some(f) = &self.free_arenas {
            total += f.bytes();
        }
        total
    }

    /// True once the PCFR+ prediction arenas exist (they are allocated
    /// lazily on the first PCFR+ iteration — the server re-checks its RAM
    /// cap before switching an already-built spot to PCFR+).
    pub fn has_preds(&self) -> bool {
        self.preds.is_some()
    }

    fn ensure_preds(&mut self) {
        if self.preds.is_some() {
            return;
        }
        let num_nodes = self.spot.tree.nodes.len();
        let ds = self.spot.tree.data_size;
        let mk = |len: u64| match self.storage {
            Storage::F32 => Store::f32(len),
            Storage::Compressed => Store::i16(len, num_nodes),
        };
        self.preds = Some(Box::new([mk(ds[0]), mk(ds[1])]));
    }

    pub fn iterate(&mut self) {
        if self.algo == Algorithm::PcfrPlus && self.preds.is_none() {
            self.ensure_preds();
        }
        if !self.fits.is_empty() {
            self.prepare_fits();
        }
        self.sym_dirty = true;
        self.locks_moved = false;
        self.iteration += 1;
        let disc = Discounts::for_solve(self.algo, self.spot.board.len(), self.iteration)
            .regrets_ahead(self.algo, self.iteration, self.regrets_ahead);
        let rnr = self.rnr_active();
        self.sync_free_arenas(rnr);
        for p in 0..2usize {
            let nh = self.spot.hands[p].len();
            let mut out = Buf::zeroed(nh);
            match rnr {
                // the hero best-responds to the read/free mixture
                Some(r) if p != r.villain => self.cfr_rnr_hero(&r, &disc, &mut out),
                // the read villain (locks bind, main arenas), then the free
                // villain (profile locks off, his own arenas)
                Some(_) => {
                    for free in [false, true] {
                        out.fill(0.0);
                        self.cfr(
                            0,
                            p,
                            &self.spot.weights[p],
                            &self.spot.weights[1 - p],
                            Dealt::default(),
                            &disc,
                            free,
                            &mut out,
                        );
                    }
                }
                None => self.cfr(
                    0,
                    p,
                    &self.spot.weights[p],
                    &self.spot.weights[1 - p],
                    Dealt::default(),
                    &disc,
                    false,
                    &mut out,
                ),
            }
        }
        if !self.fits.is_empty() {
            self.fit_dual_step();
        }
    }

    /// Run until convergence or stop. The callback receives progress after each
    /// exploitability check; returning `false` stops the run.
    pub fn run(
        &mut self,
        opts: &RunOptions,
        stop: &AtomicBool,
        mut on_progress: impl FnMut(&Progress),
    ) -> Progress {
        let start = std::time::Instant::now();
        let mut last = Progress {
            iteration: self.iteration,
            exploit_chips: f64::NAN,
            exploit_pct_pot: f64::NAN,
            elapsed_secs: 0.0,
        };
        while self.iteration < opts.max_iterations && !stop.load(Ordering::Relaxed) {
            self.iterate();
            let check = self.iteration.is_multiple_of(opts.check_every.max(1))
                || self.iteration >= opts.max_iterations;
            if check {
                let e = self.exploitability();
                last = Progress {
                    iteration: self.iteration,
                    exploit_chips: e,
                    exploit_pct_pot: e / self.spot.tree.config.starting_pot * 100.0,
                    elapsed_secs: start.elapsed().as_secs_f64(),
                };
                on_progress(&last);
                if last.exploit_pct_pot <= opts.target_exploit_pct {
                    break;
                }
            }
        }
        last
    }

    #[inline]
    fn node(&self, idx: u32) -> &Node {
        &self.spot.tree.nodes[idx as usize]
    }

    /// The lock in force at a node. `free` = the free villain's view under
    /// "trust the read": profile locks (the read) do not bind him; manual
    /// point locks still do.
    #[inline]
    pub(crate) fn lock_view(&self, node_idx: u32, free: bool) -> Option<&Vec<f32>> {
        let lock = self.locks.get(&node_idx)?;
        if free && self.is_read_lock(node_idx) {
            None
        } else {
            Some(lock)
        }
    }

    /// The (regret, strategy, prediction) arenas player `p` learns in: the
    /// free villain's own arenas under the free view while the dial is on,
    /// otherwise the main arenas.
    #[inline]
    pub(crate) fn arenas(&self, p: usize, free: bool) -> (&Store, &Store, Option<&Store>) {
        if free {
            if let Some(f) = self.free_arenas.as_deref().filter(|f| f.villain == p) {
                return (&f.regrets, &f.strat, f.preds.as_ref());
            }
        }
        (
            &self.regrets[p],
            &self.strat[p],
            self.preds.as_deref().map(|b| &b[p]),
        )
    }

    /// Current strategy from regret matching (or the locked strategy),
    /// written into `sigma` (na*nh). `free`: see `lock_view`.
    pub(crate) fn current_strategy(
        &self,
        node_idx: u32,
        node: &Node,
        sigma: &mut [f32],
        free: bool,
    ) {
        if let Some(lock) = self.lock_view(node_idx, free) {
            sigma.copy_from_slice(lock);
            return;
        }
        let p = node.player as usize;
        let nh = self.spot.hands[p].len();
        let na = node.num_children as usize;
        let n = na * nh;
        let off = node.data_offset;
        let (regrets, _, preds) = self.arenas(p, free);
        let preds = if self.algo == Algorithm::PcfrPlus {
            preds
        } else {
            None
        };
        match (regrets, preds) {
            (Store::F32(rb), None) => {
                regret_match(unsafe { rb.slice(off, n) }, na, nh, sigma);
            }
            (Store::F32(rb), Some(pred)) => {
                let r = unsafe { rb.slice(off, n) };
                let pr = match pred {
                    Store::F32(pb) => unsafe { pb.slice(off, n) },
                    _ => unreachable!("prediction store mismatch"),
                };
                for i in 0..n {
                    sigma[i] = r[i].max(0.0) + pr[i];
                }
                regret_match_inplace(sigma, na, nh);
            }
            (Store::I16 { q, .. }, None) => {
                // Regret matching normalizes per hand, so the scale cancels:
                // match directly on the quantized values.
                regret_match_q(unsafe { q.slice(off, n) }, na, nh, sigma);
            }
            (Store::I16 { q, scale }, Some(pred)) => {
                let qr = unsafe { q.slice(off, n) };
                let kr = unsafe { scale.read_at(node_idx as usize) } / 32767.0;
                let (qp, kp) = match pred {
                    Store::I16 { q, scale } => (
                        unsafe { q.slice(off, n) },
                        unsafe { scale.read_at(node_idx as usize) } / 32767.0,
                    ),
                    _ => unreachable!("prediction store mismatch"),
                };
                for i in 0..n {
                    sigma[i] = qr[i].max(0) as f32 * kr + qp[i] as f32 * kp;
                }
                regret_match_inplace(sigma, na, nh);
            }
            _ => unreachable!("regret store mismatch"),
        }
    }

    /// Apply the regret/strategy (and PCFR+ prediction) update at an action
    /// node owned by traverser `p`. `out` holds the sigma-weighted node value.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_node(
        &self,
        node_idx: u32,
        node: &Node,
        p: usize,
        sigma: &[f32],
        vals: &[f32],
        out: &[f32],
        reach_p: &[f32],
        disc: &Discounts,
        free: bool,
    ) {
        let nh = self.spot.hands[p].len();
        let na = node.num_children as usize;
        let n = na * nh;
        let off = node.data_offset;
        let (regret_store, strat_store, preds) = self.arenas(p, free);
        let preds = if self.algo == Algorithm::PcfrPlus {
            preds
        } else {
            None
        };
        match self.storage {
            Storage::F32 => {
                let regrets = match regret_store {
                    Store::F32(b) => unsafe { b.slice(off, n) },
                    _ => unreachable!(),
                };
                let strat = match strat_store {
                    Store::F32(b) => unsafe { b.slice(off, n) },
                    _ => unreachable!(),
                };
                let dp = disc.pos;
                let dn = disc.neg;
                let ds = disc.strat;
                let out_s = &out[..nh];
                let rp_s = &reach_p[..nh];
                for a in 0..na {
                    let base = a * nh;
                    let r_row = &mut regrets[base..base + nh];
                    let v_row = &vals[base..base + nh];
                    for i in 0..nh {
                        let r = r_row[i];
                        let d = if r > 0.0 { dp } else { dn };
                        r_row[i] = r * d + (v_row[i] - out_s[i]);
                    }
                    let st_row = &mut strat[base..base + nh];
                    let sig_row = &sigma[base..base + nh];
                    for i in 0..nh {
                        st_row[i] = st_row[i] * ds + rp_s[i] * sig_row[i];
                    }
                }
                if let Some(preds) = preds {
                    let pr = match preds {
                        Store::F32(b) => unsafe { b.slice(off, n) },
                        _ => unreachable!(),
                    };
                    for a in 0..na {
                        let base = a * nh;
                        let p_row = &mut pr[base..base + nh];
                        let v_row = &vals[base..base + nh];
                        for i in 0..nh {
                            p_row[i] = v_row[i] - out_s[i];
                        }
                    }
                }
            }
            Storage::Compressed => {
                // Fused decode+update+max pass, then one quantize pass.
                let (rq, rscale) = match regret_store {
                    Store::I16 { q, scale } => (unsafe { q.slice(off, n) }, scale),
                    _ => unreachable!(),
                };
                let (sq, sscale) = match strat_store {
                    Store::U16 { q, scale } => (unsafe { q.slice(off, n) }, scale),
                    _ => unreachable!(),
                };
                let kr = unsafe { rscale.read_at(node_idx as usize) } / 32767.0;
                // Fold the strategy discount into the decode constant.
                let kss = unsafe { sscale.read_at(node_idx as usize) } / 65535.0 * disc.strat;
                let mut rbuf = Buf::for_overwrite(n);
                let mut sbuf = Buf::for_overwrite(n);
                let mut rmax = 0f32;
                let mut smax = 0f32;
                let dp = disc.pos;
                let dn = disc.neg;
                let out_s = &out[..nh];
                let rp_s = &reach_p[..nh];
                for a in 0..na {
                    let base = a * nh;
                    let rq_row = &rq[base..base + nh];
                    let rb_row = &mut rbuf[base..base + nh];
                    let v_row = &vals[base..base + nh];
                    for i in 0..nh {
                        let qv = rq_row[i];
                        let d = if qv > 0 { dp } else { dn };
                        let nr = qv as f32 * kr * d + (v_row[i] - out_s[i]);
                        rb_row[i] = nr;
                        rmax = rmax.max(nr.abs());
                    }
                    let sq_row = &sq[base..base + nh];
                    let sb_row = &mut sbuf[base..base + nh];
                    let sig_row = &sigma[base..base + nh];
                    for i in 0..nh {
                        let s = sq_row[i] as f32 * kss + rp_s[i] * sig_row[i];
                        sb_row[i] = s;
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
                            seed ^ 0xD1B54A32D192ED03,
                        ),
                    );
                }
                if let Some(preds) = preds {
                    let mut pmax = 0f32;
                    for a in 0..na {
                        let base = a * nh;
                        for i in 0..nh {
                            let delta = vals[base + i] - out[i];
                            rbuf[base + i] = delta;
                            pmax = pmax.max(delta.abs());
                        }
                    }
                    let (pq, pscale) = match preds {
                        Store::I16 { q, scale } => (unsafe { q.slice(off, n) }, scale),
                        _ => unreachable!(),
                    };
                    unsafe {
                        pscale.write_at(
                            node_idx as usize,
                            crate::store::quantize_i16(&rbuf, pmax, pq),
                        );
                    }
                }
            }
        }
    }

    /// Zero-opponent-reach regret/strategy update at an action node owned by `p`.
    /// Instantaneous regrets are identically zero, so regrets only discount and
    /// strategy sums still accumulate `reach_p * sigma`.
    #[allow(clippy::too_many_arguments)]
    fn update_node_zero(
        &self,
        node_idx: u32,
        node: &Node,
        p: usize,
        sigma: &[f32],
        reach_p: &[f32],
        disc: &Discounts,
        free: bool,
    ) {
        let nh = self.spot.hands[p].len();
        let na = node.num_children as usize;
        let n = na * nh;
        let off = node.data_offset;
        let (regret_store, strat_store, preds) = self.arenas(p, free);
        let preds = if self.algo == Algorithm::PcfrPlus {
            preds
        } else {
            None
        };
        match self.storage {
            Storage::F32 => {
                let regrets = match regret_store {
                    Store::F32(b) => unsafe { b.slice(off, n) },
                    _ => unreachable!(),
                };
                let strat = match strat_store {
                    Store::F32(b) => unsafe { b.slice(off, n) },
                    _ => unreachable!(),
                };
                let dp = disc.pos;
                let dn = disc.neg;
                let ds = disc.strat;
                let rp_s = &reach_p[..nh];
                for r in regrets.iter_mut() {
                    let v = *r;
                    *r = v * if v > 0.0 { dp } else { dn };
                }
                for a in 0..na {
                    let base = a * nh;
                    let st_row = &mut strat[base..base + nh];
                    let sig_row = &sigma[base..base + nh];
                    for i in 0..nh {
                        st_row[i] = st_row[i] * ds + rp_s[i] * sig_row[i];
                    }
                }
                if let Some(preds) = preds {
                    let pr = match preds {
                        Store::F32(b) => unsafe { b.slice(off, n) },
                        _ => unreachable!(),
                    };
                    pr.fill(0.0);
                }
            }
            Storage::Compressed => {
                let (rq, rscale) = match regret_store {
                    Store::I16 { q, scale } => (unsafe { q.slice(off, n) }, scale),
                    _ => unreachable!(),
                };
                let (sq, sscale) = match strat_store {
                    Store::U16 { q, scale } => (unsafe { q.slice(off, n) }, scale),
                    _ => unreachable!(),
                };
                let kr = unsafe { rscale.read_at(node_idx as usize) } / 32767.0;
                let kss = unsafe { sscale.read_at(node_idx as usize) } / 65535.0 * disc.strat;
                let mut rbuf = Buf::for_overwrite(n);
                let mut sbuf = Buf::for_overwrite(n);
                let mut rmax = 0f32;
                let mut smax = 0f32;
                for a in 0..na {
                    let base = a * nh;
                    for i in 0..nh {
                        let qv = rq[base + i];
                        let d = if qv > 0 { disc.pos } else { disc.neg };
                        let nr = qv as f32 * kr * d;
                        rbuf[base + i] = nr;
                        rmax = rmax.max(nr.abs());
                    }
                    for i in 0..nh {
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
                            seed ^ 0xD1B54A32D192ED03,
                        ),
                    );
                }
                if let Some(preds) = preds {
                    let (pq, pscale) = match preds {
                        Store::I16 { q, scale } => (unsafe { q.slice(off, n) }, scale),
                        _ => unreachable!(),
                    };
                    pq.fill(0);
                    unsafe {
                        pscale.write_at(node_idx as usize, 0.0);
                    }
                }
            }
        }
    }

    /// Zero-opponent-reach traversal: visits only subtrees containing at least
    /// one action node of `p`, applying exact regret discounts and strategy-sum
    /// updates without computing opponent strategies, terminals, or CFVs.
    #[allow(clippy::too_many_arguments)]
    fn cfr_zero_opp(
        &self,
        node_idx: u32,
        p: usize,
        reach_p: &[f32],
        dealt: Dealt,
        disc: &Discounts,
        free: bool,
    ) {
        let spot = &*self.spot;
        let p_bit = 1u8 << p;
        if spot.subtree_actors[node_idx as usize] & p_bit == 0 {
            return;
        }
        #[cfg(test)]
        self.traversal_visits.fetch_add(1, Ordering::Relaxed);
        let node = self.node(node_idx);
        match node.kind {
            KIND_ACTION => {
                let na = node.num_children as usize;
                let cs = node.children_start as usize;
                if node.player as usize == p {
                    let nh = spot.hands[p].len();
                    let locked = self.lock_view(node_idx, free).is_some();
                    let mut sigma = Buf::for_overwrite(na * nh);
                    self.current_strategy(node_idx, node, &mut sigma, free);
                    let mut reach_buf = Buf::for_overwrite(nh);
                    for a in 0..na {
                        let child = spot.tree.children[cs + a];
                        if spot.subtree_actors[child as usize] & p_bit == 0 {
                            continue;
                        }
                        let sig = &sigma[a * nh..(a + 1) * nh];
                        for i in 0..nh {
                            reach_buf[i] = reach_p[i] * sig[i];
                        }
                        self.cfr_zero_opp(child, p, &reach_buf, dealt, disc, free);
                    }
                    if !locked {
                        self.update_node_zero(node_idx, node, p, &sigma, reach_p, disc, free);
                    }
                } else {
                    for a in 0..na {
                        let child = spot.tree.children[cs + a];
                        if spot.subtree_actors[child as usize] & p_bit != 0 {
                            self.cfr_zero_opp(child, p, reach_p, dealt, disc, free);
                        }
                    }
                }
            }
            KIND_CHANCE => {
                let orbits = self.build_chance_orbits(node, dealt);
                let nh = spot.hands[p].len();
                let cs = node.children_start as usize;
                let nreps = orbits.nreps;
                let should_par = nreps >= 2
                    && rayon::current_thread_index().is_none()
                    && spot.subtree_nodes[node_idx as usize] >= 512;
                let run_rep = |rep: u8, rp: &mut [f32]| {
                    let child = spot.tree.children[cs + rep as usize];
                    if spot.subtree_actors[child as usize] & p_bit == 0 {
                        return;
                    }
                    rp.copy_from_slice(reach_p);
                    for &i in &spot.card_hands[p][rep as usize] {
                        rp[i as usize] = 0.0;
                    }
                    self.cfr_zero_opp(child, p, rp, dealt.push(rep), disc, free);
                };
                if should_par {
                    let nthreads = rayon::current_num_threads().max(1);
                    let chunk = nreps.div_ceil(nthreads * 2).max(1);
                    orbits.reps[..nreps].par_chunks(chunk).for_each(|reps| {
                        let mut rp = Buf::for_overwrite(nh);
                        for &rep in reps {
                            run_rep(rep, &mut rp);
                        }
                    });
                } else {
                    let mut rp = Buf::for_overwrite(nh);
                    for &rep in &orbits.reps[..nreps] {
                        run_rep(rep, &mut rp);
                    }
                }
            }
            _ => {}
        }
    }

    /// Vector-form CFR traversal for traverser `p`.
    /// `out` must be zeroed on entry; receives counterfactual values for p's hands.
    #[allow(clippy::too_many_arguments)]
    fn cfr(
        &self,
        node_idx: u32,
        p: usize,
        reach_p: &[f32],
        reach_o: &[f32],
        dealt: Dealt,
        disc: &Discounts,
        free: bool,
        out: &mut [f32],
    ) {
        #[cfg(test)]
        self.traversal_visits.fetch_add(1, Ordering::Relaxed);
        let node = self.node(node_idx);
        let spot = &*self.spot;
        let p_bit = 1u8 << p;
        // Leaves and subtrees without traverser actions have no learning state
        // when opponent reach is zero.
        if matches!(node.kind, KIND_TERM_FOLD | KIND_TERM_SHOWDOWN | KIND_CHANCE)
            && !reach_o.iter().any(|&r| r > 0.0)
        {
            if spot.subtree_actors[node_idx as usize] & p_bit == 0 {
                return;
            }
            if self.fits.is_empty() {
                self.cfr_zero_opp(node_idx, p, reach_p, dealt, disc, free);
                return;
            }
        }
        match node.kind {
            KIND_TERM_FOLD => {
                let amount = spot.fold_payoff(node_idx, node, p);
                fold_cfv_spot(spot, p, reach_o, amount, out);
            }
            KIND_TERM_SHOWDOWN => {
                let eval = spot.river.get(&dealt);
                let (t_win, t_lose, t_tie) = spot.showdown_payoffs(node_idx, node, p);
                showdown_cfv(
                    eval,
                    p,
                    &spot.hands[p],
                    &spot.hands[1 - p],
                    reach_o,
                    &spot.same_combo[p],
                    t_win,
                    t_lose,
                    t_tie,
                    out,
                );
            }
            KIND_CHANCE => {
                self.chance_node(
                    node_idx,
                    node,
                    p,
                    reach_p,
                    reach_o,
                    dealt,
                    out,
                    |s, c, rp, ro, d, o| s.cfr(c, p, rp, ro, d, disc, free, o),
                );
            }
            KIND_ACTION => {
                let na = node.num_children as usize;
                let cs = node.children_start as usize;
                if node.player as usize == p {
                    let nh = spot.hands[p].len();
                    let locked = self.lock_view(node_idx, free).is_some();
                    let mut sigma = Buf::for_overwrite(na * nh);
                    self.current_strategy(node_idx, node, &mut sigma, free);
                    let mut vals = Buf::zeroed(na * nh);
                    let mut reach_buf: Option<Buf> = None;
                    let mut a_start = 0usize;
                    if na >= 2 {
                        let c0 = spot.tree.children[cs];
                        let c1 = spot.tree.children[cs + 1];
                        let n0 = self.node(c0);
                        let n1 = self.node(c1);
                        if n0.kind == KIND_TERM_FOLD && n1.kind == KIND_TERM_SHOWDOWN {
                            #[cfg(test)]
                            self.traversal_visits.fetch_add(2, Ordering::Relaxed);
                            let fold_amt = spot.fold_payoff(c0, n0, p);
                            let (t_win, t_lose, t_tie) = spot.showdown_payoffs(c1, n1, p);
                            let (v0, rest) = vals.split_at_mut(nh);
                            fold_and_showdown_cfv_spot(
                                spot,
                                spot.river.get(&dealt),
                                p,
                                reach_o,
                                fold_amt,
                                t_win,
                                t_lose,
                                t_tie,
                                v0,
                                &mut rest[..nh],
                            );
                            a_start = 2;
                        }
                    }
                    for a in a_start..na {
                        let child = spot.tree.children[cs + a];
                        let cn = self.node(child);
                        let v_dst = &mut vals[a * nh..(a + 1) * nh];
                        match cn.kind {
                            KIND_TERM_FOLD => {
                                #[cfg(test)]
                                self.traversal_visits.fetch_add(1, Ordering::Relaxed);
                                let amount = spot.fold_payoff(child, cn, p);
                                fold_cfv_spot(spot, p, reach_o, amount, v_dst);
                            }
                            KIND_TERM_SHOWDOWN => {
                                #[cfg(test)]
                                self.traversal_visits.fetch_add(1, Ordering::Relaxed);
                                let (t_win, t_lose, t_tie) = spot.showdown_payoffs(child, cn, p);
                                showdown_cfv(
                                    spot.river.get(&dealt),
                                    p,
                                    &spot.hands[p],
                                    &spot.hands[1 - p],
                                    reach_o,
                                    &spot.same_combo[p],
                                    t_win,
                                    t_lose,
                                    t_tie,
                                    v_dst,
                                );
                            }
                            _ => {
                                let rb = reach_buf.get_or_insert_with(|| Buf::for_overwrite(nh));
                                let sig = &sigma[a * nh..(a + 1) * nh];
                                for i in 0..nh {
                                    rb[i] = reach_p[i] * sig[i];
                                }
                                self.cfr(child, p, rb, reach_o, dealt, disc, free, v_dst);
                            }
                        }
                    }
                    if !self.fits.is_empty() {
                        if let Some(fit) = self.fits.get(&node_idx) {
                            fit.apply(&sigma, reach_p, &mut vals, na, nh);
                        }
                    }
                    for a in 0..na {
                        let sig = &sigma[a * nh..(a + 1) * nh];
                        let val = &vals[a * nh..(a + 1) * nh];
                        for i in 0..nh {
                            out[i] += sig[i] * val[i];
                        }
                    }
                    if !locked {
                        self.update_node(
                            node_idx, node, p, &sigma, &vals, out, reach_p, disc, free,
                        );
                    }
                } else if na == 1 && self.lock_view(node_idx, free).is_none() {
                    self.cfr(
                        spot.tree.children[cs],
                        p,
                        reach_p,
                        reach_o,
                        dealt,
                        disc,
                        free,
                        out,
                    );
                } else {
                    let o = 1 - p;
                    let nh_o = spot.hands[o].len();
                    let mut sigma = Buf::for_overwrite(na * nh_o);
                    self.current_strategy(node_idx, node, &mut sigma, free);
                    let nh = spot.hands[p].len();
                    let mut reach_buf = Buf::for_overwrite(nh_o);
                    let mut child_out: Option<Buf> = None;
                    let no_fits = self.fits.is_empty();
                    for a in 0..na {
                        let sig = &sigma[a * nh_o..(a + 1) * nh_o];
                        let mut sum_ro = 0f32;
                        for j in 0..nh_o {
                            let v = reach_o[j] * sig[j];
                            reach_buf[j] = v;
                            sum_ro += v;
                        }
                        let child = spot.tree.children[cs + a];
                        if sum_ro <= 0.0 {
                            if spot.subtree_actors[child as usize] & p_bit == 0 {
                                continue;
                            }
                            if no_fits {
                                self.cfr_zero_opp(child, p, reach_p, dealt, disc, free);
                                continue;
                            }
                        }
                        let cn = self.node(child);
                        match cn.kind {
                            KIND_TERM_FOLD => {
                                #[cfg(test)]
                                self.traversal_visits.fetch_add(1, Ordering::Relaxed);
                                let amount = spot.fold_payoff(child, cn, p);
                                fold_cfv_add_spot(spot, p, &reach_buf, amount, out);
                            }
                            KIND_TERM_SHOWDOWN => {
                                #[cfg(test)]
                                self.traversal_visits.fetch_add(1, Ordering::Relaxed);
                                let (t_win, t_lose, t_tie) = spot.showdown_payoffs(child, cn, p);
                                showdown_cfv_add(
                                    spot.river.get(&dealt),
                                    p,
                                    &reach_buf,
                                    &spot.same_combo[p],
                                    t_win,
                                    t_lose,
                                    t_tie,
                                    out,
                                );
                            }
                            _ => {
                                let co = child_out.get_or_insert_with(|| Buf::for_overwrite(nh));
                                co.fill(0.0);
                                self.cfr(child, p, reach_p, &reach_buf, dealt, disc, free, co);
                                for i in 0..nh {
                                    out[i] += co[i];
                                }
                            }
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    /// TreeBuilder gives ordinary chance nodes action-node children; all-in
    /// runouts have homogeneous chance/terminal chains instead. One path thus
    /// distinguishes the two, with at most two streets and no per-node cache.
    /// Tests compare this classification with every descendant in built trees.
    #[inline]
    pub(crate) fn action_free_runout(&self, node: &Node) -> bool {
        if node.kind != KIND_CHANCE {
            return false;
        }
        let mut current = node;
        loop {
            match current.kind {
                KIND_CHANCE => {
                    let start = current.children_start as usize;
                    let children =
                        &self.spot.tree.children[start..start + current.num_children as usize];
                    let Some(&child) = children.iter().find(|&&c| c != SENTINEL) else {
                        return false;
                    };
                    let next = self.node(child);
                    if next.kind == KIND_CHANCE && next.street <= current.street {
                        return false;
                    }
                    current = next;
                }
                KIND_TERM_FOLD | KIND_TERM_SHOWDOWN => return true,
                _ => return false,
            }
        }
    }

    /// Build stack-allocated suit-isomorphism orbit table for a chance node.
    #[inline]
    fn build_chance_orbits(&self, node: &Node, dealt: Dealt) -> ChanceOrbits {
        let spot = &*self.spot;
        let cs = node.children_start as usize;
        let mut cards = [0u8; 52];
        let mut ncards = 0usize;
        for c in 0..52u8 {
            if spot.tree.children[cs + c as usize] != SENTINEL && !dealt.contains(c) {
                cards[ncards] = c;
                ncards += 1;
            }
        }
        let mut reps = [0u8; 52];
        let mut nreps = 0usize;
        let mut rep_of = [255u8; 52];
        let mut perm_of = [0u8; 52];
        let mut has_mirrors = false;
        if self.use_isomorphism && spot.suit_perms.len() > 1 {
            let mut valid_buf = [0usize; 24];
            let nvalid = spot.perms_fixing_into(&dealt, &mut valid_buf);
            let valid = &valid_buf[..nvalid];
            if nvalid > 1 {
                for &c in &cards[..ncards] {
                    let mut rep = c;
                    let mut k_rep = 0u8;
                    for &k in valid {
                        let pc = crate::cards::permute_card(c, &spot.suit_perms[k]);
                        if pc < rep {
                            rep = pc;
                            k_rep = k as u8;
                        }
                    }
                    rep_of[c as usize] = rep;
                    perm_of[c as usize] = k_rep;
                    if rep == c {
                        reps[nreps] = c;
                        nreps += 1;
                    } else {
                        has_mirrors = true;
                    }
                }
            } else {
                for &c in &cards[..ncards] {
                    rep_of[c as usize] = c;
                    reps[nreps] = c;
                    nreps += 1;
                }
            }
        } else {
            for &c in &cards[..ncards] {
                rep_of[c as usize] = c;
                reps[nreps] = c;
                nreps += 1;
            }
        }
        ChanceOrbits {
            cards,
            ncards,
            reps,
            nreps,
            rep_of,
            perm_of,
            has_mirrors,
        }
    }

    /// Reduce per-rep outputs into `out` in exact ascending card order `0..52`,
    /// guaranteeing bit-exact thread-count independence.
    #[inline]
    fn reduce_cards_ordered(
        spot: &Spot,
        p: usize,
        orbits: &ChanceOrbits,
        by_card: &[Option<&[f32]>; 52],
        out: &mut [f32],
    ) {
        let nh = spot.hands[p].len();
        for &c in &orbits.cards[..orbits.ncards] {
            let rep = orbits.rep_of[c as usize];
            let Some(child_out) = by_card[rep as usize] else {
                continue;
            };
            if c == rep {
                for i in 0..nh {
                    out[i] += child_out[i];
                }
            } else {
                let tbl = &spot.hand_perm[p][orbits.perm_of[c as usize] as usize];
                for i in 0..nh {
                    out[i] += child_out[tbl[i] as usize];
                }
            }
        }
    }

    /// Shared chance-node logic for traversals that propagate both `reach_p` and `reach_o`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn chance_node<F>(
        &self,
        node_idx: u32,
        node: &Node,
        p: usize,
        reach_p: &[f32],
        reach_o: &[f32],
        dealt: Dealt,
        out: &mut [f32],
        recurse: F,
    ) where
        F: Fn(&Self, u32, &[f32], &[f32], Dealt, &mut [f32]) + Sync,
    {
        let spot = &*self.spot;
        let nh = spot.hands[p].len();
        let nh_o = spot.hands[1 - p].len();
        let divisor = (46 - node.street as i32) as f32;
        let cs = node.children_start as usize;

        let orbits = self.build_chance_orbits(node, dealt);
        let nreps = orbits.nreps;
        if nreps == 0 {
            return;
        }

        let first_child = spot.tree.children[cs + orbits.reps[0] as usize];
        let should_par = self.node(first_child).kind == KIND_ACTION
            && nreps >= 2
            && rayon::current_thread_index().is_none()
            && spot.subtree_nodes[node_idx as usize] >= 512;

        let eval_rep = |rep: u8, rp: &mut [f32], ro: &mut [f32], child_out: &mut [f32]| {
            let child = spot.tree.children[cs + rep as usize];
            rp.copy_from_slice(reach_p);
            for &i in &spot.card_hands[p][rep as usize] {
                rp[i as usize] = 0.0;
            }
            ro.copy_from_slice(reach_o);
            if nh_o > 0 {
                let blocked_o = &spot.card_hands[1 - p][rep as usize];
                if reach_o.len() == nh_o {
                    for &j in blocked_o {
                        ro[j as usize] = 0.0;
                    }
                } else {
                    for dst in ro.chunks_mut(nh_o) {
                        for &j in blocked_o {
                            dst[j as usize] = 0.0;
                        }
                    }
                }
            }
            child_out.fill(0.0);
            recurse(self, child, rp, ro, dealt.push(rep), child_out);
            for &i in &spot.card_hands[p][rep as usize] {
                child_out[i as usize] = 0.0;
            }
        };

        if should_par {
            let nthreads = rayon::current_num_threads().max(1);
            let chunk = nreps.div_ceil(nthreads * 2).max(1);
            let chunks: Vec<Vec<(u8, Buf)>> = orbits.reps[..nreps]
                .par_chunks(chunk)
                .map(|reps| {
                    let mut rp = Buf::for_overwrite(nh);
                    let mut ro = Buf::for_overwrite(reach_o.len());
                    let mut local = Vec::with_capacity(reps.len());
                    for &rep in reps {
                        let mut child_out = Buf::for_overwrite(nh);
                        eval_rep(rep, &mut rp, &mut ro, &mut child_out);
                        local.push((rep, child_out));
                    }
                    local
                })
                .collect();
            let mut by_card: [Option<&[f32]>; 52] = [None; 52];
            for ch in &chunks {
                for (rep, buf) in ch {
                    by_card[*rep as usize] = Some(&buf[..]);
                }
            }
            Self::reduce_cards_ordered(spot, p, &orbits, &by_card, out);
        } else if !orbits.has_mirrors {
            let mut rp = Buf::for_overwrite(nh);
            let mut ro = Buf::for_overwrite(reach_o.len());
            let mut child_out = Buf::for_overwrite(nh);
            for &rep in &orbits.reps[..nreps] {
                eval_rep(rep, &mut rp, &mut ro, &mut child_out);
                for i in 0..nh {
                    out[i] += child_out[i];
                }
            }
        } else {
            // Suit symmetries preserve rank (`card = rank * 4 + suit`), so buffering
            // at most 4 reps of the current rank preserves exact 0..52 card order
            // with zero heap allocations!
            let mut rp = Buf::for_overwrite(nh);
            let mut ro = Buf::for_overwrite(reach_o.len());
            let mut rank_bufs = [
                Buf::for_overwrite(nh),
                Buf::for_overwrite(nh),
                Buf::for_overwrite(nh),
                Buf::for_overwrite(nh),
            ];
            let cards = &orbits.cards[..orbits.ncards];
            let mut idx = 0usize;
            while idx < cards.len() {
                let r = cards[idx] >> 2;
                let mut end = idx + 1;
                while end < cards.len() && (cards[end] >> 2) == r {
                    end += 1;
                }
                for &c in &cards[idx..end] {
                    if orbits.rep_of[c as usize] == c {
                        eval_rep(c, &mut rp, &mut ro, &mut rank_bufs[(c & 3) as usize]);
                    }
                }
                for &c in &cards[idx..end] {
                    let rep = orbits.rep_of[c as usize];
                    let buf = &rank_bufs[(rep & 3) as usize];
                    if c == rep {
                        for i in 0..nh {
                            out[i] += buf[i];
                        }
                    } else {
                        let tbl = &spot.hand_perm[p][orbits.perm_of[c as usize] as usize];
                        for i in 0..nh {
                            out[i] += buf[tbl[i] as usize];
                        }
                    }
                }
                idx = end;
            }
        }

        let inv = 1.0 / divisor;
        for x in out.iter_mut() {
            *x *= inv;
        }
    }

    /// Read-only chance-node traversal: skips unused `reach_p` masking and skips
    /// cards whose masked opponent reach is identically zero.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn chance_node_ro<F>(
        &self,
        node_idx: u32,
        node: &Node,
        p: usize,
        reach_o: &[f32],
        dealt: Dealt,
        out: &mut [f32],
        recurse: F,
    ) where
        F: Fn(&Self, u32, &[f32], Dealt, &mut [f32]) + Sync,
    {
        let spot = &*self.spot;
        let nh = spot.hands[p].len();
        let nh_o = spot.hands[1 - p].len();
        let divisor = (46 - node.street as i32) as f32;
        let cs = node.children_start as usize;

        let orbits = self.build_chance_orbits(node, dealt);
        let nreps = orbits.nreps;
        if nreps == 0 {
            return;
        }

        let first_child = spot.tree.children[cs + orbits.reps[0] as usize];
        let should_par = self.node(first_child).kind == KIND_ACTION
            && nreps >= 2
            && rayon::current_thread_index().is_none()
            && spot.subtree_nodes[node_idx as usize] >= 512;

        let eval_rep = |rep: u8, ro: &mut [f32], child_out: &mut [f32]| -> bool {
            let child = spot.tree.children[cs + rep as usize];
            ro.copy_from_slice(reach_o);
            if nh_o > 0 {
                let blocked_o = &spot.card_hands[1 - p][rep as usize];
                if reach_o.len() == nh_o {
                    for &j in blocked_o {
                        ro[j as usize] = 0.0;
                    }
                } else {
                    for dst in ro.chunks_mut(nh_o) {
                        for &j in blocked_o {
                            dst[j as usize] = 0.0;
                        }
                    }
                }
            }
            if !ro.iter().any(|&x| x > 0.0) {
                return false;
            }
            child_out.fill(0.0);
            recurse(self, child, ro, dealt.push(rep), child_out);
            for &i in &spot.card_hands[p][rep as usize] {
                child_out[i as usize] = 0.0;
            }
            true
        };

        if should_par {
            let nthreads = rayon::current_num_threads().max(1);
            let chunk = nreps.div_ceil(nthreads * 2).max(1);
            let chunks: Vec<Vec<(u8, Buf)>> = orbits.reps[..nreps]
                .par_chunks(chunk)
                .map(|reps| {
                    let mut ro = Buf::for_overwrite(reach_o.len());
                    let mut local = Vec::with_capacity(reps.len());
                    for &rep in reps {
                        let mut child_out = Buf::for_overwrite(nh);
                        if eval_rep(rep, &mut ro, &mut child_out) {
                            local.push((rep, child_out));
                        }
                    }
                    local
                })
                .collect();
            let mut by_card: [Option<&[f32]>; 52] = [None; 52];
            for ch in &chunks {
                for (rep, buf) in ch {
                    by_card[*rep as usize] = Some(&buf[..]);
                }
            }
            Self::reduce_cards_ordered(spot, p, &orbits, &by_card, out);
        } else if !orbits.has_mirrors {
            let mut ro = Buf::for_overwrite(reach_o.len());
            let mut child_out = Buf::for_overwrite(nh);
            for &rep in &orbits.reps[..nreps] {
                if eval_rep(rep, &mut ro, &mut child_out) {
                    for i in 0..nh {
                        out[i] += child_out[i];
                    }
                }
            }
        } else {
            let mut ro = Buf::for_overwrite(reach_o.len());
            let mut rank_bufs = [
                Buf::for_overwrite(nh),
                Buf::for_overwrite(nh),
                Buf::for_overwrite(nh),
                Buf::for_overwrite(nh),
            ];
            let cards = &orbits.cards[..orbits.ncards];
            let mut idx = 0usize;
            while idx < cards.len() {
                let r = cards[idx] >> 2;
                let mut end = idx + 1;
                while end < cards.len() && (cards[end] >> 2) == r {
                    end += 1;
                }
                let mut active = [false; 4];
                for &c in &cards[idx..end] {
                    if orbits.rep_of[c as usize] == c {
                        let s = (c & 3) as usize;
                        active[s] = eval_rep(c, &mut ro, &mut rank_bufs[s]);
                    }
                }
                for &c in &cards[idx..end] {
                    let rep = orbits.rep_of[c as usize];
                    let s = (rep & 3) as usize;
                    if !active[s] {
                        continue;
                    }
                    let buf = &rank_bufs[s];
                    if c == rep {
                        for i in 0..nh {
                            out[i] += buf[i];
                        }
                    } else {
                        let tbl = &spot.hand_perm[p][orbits.perm_of[c as usize] as usize];
                        for i in 0..nh {
                            out[i] += buf[tbl[i] as usize];
                        }
                    }
                }
                idx = end;
            }
        }

        let inv = 1.0 / divisor;
        for x in out.iter_mut() {
            *x *= inv;
        }
    }

    /// Read-only fused chance-node traversal computing two output vectors (`br_out`
    /// and `avg_out`) in a single pass for general-sum `exploitability()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn chance_node_pair<F>(
        &self,
        node_idx: u32,
        node: &Node,
        p: usize,
        reach_o: &[f32],
        dealt: Dealt,
        out_a: &mut [f32],
        out_b: &mut [f32],
        recurse: F,
    ) where
        F: Fn(&Self, u32, &[f32], Dealt, &mut [f32], &mut [f32]) + Sync,
    {
        let spot = &*self.spot;
        let nh = spot.hands[p].len();
        let nh_o = spot.hands[1 - p].len();
        let divisor = (46 - node.street as i32) as f32;
        let cs = node.children_start as usize;

        let orbits = self.build_chance_orbits(node, dealt);
        let nreps = orbits.nreps;
        if nreps == 0 {
            return;
        }

        let first_child = spot.tree.children[cs + orbits.reps[0] as usize];
        let should_par = self.node(first_child).kind == KIND_ACTION
            && nreps >= 2
            && rayon::current_thread_index().is_none()
            && spot.subtree_nodes[node_idx as usize] >= 512;

        let eval_rep = |rep: u8, ro: &mut [f32], ca: &mut [f32], cb: &mut [f32]| -> bool {
            let child = spot.tree.children[cs + rep as usize];
            ro.copy_from_slice(reach_o);
            if nh_o > 0 {
                for &j in &spot.card_hands[1 - p][rep as usize] {
                    ro[j as usize] = 0.0;
                }
            }
            if !ro.iter().any(|&x| x > 0.0) {
                return false;
            }
            ca.fill(0.0);
            cb.fill(0.0);
            recurse(self, child, ro, dealt.push(rep), ca, cb);
            for &i in &spot.card_hands[p][rep as usize] {
                ca[i as usize] = 0.0;
                cb[i as usize] = 0.0;
            }
            true
        };

        if should_par {
            let nthreads = rayon::current_num_threads().max(1);
            let chunk = nreps.div_ceil(nthreads * 2).max(1);
            let chunks: Vec<Vec<(u8, Buf, Buf)>> = orbits.reps[..nreps]
                .par_chunks(chunk)
                .map(|reps| {
                    let mut ro = Buf::for_overwrite(reach_o.len());
                    let mut local = Vec::with_capacity(reps.len());
                    for &rep in reps {
                        let mut ca = Buf::for_overwrite(nh);
                        let mut cb = Buf::for_overwrite(nh);
                        if eval_rep(rep, &mut ro, &mut ca, &mut cb) {
                            local.push((rep, ca, cb));
                        }
                    }
                    local
                })
                .collect();
            let mut by_a: [Option<&[f32]>; 52] = [None; 52];
            let mut by_b: [Option<&[f32]>; 52] = [None; 52];
            for ch in &chunks {
                for (rep, ba, bb) in ch {
                    by_a[*rep as usize] = Some(&ba[..]);
                    by_b[*rep as usize] = Some(&bb[..]);
                }
            }
            Self::reduce_cards_ordered(spot, p, &orbits, &by_a, out_a);
            Self::reduce_cards_ordered(spot, p, &orbits, &by_b, out_b);
        } else if !orbits.has_mirrors {
            let mut ro = Buf::for_overwrite(reach_o.len());
            let mut ca = Buf::for_overwrite(nh);
            let mut cb = Buf::for_overwrite(nh);
            for &rep in &orbits.reps[..nreps] {
                if eval_rep(rep, &mut ro, &mut ca, &mut cb) {
                    for i in 0..nh {
                        out_a[i] += ca[i];
                        out_b[i] += cb[i];
                    }
                }
            }
        } else {
            let mut ro = Buf::for_overwrite(reach_o.len());
            let mut rank_a = [
                Buf::for_overwrite(nh),
                Buf::for_overwrite(nh),
                Buf::for_overwrite(nh),
                Buf::for_overwrite(nh),
            ];
            let mut rank_b = [
                Buf::for_overwrite(nh),
                Buf::for_overwrite(nh),
                Buf::for_overwrite(nh),
                Buf::for_overwrite(nh),
            ];
            let cards = &orbits.cards[..orbits.ncards];
            let mut idx = 0usize;
            while idx < cards.len() {
                let r = cards[idx] >> 2;
                let mut end = idx + 1;
                while end < cards.len() && (cards[end] >> 2) == r {
                    end += 1;
                }
                let mut active = [false; 4];
                for &c in &cards[idx..end] {
                    if orbits.rep_of[c as usize] == c {
                        let s = (c & 3) as usize;
                        active[s] = eval_rep(c, &mut ro, &mut rank_a[s], &mut rank_b[s]);
                    }
                }
                for &c in &cards[idx..end] {
                    let rep = orbits.rep_of[c as usize];
                    let s = (rep & 3) as usize;
                    if !active[s] {
                        continue;
                    }
                    let ba = &rank_a[s];
                    let bb = &rank_b[s];
                    if c == rep {
                        for i in 0..nh {
                            out_a[i] += ba[i];
                            out_b[i] += bb[i];
                        }
                    } else {
                        let tbl = &spot.hand_perm[p][orbits.perm_of[c as usize] as usize];
                        for i in 0..nh {
                            let j = tbl[i] as usize;
                            out_a[i] += ba[j];
                            out_b[i] += bb[j];
                        }
                    }
                }
                idx = end;
            }
        }

        let inv = 1.0 / divisor;
        for i in 0..nh {
            out_a[i] *= inv;
            out_b[i] *= inv;
        }
    }

    /// Average strategy (normalized cumulative strategy) for a node, written
    /// into `sigma` (na*nh). Locked nodes return the locked strategy.
    pub fn average_strategy_into(&self, node_idx: u32, node: &Node, sigma: &mut [f32]) {
        self.average_strategy_view(node_idx, node, sigma, false)
    }

    /// `average_strategy_into` under a lock view (see `lock_view`).
    pub(crate) fn average_strategy_view(
        &self,
        node_idx: u32,
        node: &Node,
        sigma: &mut [f32],
        free: bool,
    ) {
        if let Some(lock) = self.lock_view(node_idx, free) {
            sigma.copy_from_slice(lock);
            return;
        }
        let p = node.player as usize;
        self.strategy_from(self.arenas(p, free).1, node, sigma);
    }

    /// Average strategy from the accumulated strategy arena, IGNORING any lock
    /// on the node. This is the stable base for (re)computing a lock, so
    /// re-locking never compounds onto an already-locked strategy.
    pub fn solved_strategy_into(&self, node: &Node, sigma: &mut [f32]) {
        self.strategy_from(&self.strat[node.player as usize], node, sigma)
    }

    /// Normalized cumulative strategy of `node` from the strategy arena `store`.
    fn strategy_from(&self, store: &Store, node: &Node, sigma: &mut [f32]) {
        let p = node.player as usize;
        let nh = self.spot.hands[p].len();
        let na = node.num_children as usize;
        if na == 1 {
            sigma[..nh].fill(1.0);
            return;
        }
        match store {
            Store::F32(b) => {
                let strat = unsafe { b.slice(node.data_offset, na * nh) };
                normalize_f32_f64(strat, na, nh, sigma);
            }
            // Normalization cancels the scale: average directly on quants.
            Store::U16 { q, .. } => {
                let qs = unsafe { q.slice(node.data_offset, na * nh) };
                normalize_u16(qs, na, nh, sigma);
            }
            _ => unreachable!("strategy store mismatch"),
        }
    }

    /// Average strategy as a fresh Vec (see `average_strategy_into`).
    pub fn average_strategy(&self, node_idx: u32, node: &Node) -> Vec<f32> {
        let p = node.player as usize;
        let nh = self.spot.hands[p].len();
        let na = node.num_children as usize;
        let mut sigma = vec![0f32; na * nh];
        self.average_strategy_into(node_idx, node, &mut sigma);
        sigma
    }
}

impl Solver {
    /// Mark sibling chance branches as stale (e.g. after the GPU wrote fresh
    /// data into the representative branches only).
    /// Whether branches left out by suit symmetry are out of date.
    pub(crate) fn is_sym_dirty(&self) -> bool {
        self.sym_dirty
    }

    pub fn mark_sym_dirty(&mut self) {
        self.sym_dirty = true;
    }

    /// Copy solved data from representative chance branches into their
    /// isomorphic siblings (suit-permuted), so queries and saves see a fully
    /// populated tree. Cheap no-op when nothing changed or no symmetry exists.
    pub fn ensure_symmetric(&mut self) {
        if !self.sym_dirty || !self.use_isomorphism || self.spot.suit_perms.len() < 2 {
            self.sym_dirty = false;
            return;
        }
        self.symmetrize_node(0, Dealt::default());
        self.sym_dirty = false;
    }

    fn symmetrize_node(&self, node_idx: u32, dealt: Dealt) {
        let spot = &*self.spot;
        let node = &spot.tree.nodes[node_idx as usize];
        match node.kind {
            KIND_ACTION => {
                for a in 0..node.num_children as usize {
                    let child = spot.tree.children[node.children_start as usize + a];
                    self.symmetrize_node(child, dealt);
                }
            }
            KIND_CHANCE => {
                let valid = spot.perms_fixing(&dealt);
                let mut cards = [0u8; 52];
                let mut ncards = 0usize;
                for c in 0..52u8 {
                    if spot.tree.children[node.children_start as usize + c as usize] != SENTINEL
                        && !dealt.contains(c)
                    {
                        cards[ncards] = c;
                        ncards += 1;
                    }
                }
                let mut reps = Vec::with_capacity(ncards);
                let mut copies = Vec::with_capacity(ncards);
                for &c in &cards[..ncards] {
                    let mut rep = c;
                    let mut k_rep = 0usize;
                    for &k in &valid {
                        let pc = crate::cards::permute_card(c, &spot.suit_perms[k]);
                        if pc < rep {
                            rep = pc;
                            k_rep = k;
                        }
                    }
                    if c == rep {
                        reps.push(c);
                    } else {
                        copies.push((c, rep, k_rep));
                    }
                }
                // First finish the representatives' own subtrees (disjoint
                // branches; parallel across turn/river reps)...
                let parallel = reps.len() > 1 && dealt.len == 0;
                if parallel {
                    reps.par_iter().for_each(|&c| {
                        let child = spot.tree.children[node.children_start as usize + c as usize];
                        self.symmetrize_node(child, dealt.push(c));
                    });
                } else {
                    for &c in &reps {
                        let child = spot.tree.children[node.children_start as usize + c as usize];
                        self.symmetrize_node(child, dealt.push(c));
                    }
                }
                // ...then transport them onto the other orbit members. Each
                // destination branch owns disjoint node indices and arena ranges.
                if parallel && copies.len() > 1 {
                    copies.par_iter().for_each(|&(c, rep, k)| {
                        let src = spot.tree.children[node.children_start as usize + rep as usize];
                        let dst = spot.tree.children[node.children_start as usize + c as usize];
                        self.copy_branch(src, dst, k);
                    });
                } else {
                    for &(c, rep, k) in &copies {
                        let src = spot.tree.children[node.children_start as usize + rep as usize];
                        let dst = spot.tree.children[node.children_start as usize + c as usize];
                        self.copy_branch(src, dst, k);
                    }
                }
            }
            _ => {}
        }
    }

    /// Permute one arena block directly in its native storage representation
    /// (zero decode/re-encode for compressed stores: permuting hands preserves
    /// the node's exact scale).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn permute_store(
        store: &Store,
        src_idx: u32,
        src_off: u64,
        dst_idx: u32,
        dst_off: u64,
        na: usize,
        nh: usize,
        tbl: &[u16],
    ) {
        let n = na * nh;
        match store {
            Store::F32(b) => {
                let s = b.slice(src_off, n);
                let d = b.slice(dst_off, n);
                for a in 0..na {
                    let sb = &s[a * nh..(a + 1) * nh];
                    let db = &mut d[a * nh..(a + 1) * nh];
                    for i in 0..nh {
                        db[i] = sb[tbl[i] as usize];
                    }
                }
            }
            Store::I16 { q, scale } => {
                let s = q.slice(src_off, n);
                let d = q.slice(dst_off, n);
                for a in 0..na {
                    let sb = &s[a * nh..(a + 1) * nh];
                    let db = &mut d[a * nh..(a + 1) * nh];
                    for i in 0..nh {
                        db[i] = sb[tbl[i] as usize];
                    }
                }
                scale.write_at(dst_idx as usize, scale.read_at(src_idx as usize));
            }
            Store::U16 { q, scale } => {
                let s = q.slice(src_off, n);
                let d = q.slice(dst_off, n);
                for a in 0..na {
                    let sb = &s[a * nh..(a + 1) * nh];
                    let db = &mut d[a * nh..(a + 1) * nh];
                    for i in 0..nh {
                        db[i] = sb[tbl[i] as usize];
                    }
                }
                scale.write_at(dst_idx as usize, scale.read_at(src_idx as usize));
            }
        }
    }

    /// Copy all solver data below `src` onto the structurally identical
    /// branch below `dst`, permuting hands (and cards) by suit_perms[k].
    /// PCFR+ predictions are not copied: CFR only ever traverses orbit
    /// representatives, so sibling predictions are never read.
    fn copy_branch(&self, src_idx: u32, dst_idx: u32, k: usize) {
        let spot = &*self.spot;
        let src = &spot.tree.nodes[src_idx as usize];
        let dst = &spot.tree.nodes[dst_idx as usize];
        debug_assert_eq!(src.kind, dst.kind);
        match src.kind {
            KIND_ACTION => {
                let p = src.player as usize;
                let nh = spot.hands[p].len();
                let na = src.num_children as usize;
                let n = na * nh;
                let tbl = &spot.hand_perm[p][k];
                let lock = self.locks.get(&src_idx);
                unsafe {
                    Self::permute_store(
                        &self.regrets[p],
                        src_idx,
                        src.data_offset,
                        dst_idx,
                        dst.data_offset,
                        na,
                        nh,
                        tbl,
                    );
                    if let Some(l) = lock {
                        // locked source: materialize the locked sigma so
                        // average_strategy() on the copy matches it
                        let mut dst_s = Buf::for_overwrite(n);
                        for a in 0..na {
                            for i in 0..nh {
                                dst_s[a * nh + i] = l[a * nh + tbl[i] as usize];
                            }
                        }
                        self.strat[p].write_f32(dst_idx, dst.data_offset, n, &dst_s);
                    } else {
                        Self::permute_store(
                            &self.strat[p],
                            src_idx,
                            src.data_offset,
                            dst_idx,
                            dst.data_offset,
                            na,
                            nh,
                            tbl,
                        );
                    }
                }
                // the free villain's own arenas ("trust the read"): same
                // transport, materializing only the locks that bind him
                if let Some(f) = self.free_arenas.as_deref().filter(|f| f.villain == p) {
                    let free_lock = self.lock_view(src_idx, true);
                    unsafe {
                        Self::permute_store(
                            &f.regrets,
                            src_idx,
                            src.data_offset,
                            dst_idx,
                            dst.data_offset,
                            na,
                            nh,
                            tbl,
                        );
                        if let Some(l) = free_lock {
                            let mut dst_s = Buf::for_overwrite(n);
                            for a in 0..na {
                                for i in 0..nh {
                                    dst_s[a * nh + i] = l[a * nh + tbl[i] as usize];
                                }
                            }
                            f.strat.write_f32(dst_idx, dst.data_offset, n, &dst_s);
                        } else {
                            Self::permute_store(
                                &f.strat,
                                src_idx,
                                src.data_offset,
                                dst_idx,
                                dst.data_offset,
                                na,
                                nh,
                                tbl,
                            );
                        }
                    }
                }
                for a in 0..na {
                    let sc = spot.tree.children[src.children_start as usize + a];
                    let dc = spot.tree.children[dst.children_start as usize + a];
                    self.copy_branch(sc, dc, k);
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
                    self.copy_branch(sc, dc, k);
                }
            }
            _ => {}
        }
    }
}

/// Stack-allocated orbit representatives and their mirror permutation indices
/// for a chance node (at most 3 mirrors per rep since suit perms preserve rank).
struct ChanceOrbits {
    cards: [u8; 52],
    ncards: usize,
    reps: [u8; 52],
    nreps: usize,
    rep_of: [u8; 52],
    perm_of: [u8; 52],
    has_mirrors: bool,
}

/// Normalize non-negative f32 strategy sums in f64 precision, stride-1 over hands.
#[inline]
fn normalize_f32_f64(strat: &[f32], na: usize, nh: usize, sigma: &mut [f32]) {
    if na == 2 {
        let (r0, r1) = strat.split_at(nh);
        let (s0, s1) = sigma.split_at_mut(nh);
        for i in 0..nh {
            let a0 = r0[i].max(0.0) as f64;
            let a1 = r1[i].max(0.0) as f64;
            let sum = a0 + a1;
            if sum > 1e-12 {
                let inv = 1.0 / sum;
                s0[i] = (a0 * inv) as f32;
                s1[i] = (a1 * inv) as f32;
            } else {
                s0[i] = 0.5;
                s1[i] = 0.5;
            }
        }
        return;
    }
    if na == 3 {
        let r0 = &strat[..nh];
        let r1 = &strat[nh..2 * nh];
        let r2 = &strat[2 * nh..3 * nh];
        let (s0, rest) = sigma.split_at_mut(nh);
        let (s1, s2) = rest.split_at_mut(nh);
        let u = 1.0f32 / 3.0;
        for i in 0..nh {
            let a0 = r0[i].max(0.0) as f64;
            let a1 = r1[i].max(0.0) as f64;
            let a2 = r2[i].max(0.0) as f64;
            let sum = a0 + a1 + a2;
            if sum > 1e-12 {
                let inv = 1.0 / sum;
                s0[i] = (a0 * inv) as f32;
                s1[i] = (a1 * inv) as f32;
                s2[i] = (a2 * inv) as f32;
            } else {
                s0[i] = u;
                s1[i] = u;
                s2[i] = u;
            }
        }
        return;
    }
    if na == 4 {
        let r0 = &strat[..nh];
        let r1 = &strat[nh..2 * nh];
        let r2 = &strat[2 * nh..3 * nh];
        let r3 = &strat[3 * nh..4 * nh];
        let (s0, rest) = sigma.split_at_mut(nh);
        let (s1, rest) = rest.split_at_mut(nh);
        let (s2, s3) = rest.split_at_mut(nh);
        for i in 0..nh {
            let a0 = r0[i].max(0.0) as f64;
            let a1 = r1[i].max(0.0) as f64;
            let a2 = r2[i].max(0.0) as f64;
            let a3 = r3[i].max(0.0) as f64;
            let sum = a0 + a1 + a2 + a3;
            if sum > 1e-12 {
                let inv = 1.0 / sum;
                s0[i] = (a0 * inv) as f32;
                s1[i] = (a1 * inv) as f32;
                s2[i] = (a2 * inv) as f32;
                s3[i] = (a3 * inv) as f32;
            } else {
                s0[i] = 0.25;
                s1[i] = 0.25;
                s2[i] = 0.25;
                s3[i] = 0.25;
            }
        }
        return;
    }
    let mut sums_buf = [std::mem::MaybeUninit::<f64>::uninit(); crate::cards::NUM_COMBOS];
    let mut inv_buf = [std::mem::MaybeUninit::<f64>::uninit(); crate::cards::NUM_COMBOS];
    let mut bias_buf = [std::mem::MaybeUninit::<f64>::uninit(); crate::cards::NUM_COMBOS];
    assert!(nh <= crate::cards::NUM_COMBOS);
    for i in 0..nh {
        let v = strat[i].max(0.0);
        sigma[i] = v;
        sums_buf[i].write(v as f64);
    }
    let sums: &mut [f64] =
        unsafe { std::slice::from_raw_parts_mut(sums_buf.as_mut_ptr().cast(), nh) };
    for a in 1..na {
        let r = &strat[a * nh..(a + 1) * nh];
        let s = &mut sigma[a * nh..(a + 1) * nh];
        for i in 0..nh {
            let v = r[i].max(0.0);
            s[i] = v;
            sums[i] += v as f64;
        }
    }
    let u = 1.0 / na as f64;
    for i in 0..nh {
        let sum = sums[i];
        if sum > 1e-12 {
            inv_buf[i].write(1.0 / sum);
            bias_buf[i].write(0.0);
        } else {
            inv_buf[i].write(0.0);
            bias_buf[i].write(u);
        }
    }
    let invs: &[f64] = unsafe { std::slice::from_raw_parts(inv_buf.as_ptr().cast(), nh) };
    let biases: &[f64] = unsafe { std::slice::from_raw_parts(bias_buf.as_ptr().cast(), nh) };
    for a in 0..na {
        let s = &mut sigma[a * nh..(a + 1) * nh];
        for i in 0..nh {
            s[i] = (s[i] as f64 * invs[i] + biases[i]) as f32;
        }
    }
}

/// Normalize quantized u16 strategy sums, stride-1 over hands.
#[inline]
fn normalize_u16(qs: &[u16], na: usize, nh: usize, sigma: &mut [f32]) {
    if na == 2 {
        let (q0, q1) = qs.split_at(nh);
        let (s0, s1) = sigma.split_at_mut(nh);
        for i in 0..nh {
            let a0 = q0[i] as u32;
            let a1 = q1[i] as u32;
            let sum = a0 + a1;
            if sum > 0 {
                let inv = 1.0 / sum as f32;
                s0[i] = a0 as f32 * inv;
                s1[i] = a1 as f32 * inv;
            } else {
                s0[i] = 0.5;
                s1[i] = 0.5;
            }
        }
        return;
    }
    if na == 3 {
        let q0 = &qs[..nh];
        let q1 = &qs[nh..2 * nh];
        let q2 = &qs[2 * nh..3 * nh];
        let (s0, rest) = sigma.split_at_mut(nh);
        let (s1, s2) = rest.split_at_mut(nh);
        let u = 1.0f32 / 3.0;
        for i in 0..nh {
            let a0 = q0[i] as u32;
            let a1 = q1[i] as u32;
            let a2 = q2[i] as u32;
            let sum = a0 + a1 + a2;
            if sum > 0 {
                let inv = 1.0 / sum as f32;
                s0[i] = a0 as f32 * inv;
                s1[i] = a1 as f32 * inv;
                s2[i] = a2 as f32 * inv;
            } else {
                s0[i] = u;
                s1[i] = u;
                s2[i] = u;
            }
        }
        return;
    }
    if na == 4 {
        let q0 = &qs[..nh];
        let q1 = &qs[nh..2 * nh];
        let q2 = &qs[2 * nh..3 * nh];
        let q3 = &qs[3 * nh..4 * nh];
        let (s0, rest) = sigma.split_at_mut(nh);
        let (s1, rest) = rest.split_at_mut(nh);
        let (s2, s3) = rest.split_at_mut(nh);
        for i in 0..nh {
            let a0 = q0[i] as u32;
            let a1 = q1[i] as u32;
            let a2 = q2[i] as u32;
            let a3 = q3[i] as u32;
            let sum = a0 + a1 + a2 + a3;
            if sum > 0 {
                let inv = 1.0 / sum as f32;
                s0[i] = a0 as f32 * inv;
                s1[i] = a1 as f32 * inv;
                s2[i] = a2 as f32 * inv;
                s3[i] = a3 as f32 * inv;
            } else {
                s0[i] = 0.25;
                s1[i] = 0.25;
                s2[i] = 0.25;
                s3[i] = 0.25;
            }
        }
        return;
    }
    let mut sums_buf = [std::mem::MaybeUninit::<u32>::uninit(); crate::cards::NUM_COMBOS];
    let mut inv_buf = [std::mem::MaybeUninit::<f32>::uninit(); crate::cards::NUM_COMBOS];
    let mut bias_buf = [std::mem::MaybeUninit::<f32>::uninit(); crate::cards::NUM_COMBOS];
    assert!(nh <= crate::cards::NUM_COMBOS);
    for i in 0..nh {
        let v = qs[i] as u32;
        sigma[i] = v as f32;
        sums_buf[i].write(v);
    }
    let sums: &mut [u32] =
        unsafe { std::slice::from_raw_parts_mut(sums_buf.as_mut_ptr().cast(), nh) };
    for a in 1..na {
        let q = &qs[a * nh..(a + 1) * nh];
        let s = &mut sigma[a * nh..(a + 1) * nh];
        for i in 0..nh {
            let v = q[i] as u32;
            s[i] = v as f32;
            sums[i] += v;
        }
    }
    let u = 1.0 / na as f32;
    for i in 0..nh {
        let sum = sums[i];
        if sum > 0 {
            inv_buf[i].write(1.0 / sum as f32);
            bias_buf[i].write(0.0);
        } else {
            inv_buf[i].write(0.0);
            bias_buf[i].write(u);
        }
    }
    let invs: &[f32] = unsafe { std::slice::from_raw_parts(inv_buf.as_ptr().cast(), nh) };
    let biases: &[f32] = unsafe { std::slice::from_raw_parts(bias_buf.as_ptr().cast(), nh) };
    for a in 0..na {
        let s = &mut sigma[a * nh..(a + 1) * nh];
        for i in 0..nh {
            s[i] = s[i] * invs[i] + biases[i];
        }
    }
}

/// Regret matching: sigma[a][i] = max(r,0)/sum, uniform when all non-positive.
pub fn regret_match(regrets: &[f32], na: usize, nh: usize, sigma: &mut [f32]) {
    debug_assert_eq!(regrets.len(), na * nh);
    debug_assert_eq!(sigma.len(), na * nh);
    if na == 1 {
        sigma[..nh].fill(1.0);
        return;
    }
    if na == 2 {
        let (r0, r1) = regrets.split_at(nh);
        let (s0, s1) = sigma.split_at_mut(nh);
        for i in 0..nh {
            let a0 = r0[i].max(0.0);
            let a1 = r1[i].max(0.0);
            let sum = a0 + a1;
            if sum > 1e-12 {
                let inv = 1.0 / sum;
                s0[i] = a0 * inv;
                s1[i] = a1 * inv;
            } else {
                s0[i] = 0.5;
                s1[i] = 0.5;
            }
        }
        return;
    }
    if na == 3 {
        let r0 = &regrets[..nh];
        let r1 = &regrets[nh..2 * nh];
        let r2 = &regrets[2 * nh..3 * nh];
        let (s0, rest) = sigma.split_at_mut(nh);
        let (s1, s2) = rest.split_at_mut(nh);
        let u = 1.0f32 / 3.0;
        for i in 0..nh {
            let a0 = r0[i].max(0.0);
            let a1 = r1[i].max(0.0);
            let a2 = r2[i].max(0.0);
            let sum = a0 + a1 + a2;
            if sum > 1e-12 {
                let inv = 1.0 / sum;
                s0[i] = a0 * inv;
                s1[i] = a1 * inv;
                s2[i] = a2 * inv;
            } else {
                s0[i] = u;
                s1[i] = u;
                s2[i] = u;
            }
        }
        return;
    }
    if na == 4 {
        let r0 = &regrets[..nh];
        let r1 = &regrets[nh..2 * nh];
        let r2 = &regrets[2 * nh..3 * nh];
        let r3 = &regrets[3 * nh..4 * nh];
        let (s0, rest) = sigma.split_at_mut(nh);
        let (s1, rest) = rest.split_at_mut(nh);
        let (s2, s3) = rest.split_at_mut(nh);
        for i in 0..nh {
            let a0 = r0[i].max(0.0);
            let a1 = r1[i].max(0.0);
            let a2 = r2[i].max(0.0);
            let a3 = r3[i].max(0.0);
            let sum = a0 + a1 + a2 + a3;
            if sum > 1e-12 {
                let inv = 1.0 / sum;
                s0[i] = a0 * inv;
                s1[i] = a1 * inv;
                s2[i] = a2 * inv;
                s3[i] = a3 * inv;
            } else {
                s0[i] = 0.25;
                s1[i] = 0.25;
                s2[i] = 0.25;
                s3[i] = 0.25;
            }
        }
        return;
    }
    if na == 5 {
        let r0 = &regrets[..nh];
        let r1 = &regrets[nh..2 * nh];
        let r2 = &regrets[2 * nh..3 * nh];
        let r3 = &regrets[3 * nh..4 * nh];
        let r4 = &regrets[4 * nh..5 * nh];
        let (s0, rest) = sigma.split_at_mut(nh);
        let (s1, rest) = rest.split_at_mut(nh);
        let (s2, rest) = rest.split_at_mut(nh);
        let (s3, s4) = rest.split_at_mut(nh);
        for i in 0..nh {
            let a0 = r0[i].max(0.0);
            let a1 = r1[i].max(0.0);
            let a2 = r2[i].max(0.0);
            let a3 = r3[i].max(0.0);
            let a4 = r4[i].max(0.0);
            let sum = a0 + a1 + a2 + a3 + a4;
            if sum > 1e-12 {
                let inv = 1.0 / sum;
                s0[i] = a0 * inv;
                s1[i] = a1 * inv;
                s2[i] = a2 * inv;
                s3[i] = a3 * inv;
                s4[i] = a4 * inv;
            } else {
                s0[i] = 0.2;
                s1[i] = 0.2;
                s2[i] = 0.2;
                s3[i] = 0.2;
                s4[i] = 0.2;
            }
        }
        return;
    }
    let mut sums_buf = [std::mem::MaybeUninit::<f32>::uninit(); crate::cards::NUM_COMBOS];
    let mut inv_buf = [std::mem::MaybeUninit::<f32>::uninit(); crate::cards::NUM_COMBOS];
    let mut bias_buf = [std::mem::MaybeUninit::<f32>::uninit(); crate::cards::NUM_COMBOS];
    assert!(nh <= crate::cards::NUM_COMBOS);
    for i in 0..nh {
        let v = regrets[i].max(0.0);
        sigma[i] = v;
        sums_buf[i].write(v);
    }
    let sums: &mut [f32] =
        unsafe { std::slice::from_raw_parts_mut(sums_buf.as_mut_ptr().cast(), nh) };
    for a in 1..na {
        let r = &regrets[a * nh..(a + 1) * nh];
        let s = &mut sigma[a * nh..(a + 1) * nh];
        for i in 0..nh {
            let v = r[i].max(0.0);
            s[i] = v;
            sums[i] += v;
        }
    }
    let u = 1.0 / na as f32;
    for i in 0..nh {
        let sum = sums[i];
        if sum > 1e-12 {
            inv_buf[i].write(1.0 / sum);
            bias_buf[i].write(0.0);
        } else {
            inv_buf[i].write(0.0);
            bias_buf[i].write(u);
        }
    }
    let invs: &[f32] = unsafe { std::slice::from_raw_parts(inv_buf.as_ptr().cast(), nh) };
    let biases: &[f32] = unsafe { std::slice::from_raw_parts(bias_buf.as_ptr().cast(), nh) };
    for a in 0..na {
        let s = &mut sigma[a * nh..(a + 1) * nh];
        for i in 0..nh {
            s[i] = s[i] * invs[i] + biases[i];
        }
    }
}

/// Regret matching directly on quantized regrets (the per-node scale cancels
/// in the normalization, so it never needs to be applied).
pub fn regret_match_q(q: &[i16], na: usize, nh: usize, sigma: &mut [f32]) {
    debug_assert_eq!(q.len(), na * nh);
    debug_assert_eq!(sigma.len(), na * nh);
    if na == 1 {
        sigma[..nh].fill(1.0);
        return;
    }
    if na == 2 {
        let (q0, q1) = q.split_at(nh);
        let (s0, s1) = sigma.split_at_mut(nh);
        for i in 0..nh {
            let a0 = q0[i].max(0) as i32;
            let a1 = q1[i].max(0) as i32;
            let sum = a0 + a1;
            if sum > 0 {
                let inv = 1.0 / sum as f32;
                s0[i] = a0 as f32 * inv;
                s1[i] = a1 as f32 * inv;
            } else {
                s0[i] = 0.5;
                s1[i] = 0.5;
            }
        }
        return;
    }
    if na == 3 {
        let q0 = &q[..nh];
        let q1 = &q[nh..2 * nh];
        let q2 = &q[2 * nh..3 * nh];
        let (s0, rest) = sigma.split_at_mut(nh);
        let (s1, s2) = rest.split_at_mut(nh);
        let u = 1.0f32 / 3.0;
        for i in 0..nh {
            let a0 = q0[i].max(0) as i32;
            let a1 = q1[i].max(0) as i32;
            let a2 = q2[i].max(0) as i32;
            let sum = a0 + a1 + a2;
            if sum > 0 {
                let inv = 1.0 / sum as f32;
                s0[i] = a0 as f32 * inv;
                s1[i] = a1 as f32 * inv;
                s2[i] = a2 as f32 * inv;
            } else {
                s0[i] = u;
                s1[i] = u;
                s2[i] = u;
            }
        }
        return;
    }
    if na == 4 {
        let q0 = &q[..nh];
        let q1 = &q[nh..2 * nh];
        let q2 = &q[2 * nh..3 * nh];
        let q3 = &q[3 * nh..4 * nh];
        let (s0, rest) = sigma.split_at_mut(nh);
        let (s1, rest) = rest.split_at_mut(nh);
        let (s2, s3) = rest.split_at_mut(nh);
        for i in 0..nh {
            let a0 = q0[i].max(0) as i32;
            let a1 = q1[i].max(0) as i32;
            let a2 = q2[i].max(0) as i32;
            let a3 = q3[i].max(0) as i32;
            let sum = a0 + a1 + a2 + a3;
            if sum > 0 {
                let inv = 1.0 / sum as f32;
                s0[i] = a0 as f32 * inv;
                s1[i] = a1 as f32 * inv;
                s2[i] = a2 as f32 * inv;
                s3[i] = a3 as f32 * inv;
            } else {
                s0[i] = 0.25;
                s1[i] = 0.25;
                s2[i] = 0.25;
                s3[i] = 0.25;
            }
        }
        return;
    }
    let mut sums_buf = [std::mem::MaybeUninit::<i32>::uninit(); crate::cards::NUM_COMBOS];
    let mut inv_buf = [std::mem::MaybeUninit::<f32>::uninit(); crate::cards::NUM_COMBOS];
    let mut bias_buf = [std::mem::MaybeUninit::<f32>::uninit(); crate::cards::NUM_COMBOS];
    assert!(nh <= crate::cards::NUM_COMBOS);
    for i in 0..nh {
        let v = q[i].max(0) as i32;
        sigma[i] = v as f32;
        sums_buf[i].write(v);
    }
    let sums: &mut [i32] =
        unsafe { std::slice::from_raw_parts_mut(sums_buf.as_mut_ptr().cast(), nh) };
    for a in 1..na {
        let qa = &q[a * nh..(a + 1) * nh];
        let s = &mut sigma[a * nh..(a + 1) * nh];
        for i in 0..nh {
            let v = qa[i].max(0) as i32;
            s[i] = v as f32;
            sums[i] += v;
        }
    }
    let u = 1.0 / na as f32;
    for i in 0..nh {
        let sum = sums[i];
        if sum > 0 {
            inv_buf[i].write(1.0 / sum as f32);
            bias_buf[i].write(0.0);
        } else {
            inv_buf[i].write(0.0);
            bias_buf[i].write(u);
        }
    }
    let invs: &[f32] = unsafe { std::slice::from_raw_parts(inv_buf.as_ptr().cast(), nh) };
    let biases: &[f32] = unsafe { std::slice::from_raw_parts(bias_buf.as_ptr().cast(), nh) };
    for a in 0..na {
        let s = &mut sigma[a * nh..(a + 1) * nh];
        for i in 0..nh {
            s[i] = s[i] * invs[i] + biases[i];
        }
    }
}

/// Regret matching where `sigma` already holds the (possibly predicted)
/// regret values; normalized in place.
pub fn regret_match_inplace(sigma: &mut [f32], na: usize, nh: usize) {
    debug_assert_eq!(sigma.len(), na * nh);
    if na == 1 {
        sigma[..nh].fill(1.0);
        return;
    }
    if na == 2 {
        let (s0, s1) = sigma.split_at_mut(nh);
        for i in 0..nh {
            let a0 = s0[i].max(0.0);
            let a1 = s1[i].max(0.0);
            let sum = a0 + a1;
            if sum > 1e-12 {
                let inv = 1.0 / sum;
                s0[i] = a0 * inv;
                s1[i] = a1 * inv;
            } else {
                s0[i] = 0.5;
                s1[i] = 0.5;
            }
        }
        return;
    }
    if na == 3 {
        let (s0, rest) = sigma.split_at_mut(nh);
        let (s1, s2) = rest.split_at_mut(nh);
        let u = 1.0f32 / 3.0;
        for i in 0..nh {
            let a0 = s0[i].max(0.0);
            let a1 = s1[i].max(0.0);
            let a2 = s2[i].max(0.0);
            let sum = a0 + a1 + a2;
            if sum > 1e-12 {
                let inv = 1.0 / sum;
                s0[i] = a0 * inv;
                s1[i] = a1 * inv;
                s2[i] = a2 * inv;
            } else {
                s0[i] = u;
                s1[i] = u;
                s2[i] = u;
            }
        }
        return;
    }
    let mut sums_buf = [std::mem::MaybeUninit::<f32>::uninit(); crate::cards::NUM_COMBOS];
    let mut inv_buf = [std::mem::MaybeUninit::<f32>::uninit(); crate::cards::NUM_COMBOS];
    let mut bias_buf = [std::mem::MaybeUninit::<f32>::uninit(); crate::cards::NUM_COMBOS];
    assert!(nh <= crate::cards::NUM_COMBOS);
    for i in 0..nh {
        let v = sigma[i].max(0.0);
        sigma[i] = v;
        sums_buf[i].write(v);
    }
    let sums: &mut [f32] =
        unsafe { std::slice::from_raw_parts_mut(sums_buf.as_mut_ptr().cast(), nh) };
    for a in 1..na {
        let s = &mut sigma[a * nh..(a + 1) * nh];
        for i in 0..nh {
            let v = s[i].max(0.0);
            s[i] = v;
            sums[i] += v;
        }
    }
    let u = 1.0 / na as f32;
    for i in 0..nh {
        let sum = sums[i];
        if sum > 1e-12 {
            inv_buf[i].write(1.0 / sum);
            bias_buf[i].write(0.0);
        } else {
            inv_buf[i].write(0.0);
            bias_buf[i].write(u);
        }
    }
    let invs: &[f32] = unsafe { std::slice::from_raw_parts(inv_buf.as_ptr().cast(), nh) };
    let biases: &[f32] = unsafe { std::slice::from_raw_parts(bias_buf.as_ptr().cast(), nh) };
    for a in 0..na {
        let s = &mut sigma[a * nh..(a + 1) * nh];
        for i in 0..nh {
            s[i] = s[i] * invs[i] + biases[i];
        }
    }
}

#[cfg(test)]
mod parity_tests;
#[cfg(test)]
mod runout_tests;

#[cfg(test)]
mod discount_tests {
    use super::*;

    #[test]
    fn the_average_leans_on_later_rounds_except_from_the_river() {
        let kept = |algo, cards| Discounts::for_solve(algo, cards, 9).strat;
        let power = |g: i32| 0.9f64.powi(g) as f32;
        assert_eq!(kept(Algorithm::Dcfr, 3), power(4));
        assert_eq!(kept(Algorithm::Dcfr, 4), power(4));
        assert_eq!(kept(Algorithm::Dcfr, 5), power(2));
        for cards in 3..=5 {
            assert_eq!(kept(Algorithm::CfrPlus, cards), power(2));
            assert_eq!(kept(Algorithm::PcfrPlus, cards), power(2));
        }
    }

    /// After a first pass the average starts young and the regrets do not.
    #[test]
    fn regrets_ahead_of_the_average_fade_at_their_own_pace() {
        let dcfr = Algorithm::Dcfr;
        let plain = Discounts::for_solve(dcfr, 3, 21);
        let ahead = plain.regrets_ahead(dcfr, 21, 30);
        assert_eq!(ahead.pos, Discounts::for_solve(dcfr, 3, 51).pos);
        assert_eq!((ahead.neg, ahead.strat), (plain.neg, plain.strat));
        assert_eq!(plain.regrets_ahead(dcfr, 21, 0).pos, plain.pos);
    }
}
