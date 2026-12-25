//! Exact and paired real-deck joint-outcome evaluation for closed preflop
//! all-ins with 2..=8 live players (unequal stacks, uncalled returns, side
//! pots, ties, ICM payouts and progressive/KO bounties).
//!
//! Why this exists: the marginal ICM formula in `icm.rs` treats 3+ way ties as
//! fractional wins (paying phantom bounties on split pots), ignores opponent
//! card removal in side pots and folded-hero showdowns, and weights lost-pot
//! winners unconditionally. Joint evaluation deals all live hands and the
//! 5-card board from one 52-card deck, settles every pot and tie together, and
//! pairs Call and Fold on identical deals.

use std::collections::HashMap;

use rayon::prelude::*;

use super::{
    equity::{class_index, class_parts, class_prob, EquityTable, TieTable, EXACT, NUM_CLASSES},
    icm::IcmConfig,
    PreflopConfig, PreflopSolver, KIND_ACTION, KIND_FOLD_WIN, KIND_POT_SHARE,
};
use crate::{
    cards::{combo_index, make_card, Card, NUM_COMBOS},
    datagen::Rng,
    evaluator::evaluate7,
    icm::{bounty::Bounties, icm_after_hand, malmuth_harville_groups, Group},
    Range,
};

const ALL_SUIT_PERMS: [[u8; 4]; 24] = [
    [0, 1, 2, 3],
    [0, 1, 3, 2],
    [0, 2, 1, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
    [0, 3, 2, 1],
    [1, 0, 2, 3],
    [1, 0, 3, 2],
    [1, 2, 0, 3],
    [1, 2, 3, 0],
    [1, 3, 0, 2],
    [1, 3, 2, 0],
    [2, 0, 1, 3],
    [2, 0, 3, 1],
    [2, 1, 0, 3],
    [2, 1, 3, 0],
    [2, 3, 0, 1],
    [2, 3, 1, 0],
    [3, 0, 1, 2],
    [3, 0, 2, 1],
    [3, 1, 0, 2],
    [3, 1, 2, 0],
    [3, 2, 0, 1],
    [3, 2, 1, 0],
];

/// Options for joint-outcome all-in evaluation.
#[derive(Debug, Clone, Copy)]
pub struct JointAllInOptions {
    /// Monte Carlo deal count when exact enumeration is not used.
    pub samples: u64,
    /// Deterministic RNG seed for Monte Carlo runs.
    pub seed: u64,
    /// Use exact canonical board-sweep enumeration for 3-way range spots.
    pub exact_three_way: bool,
}

impl Default for JointAllInOptions {
    fn default() -> Self {
        Self {
            samples: 500_000,
            seed: 20261225,
            exact_three_way: true,
        }
    }
}

/// Settled pots and optional uncalled return for one showdown branch.
#[derive(Debug, Clone, PartialEq)]
pub struct SettledShowdown {
    /// Per-seat effective investments (including antes) after any uncalled return.
    pub invested: Vec<f64>,
    /// (amount_bb, eligible_live_mask) main pot first.
    pub pots: Vec<(f64, u32)>,
    /// (seat, amount_bb) returned before pots when one live seat's bet exceeded all others.
    pub refund: Option<(usize, f64)>,
}

/// Paired Call vs Fold joint-outcome result for one hero hand or class.
#[derive(Debug, Clone)]
pub struct JointClosingCall {
    /// Expected total value (ICM + cash bounty + future bounty share) in prize units.
    pub fold_ev: f64,
    pub call_ev: f64,
    pub diff_ev: f64,
    /// Prize-equity deltas relative to pre-hand equity, in bb equivalents.
    pub fold_ev_bb: f64,
    pub call_ev_bb: f64,
    pub diff_ev_bb: f64,
    pub bb_per_prize: f64,
    /// 1.96 * standard error of `diff_ev` in prize units (0.0 when exact).
    pub diff_ci95: f64,
    /// Expected chip difference (Call minus Fold) in bb.
    pub chip_diff_bb: f64,
    /// Hero's expected share of the main pot on Call (ties split).
    pub main_pot_share: f64,
    /// Probability of receiving any immediate cash bounty on Call.
    pub any_bounty_prob: f64,
    /// Probability of receiving an immediate cash bounty while winning 0 of the main pot.
    pub bounty_without_main_prob: f64,
    /// Mean immediate cash bounty received by hero on Call (in prize units).
    pub mean_call_cash_bounty: f64,
    /// Number of evaluated deals (weighted deal count for exact, draws for MC).
    pub samples: u64,
    /// True when computed by exact enumeration (zero sampling error).
    pub exact: bool,
    pub call_pots: Vec<(f64, u32)>,
    pub fold_pots: Vec<(f64, u32)>,
    pub call_refund: Option<(usize, f64)>,
    pub fold_refund: Option<(usize, f64)>,
}

/// Exact outcome for a single closed all-in showdown with known hole cards (2..=8 live seats).
#[derive(Debug, Clone)]
pub struct FixedHandsResult {
    /// Per-seat expected total value (ICM + bounties) in prize units.
    pub seat_ev: Vec<f64>,
    /// Per-seat expected immediate cash bounty in prize units.
    pub seat_cash_bounty: Vec<f64>,
    /// Per-seat expected main-pot share (ties split).
    pub main_pot_share: Vec<f64>,
    /// Per-seat expected final stack in bb.
    pub final_stack: Vec<f64>,
    /// Exact number of enumerated 5-card boards `C(52 - 2k, 5)`.
    pub boards: u64,
    pub pots: Vec<(f64, u32)>,
    pub refund: Option<(usize, f64)>,
}

/// Input description for a standalone closing all-in evaluation (2..=8 live seats).
#[derive(Clone)]
pub struct ClosingCallSpot {
    /// Starting stacks BEFORE hand, INCLUDING each seat's ante (in bb or consistent chip units).
    pub start_stacks: Vec<f64>,
    /// Dead ante paid per seat (already included in `start_stacks` and `invested`).
    pub antes: Vec<f64>,
    /// Per-seat total invested (including `antes`) on Call, BEFORE uncalled return.
    pub call_invested: Vec<f64>,
    /// Bitmask of live seats on Call (`2..=8` bits set, must include `hero`).
    pub call_live: u32,
    /// Per-seat total invested (including `antes`) on Fold, BEFORE uncalled return.
    pub fold_invested: Vec<f64>,
    /// Bitmask of live seats on Fold (`1..=7` bits set, must exclude `hero`).
    pub fold_live: u32,
    /// Hero seat index (`0..n`).
    pub hero: usize,
    /// Tournament payouts, off-table field, and bounties.
    pub icm: IcmConfig,
    /// Non-empty 1326-combo ranges for every live opponent `(seat, Range)`.
    pub opponent_ranges: Vec<(usize, Range)>,
}

/// Settle uncalled return and layered side pots for a closed showdown.
/// `antes[i]` is seat `i`'s dead ante (already included in `invested[i]`);
/// live bet levels are `invested[i] - antes[i]`.
pub fn settle_showdown_pots(
    antes: &[f64],
    invested: &[f64],
    live: u32,
) -> Result<SettledShowdown, String> {
    let n = invested.len();
    if !(2..=9).contains(&n) || antes.len() != n {
        return Err("invalid seat count or mismatched ante vector".into());
    }
    if invested.iter().any(|x| !x.is_finite() || *x < 0.0)
        || antes.iter().any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err("non-finite or negative chip amount".into());
    }
    for i in 0..n {
        if invested[i] + 1e-9 < antes[i] {
            return Err(format!("seat {i} invested is below its ante"));
        }
    }
    let live_count = live.count_ones();
    if live_count == 0 || (live >> n) != 0 {
        return Err("invalid live seat mask".into());
    }
    let bet = |i: usize| (invested[i] - antes[i]).max(0.0);
    if live_count == 1 {
        let w = live.trailing_zeros() as usize;
        let second = (0..n).filter(|&q| q != w).map(bet).fold(0.0f64, f64::max);
        let mut inv = invested.to_vec();
        let excess = (bet(w) - second).max(0.0);
        let refund = if excess > 1e-9 {
            inv[w] = second + antes[w];
            Some((w, excess))
        } else {
            None
        };
        let pot = inv.iter().sum::<f64>();
        return Ok(SettledShowdown {
            invested: inv,
            pots: vec![(pot, live)],
            refund,
        });
    }

    let is_live = |i: usize| live & (1 << i) != 0;
    let top = (0..n)
        .filter(|&i| is_live(i))
        .max_by(|&a, &b| bet(a).partial_cmp(&bet(b)).unwrap())
        .ok_or("no live seat")?;
    let second = (0..n).filter(|&q| q != top).map(bet).fold(0.0f64, f64::max);
    let mut inv = invested.to_vec();
    let excess = (bet(top) - second).max(0.0);
    let refund = if excess > 1e-9 {
        inv[top] = second + antes[top];
        Some((top, excess))
    } else {
        None
    };

    let mut levels: Vec<f64> = (0..n)
        .filter(|&i| is_live(i))
        .map(|i| (inv[i] - antes[i]).max(0.0))
        .collect();
    levels.sort_by(|a, b| a.partial_cmp(b).unwrap());
    levels.dedup_by(|a, b| (*a - *b).abs() < 1e-9);

    let mut pots = Vec::with_capacity(levels.len());
    let mut prev = 0.0;
    let ante_total: f64 = antes.iter().sum();
    for (k, &level) in levels.iter().enumerate() {
        let mut amount: f64 = (0..n)
            .map(|i| ((inv[i] - antes[i]).max(0.0) - prev).clamp(0.0, level - prev))
            .sum();
        if k == 0 {
            amount += ante_total;
        }
        let mask = (0..n)
            .filter(|&i| is_live(i) && (inv[i] - antes[i]).max(0.0) >= level - 1e-9)
            .fold(0u32, |m, i| m | (1 << i));
        pots.push((amount, mask));
        prev = level;
    }

    Ok(SettledShowdown {
        invested: inv,
        pots,
        refund,
    })
}

/// Fixed-size cache key for up to 8 pots' winner bitmasks (zero heap allocation).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct WonKey {
    len: u8,
    masks: [u32; 8],
}

impl WonKey {
    #[inline]
    fn from_ranks(pots: &[(f64, u32)], ranks: &[u32]) -> Self {
        let mut masks = [0u32; 8];
        for (k, &(_, elig)) in pots.iter().enumerate() {
            let mut m = elig;
            let mut best = 0u32;
            let mut winners = 0u32;
            while m != 0 {
                let q = m.trailing_zeros() as usize;
                m &= m - 1;
                let r = ranks[q];
                if r > best {
                    best = r;
                    winners = 1u32 << q;
                } else if r == best {
                    winners |= 1u32 << q;
                }
            }
            masks[k] = winners;
        }
        Self {
            len: pots.len() as u8,
            masks,
        }
    }
}

/// Cached exact ICM + bounty settlement for one branch (Call or Fold).
struct BranchPricer {
    start: Vec<f64>,
    invested: Vec<f64>,
    pots: Vec<(f64, u32)>,
    groups: Vec<Group>,
    payouts: Vec<f64>,
    bounties: Option<Bounties>,
    chips: f64,
    hero: usize,
    /// Per-outcome `(hero_total_prize, hero_cash_bounty, hero_final_stack)`.
    cache: HashMap<WonKey, (f64, f64, f64)>,
}

impl BranchPricer {
    fn new(
        start: &[f64],
        settled: &SettledShowdown,
        icm: &IcmConfig,
        hero: usize,
    ) -> Result<Self, String> {
        if start.len() != settled.invested.len()
            || start.iter().any(|x| !x.is_finite() || *x <= 0.0)
            || start
                .iter()
                .zip(&settled.invested)
                .any(|(&s, &p)| p > s + 1e-9)
        {
            return Err("invalid start stacks or investment exceeding stack".into());
        }
        if settled.pots.len() > 8 {
            return Err("joint_allin supports at most 8 pots".into());
        }
        let groups = icm.groups();
        if icm.payouts.is_empty() || icm.payouts.iter().any(|p| !p.is_finite() || *p < 0.0) {
            return Err("ICM payouts must be non-empty, finite, and non-negative".into());
        }
        if groups
            .iter()
            .any(|g| !g.stack.is_finite() || g.stack <= 0.0)
        {
            return Err("ICM field stacks must be finite and positive".into());
        }
        if crate::icm::state_count(start.len(), &groups, icm.payouts.len()).is_none() {
            return Err("ICM field state space exceeds exact pricing limit".into());
        }
        if let Some(b) = &icm.bounties {
            b.validate(start.len())?;
        }
        let players = icm.players(start.len());
        let prizes: f64 = icm.payouts.iter().take(players).sum();
        let pool = icm.bounties.as_ref().map_or(0.0, Bounties::pool);
        if prizes + pool <= 0.0 {
            return Err("ICM payouts + bounties must be positive".into());
        }
        let chips = start.iter().sum::<f64>()
            + groups.iter().map(|g| g.stack * g.count as f64).sum::<f64>();
        Ok(Self {
            start: start.to_vec(),
            invested: settled.invested.clone(),
            pots: settled.pots.clone(),
            groups,
            payouts: icm.payouts.clone(),
            bounties: icm.bounties.clone(),
            chips,
            hero,
            cache: HashMap::new(),
        })
    }

    fn clone_empty_cache(&self) -> Self {
        Self {
            start: self.start.clone(),
            invested: self.invested.clone(),
            pots: self.pots.clone(),
            groups: self.groups.clone(),
            payouts: self.payouts.clone(),
            bounties: self.bounties.clone(),
            chips: self.chips,
            hero: self.hero,
            cache: HashMap::new(),
        }
    }

    #[inline]
    fn eval_key(&mut self, key: WonKey) -> (f64, f64, f64) {
        if let Some(&v) = self.cache.get(&key) {
            return v;
        }
        let (total, cash, fin) = self.eval_all_seats(key);
        let out = (total[self.hero], cash[self.hero], fin[self.hero]);
        self.cache.insert(key, out);
        out
    }

    #[inline]
    fn eval_ranks(&mut self, ranks: &[u32]) -> (WonKey, (f64, f64, f64)) {
        let key = WonKey::from_ranks(&self.pots, ranks);
        let val = self.eval_key(key);
        (key, val)
    }

    fn eval_all_seats(&self, key: WonKey) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = self.start.len();
        let mut fin: Vec<f64> = self
            .start
            .iter()
            .zip(&self.invested)
            .map(|(s, p)| s - p)
            .collect();
        for (k, &(amount, _)) in self.pots.iter().enumerate() {
            let who = key.masks[k];
            let share = amount / who.count_ones() as f64;
            let mut m = who;
            while m != 0 {
                let q = m.trailing_zeros() as usize;
                m &= m - 1;
                fin[q] += share;
            }
        }
        for x in &mut fin {
            if *x < 1e-9 {
                *x = 0.0;
            }
        }
        let icm_vals = icm_after_hand(&self.start, &fin, &self.groups, &self.payouts).0;
        let takers = |q: usize| -> u32 {
            self.pots
                .iter()
                .rposition(|&(_, mask)| mask & (1 << q) != 0)
                .map_or(0, |k| key.masks[k])
        };
        let mut total = icm_vals;
        let mut cash = vec![0.0; n];
        if let Some(b) = &self.bounties {
            let bv = b.after_hand(&fin, self.chips, takers);
            for i in 0..n {
                total[i] += bv[i];
            }
            for (q, &bq) in b.seats.iter().enumerate() {
                if fin[q] <= 0.0 {
                    let who = takers(q);
                    if who != 0 {
                        let part = b.paid * bq / who.count_ones() as f64;
                        let mut m = who;
                        while m != 0 {
                            let w = m.trailing_zeros() as usize;
                            m &= m - 1;
                            cash[w] += part;
                        }
                    }
                }
            }
        }
        (total, cash, fin)
    }
}

fn icm_scale_and_start_equity(start: &[f64], icm: &IcmConfig) -> (f64, Vec<f64>) {
    let groups = icm.groups();
    let players = icm.players(start.len());
    let prizes: f64 = icm.payouts.iter().take(players).sum();
    let chips =
        start.iter().sum::<f64>() + groups.iter().map(|g| g.stack * g.count as f64).sum::<f64>();
    let pool = icm.bounties.as_ref().map_or(0.0, Bounties::pool);
    let scale = chips / (prizes + pool);
    let (mut eq, _) = malmuth_harville_groups(start, &groups, &icm.payouts);
    if pool > 0.0 {
        for (e, &s) in eq.iter_mut().zip(start) {
            *e += pool * s / chips;
        }
    }
    (scale, eq)
}

/// Convert a 169-class reach vector (`reaches[q]`, already weighted by `class_prob`)
/// into a 1326-combo `Range` with per-combo reaching probability `reach[cls] / class_prob(cls)`.
pub fn range_from_class_reach(reach: &[f32]) -> Range {
    let mut r = Range::default();
    for c1 in 0..52u8 {
        for c2 in (c1 + 1)..52u8 {
            let cls = class_index(c1 / 4, c2 / 4, c1 % 4 == c2 % 4);
            let w = reach[cls] / class_prob(cls);
            if w > 0.0 {
                r.weights[combo_index(c1, c2)] = w;
            }
        }
    }
    r
}

/// Representative concrete combo `(c1, c2)` for canonical class `0..169`.
pub fn canonical_combo(class: usize) -> (Card, Card) {
    let (hi, lo, suited) = class_parts(class);
    if hi == lo {
        (make_card(hi, 3), make_card(lo, 2))
    } else if suited {
        (make_card(hi, 3), make_card(lo, 3))
    } else {
        (make_card(hi, 3), make_card(lo, 2))
    }
}

fn is_suit_symmetric(r: &Range, perm: &[u8; 4]) -> bool {
    for c1 in 0..52u8 {
        for c2 in (c1 + 1)..52u8 {
            let w = r.weights[combo_index(c1, c2)];
            let p1 = (c1 / 4) * 4 + perm[(c1 % 4) as usize];
            let p2 = (c2 / 4) * 4 + perm[(c2 % 4) as usize];
            let wp = r.weights[combo_index(p1, p2)];
            if (w - wp).abs() > 1e-6 * w.abs().max(1.0) {
                return false;
            }
        }
    }
    true
}

fn weighted_combos(r: &Range, excl_mask: u64) -> Vec<(Card, Card, f64)> {
    let mut out = Vec::new();
    for c1 in 0..52u8 {
        for c2 in (c1 + 1)..52u8 {
            if ((1u64 << c1) | (1u64 << c2)) & excl_mask != 0 {
                continue;
            }
            let w = r.weights[combo_index(c1, c2)] as f64;
            if w > 0.0 {
                out.push((c1, c2, w));
            }
        }
    }
    out
}

/// Weighted prefix-CDF sampler over nonzero combos.
struct WeightedSampler {
    cdf: Vec<f64>,
    combos: Vec<(Card, Card)>,
    total: f64,
}

impl WeightedSampler {
    fn from_range(r: &Range, excl_mask: u64) -> Option<Self> {
        let mut cdf = Vec::new();
        let mut combos = Vec::new();
        let mut acc = 0.0;
        for c1 in 0..52u8 {
            for c2 in (c1 + 1)..52u8 {
                if ((1u64 << c1) | (1u64 << c2)) & excl_mask != 0 {
                    continue;
                }
                let w = r.weights[combo_index(c1, c2)] as f64;
                if w > 0.0 {
                    acc += w;
                    cdf.push(acc);
                    combos.push((c1, c2));
                }
            }
        }
        (acc > 0.0).then_some(Self {
            cdf,
            combos,
            total: acc,
        })
    }

    #[inline]
    fn sample(&self, rng: &mut Rng) -> (Card, Card) {
        let x = rng.f64() * self.total;
        let idx = self
            .cdf
            .partition_point(|&c| c <= x)
            .min(self.combos.len() - 1);
        self.combos[idx]
    }
}

/// Exact enumeration over all `C(52 - 2k, 5)` boards for `2..=8` known hole-card hands.
pub fn evaluate_fixed_hands(
    start_stacks: &[f64],
    antes: &[f64],
    invested: &[f64],
    live: u32,
    hands: &[(usize, (Card, Card))],
    icm: &IcmConfig,
) -> Result<FixedHandsResult, String> {
    let n = start_stacks.len();
    let k = live.count_ones() as usize;
    if !(2..=8).contains(&k) {
        return Err(format!("expected 2..=8 live seats, got {k}"));
    }
    if hands.len() != k {
        return Err(format!("expected {k} hole-card hands, got {}", hands.len()));
    }
    let mut used = 0u64;
    let mut seat_hands = [(0u8, 0u8); 9];
    let mut seen_seats = 0u32;
    for &(seat, (c1, c2)) in hands {
        if seat >= n || live & (1 << seat) == 0 || seen_seats & (1 << seat) != 0 {
            return Err(format!("invalid or duplicate live seat {seat}"));
        }
        if c1 >= 52 || c2 >= 52 || c1 == c2 {
            return Err("invalid hole cards".into());
        }
        let m = (1u64 << c1) | (1u64 << c2);
        if used & m != 0 {
            return Err("overlapping hole cards".into());
        }
        used |= m;
        seen_seats |= 1 << seat;
        seat_hands[seat] = (c1, c2);
    }

    let settled = settle_showdown_pots(antes, invested, live)?;
    let pricer = BranchPricer::new(start_stacks, &settled, icm, 0)?;
    let live_seats: Vec<usize> = (0..n).filter(|&i| live & (1 << i) != 0).collect();
    let rem: Vec<u8> = (0..52u8).filter(|&c| used & (1u64 << c) == 0).collect();

    let (counts, boards) = (0..rem.len())
        .into_par_iter()
        .map(|i0| {
            let mut local: HashMap<WonKey, u64> = HashMap::new();
            let mut n_boards = 0u64;
            let mut ranks = [0u32; 9];
            let b0 = rem[i0];
            for i1 in (i0 + 1)..rem.len() {
                let b1 = rem[i1];
                for i2 in (i1 + 1)..rem.len() {
                    let b2 = rem[i2];
                    for i3 in (i2 + 1)..rem.len() {
                        let b3 = rem[i3];
                        for &b4 in &rem[(i3 + 1)..] {
                            for &s in &live_seats {
                                let (c1, c2) = seat_hands[s];
                                ranks[s] = evaluate7(&[b0, b1, b2, b3, b4, c1, c2]);
                            }
                            let key = WonKey::from_ranks(&settled.pots, &ranks);
                            *local.entry(key).or_insert(0) += 1;
                            n_boards += 1;
                        }
                    }
                }
            }
            (local, n_boards)
        })
        .reduce(
            || (HashMap::new(), 0u64),
            |(mut a, na), (b, nb)| {
                for (k, v) in b {
                    *a.entry(k).or_insert(0) += v;
                }
                (a, na + nb)
            },
        );

    let mut seat_ev = vec![0.0; n];
    let mut seat_cash_bounty = vec![0.0; n];
    let mut main_pot_share = vec![0.0; n];
    let mut final_stack = vec![0.0; n];
    let denom = boards as f64;
    for (key, cnt) in counts {
        let p = cnt as f64 / denom;
        let (ev, cash, fin) = pricer.eval_all_seats(key);
        for i in 0..n {
            seat_ev[i] += p * ev[i];
            seat_cash_bounty[i] += p * cash[i];
            final_stack[i] += p * fin[i];
        }
        let main_w = key.masks[0];
        let share = 1.0 / main_w.count_ones() as f64;
        let mut m = main_w;
        while m != 0 {
            let w = m.trailing_zeros() as usize;
            m &= m - 1;
            main_pot_share[w] += p * share;
        }
    }

    Ok(FixedHandsResult {
        seat_ev,
        seat_cash_bounty,
        main_pot_share,
        final_stack,
        boards,
        pots: settled.pots,
        refund: settled.refund,
    })
}

/// Exact 13-weak-order weights for fixed hero `(h1, h2)` against two opponent
/// ranges `A` and `B`, using an `O(|A| + |B|)` sorted-rank inclusion-exclusion
/// sweep over suit-canonical 5-card boards.
///
/// Order indices:
/// 0: A=B=C, 1: A>B=C, 2: A=B>C, 3: A>B>C, 4: B>A=C, 5: B>A>C,
/// 6: A=C>B, 7: A>C>B, 8: B=C>A, 9: B>C>A, 10: C>A=B, 11: C>A>B, 12: C>B>A.
pub fn exact_three_way_orders(h1: Card, h2: Card, range_a: &Range, range_b: &Range) -> [f64; 13] {
    let hero_mask = (1u64 << h1) | (1u64 << h2);
    let ra = weighted_combos(range_a, hero_mask);
    let rb = weighted_combos(range_b, hero_mask);
    if ra.is_empty() || rb.is_empty() {
        return [0.0; 13];
    }
    let s1 = h1 % 4;
    let s2 = h2 % 4;
    let is_pair = h1 / 4 == h2 / 4;
    // Keep only suit permutations fixing hero (as a set) AND leaving both ranges invariant.
    let perms: Vec<[u8; 4]> = ALL_SUIT_PERMS
        .into_iter()
        .filter(|p| {
            let ph1 = (h1 / 4) * 4 + p[s1 as usize];
            let ph2 = (h2 / 4) * 4 + p[s2 as usize];
            let fixes_hero = (ph1 == h1 && ph2 == h2) || (is_pair && ph1 == h2 && ph2 == h1);
            fixes_hero && is_suit_symmetric(range_a, p) && is_suit_symmetric(range_b, p)
        })
        .collect();
    let rem: Vec<u8> = (0..52u8)
        .filter(|&c| (1u64 << c) & hero_mask == 0)
        .collect();

    let mut a_weight = [0.0f64; NUM_COMBOS];
    for &(c1, c2, w) in &ra {
        a_weight[combo_index(c1, c2)] = w;
    }

    (0..rem.len())
        .into_par_iter()
        .map(|i0| {
            let mut acc = [0.0f64; 13];
            let mut a_eval: Vec<(u32, u8, u8, f64)> = Vec::with_capacity(ra.len());
            let mut b_eval: Vec<(u32, u8, u8, f64)> = Vec::with_capacity(rb.len());
            let c0 = rem[i0];
            for i1 in (i0 + 1)..rem.len() {
                let c1 = rem[i1];
                for i2 in (i1 + 1)..rem.len() {
                    let c2 = rem[i2];
                    for i3 in (i2 + 1)..rem.len() {
                        let c3 = rem[i3];
                        for &c4 in &rem[(i3 + 1)..] {
                            let b = [c0, c1, c2, c3, c4];
                            let mult = if perms.len() == 1 {
                                1u32
                            } else {
                                let mut is_min = true;
                                let mut stab = 0u32;
                                for p in &perms {
                                    let mut pb = [
                                        (c0 / 4) * 4 + p[(c0 % 4) as usize],
                                        (c1 / 4) * 4 + p[(c1 % 4) as usize],
                                        (c2 / 4) * 4 + p[(c2 % 4) as usize],
                                        (c3 / 4) * 4 + p[(c3 % 4) as usize],
                                        (c4 / 4) * 4 + p[(c4 % 4) as usize],
                                    ];
                                    pb.sort_unstable();
                                    if pb < b {
                                        is_min = false;
                                        break;
                                    }
                                    if pb == b {
                                        stab += 1;
                                    }
                                }
                                if !is_min {
                                    continue;
                                }
                                perms.len() as u32 / stab
                            };

                            let bmask = (1u64 << c0)
                                | (1u64 << c1)
                                | (1u64 << c2)
                                | (1u64 << c3)
                                | (1u64 << c4);
                            let rc = evaluate7(&[c0, c1, c2, c3, c4, h1, h2]);

                            a_eval.clear();
                            for &(a1, a2, w) in &ra {
                                if ((1u64 << a1) | (1u64 << a2)) & bmask == 0 {
                                    let r = evaluate7(&[c0, c1, c2, c3, c4, a1, a2]);
                                    a_eval.push((r, a1, a2, w));
                                }
                            }
                            b_eval.clear();
                            for &(b1, b2, w) in &rb {
                                if ((1u64 << b1) | (1u64 << b2)) & bmask == 0 {
                                    let r = evaluate7(&[c0, c1, c2, c3, c4, b1, b2]);
                                    b_eval.push((r, b1, b2, w));
                                }
                            }
                            if a_eval.is_empty() || b_eval.is_empty() {
                                continue;
                            }
                            a_eval.sort_unstable_by_key(|x| x.0);
                            b_eval.sort_unstable_by_key(|x| x.0);

                            let mut tot_a = [0.0f64; 3];
                            let mut card_a = [[0.0f64; 52]; 3];
                            for &(r, a1, a2, w) in &a_eval {
                                let k = if r < rc {
                                    0
                                } else if r == rc {
                                    1
                                } else {
                                    2
                                };
                                tot_a[k] += w;
                                card_a[k][a1 as usize] += w;
                                card_a[k][a2 as usize] += w;
                            }

                            let mut less_tot = [0.0f64; 3];
                            let mut less_card = [[0.0f64; 52]; 3];
                            let mut ai = 0usize;
                            let mut bi = 0usize;
                            let mut local = [0.0f64; 13];

                            while bi < b_eval.len() {
                                let rb_val = b_eval[bi].0;
                                while ai < a_eval.len() && a_eval[ai].0 < rb_val {
                                    let (r, a1, a2, w) = a_eval[ai];
                                    let k = if r < rc {
                                        0
                                    } else if r == rc {
                                        1
                                    } else {
                                        2
                                    };
                                    less_tot[k] += w;
                                    less_card[k][a1 as usize] += w;
                                    less_card[k][a2 as usize] += w;
                                    ai += 1;
                                }
                                let mut eq_tot = 0.0f64;
                                let mut eq_card = [0.0f64; 52];
                                let a_eq_start = ai;
                                while ai < a_eval.len() && a_eval[ai].0 == rb_val {
                                    let (_, a1, a2, w) = a_eval[ai];
                                    eq_tot += w;
                                    eq_card[a1 as usize] += w;
                                    eq_card[a2 as usize] += w;
                                    ai += 1;
                                }
                                let a_eq_end = ai;

                                let bk = if rb_val < rc {
                                    0
                                } else if rb_val == rc {
                                    1
                                } else {
                                    2
                                };
                                while bi < b_eval.len() && b_eval[bi].0 == rb_val {
                                    let (_, bc1, bc2, wb) = b_eval[bi];
                                    let (u, v) = (bc1 as usize, bc2 as usize);
                                    let a_self = if a_eq_start < a_eq_end {
                                        a_weight[combo_index(bc1, bc2)]
                                    } else {
                                        0.0
                                    };
                                    let w_eq = (eq_tot - eq_card[u] - eq_card[v] + a_self).max(0.0);
                                    if bk == 0 {
                                        local[12] += wb
                                            * (less_tot[0] - less_card[0][u] - less_card[0][v])
                                                .max(0.0);
                                        local[10] += wb * w_eq;
                                        local[11] += wb
                                            * ((tot_a[0] - less_tot[0] - eq_tot)
                                                - (card_a[0][u] - less_card[0][u] - eq_card[u])
                                                - (card_a[0][v] - less_card[0][v] - eq_card[v]))
                                                .max(0.0);
                                        local[6] +=
                                            wb * (tot_a[1] - card_a[1][u] - card_a[1][v]).max(0.0);
                                        local[7] +=
                                            wb * (tot_a[2] - card_a[2][u] - card_a[2][v]).max(0.0);
                                    } else if bk == 1 {
                                        local[8] +=
                                            wb * (tot_a[0] - card_a[0][u] - card_a[0][v]).max(0.0);
                                        local[0] += wb * w_eq;
                                        local[1] +=
                                            wb * (tot_a[2] - card_a[2][u] - card_a[2][v]).max(0.0);
                                    } else {
                                        local[9] +=
                                            wb * (tot_a[0] - card_a[0][u] - card_a[0][v]).max(0.0);
                                        local[4] +=
                                            wb * (tot_a[1] - card_a[1][u] - card_a[1][v]).max(0.0);
                                        local[5] += wb
                                            * (less_tot[2] - less_card[2][u] - less_card[2][v])
                                                .max(0.0);
                                        local[2] += wb * w_eq;
                                        local[3] += wb
                                            * ((tot_a[2] - less_tot[2] - eq_tot)
                                                - (card_a[2][u] - less_card[2][u] - eq_card[u])
                                                - (card_a[2][v] - less_card[2][v] - eq_card[v]))
                                                .max(0.0);
                                    }
                                    bi += 1;
                                }
                                for &(r, a1, a2, w) in &a_eval[a_eq_start..a_eq_end] {
                                    let k = if r < rc {
                                        0
                                    } else if r == rc {
                                        1
                                    } else {
                                        2
                                    };
                                    less_tot[k] += w;
                                    less_card[k][a1 as usize] += w;
                                    less_card[k][a2 as usize] += w;
                                }
                            }
                            let m = mult as f64;
                            for i in 0..13 {
                                acc[i] += local[i] * m;
                            }
                        }
                    }
                }
            }
            acc
        })
        .reduce(
            || [0.0; 13],
            |mut a, b| {
                for i in 0..13 {
                    a[i] += b[i];
                }
                a
            },
        )
}

/// Evaluate a closing all-in Call vs Fold for 2..=8 live seats on identical deals.
pub fn evaluate_closing_call(
    spot: &ClosingCallSpot,
    hero_cards: (Card, Card),
    eq_table: Option<&EquityTable>,
    opts: JointAllInOptions,
) -> Result<JointClosingCall, String> {
    let n = spot.start_stacks.len();
    let k = spot.call_live.count_ones() as usize;
    if !(2..=8).contains(&k) {
        return Err(format!("closing all-in requires 2..=8 live seats, got {k}"));
    }
    if spot.hero >= n || spot.call_live & (1 << spot.hero) == 0 {
        return Err("hero must be in call_live".into());
    }
    if spot.fold_live & (1 << spot.hero) != 0
        || spot.fold_live != (spot.call_live & !(1 << spot.hero))
    {
        return Err("fold_live must equal call_live without hero".into());
    }
    let (h1, h2) = hero_cards;
    if h1 >= 52 || h2 >= 52 || h1 == h2 {
        return Err("invalid hero cards".into());
    }
    let opp_mask = spot.call_live & !(1 << spot.hero);
    if spot.opponent_ranges.len() != k - 1 {
        return Err(format!(
            "expected {} opponent ranges, got {}",
            k - 1,
            spot.opponent_ranges.len()
        ));
    }
    let mut seen = 0u32;
    for &(seat, _) in &spot.opponent_ranges {
        if seat >= n || opp_mask & (1 << seat) == 0 || seen & (1 << seat) != 0 {
            return Err(format!("invalid or duplicate opponent seat {seat}"));
        }
        seen |= 1 << seat;
    }

    let settled_call = settle_showdown_pots(&spot.antes, &spot.call_invested, spot.call_live)?;
    let settled_fold = settle_showdown_pots(&spot.antes, &spot.fold_invested, spot.fold_live)?;
    let mut pricer_call =
        BranchPricer::new(&spot.start_stacks, &settled_call, &spot.icm, spot.hero)?;
    let mut pricer_fold =
        BranchPricer::new(&spot.start_stacks, &settled_fold, &spot.icm, spot.hero)?;
    let (scale, start_eq) = icm_scale_and_start_equity(&spot.start_stacks, &spot.icm);
    let hero_start = start_eq[spot.hero];
    let hero_mask = (1u64 << h1) | (1u64 << h2);

    // 2-way exact path
    if k == 2 {
        let (opp_seat, opp_range) = &spot.opponent_ranges[0];
        let opp_combos = weighted_combos(opp_range, hero_mask);
        if opp_combos.is_empty() {
            return Err("no card-compatible opponent hand exists".into());
        }
        // Fold is deterministic (1 live seat wins the fold pot).
        let dummy_ranks = [1u32; 9];
        let (_, (vf, _, fin_f)) = pricer_fold.eval_ranks(&dummy_ranks);

        let mut r_win = [0u32; 9];
        r_win[spot.hero] = 2;
        r_win[*opp_seat] = 1;
        let mut r_lose = [0u32; 9];
        r_lose[spot.hero] = 1;
        r_lose[*opp_seat] = 2;
        let mut r_tie = [0u32; 9];
        r_tie[spot.hero] = 1;
        r_tie[*opp_seat] = 1;

        let (_, (v_win, cash_win, fin_win)) = pricer_call.eval_ranks(&r_win);
        let (_, (v_lose, cash_lose, fin_lose)) = pricer_call.eval_ranks(&r_lose);
        let (_, (v_tie, cash_tie, fin_tie)) = pricer_call.eval_ranks(&r_tie);

        let all_sym = ALL_SUIT_PERMS
            .iter()
            .all(|p| is_suit_symmetric(opp_range, p));
        let (p_win, p_tie, p_lose, n_deals) =
            if all_sym && eq_table.is_some_and(|t| t.samples == EXACT) {
                let eq = eq_table.unwrap();
                let ties = &TieTable::standard().t;
                let hc = class_index(h1 / 4, h2 / 4, h1 % 4 == h2 % 4);
                let (mut w_tot, mut s_win, mut s_tie) = (0.0, 0.0, 0.0);
                for &(o1, o2, w) in &opp_combos {
                    let oc = class_index(o1 / 4, o2 / 4, o1 % 4 == o2 % 4);
                    let t = ties[hc * NUM_CLASSES + oc] as f64;
                    let e = eq.eq(hc, oc) as f64;
                    s_win += w * (e - 0.5 * t).max(0.0);
                    s_tie += w * t;
                    w_tot += w;
                }
                let pw = s_win / w_tot;
                let pt = s_tie / w_tot;
                (
                    pw,
                    pt,
                    (1.0 - pw - pt).max(0.0),
                    opp_combos.len() as u64 * 1_712_304,
                )
            } else {
                // Exact board enumeration over all C(48, 5) boards for arbitrary combo ranges.
                let (sw, st, sl, tot_w) = opp_combos
                    .par_iter()
                    .map(|&(o1, o2, w)| {
                        let used = hero_mask | (1u64 << o1) | (1u64 << o2);
                        let rem: Vec<u8> = (0..52u8).filter(|&c| used & (1u64 << c) == 0).collect();
                        let (mut cw, mut ct, mut cl) = (0u64, 0u64, 0u64);
                        for i0 in 0..rem.len() {
                            let b0 = rem[i0];
                            for i1 in (i0 + 1)..rem.len() {
                                let b1 = rem[i1];
                                for i2 in (i1 + 1)..rem.len() {
                                    let b2 = rem[i2];
                                    for i3 in (i2 + 1)..rem.len() {
                                        let b3 = rem[i3];
                                        for &b4 in &rem[(i3 + 1)..] {
                                            let rh = evaluate7(&[b0, b1, b2, b3, b4, h1, h2]);
                                            let ro = evaluate7(&[b0, b1, b2, b3, b4, o1, o2]);
                                            if rh > ro {
                                                cw += 1;
                                            } else if rh == ro {
                                                ct += 1;
                                            } else {
                                                cl += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        (
                            cw as f64 * w,
                            ct as f64 * w,
                            cl as f64 * w,
                            (cw + ct + cl) as f64 * w,
                        )
                    })
                    .reduce(
                        || (0.0, 0.0, 0.0, 0.0),
                        |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
                    );
                (
                    sw / tot_w,
                    st / tot_w,
                    sl / tot_w,
                    opp_combos.len() as u64 * 1_712_304,
                )
            };

        let call_ev = p_win * v_win + p_tie * v_tie + p_lose * v_lose;
        let fin_c = p_win * fin_win + p_tie * fin_tie + p_lose * fin_lose;
        let mean_cash = p_win * cash_win + p_tie * cash_tie + p_lose * cash_lose;
        let any_bounty = (if cash_win > 0.0 { p_win } else { 0.0 })
            + (if cash_tie > 0.0 { p_tie } else { 0.0 })
            + (if cash_lose > 0.0 { p_lose } else { 0.0 });
        let main_share = p_win + 0.5 * p_tie;
        let diff_ev = call_ev - vf;
        return Ok(JointClosingCall {
            fold_ev: vf,
            call_ev,
            diff_ev,
            fold_ev_bb: (vf - hero_start) * scale,
            call_ev_bb: (call_ev - hero_start) * scale,
            diff_ev_bb: diff_ev * scale,
            bb_per_prize: scale,
            diff_ci95: 0.0,
            chip_diff_bb: fin_c - fin_f,
            main_pot_share: main_share,
            any_bounty_prob: any_bounty,
            bounty_without_main_prob: 0.0,
            mean_call_cash_bounty: mean_cash,
            samples: n_deals,
            exact: true,
            call_pots: settled_call.pots,
            fold_pots: settled_fold.pots,
            call_refund: settled_call.refund,
            fold_refund: settled_fold.refund,
        });
    }

    // 3-way exact path via O(|A| + |B|) canonical board sweep
    if k == 3 && opts.exact_three_way {
        let (seat_a, range_a) = &spot.opponent_ranges[0];
        let (seat_b, range_b) = &spot.opponent_ranges[1];
        let orders = exact_three_way_orders(h1, h2, range_a, range_b);
        let total_w: f64 = orders.iter().sum();
        if total_w <= 0.0 {
            return Err("no card-compatible opponent deal exists".into());
        }
        // Representative (rank_a, rank_b, rank_c) for each of the 13 weak orders
        const ORDER_RANKS: [(u32, u32, u32); 13] = [
            (2, 2, 2), // 0: A=B=C
            (3, 2, 2), // 1: A>B=C
            (3, 3, 2), // 2: A=B>C
            (3, 2, 1), // 3: A>B>C
            (2, 3, 2), // 4: B>A=C
            (2, 3, 1), // 5: B>A>C
            (3, 2, 3), // 6: A=C>B
            (3, 1, 2), // 7: A>C>B
            (2, 3, 3), // 8: B=C>A
            (1, 3, 2), // 9: B>C>A
            (2, 2, 3), // 10: C>A=B
            (2, 1, 3), // 11: C>A>B
            (1, 2, 3), // 12: C>B>A
        ];
        let (mut call_ev, mut fold_ev, mut chip_diff) = (0.0, 0.0, 0.0);
        let (mut main_share, mut any_b, mut nomain_b, mut mean_cash) = (0.0, 0.0, 0.0, 0.0);
        for (idx, &(ra, rb, rc)) in ORDER_RANKS.iter().enumerate() {
            let p = orders[idx] / total_w;
            if p == 0.0 {
                continue;
            }
            let mut ranks = [0u32; 9];
            ranks[*seat_a] = ra;
            ranks[*seat_b] = rb;
            ranks[spot.hero] = rc;
            let (kc, (vc, cash_c, fin_c)) = pricer_call.eval_ranks(&ranks);
            let (_, (vf, _, fin_f)) = pricer_fold.eval_ranks(&ranks);
            call_ev += p * vc;
            fold_ev += p * vf;
            chip_diff += p * (fin_c - fin_f);
            let ms = if kc.masks[0] & (1 << spot.hero) != 0 {
                1.0 / kc.masks[0].count_ones() as f64
            } else {
                0.0
            };
            main_share += p * ms;
            mean_cash += p * cash_c;
            if cash_c > 0.0 {
                any_b += p;
                if ms == 0.0 {
                    nomain_b += p;
                }
            }
        }
        let diff_ev = call_ev - fold_ev;
        return Ok(JointClosingCall {
            fold_ev,
            call_ev,
            diff_ev,
            fold_ev_bb: (fold_ev - hero_start) * scale,
            call_ev_bb: (call_ev - hero_start) * scale,
            diff_ev_bb: diff_ev * scale,
            bb_per_prize: scale,
            diff_ci95: 0.0,
            chip_diff_bb: chip_diff,
            main_pot_share: main_share,
            any_bounty_prob: any_b,
            bounty_without_main_prob: nomain_b,
            mean_call_cash_bounty: mean_cash,
            samples: total_w.round() as u64,
            exact: true,
            call_pots: settled_call.pots,
            fold_pots: settled_fold.pots,
            call_refund: settled_call.refund,
            fold_refund: settled_fold.refund,
        });
    }

    // Paired joint real-deck Monte Carlo for 3..=8 live seats
    if opts.samples == 0 {
        return Err("samples must be > 0".into());
    }
    let mut opp_seats = Vec::with_capacity(k - 1);
    let mut samplers = Vec::with_capacity(k - 1);
    for &(seat, ref range) in &spot.opponent_ranges {
        let s = WeightedSampler::from_range(range, hero_mask)
            .ok_or_else(|| format!("opponent seat {seat} has no compatible combos"))?;
        opp_seats.push(seat);
        samplers.push(s);
    }

    let chunks = 8usize.min(opts.samples as usize).max(1);
    let base_per = opts.samples / chunks as u64;
    let extra = opts.samples % chunks as u64;

    let partials: Result<Vec<_>, String> = (0..chunks)
        .into_par_iter()
        .map(|cid| {
            let count = base_per + u64::from((cid as u64) < extra);
            let chunk_seed =
                Rng::new(opts.seed ^ (cid as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)).next_u64();
            let mut rng = Rng::new(chunk_seed);
            let mut pc = pricer_call.clone_empty_cache();
            let mut pf = pricer_fold.clone_empty_cache();
            let mut opp_hands = [(0u8, 0u8); 7];
            let mut deck = [0u8; 52];
            let mut ranks = [0u32; 9];
            let (mut s_call, mut s_fold, mut s_d2, mut s_chip) = (0.0, 0.0, 0.0, 0.0);
            let (mut s_main, mut s_b_any, mut s_b_nomain, mut s_cash) = (0.0, 0.0, 0.0, 0.0);
            let max_tries = 10_000usize;

            for _ in 0..count {
                let mut tries = 0usize;
                let used = loop {
                    let mut u = hero_mask;
                    let mut ok = true;
                    for i in 0..samplers.len() {
                        let (c1, c2) = samplers[i].sample(&mut rng);
                        let m = (1u64 << c1) | (1u64 << c2);
                        if u & m != 0 {
                            ok = false;
                            break;
                        }
                        u |= m;
                        opp_hands[i] = (c1, c2);
                    }
                    if ok {
                        break u;
                    }
                    tries += 1;
                    if tries >= max_tries {
                        return Err("no card-compatible opponent deal found".into());
                    }
                };
                let mut m = 0usize;
                for c in 0..52u8 {
                    if used & (1u64 << c) == 0 {
                        deck[m] = c;
                        m += 1;
                    }
                }
                for i in 0..5 {
                    let r = i + rng.below((m - i) as u64) as usize;
                    deck.swap(i, r);
                }
                let b = [deck[0], deck[1], deck[2], deck[3], deck[4]];
                ranks[spot.hero] = evaluate7(&[b[0], b[1], b[2], b[3], b[4], h1, h2]);
                for i in 0..opp_seats.len() {
                    let (c1, c2) = opp_hands[i];
                    ranks[opp_seats[i]] = evaluate7(&[b[0], b[1], b[2], b[3], b[4], c1, c2]);
                }
                let (kc, (vc, cash_c, fin_c)) = pc.eval_ranks(&ranks);
                let (_, (vf, _, fin_f)) = pf.eval_ranks(&ranks);
                let d = vc - vf;
                s_call += vc;
                s_fold += vf;
                s_d2 += d * d;
                s_chip += fin_c - fin_f;
                let ms = if kc.masks[0] & (1 << spot.hero) != 0 {
                    1.0 / kc.masks[0].count_ones() as f64
                } else {
                    0.0
                };
                s_main += ms;
                s_cash += cash_c;
                if cash_c > 0.0 {
                    s_b_any += 1.0;
                    if ms == 0.0 {
                        s_b_nomain += 1.0;
                    }
                }
            }
            Ok((
                s_call, s_fold, s_d2, s_chip, s_main, s_b_any, s_b_nomain, s_cash,
            ))
        })
        .collect();

    let partials = partials?;
    let nf = opts.samples as f64;
    let call_ev = partials.iter().map(|x| x.0).sum::<f64>() / nf;
    let fold_ev = partials.iter().map(|x| x.1).sum::<f64>() / nf;
    let diff_ev = call_ev - fold_ev;
    let mean_d2 = partials.iter().map(|x| x.2).sum::<f64>() / nf;
    let var = (mean_d2 - diff_ev * diff_ev).max(0.0);
    let diff_ci95 = 1.96 * (var / nf).sqrt();

    Ok(JointClosingCall {
        fold_ev,
        call_ev,
        diff_ev,
        fold_ev_bb: (fold_ev - hero_start) * scale,
        call_ev_bb: (call_ev - hero_start) * scale,
        diff_ev_bb: diff_ev * scale,
        bb_per_prize: scale,
        diff_ci95,
        chip_diff_bb: partials.iter().map(|x| x.3).sum::<f64>() / nf,
        main_pot_share: partials.iter().map(|x| x.4).sum::<f64>() / nf,
        any_bounty_prob: partials.iter().map(|x| x.5).sum::<f64>() / nf,
        bounty_without_main_prob: partials.iter().map(|x| x.6).sum::<f64>() / nf,
        mean_call_cash_bounty: partials.iter().map(|x| x.7).sum::<f64>() / nf,
        samples: opts.samples,
        exact: false,
        call_pots: settled_call.pots,
        fold_pots: settled_fold.pots,
        call_refund: settled_call.refund,
        fold_refund: settled_fold.refund,
    })
}

/// Check whether a terminal node is closed all-in (at most 1 live seat has chips behind).
fn is_closed_allin_terminal(cfg: &PreflopConfig, nd: &super::PNode) -> bool {
    if nd.kind == KIND_FOLD_WIN {
        return true;
    }
    if nd.kind != KIND_POT_SHARE {
        return false;
    }
    let mut behind: Vec<f64> = (0..cfg.positions.len())
        .filter(|&q| nd.live & (1 << q) != 0)
        .map(|q| cfg.left(q, nd.invested[q]).max(0.0))
        .collect();
    behind.sort_by(|a, b| b.partial_cmp(a).unwrap());
    behind.get(1).copied().unwrap_or(0.0) <= 1e-9
}

struct ClosingInfo {
    actor: usize,
    fold_idx: usize,
    call_idx: usize,
    fold_node: usize,
    call_node: usize,
}

fn inspect_closing_allin(s: &PreflopSolver, node: usize) -> Option<ClosingInfo> {
    let nd = &s.nodes[node];
    if nd.kind != KIND_ACTION || nd.actions.len() != 2 {
        return None;
    }
    let fold_idx = nd.actions.iter().position(|a| a.kind == "fold")?;
    let call_idx = nd.actions.iter().position(|a| a.kind == "call")?;
    let fold_node = s.child(node, fold_idx);
    let call_node = s.child(node, call_idx);
    let fnd = &s.nodes[fold_node];
    let cnd = &s.nodes[call_node];
    if !is_closed_allin_terminal(&s.cfg, fnd) || !is_closed_allin_terminal(&s.cfg, cnd) {
        return None;
    }
    let actor = nd.actor as usize;
    if cnd.live & (1 << actor) == 0 || fnd.live & (1 << actor) != 0 {
        return None;
    }
    let live_call = cnd.live.count_ones();
    if !(2..=8).contains(&live_call) {
        return None;
    }
    Some(ClosingInfo {
        actor,
        fold_idx,
        call_idx,
        fold_node,
        call_node,
    })
}

fn build_spot_from_solver(
    s: &PreflopSolver,
    node: usize,
    info: &ClosingInfo,
    reaches: &[Vec<f32>],
) -> Result<ClosingCallSpot, String> {
    if s.cfg.rake_pct > 0.0 || s.cfg.splash > 0.0 {
        return Err("joint_closing_call does not support rake or splash pots".into());
    }
    let icm = s
        .cfg
        .icm
        .clone()
        .ok_or("joint_closing_call requires an ICM/PKO PreflopConfig")?;
    let nd = &s.nodes[node];
    let fnd = &s.nodes[info.fold_node];
    let cnd = &s.nodes[info.call_node];
    let n = s.n;
    let start_stacks: Vec<f64> = (0..n)
        .map(|i| s.cfg.stack_of(i) + s.cfg.ante_of(i))
        .collect();
    let antes: Vec<f64> = (0..n).map(|i| s.cfg.ante_of(i)).collect();
    let mut call_invested = nd.invested.clone();
    call_invested[info.actor] = nd.actions[info.call_idx].to + s.cfg.ante_of(info.actor);
    let fold_invested = nd.invested.clone();
    let mut opponent_ranges = Vec::new();
    for (q, reach) in reaches.iter().enumerate().take(n) {
        if q != info.actor && cnd.live & (1 << q) != 0 {
            let r = range_from_class_reach(reach);
            if r.is_empty() {
                return Err(format!("live opponent seat {q} has empty reach"));
            }
            opponent_ranges.push((q, r));
        }
    }
    Ok(ClosingCallSpot {
        start_stacks,
        antes,
        call_invested,
        call_live: cnd.live,
        fold_invested,
        fold_live: fnd.live,
        hero: info.actor,
        icm,
        opponent_ranges,
    })
}

/// Evaluate all 169 hero classes for a 3..=8 player non-linear ICM closing all-in
/// inside `PreflopSolver::action_values(&path)`:
/// 1) Unbiased paired joint real-deck Monte Carlo over all 169 classes simultaneously.
/// 2) For 3-way spots, exact `O(|A| + |B|)` board-sweep refinement on boundary classes
///    whose cluster-corrected MC CI95 is near zero (`|diff| < 1.5 * ci95`, up to 6 classes).
pub(super) fn action_values_for_closing_allin(
    s: &PreflopSolver,
    node: usize,
    reaches: &[Vec<f32>],
) -> Option<Vec<Option<f32>>> {
    if s.cfg.rake_pct > 0.0 || s.cfg.splash > 0.0 {
        return None;
    }
    let icm = s.cfg.icm.as_ref()?;
    let is_nonlinear = icm.bounties.is_some() || icm.payouts.iter().skip(1).any(|&p| p > 0.0);
    if !is_nonlinear {
        return None;
    }
    let info = inspect_closing_allin(s, node)?;
    let cnd = &s.nodes[info.call_node];
    let k = cnd.live.count_ones() as usize;
    if !(3..=8).contains(&k) {
        return None;
    }
    // Any zero-mass non-actor seat makes the line unreachable -> keep standard path.
    for (q, r) in reaches.iter().enumerate() {
        if q != info.actor && r.iter().sum::<f32>() <= 0.0 {
            return None;
        }
    }

    let spot = build_spot_from_solver(s, node, &info, reaches).ok()?;
    let settled_call =
        settle_showdown_pots(&spot.antes, &spot.call_invested, spot.call_live).ok()?;
    let settled_fold =
        settle_showdown_pots(&spot.antes, &spot.fold_invested, spot.fold_live).ok()?;
    let pricer_call =
        BranchPricer::new(&spot.start_stacks, &settled_call, &spot.icm, spot.hero).ok()?;
    let pricer_fold =
        BranchPricer::new(&spot.start_stacks, &settled_fold, &spot.icm, spot.hero).ok()?;
    let (scale, start_eq) = icm_scale_and_start_equity(&spot.start_stacks, &spot.icm);
    let hero_start = start_eq[spot.hero];

    let mut opp_seats = Vec::with_capacity(k - 1);
    let mut samplers = Vec::with_capacity(k - 1);
    for &(seat, ref range) in &spot.opponent_ranges {
        let sm = WeightedSampler::from_range(range, 0)?;
        opp_seats.push(seat);
        samplers.push(sm);
    }

    // Step 1: 40,000 paired (opponents, board) draws with cluster-corrected ratio SE.
    const DRAWS: u64 = 40_000;
    const CHUNKS: usize = 8;
    let base_per = DRAWS / CHUNKS as u64;
    let seed_base = 0x7a11_1a01_u64 ^ ((spot.call_live as u64) << 32) ^ (spot.hero as u64);

    struct ChunkStats {
        s_call: [f64; NUM_CLASSES],
        s_fold: [f64; NUM_CLASSES],
        s_y2: [f64; NUM_CLASSES],
        s_yn: [f64; NUM_CLASSES],
        s_n2: [f64; NUM_CLASSES],
        cnt: [f64; NUM_CLASSES],
    }

    let chunk_res: Vec<ChunkStats> = (0..CHUNKS)
        .into_par_iter()
        .map(|cid| {
            let chunk_seed =
                Rng::new(seed_base ^ (cid as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)).next_u64();
            let mut rng = Rng::new(chunk_seed);
            let mut pc = pricer_call.clone_empty_cache();
            let mut pf = pricer_fold.clone_empty_cache();
            let mut st = ChunkStats {
                s_call: [0.0; NUM_CLASSES],
                s_fold: [0.0; NUM_CLASSES],
                s_y2: [0.0; NUM_CLASSES],
                s_yn: [0.0; NUM_CLASSES],
                s_n2: [0.0; NUM_CLASSES],
                cnt: [0.0; NUM_CLASSES],
            };
            let mut opp_hands = [(0u8, 0u8); 7];
            let mut deck = [0u8; 52];
            let mut ranks = [0u32; 9];
            let mut unique_r = [0u32; 7];
            let mut pay_interval = [0.0f64; 15];

            for _ in 0..base_per {
                let mut tries = 0usize;
                let used = loop {
                    let mut u = 0u64;
                    let mut ok = true;
                    for i in 0..samplers.len() {
                        let (c1, c2) = samplers[i].sample(&mut rng);
                        let m = (1u64 << c1) | (1u64 << c2);
                        if u & m != 0 {
                            ok = false;
                            break;
                        }
                        u |= m;
                        opp_hands[i] = (c1, c2);
                    }
                    if ok {
                        break u;
                    }
                    tries += 1;
                    if tries >= 10_000 {
                        return st;
                    }
                };
                let mut m = 0usize;
                for c in 0..52u8 {
                    if used & (1u64 << c) == 0 {
                        deck[m] = c;
                        m += 1;
                    }
                }
                for i in 0..5 {
                    let r = i + rng.below((m - i) as u64) as usize;
                    deck.swap(i, r);
                }
                let b = [deck[0], deck[1], deck[2], deck[3], deck[4]];
                let rem = &deck[5..m];
                for i in 0..opp_seats.len() {
                    let (c1, c2) = opp_hands[i];
                    ranks[opp_seats[i]] = evaluate7(&[b[0], b[1], b[2], b[3], b[4], c1, c2]);
                }
                let (_, (vf, _, _)) = pf.eval_ranks(&ranks);

                // Partition hero rank axis by sorted unique opponent ranks (<= 7 ranks -> <= 15 intervals).
                let mut ur_len = opp_seats.len();
                for i in 0..ur_len {
                    unique_r[i] = ranks[opp_seats[i]];
                }
                unique_r[..ur_len].sort_unstable();
                let mut w = 0usize;
                for i in 0..ur_len {
                    if w == 0 || unique_r[i] != unique_r[w - 1] {
                        unique_r[w] = unique_r[i];
                        w += 1;
                    }
                }
                ur_len = w;
                let mut dense_ranks = [0u32; 9];
                for &s_opp in &opp_seats {
                    let pos = unique_r[..ur_len]
                        .iter()
                        .position(|&x| x == ranks[s_opp])
                        .unwrap();
                    dense_ranks[s_opp] = (2 * pos + 2) as u32;
                }
                for (slot, pay_slot) in pay_interval.iter_mut().enumerate().take(2 * ur_len + 1) {
                    dense_ranks[spot.hero] = (slot + 1) as u32;
                    *pay_slot = pc.eval_ranks(&dense_ranks).1 .0;
                }

                // Sweep all compatible hero combos from `rem` and track per-draw cluster totals.
                let mut draw_y = [0.0f64; NUM_CLASSES];
                let mut draw_n = [0u8; NUM_CLASSES];
                for i in 0..rem.len() {
                    let c1 = rem[i];
                    let r1 = c1 / 4;
                    let s1 = c1 % 4;
                    for &c2 in &rem[(i + 1)..] {
                        let rh = evaluate7(&[b[0], b[1], b[2], b[3], b[4], c1, c2]);
                        let mut slot = 0usize;
                        while slot < ur_len && rh > unique_r[slot] {
                            slot += 1;
                        }
                        let idx = if slot < ur_len && rh == unique_r[slot] {
                            2 * slot + 1
                        } else {
                            2 * slot
                        };
                        let vc = pay_interval[idx];
                        let cls = class_index(r1, c2 / 4, s1 == c2 % 4);
                        st.s_call[cls] += vc;
                        st.s_fold[cls] += vf;
                        draw_y[cls] += vc - vf;
                        draw_n[cls] += 1;
                    }
                }
                for h in 0..NUM_CLASSES {
                    let n_t = draw_n[h] as f64;
                    if n_t > 0.0 {
                        let y_t = draw_y[h];
                        st.cnt[h] += n_t;
                        st.s_y2[h] += y_t * y_t;
                        st.s_yn[h] += y_t * n_t;
                        st.s_n2[h] += n_t * n_t;
                    }
                }
            }
            st
        })
        .collect();

    let mut fold_prize = [None; NUM_CLASSES];
    let mut call_prize = [None; NUM_CLASSES];
    let mut boundary: Vec<(f64, usize)> = Vec::new();
    for h in 0..NUM_CLASSES {
        let n_h: f64 = chunk_res.iter().map(|x| x.cnt[h]).sum();
        if n_h < 1.0 {
            continue;
        }
        let c_ev = chunk_res.iter().map(|x| x.s_call[h]).sum::<f64>() / n_h;
        let f_ev = chunk_res.iter().map(|x| x.s_fold[h]).sum::<f64>() / n_h;
        let d = c_ev - f_ev;
        let sum_y2: f64 = chunk_res.iter().map(|x| x.s_y2[h]).sum();
        let sum_yn: f64 = chunk_res.iter().map(|x| x.s_yn[h]).sum();
        let sum_n2: f64 = chunk_res.iter().map(|x| x.s_n2[h]).sum();
        // Ratio-estimator cluster SE over independent (opponents, board) draws.
        let se = (sum_y2 - 2.0 * d * sum_yn + d * d * sum_n2).max(0.0).sqrt() / n_h;
        let ci95 = 1.96 * se;
        fold_prize[h] = Some(f_ev);
        call_prize[h] = Some(c_ev);
        if k == 3 && ci95 > 0.0 && d.abs() < 1.5 * ci95 {
            boundary.push((d.abs() / ci95, h));
        }
    }

    // Step 2: exact 3-way canonical sweep for sign-uncertain boundary classes (capped at 6).
    if k == 3 && !boundary.is_empty() {
        boundary.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let exact_opts = JointAllInOptions {
            exact_three_way: true,
            ..Default::default()
        };
        for &(_, h) in boundary.iter().take(6) {
            if let Ok(exact) =
                evaluate_closing_call(&spot, canonical_combo(h), Some(&s.eq), exact_opts)
            {
                fold_prize[h] = Some(exact.fold_ev);
                call_prize[h] = Some(exact.call_ev);
            }
        }
    }

    let mut out = vec![None; 2 * NUM_CLASSES];
    for h in 0..NUM_CLASSES {
        if let (Some(f_ev), Some(c_ev)) = (fold_prize[h], call_prize[h]) {
            out[info.fold_idx * NUM_CLASSES + h] = Some(((f_ev - hero_start) * scale) as f32);
            out[info.call_idx * NUM_CLASSES + h] = Some(((c_ev - hero_start) * scale) as f32);
        }
    }
    Some(out)
}

impl PreflopSolver {
    /// True when `path` ends at a closing all-in Fold/Call decision (both actions
    /// lead directly to terminal nodes with at most one live seat holding chips
    /// behind). Returns `false` when further preflop or postflop betting remains.
    pub fn is_closing_allin(&self, path: &[usize]) -> Result<bool, String> {
        let (node, _) = self.walk(path)?;
        Ok(inspect_closing_allin(self, node).is_some())
    }

    /// Joint-outcome Call vs Fold evaluation for concrete hero cards `(c1, c2)`
    /// at a closing all-in decision `path` (2..=8 live seats), using the solver's
    /// current opponent reaches without modifying GTO strategies.
    pub fn joint_closing_call(
        &self,
        path: &[usize],
        hero_cards: (Card, Card),
        opts: JointAllInOptions,
    ) -> Result<JointClosingCall, String> {
        let (node, reaches) = self.walk(path)?;
        let info = inspect_closing_allin(self, node)
            .ok_or("node is not a closing all-in Fold/Call decision (unclosed betting remains)")?;
        let spot = build_spot_from_solver(self, node, &info, &reaches)?;
        evaluate_closing_call(&spot, hero_cards, Some(&self.eq), opts)
    }

    /// Same as [`PreflopSolver::joint_closing_call`], using a canonical combo of class `0..169`.
    pub fn joint_closing_call_class(
        &self,
        path: &[usize],
        class: usize,
        opts: JointAllInOptions,
    ) -> Result<JointClosingCall, String> {
        if class >= NUM_CLASSES {
            return Err(format!("invalid hand class {class}"));
        }
        self.joint_closing_call(path, canonical_combo(class), opts)
    }
}

#[cfg(test)]
mod tests;
