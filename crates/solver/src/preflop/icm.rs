//! Tournament (ICM) payoffs for the Preflop Lab.
//!
//! With `PreflopConfig.icm` set, every terminal pays each seat the change in
//! its Malmuth–Harville prize equity instead of its chip delta. Values are
//! reported in big-blind equivalents: prize equity times total chips over
//! total prizes, so a winner-take-all payout reproduces chip EV exactly.
//!
//! The stacks after a hand depend only on who wins each pot, never on the
//! hole cards, so each terminal's possible outcomes and every seat's prize
//! change in each are computed once when the game is built. During the solve
//! a seat's value for hand class h is
//!
//! ```text
//! sum over t of P(h wins exactly the pots t..j) * V_t
//! ```
//!
//! where the seat is eligible for pots 1..j (main pot first) and `V_t` is
//! its average prize change over the ways the other pots can fall, given
//! that result. The seat's own result is exact under the game's showdown
//! model: it wins pots t..j exactly when it holds the best hand among the
//! seats eligible for pot t but not for pot t-1, and those chances are the
//! side-pot shares the chip-EV game already uses. Who else wins the pots
//! the seat loses is weighted by the other seats' range-against-range
//! chances, which do not depend on the seat's own hand: an approximation
//! that only matters with three or more live seats. Ties count as fractional
//! wins, as in the chip-EV game.
//!
//! Terminals that see a flop with chips behind are priced as a pot lottery:
//! the continuation model's share of the pot becomes the chance of winning
//! the whole pot, and otherwise the seat loses what it put in. This captures
//! the risk premium on the preflop pot but not on the chips still behind.
//!
//! With `IcmConfig.bounties` every outcome also counts the bounties taken in
//! it and a share, by chips, of the ones left (icm/bounty.rs). Everything
//! above stays as it is, but for one thing: nobody busts in a split pot, so
//! half a win is not worth half a bounty. All-ins between two players
//! therefore get a correction, `P(split) * (V_split - (V_win + V_lose) / 2)`,
//! with the exact chance of a split (`TieTable`). With three or more
//! players all in, and in pots that go all in after the flop, splits still
//! count as fractional wins.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use super::{
    equity::{TieTable, NUM_CLASSES},
    removal, PNode, PreflopConfig, PreflopSolver, KIND_FOLD_WIN, KIND_POT_SHARE,
};
pub use crate::icm::bounty::Bounties;
use crate::icm::{
    canonical_f64_bits, fill_busted_payouts, malmuth_harville_cached_batch,
    malmuth_harville_groups, state_count, Group,
};

fn is_false(b: &bool) -> bool {
    !*b
}

/// Tournament payout settings for an ICM game.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IcmConfig {
    /// Prize for each finishing place among the players still in, first
    /// place first, in any currency (only ratios matter). Places past the
    /// number of players are ignored; missing places pay nothing.
    pub payouts: Vec<f64>,
    /// Stacks in bb of players at other tables, who take no part in the
    /// hand but share the remaining places.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub field: Vec<f64>,
    /// More players at other tables, as counts of equal stacks (e.g. 144
    /// players of 25bb). Equal stacks price exactly and cheaply.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub field_groups: Vec<FieldGroup>,
    /// How often a pot that sees the flop with chips behind is played for
    /// them: it ends all-in with chance k / (k + SPR), SPR being the second
    /// largest stack behind over the pot. 0 keeps the plain pot lottery.
    /// The default 0.4 best matched the canonical Range Lab final table and
    /// bubble charts' ICM shifts (BB folds vs a button open) in a sweep.
    #[serde(default = "default_stack_off")]
    pub stack_off: f64,
    /// Bounties of a knockout tournament, in the payouts' unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounties: Option<Bounties>,
    /// GG House Rules tie-break for simultaneous busts with equal starting
    /// stacks: rank clockwise left of the button (`SB` highest, `BTN` lowest;
    /// heads-up `BB` ahead of `BTN/SB`) instead of splitting places equally.
    /// Default `false` preserves standard equal-split ICM.
    #[serde(default, skip_serializing_if = "is_false")]
    pub clockwise_bust_order: bool,
}

pub(crate) fn default_stack_off() -> f64 {
    0.4
}

/// `count` players with `stack` bb each, at other tables.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldGroup {
    pub stack: f64,
    pub count: usize,
}

impl IcmConfig {
    /// Every off-table player as groups of equal stacks, in first-seen order.
    pub fn groups(&self) -> Vec<Group> {
        let mut out: Vec<Group> = Vec::new();
        let all = self
            .field
            .iter()
            .map(|&s| (s, 1))
            .chain(self.field_groups.iter().map(|g| (g.stack, g.count)));
        for (stack, count) in all {
            match out.iter_mut().find(|g| g.stack == stack) {
                Some(g) => g.count += count,
                None => out.push(Group { stack, count }),
            }
        }
        out.retain(|g| g.count > 0);
        out
    }

    /// Players still in the tournament: the table plus every field player.
    pub fn players(&self, table: usize) -> usize {
        table + self.groups().iter().map(|g| g.count).sum::<usize>()
    }

    pub(super) fn validate(&self, cfg: &PreflopConfig, n: usize) -> Result<(), String> {
        if self.payouts.is_empty() {
            return Err("ICM needs at least one payout".into());
        }
        if self.payouts.iter().any(|p| !p.is_finite() || *p < 0.0) {
            return Err("ICM payouts must be finite and not negative".into());
        }
        if self
            .field
            .iter()
            .chain(self.field_groups.iter().map(|g| &g.stack))
            .any(|s| !s.is_finite() || *s <= 0.0)
        {
            return Err("ICM field stacks must be positive bb amounts".into());
        }
        let players = self.players(n);
        if self.payouts.iter().take(players).sum::<f64>() <= 0.0 {
            return Err("ICM payouts must pay something to the players still in".into());
        }
        if state_count(n, &self.groups(), self.payouts.len()).is_none() {
            return Err(format!(
                "this ICM field is too large to price exactly: give the players at other tables fewer distinct stacks ({} distinct now)",
                self.groups().len()
            ));
        }
        if !self.stack_off.is_finite() || self.stack_off < 0.0 {
            return Err("ICM stack_off must be 0 or more".into());
        }
        if cfg.rake_pct != 0.0 {
            return Err("ICM games have no rake: set rake_pct to 0".into());
        }
        if let Some(b) = &self.bounties {
            b.validate(n)?;
        }
        Ok(())
    }
}

/// One terminal's money: its pots and every way they can fall.
struct Term {
    /// (amount, eligible live-seat mask) per pot, main pot first.
    pots: Vec<(f64, u32)>,
    /// Winner seat per pot, and each seat's prize change in bb equivalents.
    outcomes: Vec<(Vec<u8>, Vec<f32>)>,
    /// Flop pots with chips behind: the all-in the hand can turn into.
    /// Folds and closed all-ins need only a nullable pointer in the dense
    /// terminal table, not four Vec headers and two f64s.
    stack_off: Option<Box<StackOff>>,
    /// All-ins between two players in a game with bounties: what a split pot
    /// is worth to each seat beyond half a win and half a loss.
    split: Option<Vec<f32>>,
}

/// The all-in a flop pot turns into with chance `weight`: every live seat
/// puts in up to the second largest stack behind. A seat that wins its
/// share of the flop pot wins every pot it is eligible for here with the
/// chance that keeps its chip EV unchanged, (b * pot + commit) / wins, so
/// the stack-off moves prize equity, never chips.
struct StackOff {
    weight: f64,
    pot: f64,
    pots: Vec<(f64, u32)>,
    outcomes: Vec<(Vec<u8>, Vec<f32>)>,
    /// Chips each seat adds, and the total of the pots it is eligible for.
    commit: Vec<f64>,
    wins: Vec<f64>,
}

/// Precomputed prize changes for every terminal of an ICM game.
pub(crate) struct IcmTables {
    /// Node index -> term index (u32::MAX for action nodes).
    index: Vec<u32>,
    terms: Vec<Term>,
    /// Big blinds per unit of prize: total chips over total prizes, bounties
    /// included.
    pub scale: f64,
    /// Each seat's prize equity before the hand (bounties included), in
    /// payout units.
    pub start_equity: Vec<f64>,
    /// Off-table groups and each one's per-player equity before the hand.
    pub groups: Vec<Group>,
    pub group_equity: Vec<f64>,
    /// Symmetrized heads-up equity, `bal[j * 169 + h]` = class h vs class j.
    pub(crate) bal: Vec<f32>,
}

/// One way a hand can end: the stacks after it (by index into the priced
/// ones), and each seat's bounty money index when at least one seat busted
/// (`u32::MAX` when no seat busted: bounty share is simply `pool * fin / chips`).
#[derive(Clone, Copy)]
struct Ending {
    stacks: u32,
    bounty_idx: u32,
}

/// The ways hands can end, each distinct set of stacks kept once.
struct Endings<'a> {
    start: &'a [f64],
    /// All the chips in the tournament.
    chips: f64,
    bounties: Option<&'a Bounties>,
    pool: f64,
    keys: HashMap<[u64; 9], u32>,
    stacks: Vec<[f64; 9]>,
    bounty_keys: HashMap<(u32, [u16; 9]), u32>,
    bounty_vals: Vec<[f64; 9]>,
}

impl Endings<'_> {
    /// How a hand ends when `pots` fall to the seats in `won` (a mask per
    /// pot, several bits in a split) after each seat has paid `paid`.
    fn end(&mut self, pots: &[(f64, u32)], paid: &[f64], won: &[u32]) -> Ending {
        let n = self.start.len();
        let mut fin = [0.0f64; 9];
        for q in 0..n {
            fin[q] = self.start[q] - paid[q];
        }
        for (&(amount, _), &who) in pots.iter().zip(won) {
            let share = amount / who.count_ones() as f64;
            for (q, x) in fin[..n].iter_mut().enumerate() {
                if who & (1 << q) != 0 {
                    *x += share;
                }
            }
        }
        let mut any_busted = false;
        let mut key = [0u64; 9];
        for q in 0..n {
            if fin[q] < 1e-9 {
                fin[q] = 0.0;
                any_busted = true;
            }
            key[q] = canonical_f64_bits(fin[q]);
        }
        let stacks = *self.keys.entry(key).or_insert_with(|| {
            let idx = self.stacks.len() as u32;
            self.stacks.push(fin);
            idx
        });
        let bounty_idx = match self.bounties {
            Some(b) if any_busted => {
                // a busted seat's last chips are in the last pot it could win
                let mut takers = [0u16; 9];
                for (q, &x) in fin[..n].iter().enumerate() {
                    if x <= 0.0 {
                        let last = pots.iter().rposition(|(_, mask)| mask & (1 << q) != 0);
                        takers[q] = last.map_or(0, |k| won[k]) as u16;
                    }
                }
                *self.bounty_keys.entry((stacks, takers)).or_insert_with(|| {
                    let mut money = [0.0f64; 9];
                    let mut left = self.pool;
                    for (q, &bounty) in b.seats.iter().enumerate() {
                        let who = takers[q] as u32;
                        if fin[q] > 0.0 || who == 0 {
                            continue;
                        }
                        let cash = b.paid * bounty;
                        left -= cash;
                        let part = cash / who.count_ones() as f64;
                        for (w, m) in money[..n].iter_mut().enumerate() {
                            if who & (1 << w) != 0 {
                                *m += part;
                            }
                        }
                    }
                    for (m, &stack) in money[..n].iter_mut().zip(&fin[..n]) {
                        *m += left * stack / self.chips;
                    }
                    let idx = self.bounty_vals.len() as u32;
                    self.bounty_vals.push(money);
                    idx
                })
            }
            _ => u32::MAX,
        };
        Ending { stacks, bounty_idx }
    }

    /// Every way `pots` can fall to one winner each.
    fn outcomes(&mut self, pots: &[(f64, u32)], paid: &[f64]) -> (Vec<Vec<u8>>, Vec<Ending>) {
        let mut winners = Vec::new();
        enumerate(pots, 0, &mut Vec::new(), &mut winners);
        let mut won_buf = [0u32; 9];
        let ends = winners
            .iter()
            .map(|w| {
                if w.len() <= won_buf.len() {
                    for (dst, &q) in won_buf.iter_mut().zip(w) {
                        *dst = 1 << q;
                    }
                    self.end(pots, paid, &won_buf[..w.len()])
                } else {
                    let won: Vec<u32> = w.iter().map(|&q| 1 << q).collect();
                    self.end(pots, paid, &won)
                }
            })
            .collect();
        (winners, ends)
    }
}

fn pots_of(nd: &PNode) -> Vec<(f64, u32)> {
    match nd.kind {
        KIND_FOLD_WIN => vec![(nd.pot, 1u32 << nd.winner)],
        _ if nd.side_pots.is_empty() => vec![(nd.pot, nd.live)],
        _ => nd.side_pots.clone(),
    }
}

/// Every consistent assignment of a winner to each pot: the winner of a pot
/// also wins every later (smaller) pot it is eligible for.
fn enumerate(pots: &[(f64, u32)], k: usize, cur: &mut Vec<u8>, out: &mut Vec<Vec<u8>>) {
    if k == pots.len() {
        out.push(cur.clone());
        return;
    }
    let mask = pots[k].1;
    if let Some(&prev) = cur.last() {
        if mask & (1 << prev) != 0 {
            cur.push(prev);
            enumerate(pots, k + 1, cur, out);
            cur.pop();
            return;
        }
    }
    for w in 0..32u8 {
        if mask & (1 << w) != 0 {
            cur.push(w);
            enumerate(pots, k + 1, cur, out);
            cur.pop();
        }
    }
}

/// Different betting histories can settle to the same pots and contributions.
/// Only the immutable payout data is shared: ranges, action nodes and the two
/// learning tables remain separate. Compare all inputs to the terminal pricing
/// below, including folded seats and the order of the side pots.
fn same_settlement(a: &PNode, b: &PNode) -> bool {
    a.kind == b.kind
        && a.live == b.live
        && a.winner == b.winner
        && a.pot.to_bits() == b.pot.to_bits()
        && a.invested
            .iter()
            .map(|x| x.to_bits())
            .eq(b.invested.iter().map(|x| x.to_bits()))
        && a.side_pots
            .iter()
            .map(|(x, mask)| (x.to_bits(), mask))
            .eq(b.side_pots.iter().map(|(x, mask)| (x.to_bits(), mask)))
}

impl IcmTables {
    pub(super) fn build(s: &PreflopSolver, icm: &IcmConfig) -> IcmTables {
        let n = s.n;
        let start: Vec<f64> = (0..n)
            .map(|i| s.cfg.stack_of(i) + s.cfg.ante_of(i))
            .collect();
        let groups = icm.groups();
        let players = icm.players(n);
        let prizes: f64 = icm.payouts.iter().take(players).sum();
        let chips = start.iter().sum::<f64>()
            + groups.iter().map(|g| g.stack * g.count as f64).sum::<f64>();
        let pool = icm.bounties.as_ref().map_or(0.0, Bounties::pool);
        let scale = chips / (prizes + pool);
        let (mut start_equity, mut group_equity) =
            malmuth_harville_groups(&start, &groups, &icm.payouts);
        if pool > 0.0 {
            // before the hand every bounty is still to be won
            for (e, stack) in start_equity.iter_mut().zip(&start) {
                *e += pool * stack / chips;
            }
            for (e, g) in group_equity.iter_mut().zip(&groups) {
                *e += pool * g.stack / chips;
            }
        }

        let mut index = vec![u32::MAX; s.nodes.len()];
        let mut terms = Vec::new();
        // Bounded direct-mapped cache of representative nodes (at most 4 MiB),
        // not another copy of all the contributions. Collisions only cost a miss.
        let mut representatives = vec![u32::MAX; s.nodes.len().min(1 << 20)];
        let mut endings = Endings {
            start: &start,
            chips,
            bounties: icm.bounties.as_ref(),
            pool,
            keys: HashMap::new(),
            stacks: Vec::new(),
            bounty_keys: HashMap::new(),
            bounty_vals: Vec::new(),
        };
        let mut refs: Vec<Vec<Ending>> = Vec::new();
        let mut stack_off_refs: Vec<Option<Vec<Ending>>> = Vec::new();
        let mut split_refs: Vec<Option<Ending>> = Vec::new();
        let mut behind = [0.0f64; 9];
        let mut commit_buf = [0.0f64; 9];
        let mut paid_buf = [0.0f64; 9];
        for (node, nd) in s.nodes.iter().enumerate() {
            if nd.kind != KIND_FOLD_WIN && nd.kind != KIND_POT_SHARE {
                continue;
            }
            let slot = {
                use std::hash::{DefaultHasher, Hasher};
                let mut h = DefaultHasher::new();
                h.write_u32(nd.live);
                for x in &nd.invested {
                    h.write_u64(x.to_bits());
                }
                h.finish() as usize % representatives.len()
            };
            let prev = representatives[slot];
            if prev != u32::MAX && same_settlement(&s.nodes[prev as usize], nd) {
                index[node] = index[prev as usize];
                continue;
            }
            representatives[slot] = node as u32;
            let pots = pots_of(nd);
            let (winners, term_refs) = endings.outcomes(&pots, &nd.invested);
            let mut stack_off = None;
            let mut off_refs = None;
            // what the live seats can still play for: the second largest stack behind
            let mut nb = 0usize;
            for q in 0..n {
                if nd.live & (1 << q) != 0 {
                    behind[nb] = s.cfg.left(q, nd.invested[q]).max(0.0);
                    nb += 1;
                }
            }
            behind[..nb].sort_by(|a, b| b.partial_cmp(a).unwrap());
            let cover = if nb >= 2 { behind[1] } else { 0.0 };
            let all_in = nd.kind == KIND_POT_SHARE && nb == 2 && cover <= 1e-9;
            let split = (icm.bounties.is_some() && all_in).then(|| {
                let mut shared = [0u32; 9];
                if pots.len() <= shared.len() {
                    for (dst, &(_, mask)) in shared.iter_mut().zip(&pots) {
                        *dst = mask;
                    }
                    endings.end(&pots, &nd.invested, &shared[..pots.len()])
                } else {
                    let shared_v: Vec<u32> = pots.iter().map(|&(_, mask)| mask).collect();
                    endings.end(&pots, &nd.invested, &shared_v)
                }
            });
            if nd.kind == KIND_POT_SHARE
                && nd.side_pots.is_empty()
                && icm.stack_off > 0.0
                && cover > 1e-9
                && nd.pot > 0.0
            {
                for q in 0..n {
                    let c = if nd.live & (1 << q) != 0 {
                        s.cfg.left(q, nd.invested[q]).max(0.0).min(cover)
                    } else {
                        0.0
                    };
                    commit_buf[q] = c;
                    paid_buf[q] = nd.invested[q] + c;
                }
                let paid = &paid_buf[..n];
                let a_pots = super::settle_pots(&s.cfg, paid, nd.live)
                    .map(|(_, p)| p)
                    .filter(|p| !p.is_empty())
                    .unwrap_or_else(|| vec![(paid.iter().sum(), nd.live)]);
                let wins = (0..n)
                    .map(|q| {
                        a_pots
                            .iter()
                            .filter(|(_, m)| m & (1 << q) != 0)
                            .map(|(a, _)| a)
                            .sum()
                    })
                    .collect();
                let (a_winners, a_ids) = endings.outcomes(&a_pots, paid);
                stack_off = Some(StackOff {
                    weight: icm.stack_off / (icm.stack_off + cover / nd.pot),
                    pot: nd.pot,
                    pots: a_pots,
                    outcomes: a_winners.into_iter().map(|w| (w, Vec::new())).collect(),
                    commit: commit_buf[..n].to_vec(),
                    wins,
                });
                off_refs = Some(a_ids);
            }
            index[node] = terms.len() as u32;
            terms.push(Term {
                pots,
                outcomes: winners.into_iter().map(|w| (w, Vec::new())).collect(),
                stack_off: stack_off.map(Box::new),
                split: None,
            });
            refs.push(term_refs);
            stack_off_refs.push(off_refs);
            split_refs.push(split);
        }

        // The large construction-only indices are not needed while pricing.
        drop(representatives);
        drop(endings.keys);
        drop(endings.bounty_keys);

        // Deduplicate final stacks by sorted alive-stack multiset: Malmuth–Harville
        // is symmetric under seat permutation, while busted-seat ordering is applied
        // afterward in O(n log n) using exact starting stacks and clockwise_bust_order.
        let start_scale = start.iter().copied().fold(1.0f64, f64::max);
        let bust_eps = 1e-12 * start_scale;
        let field_count = groups.iter().map(|g| g.count).sum::<usize>();
        let mut alive_map: HashMap<(u8, [u64; 9]), usize> = HashMap::new();
        let mut unique_alive: Vec<([f64; 9], usize)> = Vec::new();
        let mut fin_to_alive: Vec<usize> = Vec::with_capacity(endings.stacks.len());
        for fin in &endings.stacks {
            let mut alive_vals = [0.0f64; 9];
            let mut k = 0usize;
            for &x in &fin[..n] {
                if x > bust_eps {
                    alive_vals[k] = x;
                    k += 1;
                }
            }
            alive_vals[..k].sort_by(f64::total_cmp);
            let mut key_bits = [0u64; 9];
            for (dst, &v) in key_bits[..k].iter_mut().zip(&alive_vals[..k]) {
                *dst = canonical_f64_bits(v);
            }
            let uid = *alive_map.entry((k as u8, key_bits)).or_insert_with(|| {
                let id = unique_alive.len();
                unique_alive.push((alive_vals, k));
                id
            });
            fin_to_alive.push(uid);
        }
        drop(alive_map);
        let alive_slices: Vec<&[f64]> = unique_alive.iter().map(|(vals, k)| &vals[..*k]).collect();
        let alive_evs = malmuth_harville_cached_batch(&alive_slices, &groups, &icm.payouts);

        let mut equities: Vec<[f64; 9]> = Vec::with_capacity(endings.stacks.len());
        for (fin, &uid) in endings.stacks.iter().zip(&fin_to_alive) {
            let mut eq = [0.0f64; 9];
            let (ref u_vals, u_len) = unique_alive[uid];
            let u_ev = &alive_evs[uid];
            let mut alive_cnt = 0usize;
            for i in 0..n {
                if fin[i] > bust_eps {
                    let target = canonical_f64_bits(fin[i]);
                    let pos = u_vals[..u_len]
                        .iter()
                        .position(|&v| canonical_f64_bits(v) == target)
                        .expect("alive stack present in deduplicated multiset");
                    eq[i] = u_ev[pos];
                    alive_cnt += 1;
                }
            }
            if alive_cnt < n {
                fill_busted_payouts(
                    &start,
                    &fin[..n],
                    field_count,
                    &icm.payouts,
                    icm.clockwise_bust_order,
                    &mut eq[..n],
                );
            }
            equities.push(eq);
        }

        drop(alive_slices);
        drop(alive_evs);
        drop(unique_alive);
        drop(fin_to_alive);

        let has_bounties = icm.bounties.is_some();
        let change = |end: &Ending, i: usize| -> f64 {
            let s_idx = end.stacks as usize;
            let bounty = if !has_bounties {
                0.0
            } else if end.bounty_idx == u32::MAX {
                pool * endings.stacks[s_idx][i] / chips
            } else {
                endings.bounty_vals[end.bounty_idx as usize][i]
            };
            (equities[s_idx][i] + bounty - start_equity[i]) * scale
        };
        let price = |end: &Ending| -> Vec<f32> { (0..n).map(|i| change(end, i) as f32).collect() };
        for (t, term) in terms.iter_mut().enumerate() {
            for (outcome, end) in term.outcomes.iter_mut().zip(&refs[t]) {
                outcome.1 = price(end);
            }
            if let (Some(a), Some(ends)) = (term.stack_off.as_mut(), &stack_off_refs[t]) {
                for (outcome, end) in a.outcomes.iter_mut().zip(ends) {
                    outcome.1 = price(end);
                }
            }
            if let (Some(split), [a, b]) = (&split_refs[t], &refs[t][..]) {
                let extra = |i| change(split, i) - 0.5 * (change(a, i) + change(b, i));
                term.split = Some((0..n).map(|i| extra(i) as f32).collect());
            }
        }
        let mut bal = vec![0f32; NUM_CLASSES * NUM_CLASSES];
        for j in 0..NUM_CLASSES {
            for h in 0..NUM_CLASSES {
                bal[j * NUM_CLASSES + h] = s.balanced_raw_equity(h, j);
            }
        }
        IcmTables {
            index,
            terms,
            scale,
            start_equity,
            groups,
            group_equity,
            bal,
        }
    }

    /// The tables flattened for the GPU (see `gpu/icm.rs`): one entry per
    /// terminal in node order. `None` when a terminal has more than eight
    /// pots, which the packed winner words cannot hold.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn flat(&self, s: &PreflopSolver) -> Option<IcmFlat> {
        let mut f = IcmFlat::default();
        f.pot_start.push(0);
        f.out_start.push(0);
        f.a_pot_start.push(0);
        f.a_out_start.push(0);
        let pack = |w: &[u8]| {
            w.iter()
                .enumerate()
                .fold(0u32, |acc, (k, &x)| acc | (x as u32) << (4 * k))
        };
        for (node, &ti) in self.index.iter().enumerate() {
            if ti == u32::MAX {
                continue;
            }
            let term = &self.terms[ti as usize];
            if term.pots.len() > 8 || term.stack_off.as_ref().is_some_and(|a| a.pots.len() > 8) {
                return None;
            }
            let nd = &s.nodes[node];
            if s.cfg.has_bounties() {
                if term.split.is_some() {
                    f.split_terms.push(f.nodes.len() as u32);
                }
                match &term.split {
                    Some(v) => f.split.extend_from_slice(v),
                    None => f.split.extend(std::iter::repeat_n(0.0, s.n)),
                }
            }
            f.nodes.push(node as u32);
            f.kinds.push(if nd.kind == KIND_FOLD_WIN {
                0
            } else if nd.side_pots.is_empty() {
                1
            } else {
                2
            });
            match &term.stack_off {
                Some(a) => {
                    f.weight.push(a.weight as f32);
                    f.pot.push(a.pot as f32);
                    f.commit.extend(a.commit.iter().map(|&x| x as f32));
                    f.wins.extend(a.wins.iter().map(|&x| x as f32));
                    f.a_masks.extend(a.pots.iter().map(|&(_, m)| m));
                    for (w, value) in &a.outcomes {
                        f.a_winners.push(pack(w));
                        f.a_values.extend_from_slice(value);
                    }
                }
                None => {
                    f.weight.push(0.0);
                    f.pot.push(0.0);
                    f.commit.extend(std::iter::repeat_n(0.0, s.n));
                    f.wins.extend(std::iter::repeat_n(1.0, s.n));
                }
            }
            f.a_pot_start.push(f.a_masks.len() as u32);
            f.a_out_start.push(f.a_winners.len() as u32);
            f.masks.extend(term.pots.iter().map(|&(_, m)| m));
            f.pot_start.push(f.masks.len() as u32);
            for (w, value) in &term.outcomes {
                f.winners.push(pack(w));
                f.values.extend_from_slice(value);
            }
            f.out_start.push(f.winners.len() as u32);
        }
        f.bal = self.bal.clone();
        Some(f)
    }

    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn terminal_count(&self) -> usize {
        self.index.iter().filter(|&&id| id != u32::MAX).count()
    }

    fn outcomes(&self) -> usize {
        // The public summary, like the flat GPU layout, counts every path.
        self.index
            .iter()
            .filter(|&&id| id != u32::MAX)
            .map(|&id| &self.terms[id as usize])
            .map(|t| t.outcomes.len() + t.stack_off.as_ref().map_or(0, |a| a.outcomes.len()))
            .sum()
    }
}

/// ICM terminals flattened for the GPU, one entry per terminal.
#[derive(Default)]
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) struct IcmFlat {
    pub nodes: Vec<u32>,
    /// 0 = fold win, 1 = one pot, 2 = side pots.
    pub kinds: Vec<i32>,
    /// Eligible-seat mask of each pot, terminal t's at `pot_start[t]..pot_start[t + 1]`.
    pub pot_start: Vec<u32>,
    pub masks: Vec<u32>,
    /// Outcomes of terminal t at `out_start[t]..out_start[t + 1]`: winner of
    /// pot k in bits 4k..4k+4, and each seat's prize change at `values[o * n + q]`.
    pub out_start: Vec<u32>,
    pub winners: Vec<u32>,
    pub values: Vec<f32>,
    pub bal: Vec<f32>,
    /// The stack-off all-in of each flop pot (empty ranges elsewhere): its
    /// chance, the flop pot, each seat's added chips and eligible pots
    /// (`[t * n + q]`), and its pots and outcomes laid out as above.
    pub weight: Vec<f32>,
    pub pot: Vec<f32>,
    pub commit: Vec<f32>,
    pub wins: Vec<f32>,
    pub a_pot_start: Vec<u32>,
    pub a_masks: Vec<u32>,
    pub a_out_start: Vec<u32>,
    pub a_winners: Vec<u32>,
    pub a_values: Vec<f32>,
    /// With bounties: what a split pot is worth to each seat beyond half a
    /// win and half a loss (`[t * n + q]`, zeros where nothing splits), and
    /// the terminals t that have one. Empty without bounties.
    pub split: Vec<f32>,
    pub split_terms: Vec<u32>,
}

/// What an ICM game's values mean, for API readers.
#[derive(Debug, Clone, Serialize)]
pub struct IcmSummary {
    /// Big blinds per unit of prize: EVs are prize-equity changes times this.
    pub bb_per_prize: f64,
    /// Each table seat's prize equity before the hand (its share of the
    /// bounties included), in payout units.
    pub seat_equity: Vec<f64>,
    /// With bounties: what taking each seat's bounty pays in cash, in bb.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub knockout_bb: Vec<f64>,
    /// Players at other tables as (stack, count, per-player prize equity
    /// before the hand in payout units), equal stacks grouped.
    pub field: Vec<(f64, usize, f64)>,
    /// Terminal outcomes priced when the game was built.
    pub outcomes: usize,
}

impl PreflopSolver {
    /// Present when the game pays ICM prizes rather than chips.
    pub fn icm_summary(&self) -> Option<IcmSummary> {
        let t = self.icm.as_ref()?;
        let bounties = self.cfg.icm.as_ref().and_then(|c| c.bounties.as_ref());
        Some(IcmSummary {
            bb_per_prize: t.scale,
            seat_equity: t.start_equity.clone(),
            knockout_bb: bounties.map_or_else(Vec::new, |b| {
                b.seats.iter().map(|x| x * b.paid * t.scale).collect()
            }),
            field: t
                .groups
                .iter()
                .zip(&t.group_equity)
                .map(|(g, e)| (g.stack, g.count, *e))
                .collect(),
            outcomes: t.outcomes(),
        })
    }
}

impl PreflopSolver {
    /// Chance that a hand from range `a` beats one from range `b` (both
    /// normalized), ties split, from the symmetrized pairwise table.
    fn icm_pair_odds(tables: &IcmTables, a: &[f32], b: &[f32]) -> f64 {
        let mut total = 0f32;
        for j in 0..NUM_CLASSES {
            let db = b[j];
            if db == 0.0 {
                continue;
            }
            total += db * dot(&tables.bal[j * NUM_CLASSES..(j + 1) * NUM_CLASSES], a);
        }
        total as f64
    }

    /// Range-against-range chance of each seat in `set` holding the best
    /// hand among `set`: the product of its heads-up chances against each
    /// other seat, normalized to sum to one. `pairs[w * 9 + x]` caches the
    /// heads-up chances (negative until computed).
    fn icm_range_odds(
        &self,
        tables: &IcmTables,
        dists: &[Option<Vec<f32>>],
        set: u32,
        pairs: &mut [f64; 81],
    ) -> [f64; 9] {
        let mut out = [0.0; 9];
        let mut seats = [0usize; 9];
        let mut ns = 0usize;
        for q in 0..self.n {
            if set & (1 << q) != 0 {
                seats[ns] = q;
                ns += 1;
            }
        }
        let seats = &seats[..ns];
        if let [only] = *seats {
            out[only] = 1.0;
            return out;
        }
        for &w in seats {
            let mut v = 1f64;
            for &x in seats {
                if x == w {
                    continue;
                }
                if pairs[w * 9 + x] < 0.0 {
                    let r = match (&dists[w], &dists[x]) {
                        (Some(a), Some(b)) => Self::icm_pair_odds(tables, a, b),
                        _ => 0.5,
                    };
                    pairs[w * 9 + x] = r;
                    pairs[x * 9 + w] = 1.0 - r;
                }
                v *= pairs[w * 9 + x];
            }
            out[w] = v;
        }
        let total: f64 = out[..self.n].iter().sum();
        if total > 0.0 {
            out[..self.n].iter_mut().for_each(|x| *x /= total);
        } else {
            let k = seats.len() as f64;
            for &w in seats {
                out[w] = 1.0 / k;
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn icm_range_odds_cached(
        &self,
        tables: &IcmTables,
        scratch: &mut super::multiway::TraverseScratch,
        reaches: &[Vec<f32>],
        keys: &super::multiway::ReachKeys,
        live_mask: u32,
        set: u32,
        pairs: &mut [f64; 81],
    ) -> [f64; 9] {
        let mut out = [0.0; 9];
        let mut seats = [0usize; 9];
        let mut ns = 0usize;
        for q in 0..self.n {
            if set & (1 << q) != 0 {
                seats[ns] = q;
                ns += 1;
            }
        }
        let seats = &seats[..ns];
        if let [only] = *seats {
            out[only] = 1.0;
            return out;
        }
        for &w in seats {
            let mut v = 1f64;
            for &x in seats {
                if x == w {
                    continue;
                }
                if pairs[w * 9 + x] < 0.0 {
                    let w_ok = (live_mask & (1 << w)) != 0 && scratch.seat_has_mass(w);
                    let x_ok = (live_mask & (1 << x)) != 0 && scratch.seat_has_mass(x);
                    let r = if w_ok && x_ok {
                        scratch.icm_pair_odds(&tables.bal, w, x, keys, reaches)
                    } else {
                        0.5
                    };
                    pairs[w * 9 + x] = r;
                    pairs[x * 9 + w] = 1.0 - r;
                }
                v *= pairs[w * 9 + x];
            }
            out[w] = v;
        }
        let total: f64 = out[..self.n].iter().sum();
        if total > 0.0 {
            out[..self.n].iter_mut().for_each(|x| *x /= total);
        } else {
            let k = seats.len() as f64;
            for &w in seats {
                out[w] = 1.0 / k;
            }
        }
        out
    }

    /// Cached version of [`icm_terminal_value`] used during tree traversals.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn icm_terminal_value_cached(
        &self,
        tables: &IcmTables,
        node: usize,
        p: usize,
        reaches: &[Vec<f32>],
        keys: &super::multiway::ReachKeys,
        plain: f64,
        prob: &[f64; NUM_CLASSES],
        scratch: &mut super::multiway::TraverseScratch,
        out: &mut [f32],
    ) {
        let nd = &self.nodes[node];
        let term = &tables.terms[tables.index[node] as usize];
        if nd.kind == KIND_FOLD_WIN {
            let v = term.outcomes[0].1[p] as f64;
            for (x, prob) in out.iter_mut().zip(prob) {
                *x = (prob * v) as f32;
            }
            return;
        }
        for (q, reach) in reaches.iter().enumerate() {
            if nd.live & (1 << q) != 0 {
                scratch.ensure_norm(q, reach, keys);
            }
        }
        let pots = &term.pots;
        let j = pots
            .iter()
            .take_while(|(_, mask)| mask & (1 << p) != 0)
            .count();

        let mut odds: [(u32, [f64; 9]); 16] = [(0, [0.0; 9]); 16];
        let mut odds_len = 0usize;
        let mut pairs = [-1f64; 81];
        let live_mask = nd.live;
        let mut odds_of = |set: u32| -> [f64; 9] {
            for &(s, v) in &odds[..odds_len] {
                if s == set {
                    return v;
                }
            }
            let v = self
                .icm_range_odds_cached(tables, scratch, reaches, keys, live_mask, set, &mut pairs);
            if odds_len < odds.len() {
                odds[odds_len] = (set, v);
                odds_len += 1;
            }
            v
        };
        let me = 1u32 << p;
        let mut v_t = [0.0f64; 10];
        for (t, slot) in v_t.iter_mut().enumerate().take(j + 1) {
            *slot = icm_v(pots, &term.outcomes, p, t, j, &mut odds_of);
        }
        let (mut base, mut c) = if j == 0 {
            (v_t[0], 0.0)
        } else {
            (v_t[1], v_t[0] - v_t[1])
        };
        if let Some(a) = &term.stack_off {
            let ja = a.pots.iter().take_while(|(_, mask)| mask & me != 0).count();
            let w = a.weight;
            if ja == 0 {
                base = (1.0 - w) * base + w * icm_v(&a.pots, &a.outcomes, p, 0, 0, &mut odds_of);
            } else {
                let win = icm_v(&a.pots, &a.outcomes, p, 0, ja, &mut odds_of);
                let lose = icm_v(&a.pots, &a.outcomes, p, ja, ja, &mut odds_of);
                base = (1.0 - w) * base + w * (lose + a.commit[p] / a.wins[p] * (win - lose));
                c = (1.0 - w) * c + w * a.pot / a.wins[p] * (win - lose);
            }
        }

        if j == 0 {
            if let Some(split) = &term.split {
                let mut two = [0usize; 2];
                let mut cnt = 0usize;
                for q in 0..self.n {
                    if (live_mask & (1 << q)) != 0 && scratch.seat_has_mass(q) {
                        if cnt < 2 {
                            two[cnt] = q;
                        }
                        cnt += 1;
                    }
                }
                let split_odds = if cnt == 2 {
                    let a = scratch.norm_dist(two[0]);
                    let b = scratch.norm_dist(two[1]);
                    let ties = &TieTable::standard().t;
                    (0..NUM_CLASSES)
                        .map(|k| b[k] * dot(&ties[k * NUM_CLASSES..(k + 1) * NUM_CLASSES], a))
                        .sum::<f32>() as f64
                } else {
                    0.0
                };
                base += split_odds * split[p] as f64;
            }
            for (x, prob) in out.iter_mut().zip(prob) {
                *x = (prob * base) as f32;
            }
            return;
        }
        if nd.side_pots.is_empty() {
            if nd.live.count_ones() >= 3 && self.multiway.is_some() && self.three_way.is_none() {
                let mut opp = [0usize; 8];
                let mut m = 0usize;
                for q in 0..self.n {
                    if q != p && (live_mask & (1 << q)) != 0 && scratch.seat_has_mass(q) {
                        opp[m] = q;
                        m += 1;
                    }
                }
                let equities = self.multiway_shares_cached(scratch, &opp[..m], reaches, keys);
                let rake = self.rake_of(nd.pot);
                let pot_eff = nd.pot - rake;
                let corr = self.leaf3_correction(node, p);
                let inv = nd.invested[p];
                let c = c.max(0.0);
                let inv_pot = c / nd.pot;
                if self.cfg.card_removal {
                    for h in 0..NUM_CLASSES {
                        let learned = corr.map_or(0.0, |cc| nd.pot * cc[h] as f64);
                        let plain_chip = (plain * (pot_eff * equities[h] + learned - inv)) as f32;
                        let chip = (plain_chip as f64 / plain * prob[h]) as f32;
                        out[h] = (prob[h] * base + (chip as f64 + prob[h] * inv) * inv_pot) as f32;
                    }
                } else {
                    for h in 0..NUM_CLASSES {
                        let learned = corr.map_or(0.0, |cc| nd.pot * cc[h] as f64);
                        let chip = (plain * (pot_eff * equities[h] + learned - inv)) as f32;
                        out[h] = (prob[h] * base + (chip as f64 + prob[h] * inv) * inv_pot) as f32;
                    }
                }
                self.icm_add_split(term, p, nd.live, reaches, prob, out);
                return;
            }
            let mut chip = [0f32; NUM_CLASSES];
            self.chip_terminal_value_with_prob(node, p, reaches, plain, prob, &mut chip);
            let inv = nd.invested[p];
            let c = c.max(0.0);
            for h in 0..NUM_CLASSES {
                out[h] = (prob[h] * base + (chip[h] as f64 + prob[h] * inv) * c / nd.pot) as f32;
            }
            self.icm_add_split(term, p, nd.live, reaches, prob, out);
            return;
        }
        let mut value = [v_t[j]; NUM_CLASSES];
        for (t, &(_, mask)) in pots[..j].iter().enumerate() {
            let mut opp = [0usize; 8];
            let mut m = 0usize;
            for q in 0..self.n {
                if q != p && (mask & (1 << q)) != 0 && scratch.seat_has_mass(q) {
                    opp[m] = q;
                    m += 1;
                }
            }
            let b = if m >= 2 && self.multiway.is_some() && self.three_way.is_none() {
                self.multiway_shares_cached(scratch, &opp[..m], reaches, keys)
            } else {
                let opponents: Vec<Vec<f32>> = opp[..m]
                    .iter()
                    .map(|&q| scratch.norm_dist(q).to_vec())
                    .collect();
                self.showdown_shares(&opponents)
            };
            let c = v_t[t] - v_t[t + 1];
            for h in 0..NUM_CLASSES {
                value[h] += b[h] * c;
            }
        }
        for h in 0..NUM_CLASSES {
            out[h] = (prob[h] * value[h]) as f32;
        }
        self.icm_add_split(term, p, nd.live, reaches, prob, out);
    }

    /// Terminal value for traverser `p` in an ICM game, times `prob` (per
    /// class, the product of the other seats' reach mass), as
    /// `terminal_value` returns. With blockers `prob` differs by class and the
    /// chip-EV share is the one against the conditioned range (removal.rs);
    /// who else wins the pots the seat loses stays range against range.
    pub(super) fn icm_terminal_value(
        &self,
        tables: &IcmTables,
        node: usize,
        p: usize,
        reaches: &[Vec<f32>],
        prob: &[f64; NUM_CLASSES],
        out: &mut [f32],
    ) {
        let nd = &self.nodes[node];
        let term = &tables.terms[tables.index[node] as usize];
        if nd.kind == KIND_FOLD_WIN {
            let v = term.outcomes[0].1[p] as f64;
            for (x, prob) in out.iter_mut().zip(prob) {
                *x = (prob * v) as f32;
            }
            return;
        }
        let dists: Vec<Option<Vec<f32>>> = (0..self.n)
            .map(|q| {
                if nd.live & (1 << q) == 0 {
                    return None;
                }
                let s: f32 = reaches[q].iter().sum();
                (s > 0.0).then(|| reaches[q].iter().map(|&x| x / s).collect())
            })
            .collect();
        let pots = &term.pots;
        let j = pots
            .iter()
            .take_while(|(_, mask)| mask & (1 << p) != 0)
            .count();

        // V[t]: average prize change given the traverser first wins pot t
        // (t = j: wins nothing), over how the other pots fall.
        let mut odds: Vec<(u32, [f64; 9])> = Vec::new();
        let mut pairs = [-1f64; 81];
        let mut odds_of = |set: u32| -> [f64; 9] {
            if let Some(&(_, v)) = odds.iter().find(|(s, _)| *s == set) {
                return v;
            }
            let v = self.icm_range_odds(tables, &dists, set, &mut pairs);
            odds.push((set, v));
            v
        };
        let me = 1u32 << p;
        let v_t: Vec<f64> = (0..=j)
            .map(|t| icm_v(pots, &term.outcomes, p, t, j, &mut odds_of))
            .collect();
        // A flop pot that may end all-in: blend in the all-in's values.
        let (mut base, mut c) = if j == 0 {
            (v_t[0], 0.0)
        } else {
            (v_t[1], v_t[0] - v_t[1])
        };
        if let Some(a) = &term.stack_off {
            let ja = a.pots.iter().take_while(|(_, mask)| mask & me != 0).count();
            let w = a.weight;
            if ja == 0 {
                base = (1.0 - w) * base + w * icm_v(&a.pots, &a.outcomes, p, 0, 0, &mut odds_of);
            } else {
                let win = icm_v(&a.pots, &a.outcomes, p, 0, ja, &mut odds_of);
                let lose = icm_v(&a.pots, &a.outcomes, p, ja, ja, &mut odds_of);
                base = (1.0 - w) * base + w * (lose + a.commit[p] / a.wins[p] * (win - lose));
                c = (1.0 - w) * c + w * a.pot / a.wins[p] * (win - lose);
            }
        }

        if j == 0 {
            // a folded seat: the other two's split counts range against range
            if let Some(split) = &term.split {
                base += Self::icm_split_odds(&dists) * split[p] as f64;
            }
            for (x, prob) in out.iter_mut().zip(prob) {
                *x = (prob * base) as f32;
            }
            return;
        }
        // The value is linear in b[t][h], the chance class h holds the best
        // hand among pot t's seats: V[j] + sum over t < j of b[t] (V[t] - V[t+1]).
        // The GPU prices it with the chip-EV kernels by swapping the pot
        // amounts for those coefficients, so the two must stay identical.
        if nd.side_pots.is_empty() {
            // One pot: b is the chip-EV share, which carries the game's
            // showdown or continuation model (the pot lottery at flop leaves).
            let mut chip = vec![0f32; NUM_CLASSES];
            self.chip_terminal_value(node, p, reaches, &mut chip);
            let inv = nd.invested[p];
            let c = c.max(0.0);
            for h in 0..NUM_CLASSES {
                out[h] = (prob[h] * base + (chip[h] as f64 + prob[h] * inv) * c / nd.pot) as f32;
            }
            self.icm_add_split(term, p, nd.live, reaches, prob, out);
            return;
        }
        let mut value = vec![v_t[j]; NUM_CLASSES];
        for (t, &(_, mask)) in pots[..j].iter().enumerate() {
            let opponents: Vec<Vec<f32>> = (0..self.n)
                .filter(|&q| q != p && mask & (1 << q) != 0)
                .filter_map(|q| dists[q].clone())
                .collect();
            let b = self.showdown_shares(&opponents);
            let c = v_t[t] - v_t[t + 1];
            for h in 0..NUM_CLASSES {
                value[h] += b[h] * c;
            }
        }
        for h in 0..NUM_CLASSES {
            out[h] = (prob[h] * value[h]) as f32;
        }
        self.icm_add_split(term, p, nd.live, reaches, prob, out);
    }

    /// Chance that the two players still in split the pot, range against
    /// range (0 when either has no hand left).
    fn icm_split_odds(dists: &[Option<Vec<f32>>]) -> f64 {
        let live: Vec<&Vec<f32>> = dists.iter().flatten().collect();
        let [a, b] = live[..] else { return 0.0 };
        let ties = &TieTable::standard().t;
        (0..NUM_CLASSES)
            .map(|j| b[j] * dot(&ties[j * NUM_CLASSES..(j + 1) * NUM_CLASSES], a))
            .sum::<f32>() as f64
    }

    /// Add what each hand's split pots are worth beyond half a win and half
    /// a loss, in an all-in between `p` and one other player.
    fn icm_add_split(
        &self,
        term: &Term,
        p: usize,
        live: u32,
        reaches: &[Vec<f32>],
        prob: &[f64; NUM_CLASSES],
        out: &mut [f32],
    ) {
        let Some(split) = &term.split else { return };
        let q = (live & !(1 << p)).trailing_zeros() as usize;
        let ties = &TieTable::standard().t; // symmetric: by hero and by opponent alike
        let extra = split[p] as f64;
        let mut add = |h: usize, tied: f64, all: f64| {
            if all > 0.0 {
                out[h] = (out[h] as f64 + prob[h] * extra * tied / all) as f32;
            }
        };
        if self.cfg.card_removal {
            let w = removal::weights_by_opponent();
            let (all, tied, _) = super::pairwise::conditioned_shares(&reaches[q], w, ties, ties);
            (0..NUM_CLASSES).for_each(|h| add(h, tied[h], all[h]));
        } else {
            let all: f64 = reaches[q].iter().map(|&x| x as f64).sum();
            let (tied, _) = super::pairwise::shares(&reaches[q], ties, ties);
            (0..NUM_CLASSES).for_each(|h| add(h, tied[h] as f64, all));
        }
    }
}

/// The traverser's average prize change when it first wins pot `t` of
/// `pots` (t = j: wins nothing, j being how many pots it is eligible for),
/// over how the other pots fall by the other seats' range odds.
fn icm_v(
    pots: &[(f64, u32)],
    outcomes: &[(Vec<u8>, Vec<f32>)],
    p: usize,
    t: usize,
    j: usize,
    odds_of: &mut impl FnMut(u32) -> [f64; 9],
) -> f64 {
    let me = 1u32 << p;
    let (mut num, mut den) = (0f64, 0f64);
    for (w, value) in outcomes {
        let mut q = 1f64;
        for (k, &(_, mask)) in pots.iter().enumerate() {
            let wk = w[k] as usize;
            if k > 0 && mask & (1 << w[k - 1]) != 0 {
                if w[k] != w[k - 1] {
                    q = 0.0;
                    break;
                }
                continue;
            }
            let cand = if mask & me != 0 {
                if k == t {
                    if wk != p {
                        q = 0.0;
                        break;
                    }
                    continue;
                }
                if t == j {
                    mask & !me
                } else if k < t {
                    mask & !pots[t].1 & !me
                } else {
                    0 // the traverser already won a larger pot it is in
                }
            } else {
                mask
            };
            if cand & (1 << wk) == 0 {
                q = 0.0;
                break;
            }
            if cand.count_ones() > 1 {
                q *= odds_of(cand)[wk];
            }
            if q == 0.0 {
                break;
            }
        }
        if q > 0.0 {
            num += q * value[p] as f64;
            den += q;
        }
    }
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}

/// Dot product in eight independent lanes, so it vectorizes.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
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

#[cfg(test)]
mod tests;
