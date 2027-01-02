//! Multiway preflop solver over a postflop equity-realization model.
//!
//! Solves the configured 2..9-player action tree with modeled continuation
//! payoffs, not a full postflop game. New 3+ player leaves use a fixed coupled
//! deck rank approximation that divides one pot, net of rake. Heads-up keeps
//! the equity table and optional calibrated realization. Legacy saves retain
//! their original pairwise-product payoffs until rebuilt.
//!
//! The 169-class chance model ignores joint card removal. Coupled ranks improve
//! broad-range equity but can still err substantially for overlapping narrow
//! ranges. Multiway continuation is showdown value, not learned postflop EV.
//! DCFR reports each seat's best-response gap against these model payoffs;
//! a small gap is not evidence of an accurate poker model or a Nash equilibrium.

pub mod equity;
pub mod icm;
pub mod joint_allin;
pub mod multiway;
pub mod three_way;
pub use icm::{Bounties, FieldGroup, IcmConfig, IcmSummary};
pub use joint_allin::{ClosingCallSpot, FixedHandsResult, JointAllInOptions, JointClosingCall};
pub mod contextual;
pub mod dataset;
pub mod deal;
pub mod evidence;
pub mod leaf3;
pub mod leaf_fix;
pub mod leaf_icm;
mod leaf_model;
pub mod leaf_total;
pub mod leafnet;
pub mod leafnet_catalog;
pub mod reference;
pub use leaf_model::{FlopLeaf, FlopLeaf3, LeafRefresh, LeafTerminalSums};
pub(crate) mod compact_arena;
mod continuation;
mod pairwise;
pub mod removal;
pub mod rnr;
pub mod shape;
pub use continuation::{ContinuationEstimate, ContinuationPlayerValue};
mod compare;
#[cfg(feature = "preflop-research")]
mod convergence_behavioral_transition;
#[cfg(feature = "preflop-research")]
pub mod convergence_policy_repair;
#[cfg(feature = "preflop-research")]
mod convergence_quality;
#[cfg(feature = "preflop-research")]
mod convergence_refine;
#[cfg(feature = "preflop-research")]
mod convergence_refine_gpu;
#[cfg(feature = "preflop-research")]
pub mod convergence_research;
#[cfg(feature = "gpu")]
pub mod gpu;
pub use compare::StrategyDistance;
mod save;
#[cfg(feature = "preflop-research")]
pub use convergence_refine_gpu::AncestorResearchState;
#[cfg(feature = "preflop-research")]
mod convergence_fixed_units;
use std::{
    cell::UnsafeCell,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

#[cfg(feature = "preflop-research")]
pub use convergence_fixed_units::FixedUnitResearchState;
use equity::{class_combos, class_prob, EquityTable, NUM_CLASSES};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const KIND_ACTION: u8 = 0;
const KIND_FOLD_WIN: u8 = 1;
const KIND_POT_SHARE: u8 = 2;

// DCFR constants (match the postflop engine: alpha=1.5, beta=0, gamma=2)
const DCFR_ALPHA: f64 = 1.5;
const DCFR_GAMMA: f64 = 2.0;

/// Live straddles other than the single UTG straddle (`utg_straddle`). The
/// amounts are in `posts`; the blinds stay in the last two seats and seat
/// identities never move. The last straddler acts last before the flop;
/// after the flop every seat acts in its usual place.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StraddleSetup {
    /// Seats that post a straddle, in the order they post: each amount is at
    /// least double the one before (the first at least double the big blind).
    pub seats: Vec<usize>,
    /// False: the seat after the last straddle acts first and action runs
    /// clockwise from there (re-straddles from UTG, a Mississippi straddle).
    /// True, with one straddle: seat 0 acts first as in an unstraddled hand
    /// and the straddler is passed over, acting after the big blind for the
    /// whole preflop round (the button straddle where UTG starts).
    #[serde(default, skip_serializing_if = "is_false")]
    pub utg_first: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreflopConfig {
    /// Seats clockwise from the usual first preflop seat (UTG..BTN,SB,BB).
    /// A live UTG straddle rotates first action, never these seat identities.
    pub positions: Vec<String>,
    /// Starting stack in bb, before antes (the ante is posted on top). With
    /// `stacks` present this is ignored for play; keep it at the deepest stack.
    pub stack: f64,
    /// Per-seat starting stacks in bb, aligned with `positions`. Absent (or
    /// all equal to `stack`) is the equal-stack game; unequal stacks create
    /// all-ins for less, uncalled returns and side pots.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stacks: Option<Vec<f64>>,
    /// Blind/straddle posted per seat, aligned with `positions` (counts
    /// toward calling); e.g. [0,0,0,0,0.5,1].
    pub posts: Vec<f64>,
    /// Live UTG straddle at posts[0]; preflop starts at seat 1. Other posts
    /// remain SB/BB in the final two seats. False preserves legacy trees.
    #[serde(default, skip_serializing_if = "is_false")]
    pub utg_straddle: bool,
    /// Every other straddle set-up: several straddles, a straddle from the
    /// button or another seat, either order of action. Absent (every older
    /// game) leaves the tree exactly as `utg_straddle` alone makes it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub straddle: Option<StraddleSetup>,
    /// Dead ante per seat (goes to the pot, does not count toward calls).
    #[serde(default)]
    pub ante: f64,
    /// Big blind ante: a dead ante only the big blind (the last seat) pays,
    /// on top of `ante`. Like `ante` it is paid on top of the stack, so the
    /// big blind still has `stack_of` to play with. Zero (the default, and
    /// every older save) leaves the game exactly as it was.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub bb_ante: f64,
    /// Splash pot: money the house puts in the pot before the cards are
    /// dealt. No seat pays it, so it is in every node's `pot` and in no
    /// seat's `invested`; whoever wins the hand wins it, a preflop fold-out
    /// included, and it is raked like the rest of the pot. Zero (the
    /// default, and every older save) leaves the game exactly as it was.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub splash: f64,
    /// Allow open-limps / limps behind (calls with no raise pending).
    #[serde(default)]
    pub limp: bool,
    /// First-raise TO-amounts in bb (e.g. [2.5] or [2.0, 2.5, 3.0]).
    pub open_raises: Vec<f64>,
    /// Re-raise TO-amount as multiples of the current bet (e.g. [3.0]).
    pub raise_mults: Vec<f64>,
    /// Max raises in total (open counts as the first).
    #[serde(default = "default_max_raises")]
    pub max_raises: u8,
    /// Always offer jam as a raise option.
    #[serde(default)]
    pub add_allin: bool,
    /// A raise TO more than this fraction of the stack becomes a jam.
    #[serde(default = "default_allin_threshold")]
    pub allin_threshold: f64,
    /// Rake in percent (e.g. 5.0) with a cap in bb; taken from pots that see
    /// a flop, and from preflop fold-outs under the rules below.
    #[serde(default)]
    pub rake_pct: f64,
    #[serde(default)]
    pub rake_cap: f64,
    /// The live-cash rule: a pot that ends before the flop is not raked.
    /// False rakes every pot, including a preflop fold-out (the Lab's "Full").
    #[serde(default = "default_true")]
    pub no_flop_no_drop: bool,
    /// GG Network's rule: while no_flop_no_drop is true, a preflop fold-out
    /// is raked once the line had a 3-bet or more. Redundant (and
    /// ignored) when no_flop_no_drop is false, since every pot is raked then.
    #[serde(default, skip_serializing_if = "is_false")]
    pub rake_threebet: bool,
    /// "raw" (R = 1), "static" (positional realization vs SPR), "balanced",
    /// "calibrated" (legacy) or "leafnet" (balanced plus the learned flop
    /// correction, see leaf_model.rs).
    #[serde(default = "default_realization")]
    pub realization: String,
    /// Which leaf net realization "leafnet" uses: None (or "v1") is the
    /// first shipped net; "v4" is the shipped net a new Preflop Lab game
    /// uses, "v3" and "v2" the ones before it; "SNAPSHOT/RUN" is a net the leaf-net harness (tools/leafnet)
    /// exported under its work folder. Kept in saves, so a loaded game is
    /// priced by the net it was solved with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_net: Option<String>,
    /// The three-player leaf net that prices a flop three players see
    /// (leaf3.rs), by its shipped name ("v1"): None is none, the check-down
    /// of every game built before that net shipped. Only under realization
    /// "leafnet" and without tournament payouts. Kept in saves, so a loaded
    /// game is priced as it was solved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_net_3p: Option<String>,
    /// The payout net that corrects the leaf net's flops for tournament
    /// payouts and bounties (leaf_icm.rs), by its shipped name ("v1"): None
    /// is none, the formula alone of every game built before that net
    /// shipped. Only under realization "leafnet" and with tournament
    /// payouts; at another `icm.stack_off` than the default, which it was
    /// trained with, it stays out. Kept in saves like `leaf_net_3p`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_net_icm: Option<String>,
    /// Seats that may never raise: their action menus keep fold/limp/call/check
    /// but drop every raise and jam (prop-player / calling-station constraint
    /// studies). Other seats' menus are unaffected.
    #[serde(default)]
    pub call_only_seats: Vec<usize>,
    /// Per-seat size-menu overrides (len n when present; an empty inner list
    /// means "use the global menu"). Lets one seat explore a wide sizing menu
    /// while modeled opponents stay pinned to their observed sizes.
    #[serde(default)]
    pub open_raises_by_seat: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    pub raise_mults_by_seat: Option<Vec<Vec<f64>>>,
    /// 4-bets and later; absent preserves the legacy re-raise menu.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fourbet_mults: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fourbet_mults_by_seat: Option<Vec<Vec<f64>>>,
    /// Tournament payouts: when present every terminal pays the change in
    /// Malmuth–Harville prize equity (in bb equivalents) instead of chips.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub icm: Option<IcmConfig>,
    /// Blockers: condition each opponent's range on the traverser's own two
    /// cards at every terminal (removal.rs), so hands differ in how often
    /// the others fold. Off keeps the independent-class model, and with it
    /// every older save's payoffs. With ICM payouts too since 1.66.0.
    #[serde(default, skip_serializing_if = "is_false")]
    pub card_removal: bool,
    /// Sizes that follow the action so far (all off by default, which keeps
    /// every older tree). Each spot keeps the same number of raise sizes;
    /// only the amounts change.
    ///
    /// Raising over limpers: every open size grows by this many bb for each
    /// limper already in (open 3 with two limpers and 1 here = 5).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub limper_extra: f64,
    /// Re-raising over callers: this share of what the callers of the raise
    /// faced have put in is added on top of the multiple (1 = all of it: 3x
    /// an open of 3 with two callers = 9 + 3 + 3 = 15). Limpers who have
    /// not called the raise are not callers.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub caller_extra: f64,
    /// 3-bet multipliers for a seat that is out of position to the raiser
    /// it faces (acts before that seat on the flop, see `postflop_order`).
    /// None = the same as in position (`raise_mults`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raise_mults_oop: Option<Vec<f64>>,
    /// The same for 4-bets and later. None = `fourbet_mults`, or with that
    /// absent too the 3-bet menu for the seat's position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fourbet_mults_oop: Option<Vec<f64>>,
}

fn is_false(value: &bool) -> bool {
    !*value
}
fn is_zero(value: &f64) -> bool {
    *value == 0.0
}

impl PreflopConfig {
    /// Seat `seat`'s starting stack (bb, before antes).
    #[inline]
    pub fn stack_of(&self, seat: usize) -> f64 {
        match &self.stacks {
            Some(v) => v[seat],
            None => self.stack,
        }
    }
    /// The deepest starting stack at the table.
    pub fn max_stack(&self) -> f64 {
        match &self.stacks {
            Some(v) => v.iter().cloned().fold(f64::MIN, f64::max),
            None => self.stack,
        }
    }

    /// A tournament game that counts bounties.
    pub fn has_bounties(&self) -> bool {
        self.icm.as_ref().is_some_and(|icm| icm.bounties.is_some())
    }
    /// True when some seat's stack differs from another's.
    pub fn unequal_stacks(&self) -> bool {
        self.stacks
            .as_ref()
            .is_some_and(|v| v.iter().any(|&x| x != v[0]))
    }
    /// What only the big blind pays of the dead antes (see `bb_ante`).
    #[inline]
    pub fn bb_extra(&self, seat: usize) -> f64 {
        if seat + 1 == self.positions.len() {
            self.bb_ante
        } else {
            0.0
        }
    }
    /// Seat `seat`'s dead ante: the per-seat ante, plus the big blind ante
    /// for the big blind. A node's `invested` holds it; it never counts
    /// toward matching a bet.
    #[inline]
    pub fn ante_of(&self, seat: usize) -> f64 {
        self.ante + self.bb_extra(seat)
    }
    /// All the dead antes in the pot.
    pub fn ante_total(&self) -> f64 {
        self.ante * self.positions.len() as f64 + self.bb_ante
    }
    pub fn has_ante(&self) -> bool {
        self.ante != 0.0 || self.bb_ante != 0.0
    }
    /// Chips seat `seat` still has behind given its total investment
    /// (`invested` includes the dead ante, which is posted on top of the stack).
    #[inline]
    pub fn left(&self, seat: usize, invested: f64) -> f64 {
        self.stack_of(seat) - invested + self.ante_of(seat)
    }
    /// True with any live straddle.
    pub fn has_straddle(&self) -> bool {
        self.utg_straddle || self.straddle.is_some()
    }
    /// Seats holding a live straddle, in the order they posted.
    pub fn straddle_seats(&self) -> &[usize] {
        match &self.straddle {
            Some(setup) => &setup.seats,
            None if self.utg_straddle => &[0],
            None => &[],
        }
    }
    /// The straddler who is passed over and acts after the big blind
    /// (`StraddleSetup::utg_first`).
    fn late_seat(&self) -> Option<usize> {
        self.straddle
            .as_ref()
            .filter(|setup| setup.utg_first)
            .map(|setup| setup.seats[0])
    }
    pub fn first_to_act(&self) -> usize {
        match &self.straddle {
            Some(setup) if setup.utg_first => 0,
            Some(setup) => (setup.seats[setup.seats.len() - 1] + 1) % self.positions.len(),
            None => usize::from(self.utg_straddle),
        }
    }
    /// The seat whose turn follows `seat`'s before the flop: the next seat
    /// clockwise, except around a straddler who acts after the big blind.
    #[inline]
    pub fn next_to_act(&self, seat: usize) -> usize {
        let n = self.positions.len();
        match self.late_seat() {
            None => (seat + 1) % n,
            Some(late) if seat == late => 0,
            Some(late) if seat + 1 == n => late,
            Some(late) if seat + 1 == late => seat + 2,
            Some(_) => seat + 1,
        }
    }
    /// Every seat in the order they act before the flop.
    pub fn preflop_order(&self) -> Vec<usize> {
        let mut out = vec![self.first_to_act()];
        while out.len() < self.positions.len() {
            out.push(self.next_to_act(out[out.len() - 1]));
        }
        out
    }
    pub fn unraised_winner(&self) -> Option<usize> {
        if self.straddle.is_some() {
            self.preflop_order().last().copied()
        } else if self.utg_straddle {
            Some(0)
        } else {
            self.posts.iter().rposition(|p| *p > 0.0)
        }
    }
    fn posted_blind(&self, seat: usize) -> bool {
        self.posts[seat] > 0.0 && !self.straddle_seats().contains(&seat)
    }
    fn acts_before(&self, a: usize, b: usize) -> bool {
        if self.late_seat().is_some() {
            let order = self.preflop_order();
            let rank = |s: usize| order.iter().position(|&x| x == s);
            return rank(a) < rank(b);
        }
        let n = self.positions.len();
        let start = self.first_to_act();
        (a + n - start) % n < (b + n - start) % n
    }
    fn opens_of(&self, actor: usize) -> &[f64] {
        match &self.open_raises_by_seat {
            Some(per) if !per[actor].is_empty() => &per[actor],
            _ => &self.open_raises,
        }
    }
    /// Re-raise multipliers for `actor` facing raise number `raises`. A
    /// seat's own list wins; otherwise `oop` (the seat acts before the
    /// raiser on the flop) picks the out-of-position list when one is set.
    fn mults_of(&self, actor: usize, raises: u8, oop: bool) -> &[f64] {
        if raises >= 2 {
            if let Some(per) = &self.fourbet_mults_by_seat {
                if !per[actor].is_empty() {
                    return &per[actor];
                }
            }
            if oop {
                if let Some(out) = &self.fourbet_mults_oop {
                    return out;
                }
            }
            if let Some(global) = &self.fourbet_mults {
                return global;
            }
        }
        if let Some(per) = &self.raise_mults_by_seat {
            if !per[actor].is_empty() {
                return &per[actor];
            }
        }
        match &self.raise_mults_oop {
            Some(out) if oop => out,
            _ => &self.raise_mults,
        }
    }
    /// Postflop acting order: seats with posts first (SB before BB by post
    /// size), then the rest in seat order (matches standard table layouts).
    /// Heads-up is the exception: the SB IS the button and acts LAST
    /// postflop, so the BB is OOP.
    pub fn postflop_order(&self) -> Vec<usize> {
        let n = self.positions.len();
        if n == 2 {
            let mut out = vec![0usize, 1];
            out.sort_by(|&a, &b| {
                self.posts[b]
                    .partial_cmp(&self.posts[a])
                    .unwrap()
                    .then_with(|| b.cmp(&a))
            }); // Equal blinds: seat 1 is still the BB/OOP.
            return out;
        }
        if self.straddle.is_some() {
            // A straddle buys last action before the flop only: after it
            // the blinds act first and every other seat keeps its place.
            return [n - 2, n - 1].into_iter().chain(0..n - 2).collect();
        }
        let mut blinds: Vec<usize> = (0..n).filter(|&i| self.posts[i] > 0.0).collect();
        blinds.sort_by(|&a, &b| self.posts[a].partial_cmp(&self.posts[b]).unwrap());
        let mut out = blinds.clone();
        out.extend((0..n).filter(|i| !blinds.contains(i)));
        out
    }
    /// True when `seat` is out of position to `other`: it acts before
    /// `other` on the flop and every later street.
    pub fn out_of_position(&self, seat: usize, other: usize) -> bool {
        let order = self.postflop_order();
        let rank = |s: usize| order.iter().position(|&x| x == s);
        rank(seat) < rank(other)
    }
    /// True when any size follows the action (limpers, callers, position).
    /// Such games save in a format older binaries refuse (save.rs).
    pub fn situational_sizing(&self) -> bool {
        self.limper_extra != 0.0
            || self.caller_extra != 0.0
            || self.raise_mults_oop.is_some()
            || self.fourbet_mults_oop.is_some()
    }
}

fn default_max_raises() -> u8 {
    4
}
fn default_allin_threshold() -> f64 {
    0.85
}
fn default_true() -> bool {
    true
}
fn default_realization() -> String {
    "static".to_string()
}
/// "balanced" and "leafnet" share the balanced heads-up pricing; "leafnet"
/// adds the learned correction on top.
pub(crate) fn balanced_family(realization: &str) -> bool {
    realization == "balanced" || realization == "leafnet"
}

/// One situation bucket of a player profile: per-class mass on the passive
/// action, on a raise (at the chosen size), and on the jam; fold gets the
/// remainder. Actions that don't exist at a node degrade sensibly
/// (raise -> jam -> passive -> fold; fold -> passive when checking is free).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BucketPolicy {
    /// Optional non-jam multiples of the current faced raise-to, excluding ante.
    /// Kept separate so old binaries ignore this and retain min/max sizing
    /// instead of reinterpreting a multiplier as an absolute bb amount.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub raise_multiples: Vec<(f64, f64)>,
    /// Optional non-jam absolute raise-to amounts (bb) and relative weights.
    /// Mapped to the nearest legal non-jam size in log space; ties go smaller.
    /// Empty retains the legacy min/max rule. Independent of hand conditional on raise.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub raise_sizes: Vec<(f64, f64)>,
    pub call: Vec<f32>,
    pub raise: Vec<f32>,
    pub jam: Vec<f32>,
    /// "min" | "max" — which raise size this player uses.
    #[serde(default = "default_raise_size")]
    pub raise_size: String,
}
fn default_raise_size() -> String {
    "max".to_string()
}
impl BucketPolicy {
    fn valid_sizing(&self) -> bool {
        (self.raise_sizes.is_empty() || self.raise_multiples.is_empty())
            && self
                .raise_sizes
                .iter()
                .chain(&self.raise_multiples)
                .all(|(size, w)| size.is_finite() && *size > 0.0 && w.is_finite() && *w > 0.0)
            && self
                .raise_sizes
                .iter()
                .chain(&self.raise_multiples)
                .map(|x| x.1)
                .sum::<f64>()
                .is_finite()
    }
}

/// A seat's behavioral model: one optional policy per situation bucket
/// (None = the solver plays that bucket normally).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeatProfile {
    pub name: String,
    pub buckets: Vec<Option<BucketPolicy>>,
    /// Size-banded VS_RAISE response: ascending (max_faced_to_bb, policy)
    /// pairs. Facing a SINGLE raise, the first band whose threshold covers
    /// the TO-amount the seat must call is applied (anything above the last
    /// threshold uses the last band); `buckets[BUCKET_VS_RAISE]` stays as
    /// the band-less fallback. Squeeze and re-raise buckets are unaffected.
    /// Defaulted so pre-band profiles and game saves keep loading.
    #[serde(default)]
    pub vs_raise_bands: Option<Vec<(f64, BucketPolicy)>>,
    /// Postflop HUD stats carried with the player (used when a lab spot is
    /// sent to the postflop solver: they compile into node locks there).
    /// Defaulted so pre-2026-07-05 saved profiles keep loading.
    #[serde(default)]
    pub postflop: Option<crate::query::PostflopStats>,
    /// How the player defends AFTER LIMPING (or calling) when a raise comes
    /// in: a policy built over its limp range at the measured after-limping
    /// continue rate (`HudStats::cont_vs_raise_limped`). None = the plain
    /// VS RAISE policy applies (built over all hands, so a junk limp range
    /// mostly folds). Defaulted so older profiles keep loading.
    #[serde(default)]
    pub limp_defense: Option<BucketPolicy>,
    /// Explicit assumptions for responses not covered by measured HUD rates.
    #[serde(default)]
    pub response: Option<ProfileResponse>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProfileResponse {
    /// Immutable experimental inference version; absent retains old saved behavior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contextual_reraise: Option<String>,
    /// Defense conditioned on first-in limps, separately from over-limps.
    #[serde(default)]
    pub limp_unopened: Option<BucketPolicy>,
    /// Faced TO amount / stack at which responses are learned, not forced.
    /// None retains fully fixed legacy behavior.
    #[serde(default)]
    pub adaptive_from: Option<f64>,
    /// Generation inputs for the editor; metadata, not an additional rule.
    #[serde(default)]
    pub source_stats: Option<HudStats>,
    /// Learned cold response to a re-raise, distinct from previously entered hands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cold_reraise: Option<BucketPolicy>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub limp_contexts: Vec<LimpContextPolicy>,
    /// Measured corrections of the answers to a raise, by raiser's seat and
    /// size faced; they act on top of the policies above, edits included.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub raise_tilts: dataset::RaiseTilts,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LimpContextPolicy {
    /// 1, 2, or 3 (three or more limpers).
    pub limpers: u8,
    pub free_check: bool,
    pub policy: BucketPolicy,
}

/// Compact 1-byte representation of a preflop action kind (`"fold"`, `"check"`,
/// `"call"`, `"raise"`, `"jam"`). Eliminates per-edge heap `String` allocations while
/// remaining API-compatible with `&str` comparisons, `.as_str()`, `Deref<Target = str>`,
/// and JSON serialization.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ActionKind {
    Fold = 0,
    Check = 1,
    Call = 2,
    Raise = 3,
    Jam = 4,
}

impl ActionKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fold => "fold",
            Self::Check => "check",
            Self::Call => "call",
            Self::Raise => "raise",
            Self::Jam => "jam",
        }
    }
}

impl std::ops::Deref for ActionKind {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl std::fmt::Display for ActionKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::fmt::Debug for ActionKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), f)
    }
}

impl PartialEq<str> for ActionKind {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for ActionKind {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<String> for ActionKind {
    #[inline]
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl PartialEq<ActionKind> for &str {
    #[inline]
    fn eq(&self, other: &ActionKind) -> bool {
        *self == other.as_str()
    }
}

impl PartialEq<ActionKind> for String {
    #[inline]
    fn eq(&self, other: &ActionKind) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Serialize for ActionKind {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PAction {
    /// "fold" | "check" | "call" | "raise" | "jam"
    pub kind: ActionKind,
    /// Compact label discriminator (0 = default; for Call: 1 = Limp, 2 = Call all-in;
    /// for Raise: prior `raises` count, 0 => "Raise", r >= 1 => "{r+2}-bet").
    label_meta: u8,
    /// TO-amount in bb (raises/jams; call amount for calls).
    pub to: f64,
}

impl PAction {
    #[inline]
    pub fn label(&self) -> String {
        match self.kind {
            ActionKind::Fold => "Fold".into(),
            ActionKind::Check => "Check".into(),
            ActionKind::Call => match self.label_meta {
                2 => format!("Call all-in {}", trim(self.to)),
                1 => format!("Limp {}", trim(self.to)),
                _ => format!("Call {}", trim(self.to)),
            },
            ActionKind::Raise => {
                if self.label_meta == 0 {
                    format!("Raise {}", trim(self.to))
                } else {
                    format!("{}-bet {}", self.label_meta + 2, trim(self.to))
                }
            }
            ActionKind::Jam => format!("All-in {}", trim(self.to)),
        }
    }
}

impl Serialize for PAction {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut st = serializer.serialize_struct("PAction", 3)?;
        st.serialize_field("kind", &self.kind)?;
        st.serialize_field("to", &self.to)?;
        st.serialize_field("label", &self.label())?;
        st.end()
    }
}

/// Thin 8-byte `Arc`-backed slice for per-seat values (`len <= MAX_SEATS = 9`),
/// halving the in-node pointer size vs `Arc<[T]>` with zero `unsafe`.
#[derive(Debug)]
pub struct ThinSeats<T>(Arc<ThinSeatsInner<T>>);

#[derive(Debug)]
struct ThinSeatsInner<T> {
    len: u8,
    data: [T; MAX_SEATS],
}

impl<T: Copy + Default> ThinSeats<T> {
    #[inline]
    pub(crate) fn from_slice(src: &[T]) -> Self {
        debug_assert!(src.len() <= MAX_SEATS);
        let mut data = [T::default(); MAX_SEATS];
        data[..src.len()].copy_from_slice(src);
        Self(Arc::new(ThinSeatsInner {
            len: src.len() as u8,
            data,
        }))
    }

    #[inline]
    pub(crate) fn empty() -> Self {
        Self::from_slice(&[])
    }
}

impl<T> Clone for ThinSeats<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T> std::ops::Deref for ThinSeats<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        &self.0.data[..self.0.len as usize]
    }
}

impl<T> AsRef<[T]> for ThinSeats<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self
    }
}

impl<T: PartialEq> PartialEq for ThinSeats<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_ref() == other.as_ref()
    }
}

impl<'a, T> IntoIterator for &'a ThinSeats<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<T: Serialize> Serialize for ThinSeats<T> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.as_ref().serialize(s)
    }
}

/// Thin 8-byte side-pot slice: `None` (zero heap bytes) in single-pot terminals,
/// `Some(Box<Vec<_>>)` only when side pots actually exist.
// Intentional Box<Vec<..>> so Option<Box<..>> stays an 8-byte thin pointer inside PNode (vs 24 B Vec).
#[derive(Debug, Default, Clone)]
#[allow(clippy::box_collection)]
pub struct ThinSidePots(Option<Box<Vec<(f64, u32)>>>);

impl ThinSidePots {
    #[inline]
    pub(crate) fn from_vec(v: Vec<(f64, u32)>) -> Self {
        if v.is_empty() {
            Self(None)
        } else {
            Self(Some(Box::new(v)))
        }
    }
}

impl std::ops::Deref for ThinSidePots {
    type Target = [(f64, u32)];
    #[inline]
    fn deref(&self) -> &[(f64, u32)] {
        match &self.0 {
            Some(v) => v.as_slice(),
            None => &[],
        }
    }
}

impl AsRef<[(f64, u32)]> for ThinSidePots {
    #[inline]
    fn as_ref(&self) -> &[(f64, u32)] {
        self
    }
}

impl<'a> IntoIterator for &'a ThinSidePots {
    type Item = &'a (f64, u32);
    type IntoIter = std::slice::Iter<'a, (f64, u32)>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl Serialize for ThinSidePots {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.as_ref().serialize(s)
    }
}

pub struct PNode {
    pub kind: u8,
    pub actor: u8,
    pub actions: Box<[PAction]>,
    pub child_start: u32,
    pub pot: f64,
    pub invested: ThinSeats<f64>,
    pub live: u32,
    pub winner: u8,
    /// pot_share: per-seat realization weight (1.0 under "raw").
    pub r: ThinSeats<f32>,
    /// action nodes: offset into the regret/strategy arenas (or compact slot tag).
    pub data_off: usize,
    /// Preflop aggressor when this node is reached (255 = limped/unopened).
    pub aggressor: u8,
    /// POT_SHARE terminals: postflop acting order per seat in [-0.5, +0.5]
    /// (empty elsewhere). Feeds the calibrated realization model.
    pub posf: ThinSeats<f32>,
    /// Situation bucket (action nodes; see BUCKET_*).
    pub bucket: u8,
    /// Exact prior raise depth and ever-raised seats, rebuilt from the action history.
    pub raises: u8,
    pub raised: u32,
    /// POT_SHARE terminals with side pots: (amount in bb, eligible live-seat
    /// mask) per pot, main pot first, summing to `pot`. Empty when the
    /// terminal has a single pot (always the case with equal stacks).
    pub side_pots: ThinSidePots,
}

struct BuildState {
    invested: Vec<f64>,
    folded: u32,
    allin: u32,
    needs: u32,
    to_call: f64,
    last_raise: f64,
    raises: u8,
    raised: u32,
    limpers: u8,
    callers: u8,
    /// What the callers of the current raise have put in between them (bb;
    /// a call all-in for less counts for what it is). Back to 0 at a raise.
    call_money: f64,
    next_seat: usize,
    /// Last raiser/jammer so far (255 = nobody — limped or unopened pot).
    aggressor: u8,
    /// The TO amount each seat faced when it last acted (-1 = has not acted).
    /// An all-in for less than a full raise does not reopen raising for a
    /// seat that already acted, unless the raises since add up to a full one.
    acted: Vec<f64>,
}

/// Temporary deduplication cache used only during `PreflopSolver::build`, then dropped.
/// Shares identical `invested`, `r`, and `posf` slices across nodes via `Arc<[T]>`.
struct BuildCache {
    empty_f32: ThinSeats<f32>,
    inv_cache: Vec<Option<ThinSeats<f64>>>,
    posf_cache: Vec<Option<ThinSeats<f32>>>,
    r_cache: Vec<Option<ThinSeats<f32>>>,
}

impl BuildCache {
    fn new(seats: usize, est_nodes: u64) -> Self {
        let inv_slots = (est_nodes as usize)
            .clamp(256, 1 << 20)
            .next_power_of_two()
            .min(1 << 20);
        let r_slots = (est_nodes as usize / 4)
            .clamp(64, 1 << 14)
            .next_power_of_two()
            .min(1 << 14);
        Self {
            empty_f32: ThinSeats::empty(),
            inv_cache: vec![None; inv_slots],
            posf_cache: vec![None; 1usize << seats],
            r_cache: vec![None; r_slots],
        }
    }

    #[inline]
    fn hash_f64s(xs: &[f64]) -> usize {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for &x in xs {
            h ^= x.to_bits();
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        (h ^ (h >> 32)) as usize
    }

    #[inline]
    fn hash_f32s(xs: &[f32]) -> usize {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for &x in xs {
            h ^= x.to_bits() as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        (h ^ (h >> 32)) as usize
    }

    fn intern_invested(&mut self, inv: &[f64]) -> ThinSeats<f64> {
        let mask = self.inv_cache.len() - 1;
        let slot = Self::hash_f64s(inv) & mask;
        if let Some(existing) = &self.inv_cache[slot] {
            if existing.len() == inv.len()
                && existing
                    .iter()
                    .zip(inv)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                return existing.clone();
            }
        }
        let arc = ThinSeats::from_slice(inv);
        self.inv_cache[slot] = Some(arc.clone());
        arc
    }

    fn intern_r(&mut self, r: &[f32]) -> ThinSeats<f32> {
        let mask = self.r_cache.len() - 1;
        let slot = Self::hash_f32s(r) & mask;
        if let Some(existing) = &self.r_cache[slot] {
            if existing.len() == r.len()
                && existing
                    .iter()
                    .zip(r)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                return existing.clone();
            }
        }
        let arc = ThinSeats::from_slice(r);
        self.r_cache[slot] = Some(arc.clone());
        arc
    }

    fn posf(&mut self, live: u32, build_fn: impl FnOnce() -> Vec<f32>) -> ThinSeats<f32> {
        let idx = live as usize;
        if let Some(existing) = &self.posf_cache[idx] {
            return existing.clone();
        }
        let v = build_fn();
        let arc = ThinSeats::from_slice(&v);
        self.posf_cache[idx] = Some(arc.clone());
        arc
    }
}

/// Situation buckets for player profiles (stored per action node).
pub const BUCKET_UNOPENED: u8 = 0;
pub const BUCKET_VS_LIMPS: u8 = 1;
pub const BUCKET_VS_RAISE: u8 = 2;
pub const BUCKET_SQUEEZE: u8 = 3;
/// Facing ANY second-or-later raise: 3-bets, 4-bets, 5-bet jams. One policy
/// (and one fold-to-3bet+ stat) at every re-raise depth.
pub const BUCKET_VS_3BET: u8 = 4;
pub const NUM_BUCKETS: usize = 5;

/// A profile covering every bucket forces the seat's play everywhere —
/// such a seat never needs solved averages.
fn fully_ruled(p: &Option<SeatProfile>) -> bool {
    p.as_ref()
        .map(|prof| {
            prof.response
                .as_ref()
                .and_then(|r| r.adaptive_from)
                .is_none()
                && (0..NUM_BUCKETS).all(|b| prof.buckets.get(b).is_some_and(|x| x.is_some()))
        })
        .unwrap_or(false)
}

pub(crate) fn validate_profiles(profiles: &[Option<SeatProfile>]) -> Result<(), String> {
    for p in profiles.iter().flatten() {
        if p.buckets.len() != NUM_BUCKETS {
            return Err(format!("profiles need {NUM_BUCKETS} buckets"));
        }
        let shaped = |b: &BucketPolicy| {
            b.valid_sizing()
                && b.call.len() == NUM_CLASSES
                && b.raise.len() == NUM_CLASSES
                && b.jam.len() == NUM_CLASSES
                && b.call
                    .iter()
                    .chain(&b.raise)
                    .chain(&b.jam)
                    .all(|v| v.is_finite() && *v >= 0.0)
        };
        if p.response
            .as_ref()
            .and_then(|r| r.adaptive_from)
            .is_some_and(|f| !f.is_finite() || f <= 0.0 || f > 1.0)
        {
            return Err("adaptive_from must be a finite stack fraction in (0, 1]".into());
        }
        if let Some(response) = &p.response {
            if let Some(version) = &response.contextual_reraise {
                contextual::validate_version(version)?;
            }
            if !dataset::valid_tilts(&response.raise_tilts) {
                return Err("invalid raise tilts".into());
            }
            let mut contexts = std::collections::HashSet::new();
            for c in &response.limp_contexts {
                if !(1..=3).contains(&c.limpers)
                    || !contexts.insert((c.limpers, c.free_check))
                    || !shaped(&c.policy)
                {
                    return Err("invalid limp context policy".into());
                }
            }
        }
        for b in p
            .buckets
            .iter()
            .flatten()
            .chain(p.limp_defense.iter())
            .chain(p.response.iter().filter_map(|r| r.limp_unopened.as_ref()))
            .chain(p.response.iter().filter_map(|r| r.cold_reraise.as_ref()))
        {
            if !shaped(b) {
                return Err("bucket policies need 169-class vectors".into());
            }
        }
        if let Some(bands) = &p.vs_raise_bands {
            if bands.is_empty() {
                return Err("vs_raise_bands must not be empty (omit it instead)".into());
            }
            let mut prev = f64::NEG_INFINITY;
            for (max_to, pol) in bands {
                if !max_to.is_finite() || *max_to <= 0.0 {
                    return Err(format!(
                        "vs_raise_bands thresholds must be finite bb amounts > 0, got {max_to}"
                    ));
                }
                if *max_to <= prev {
                    return Err(format!(
                        "vs_raise_bands thresholds must be strictly ascending, got {max_to} after {prev}"
                    ));
                }
                prev = *max_to;
                if !shaped(pol) {
                    return Err("vs_raise_bands policies need 169-class vectors".into());
                }
            }
        }
    }
    Ok(())
}

/// The M5-calibrated realization model: R = clip(dot(features)), fitted
/// from this engine's own postflop solves (m5_spots/fit_phase_c.py). All
/// features are evaluable at a POT_SHARE terminal. NOTE: r_obs was measured
/// as net-of-rake EV over GROSS pot, so this R already embeds the postflop
/// rake drain — calibrated terminals must use the gross pot and skip the
/// separate rake deduction (else rake is charged twice).
#[derive(Debug, Clone)]
pub struct RealizationFit {
    spr_edges: Vec<f64>,
    /// Measured per-class realization (v4: role-standardized at a fixed
    /// facing/init reference mix, equity-curve-shrunk, domination-chained —
    /// see the fitter docstring for why raw in-context means invert ladders).
    class_base: Vec<f32>,
    c0: f32,
    b_pos: f32,
    b_spr: Vec<f32>,
    b_range_eq: f32,
    b_init: f32,
    mult_clip: (f32, f32),
    clip: (f32, f32),
}

impl RealizationFit {
    pub fn load(path: &str) -> Result<RealizationFit, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Self::from_bytes(path, &bytes)
    }

    fn from_bytes(path: &str, bytes: &[u8]) -> Result<RealizationFit, String> {
        let v: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| format!("{path}: {e}"))?;
        if v.get("version").and_then(|x| x.as_i64()) != Some(5) {
            return Err(format!("{path}: expected fit table version 5"));
        }
        let ctx = v.get("ctx").ok_or("missing ctx")?;
        let g = |name: &str| -> Result<f32, String> {
            ctx.get(name)
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .ok_or_else(|| format!("missing ctx coef {name}"))
        };
        let spr_edges: Vec<f64> = v
            .get("spr_edges")
            .and_then(|x| x.as_array())
            .ok_or("missing spr_edges")?
            .iter()
            .filter_map(|x| x.as_f64())
            .collect();
        let nb = spr_edges.len() + 1;
        let class_base: Vec<f32> = v
            .get("class_base")
            .and_then(|x| x.as_array())
            .ok_or("missing class_base")?
            .iter()
            .filter_map(|x| x.as_f64().map(|f| f as f32))
            .collect();
        if class_base.len() != NUM_CLASSES {
            return Err("class_base must have 169 entries".into());
        }
        let pair = |key: &str, dflt: (f32, f32)| -> Result<(f32, f32), String> {
            match v.get(key) {
                None => Ok(dflt),
                Some(x) => {
                    // Err (not panic) on a malformed array so the caller's
                    // calibrated->static fallback still works.
                    let a = x
                        .as_array()
                        .filter(|a| a.len() == 2)
                        .ok_or_else(|| format!("{path}: {key} must be a 2-element array"))?;
                    Ok((
                        a[0].as_f64().unwrap_or(dflt.0 as f64) as f32,
                        a[1].as_f64().unwrap_or(dflt.1 as f64) as f32,
                    ))
                }
            }
        };
        Ok(RealizationFit {
            c0: g("c0")?,
            b_pos: g("pos")?,
            b_spr: (0..nb)
                .map(|i| g(&format!("spr{i}")))
                .collect::<Result<_, _>>()?,
            b_range_eq: g("range_eq")?,
            b_init: g("initiative")?,
            class_base,
            mult_clip: pair("mult_clip", (0.8, 1.25))?,
            clip: pair("clip", (0.2, 2.5))?,
            spr_edges,
        })
    }

    /// Default search: REALIZATION_FIT env, then cache/ from the CWD, then
    /// relative to the crate (tests run from crates/solver).
    pub fn load_default() -> Result<RealizationFit, String> {
        if let Ok(p) = std::env::var("REALIZATION_FIT") {
            return Self::load(&p);
        }
        Self::load("cache/realization_fit.json")
            .or_else(|_| Self::load("../../cache/realization_fit.json"))
    }

    pub(crate) fn load_path_shared(path: &std::path::Path) -> Result<Arc<RealizationFit>, String> {
        use std::sync::{Mutex, OnceLock};

        type CacheEntry = ((u64, [u8; 32]), Arc<RealizationFit>);
        static CACHE: OnceLock<Mutex<Vec<CacheEntry>>> = OnceLock::new();

        let label = path.to_string_lossy();
        let bytes = std::fs::read(path).map_err(|e| format!("{label}: {e}"))?;
        let key = crate::datagen_mix::content_digest(&bytes);
        {
            let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
                let entry = guard.remove(pos);
                let fit = Arc::clone(&entry.1);
                guard.push(entry);
                return Ok(fit);
            }
        }
        let loaded = Arc::new(Self::from_bytes(&label, &bytes)?);
        {
            let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            guard.retain(|(k, _)| *k != key);
            while guard.len() >= 2 {
                guard.remove(0);
            }
            guard.push((key, Arc::clone(&loaded)));
        }
        Ok(loaded)
    }

    /// Like [`Self::load_default`], cached by exact full-file content digest
    /// `(len, sha256)` so repeated solver builds skip reparsing JSON while
    /// same-size same-mtime replacements never serve stale weights.
    pub(crate) fn load_default_shared() -> Result<Arc<RealizationFit>, String> {
        use std::path::Path;

        if let Ok(p) = std::env::var("REALIZATION_FIT") {
            return Self::load_path_shared(Path::new(&p));
        }
        Self::load_path_shared(Path::new("cache/realization_fit.json"))
            .or_else(|_| Self::load_path_shared(Path::new("../../cache/realization_fit.json")))
    }

    fn spr_bucket(&self, spr: f64) -> usize {
        for (i, e) in self.spr_edges.iter().enumerate() {
            if spr < *e {
                return i;
            }
        }
        self.spr_edges.len()
    }

    /// Class-independent context multiplier for one seat at a terminal.
    /// KEPT FOR ANALYSIS ONLY — see the engine note: initiative/range-eq
    /// are equilibrium correlates and must not feed back into optimization
    /// (the solver learns to buy the aggressor premium).
    pub fn seat_mult(&self, pos_frac: f32, spr: f64, range_eq: f32, init: f32) -> f32 {
        let m = self.c0
            + self.b_pos * pos_frac
            + self.b_spr[self.spr_bucket(spr)]
            + self.b_range_eq * (range_eq - 0.5)
            + self.b_init * init;
        m.clamp(self.mult_clip.0, self.mult_clip.1)
    }

    /// Full R for class k given a seat multiplier (analysis path).
    pub fn eval(&self, seat_mult: f32, k: usize) -> f32 {
        (self.class_base[k] * seat_mult).clamp(self.clip.0, self.clip.1)
    }

    /// Engine path: measured class base x an externally supplied (causally
    /// sane) positional weight, clipped.
    pub fn class_r(&self, k: usize, pos_weight: f64) -> f64 {
        (self.class_base[k] as f64 * pos_weight).clamp(self.clip.0 as f64, self.clip.1 as f64)
    }

    /// Pairwise relative scores, not a recovered rake-free postflop solve.
    /// Opposite orientations are complements, so every matched pair divides
    /// one pot. A common scale (including a common rake drain) cancels.
    pub fn balanced_share(&self, eq: f32, hero: usize, villain: usize, oop: bool) -> f32 {
        let eq = if hero == villain { 0.5 } else { eq };
        if !oop {
            return 1.0 - self.balanced_share(1.0 - eq, villain, hero, true);
        }
        let a = eq as f64 * self.class_base[hero] as f64 * 0.92;
        let b = (1.0 - eq as f64) * self.class_base[villain] as f64 * 1.08;
        (a / (a + b).max(1e-12)) as f32
    }

    /// Measured per-class realization (169 entries) — the GPU engine uploads
    /// this table and applies `class_r` on-device.
    pub fn class_base(&self) -> &[f32] {
        &self.class_base
    }

    /// (lo, hi) clip applied to the final R.
    pub fn clip(&self) -> (f32, f32) {
        self.clip
    }
}

/// Cold-facing-a-3-bet policy: continue only with the hands the player
/// would 3-bet a single raise with (the VS RAISE raising + jamming slice),
/// and among those split raise vs call the way his VS 3-BET+ policy does.
fn cold_vs_3bet_policy(vs_raise: &BucketPolicy, vs_3bet: &BucketPolicy) -> BucketPolicy {
    let mut out = BucketPolicy {
        raise_multiples: Vec::new(),
        raise_sizes: Vec::new(),
        call: vec![0.0; NUM_CLASSES],
        raise: vec![0.0; NUM_CLASSES],
        jam: vec![0.0; NUM_CLASSES],
        raise_size: vs_3bet.raise_size.clone(),
    };
    for h in 0..NUM_CLASSES {
        let g = |v: &Vec<f32>| v.get(h).copied().unwrap_or(0.0).max(0.0);
        let entered = (g(&vs_raise.raise) + g(&vs_raise.jam)).min(1.0);
        let (c3, r3, j3) = (g(&vs_3bet.call), g(&vs_3bet.raise), g(&vs_3bet.jam));
        let tot = c3 + r3 + j3;
        let (rs, js) = if tot > 1e-9 {
            (r3 / tot, j3 / tot)
        } else {
            (0.0, 0.0)
        };
        out.raise[h] = entered * rs;
        out.jam[h] = entered * js;
        out.call[h] = entered * (1.0 - rs - js).max(0.0);
    }
    out
}

pub(crate) fn compute_subtree_actors(nodes: &[PNode], children: &[u32]) -> Vec<u32> {
    let mut mask = vec![0u32; nodes.len()];
    for u in (0..nodes.len()).rev() {
        let nd = &nodes[u];
        if nd.kind == KIND_ACTION {
            let mut m = 1u32 << (nd.actor as u32);
            let cs = nd.child_start as usize;
            for a in 0..nd.actions.len() {
                m |= mask[children[cs + a] as usize];
            }
            mask[u] = m;
        }
    }
    mask
}

fn bucket_of(st: &BuildState) -> u8 {
    match (st.raises, st.limpers, st.callers) {
        (0, 0, _) => BUCKET_UNOPENED,
        (0, _, _) => BUCKET_VS_LIMPS,
        (1, _, 0) => BUCKET_VS_RAISE,
        (1, _, _) => BUCKET_SQUEEZE,
        _ => BUCKET_VS_3BET,
    }
}

/// Shared-write arena for the parallel traversal. Writes are lock-free and
/// sound because concurrently-processed subtrees are disjoint: every action
/// node belongs to exactly one subtree of the parallel fan-out, so its
/// regret/strategy block is touched by exactly one thread, and reads never
/// cross into a sibling's subtree during the parallel section.
pub(crate) enum Arena {
    Heap(Box<[UnsafeCell<f32>]>),
    File(memmap2::MmapRaw),
}
unsafe impl Sync for Arena {}
impl Arena {
    fn new(n: usize) -> Self {
        // SAFETY: UnsafeCell<f32> has f32's layout and zero bits mean +0.0.
        Self::Heap(unsafe { Box::new_zeroed_slice(n).assume_init() })
    }

    fn training(n: usize, on_disk: bool) -> Result<Self, String> {
        if !on_disk {
            return Ok(Self::new(n));
        }
        // A sparse set_len can fail with SIGBUS on a later update. Write and
        // sync the zeros before mapping, so insufficient space fails the build.
        let bytes = n * size_of::<f32>(); // checked by reserve_tree
        let map = || -> std::io::Result<_> {
            use std::io::Write;
            let mut file = tempfile::tempfile()?;
            const ZERO: &[u8] = &[0; 256 * 1024];
            for i in (0..bytes).step_by(ZERO.len()) {
                file.write_all(&ZERO[..ZERO.len().min(bytes - i)])?;
            }
            file.sync_data()?;
            memmap2::MmapRaw::map_raw(&file)
        };
        let map = map().map_err(|e| format!("preflop temporary table ({bytes} bytes): {e}"))?;
        if map.len() != bytes || !map.as_mut_ptr().cast::<f32>().is_aligned() {
            return Err("invalid preflop table mapping".into());
        }
        Ok(Self::File(map))
    }

    // Both owners keep a stable, aligned allocation. The anonymous temporary
    // file has no other users; the mapping retains its storage until drop.
    #[inline]
    fn parts(&self) -> (*mut f32, usize) {
        match self {
            Self::Heap(cells) => (cells.as_ptr().cast_mut().cast(), cells.len()),
            Self::File(map) => (map.as_mut_ptr().cast(), map.len() / size_of::<f32>()),
        }
    }
    #[inline]
    unsafe fn block(&self, offset: usize, count: usize) -> &[f32] {
        let (ptr, len) = self.parts();
        assert!(offset <= len && count <= len - offset);
        std::slice::from_raw_parts(ptr.add(offset), count)
    }
    #[inline]
    unsafe fn slice(&self) -> &[f32] {
        let (ptr, len) = self.parts();
        std::slice::from_raw_parts(ptr, len)
    }
    #[allow(clippy::mut_from_ref)]
    #[inline]
    unsafe fn slice_mut(&self) -> &mut [f32] {
        let (ptr, len) = self.parts();
        std::slice::from_raw_parts_mut(ptr, len)
    }
    #[inline]
    unsafe fn add(&self, i: usize, v: f32) {
        let (ptr, len) = self.parts();
        assert!(i < len);
        *ptr.add(i) += v;
    }
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.parts().1 == 0
    }
    #[inline]
    pub(crate) fn heap_bytes(&self) -> u64 {
        match self {
            Self::Heap(cells) => (cells.len() as u64).saturating_mul(size_of::<f32>() as u64),
            Self::File(_) => 0,
        }
    }
    #[inline]
    pub(crate) fn file_bytes(&self) -> u64 {
        match self {
            Self::Heap(_) => 0,
            Self::File(map) => map.len() as u64,
        }
    }
}
impl Default for Arena {
    fn default() -> Self {
        Self::new(0)
    }
}

/// Fan subtrees across threads down to this depth; below it recursion is
/// sequential (tasks get too small to be worth scheduling).
const PAR_DEPTH: u32 = 7;

/// Active fan-out depth adapted to the current Rayon thread pool size so low-core
/// runs keep deep contiguous DFS locality while wide pools still scale out.
#[inline]
pub(super) fn par_depth_limit() -> u32 {
    match rayon::current_num_threads() {
        0..=1 => 0,
        2 => 4,
        3..=4 => 5,
        5..=8 => 6,
        _ => PAR_DEPTH,
    }
}

/// True when every class takes the exact same positive power-of-two weight
/// (`1.0`, `0.5`, `0.25`, ...): multiplying by a power of two shifts only the
/// exponent bits, so the normalized distribution `r / sum(r)` is bit-identical
/// to the parent's.
#[inline]
pub(super) fn is_uniform_pow2_positive(slice: &[f32]) -> bool {
    let c0 = slice[0];
    c0 >= 1e-20 && (c0.to_bits() & 0x007f_ffff) == 0 && slice.iter().all(|&x| x == c0)
}
/// Regret-based pruning (Brown & Sandholm lineage): zero-mass actions'
/// subtrees are skipped. The traverser's own dead actions still get a full
/// refresh pass every PRUNE_REFRESH iterations so they can revive (DCFR's
/// beta=0 decays their negative regrets toward zero in the meantime).
const PRUNE_REFRESH: u32 = 8;
const PRUNE_WARMUP: u32 = 32;

/// The hero's pre-hero arena blocks (regrets + strategy sums) and the table's
/// iteration count, taken on hero entry so that leaving hero mode — or
/// switching to another hero — puts the seat back on its SOLVED table
/// strategy instead of the max-exploit line it learned while hero.
#[derive(Clone)]
pub(crate) struct HeroBackup {
    pub(crate) seat: usize,
    pub(crate) iteration: u32,
    pub(crate) regrets: Vec<f32>,
    pub(crate) sums: Vec<f32>,
}

#[cfg(test)]
std::thread_local! {
    static MULTIWAY_SHARES_RNR_BOUNTY_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub struct PreflopSolver {
    pub cfg: PreflopConfig,
    pub eq: Arc<EquityTable>,
    pub nodes: Vec<PNode>,
    children: Vec<u32>,
    pub n: usize,
    regrets: Arena,
    strat_sum: Arena,
    compact: Option<compact_arena::CompactTables>,
    arena_len: usize,
    pub iteration: u32,
    /// Regret-based pruning of zero-mass learned action subtrees (`PREFLOP_PRUNE=0`
    /// disables; tests that mirror traversals bit-for-bit turn it off, and so does
    /// the learned realization unless `PREFLOP_PRUNE` is set: see `install_leaf_net`).
    /// Zero-mass actions of a `forced_sigma` node are still skipped from iteration 0
    /// (except in own unconstrained best-response `mode == 2`).
    pub prune: bool,
    /// Loaded for calibrated or balanced; fallbacks preserve each model's semantics.
    pub fit: Option<Arc<RealizationFit>>,
    /// Frozen seats play their current average strategy and stop adapting.
    pub seat_frozen: Vec<bool>,
    /// Ruled seats play their profile in covered buckets.
    pub seat_profiles: Vec<Option<SeatProfile>>,
    /// Hero seat while hero mode is on. The hero is exempt from its own
    /// seat profile (a fully-ruled hero could never learn an exploit).
    pub hero: Option<usize>,
    /// Frozen flags as they were before hero mode, restored on exit.
    pre_hero_frozen: Option<Vec<bool>>,
    /// The hero's pre-hero arena blocks, taken on hero entry and restored
    /// on hero exit / hero switch (see `set_hero`).
    hero_backup: Option<HeroBackup>,
    /// Spot-specific locks: node -> exact sigma (na x 169).
    point_locks: std::collections::HashMap<u32, Vec<f32>>,
    /// Non-empty when "calibrated" was requested but the fit could not be
    /// loaded and the engine priced leaves with the static model instead —
    /// surfaced through /api/preflop/status so the downgrade is never silent.
    pub realization_note: String,
    pub(crate) multiway: Option<Arc<multiway::CoupledDeck>>,
    /// Jointly dealt 3-way showdown table (three_way_table_v1): replaces the
    /// coupled model in pots with exactly three seats.
    pub(crate) three_way: Option<Arc<three_way::ThreeWayTable>>,
    /// Per-terminal prize changes when the game has ICM payouts.
    pub(crate) icm: Option<Arc<icm::IcmTables>>,
    /// Cooperative stop for long traversals: checked at the parallel
    /// fan-out nodes (depth < PAR_DEPTH), so a stop request aborts a pass
    /// within a fraction of an iteration instead of after a whole one.
    /// Once observed, the rest of that pass writes nothing (see `traverse`).
    stop_flag: Option<Arc<AtomicBool>>,
    /// Reuses inference across identical contexts without a 169-vector per node.
    /// Hard cap is 16,384 entries (33 MB vector payload); overflow stays correct
    /// by computing an uncached prediction. Old profiles allocate no entries.
    contextual_cache:
        std::sync::RwLock<std::collections::HashMap<ContextualKey, Arc<BucketPolicy>>>,
    /// "Trust the read" in hero mode (see rnr.rs); None = plain hero mode.
    pub(crate) trust: Option<f32>,
    /// The free types' arenas while the dial is active.
    pub(crate) pf_free: Option<Box<rnr::PfFree>>,
    /// Bumped when a new trust level restarts the hero's average (the GPU
    /// engine follows it).
    pub(crate) trust_epoch: u32,
    /// The learned flop correction under realization "leafnet".
    pub(crate) leaf: Option<Box<leaf_model::LeafState>>,
    /// The three-player leaf net's state (leaf3.rs); None unless the game
    /// names a net (`leaf_net_3p`) or the research switch LEAF_NET_3P does.
    pub(crate) leaf3: Option<Box<leaf3::Leaf3State>>,
    /// Pairwise balanced-model shares, filled on first use (see balanced_tables).
    balanced_cache: std::sync::OnceLock<Arc<BalancedTables>>,
    /// Per-node cache of paired joint all-in payoffs at closing ICM/PKO nodes,
    /// shared between `iterate()` (DCFR training) and `action_values()`.
    pub(crate) closing_cache:
        std::sync::Mutex<std::collections::HashMap<usize, joint_allin::ClosingNodeCache>>,
    /// Optional `(node_idx, optional_hero_class)` focus for paired joint all-in
    /// evaluation during `iterate()` / checkpoint / RNR traversals.
    pub(crate) closing_focus: Option<(usize, Option<usize>)>,
    /// Strict ancestor `(node_idx, taken_action_idx)` chain from root `0` to
    /// `closing_focus.0`; used for off-path pruning ONLY when all strict ancestors are fixed.
    pub(crate) closing_focus_path: Vec<(usize, usize)>,
    /// Bitmask of seats owning at least one `KIND_ACTION` node in each node's subtree.
    pub(crate) subtree_actors: Vec<u32>,
    /// Optional CPU rotating sample window for 3+ way learning passes,
    /// mirroring `gpu/sample_rotation.rs` (`(samples, seed, active)`).
    /// Evaluation paths (`action_values`, `node_view`, `gaps_and_evs`, `evs`)
    /// always use all `multiway::SAMPLES` (1,024) canonical deals.
    pub(crate) sample_rotation: Option<(u32, u64, bool)>,
}

/// The balanced model's pairwise shares for every class pair: the
/// symmetrized raw equity, and the relative share for hero out of position
/// and in position. Exactly the values chip_terminal_value used to compute
/// pair by pair, kept by opponent class, `[j * 169 + h]`, as the terminal
/// pricing reads them (pairwise.rs).
pub(crate) struct BalancedTables {
    pub raw_t: Vec<f32>,
    pub rel_t: [Vec<f32>; 2],
}

#[derive(PartialEq, Eq, Hash)]
struct ContextualKey {
    seat: u8,
    entry: contextual::Entry,
    depth: bool,
    pot: u64,
    invested: u64,
    faced: u64,
    stack: u64,
}

impl PreflopSolver {
    pub(super) fn balanced_raw_equity(&self, h: usize, j: usize) -> f32 {
        // Sampling noise must not create/destroy chips, including identical classes.
        if h == j {
            0.5
        } else {
            0.5 * (self.eq.eq(h, j) + (1.0 - self.eq.eq(j, h)))
        }
    }
    /// The balanced pairwise tables, computed once per solver.
    pub(crate) fn balanced_tables(&self) -> &BalancedTables {
        self.balanced_cache.get_or_init(|| {
            let mut raw = vec![0f32; NUM_CLASSES * NUM_CLASSES];
            let mut rel = [raw.clone(), raw.clone()];
            for h in 0..NUM_CLASSES {
                for j in 0..NUM_CLASSES {
                    let eq = self.balanced_raw_equity(h, j);
                    raw[h * NUM_CLASSES + j] = eq;
                    for (side, oop) in [(0, true), (1, false)] {
                        rel[side][h * NUM_CLASSES + j] = self
                            .fit
                            .as_ref()
                            .map_or(eq, |f| f.balanced_share(eq, h, j, oop));
                    }
                }
            }
            let raw_t = pairwise::transposed(&raw);
            let rel_t = [pairwise::transposed(&rel[0]), pairwise::transposed(&rel[1])];
            Arc::new(BalancedTables { raw_t, rel_t })
        })
    }
    /// Heads-up flop leaf values under this solver's realization model, for
    /// scoring the model against solved flops (datagen go/no-go). `ranges[0]`
    /// is out of position. Both players have put `pot / 2` in and have
    /// `behind` left; ranges are per-class frequencies (0..1), as in datagen
    /// examples. Returns each class's value as a fraction of the pot
    /// (pot-share convention, as in datagen examples) per player, out of
    /// position first. Only for a plain two-seat game without ICM.
    pub fn hu_leaf_values(
        &mut self,
        ranges: [&[f32]; 2],
        pot: f64,
        behind: f64,
        rake_pct: f64,
        rake_cap: f64,
    ) -> Result<[Vec<f32>; 2], String> {
        if self.n != 2 || self.icm.is_some() {
            return Err("hu_leaf_values needs a plain two-seat game".into());
        }
        let saved = (
            self.cfg.stack,
            self.cfg.stacks.take(),
            self.cfg.rake_pct,
            self.cfg.rake_cap,
        );
        // both players are given the same chips: no big blind ante here
        let bb_ante = std::mem::take(&mut self.cfg.bb_ante);
        self.cfg.stack = pot / 2.0 + behind - self.cfg.ante;
        self.cfg.rake_pct = rake_pct;
        self.cfg.rake_cap = rake_cap;
        let order = self.postflop_order();
        let (oop, ip) = (order[0], order[1]);
        let live = 0b11u32;
        let invested = ThinSeats::from_slice(&[pot / 2.0; 2]);
        let node = PNode {
            kind: KIND_POT_SHARE,
            actor: 0,
            actions: Box::default(),
            child_start: 0,
            pot,
            r: ThinSeats::from_slice(&self.realization_weights(live, &invested, pot)),
            invested,
            live,
            winner: 0,
            data_off: 0,
            aggressor: 255,
            posf: ThinSeats::from_slice(&self.pos_fracs(live)),
            bucket: 0,
            raises: 0,
            raised: 0,
            side_pots: ThinSidePots::default(),
        };
        let mut reaches = vec![Vec::new(), Vec::new()];
        for (seat, range) in [(oop, ranges[0]), (ip, ranges[1])] {
            // range weights are per-class frequencies; reaches are combo mass
            let mass: f32 = range
                .iter()
                .enumerate()
                .map(|(k, w)| w * class_prob(k))
                .sum();
            if range.len() != NUM_CLASSES
                || mass.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
            {
                (
                    self.cfg.stack,
                    self.cfg.stacks,
                    self.cfg.rake_pct,
                    self.cfg.rake_cap,
                ) = saved;
                self.cfg.bb_ante = bb_ante;
                return Err("each range needs 169 weights with positive mass".into());
            }
            reaches[seat] = range
                .iter()
                .enumerate()
                .map(|(k, w)| w * class_prob(k) / mass)
                .collect();
        }
        self.nodes.push(node);
        let idx = self.nodes.len() - 1;
        let mut out = [vec![0f32; NUM_CLASSES], vec![0f32; NUM_CLASSES]];
        for (k, seat) in [oop, ip].into_iter().enumerate() {
            let mut v = [0f32; NUM_CLASSES];
            self.terminal_value(idx, seat, &reaches, &mut v);
            for h in 0..NUM_CLASSES {
                out[k][h] = ((v[h] as f64 + pot / 2.0) / pot) as f32;
            }
        }
        self.nodes.pop();
        self.cfg.bb_ante = bb_ante;
        (
            self.cfg.stack,
            self.cfg.stacks,
            self.cfg.rake_pct,
            self.cfg.rake_cap,
        ) = saved;
        Ok(out)
    }

    /// Tables beyond the GPU's u32 indexing range use anonymous temporary
    /// files instead of committed heap. Allow 8 bytes per arena entry on the
    /// temporary volume. Admission accounts for tree memory, ICM, resident
    /// file pages, other required allocations, and temporary disk space.
    pub fn new(cfg: PreflopConfig, eq: Arc<EquityTable>) -> Result<Self, String> {
        let policy = AdmissionPolicy::from_host();
        let n = validate(&cfg)?;
        let profile = MemoryProfile::for_config(&cfg, n);
        let est = count_tree(&cfg, n, false, policy.walk_cap(profile));
        let storage = est.select_storage(profile, &policy);
        Self::with_exact_storage_policy_from_est(cfg, eq, n, profile, est, storage, &policy)
    }

    #[cfg(test)]
    pub(crate) fn with_storage(
        cfg: PreflopConfig,
        eq: Arc<EquityTable>,
        use_disk: impl FnOnce(&TreeEstimate) -> bool,
    ) -> Result<Self, String> {
        let policy = AdmissionPolicy::from_host();
        Self::with_storage_policy(cfg, eq, use_disk, &policy)
    }

    #[cfg(test)]
    pub(crate) fn new_compact_for_test(
        cfg: PreflopConfig,
        eq: Arc<EquityTable>,
        on_disk: bool,
    ) -> Result<Self, String> {
        let policy = AdmissionPolicy::from_host();
        Self::with_exact_storage_policy(
            cfg,
            eq,
            if on_disk {
                TableStorage::CompactFile
            } else {
                TableStorage::CompactHeap
            },
            &policy,
        )
    }

    #[cfg(test)]
    fn with_storage_policy(
        cfg: PreflopConfig,
        eq: Arc<EquityTable>,
        use_disk: impl FnOnce(&TreeEstimate) -> bool,
        policy: &AdmissionPolicy,
    ) -> Result<Self, String> {
        let n = validate(&cfg)?;
        let profile = MemoryProfile::for_config(&cfg, n);
        let est = count_tree(&cfg, n, false, policy.walk_cap(profile));
        let storage = if use_disk(&est) {
            TableStorage::File
        } else {
            TableStorage::Heap
        };
        Self::with_exact_storage_policy_from_est(cfg, eq, n, profile, est, storage, policy)
    }

    #[cfg(test)]
    fn with_exact_storage_policy(
        cfg: PreflopConfig,
        eq: Arc<EquityTable>,
        storage: TableStorage,
        policy: &AdmissionPolicy,
    ) -> Result<Self, String> {
        let n = validate(&cfg)?;
        let profile = MemoryProfile::for_config(&cfg, n);
        let est = count_tree(&cfg, n, false, policy.walk_cap(profile));
        Self::with_exact_storage_policy_from_est(cfg, eq, n, profile, est, storage, policy)
    }

    fn with_exact_storage_policy_from_est(
        cfg: PreflopConfig,
        eq: Arc<EquityTable>,
        n: usize,
        profile: MemoryProfile,
        est: TreeEstimate,
        storage: TableStorage,
        policy: &AdmissionPolicy,
    ) -> Result<Self, String> {
        let mut realization_note = String::new();
        let fit = if cfg.realization == "calibrated" || balanced_family(&cfg.realization) {
            match RealizationFit::load_default_shared() {
                Ok(f) => Some(f),
                Err(e) => {
                    realization_note =
                        format!("realization fit unavailable ({e}) — balanced uses raw equity; legacy calibrated uses positional values");
                    eprintln!("{realization_note}");
                    None
                }
            }
        } else {
            None
        };
        let (nodes, children, plan) = est.reserve_tree_with(storage, profile, policy)?;
        let mut s = PreflopSolver {
            cfg,
            eq,
            nodes,
            children,
            n,
            regrets: Arena::new(0),
            strat_sum: Arena::new(0),
            compact: None,
            arena_len: 0,
            iteration: 0,
            prune: std::env::var("PREFLOP_PRUNE")
                .map(|v| v != "0")
                .unwrap_or(true),
            fit,
            seat_frozen: vec![false; n],
            seat_profiles: vec![None; n],
            hero: None,
            pre_hero_frozen: None,
            hero_backup: None,
            point_locks: std::collections::HashMap::new(),
            realization_note,
            multiway: Some(multiway::CoupledDeck::shared()),
            three_way: None,
            icm: None,
            stop_flag: None,
            contextual_cache: Default::default(),
            trust: None,
            pf_free: None,
            trust_epoch: 0,
            leaf: None,
            leaf3: None,
            balanced_cache: Default::default(),
            closing_cache: Default::default(),
            closing_focus: None,
            closing_focus_path: Vec::new(),
            subtree_actors: Vec::new(),
            sample_rotation: None,
        };
        let init = root_state(&s.cfg, n);
        let mut cache = BuildCache::new(n, est.nodes);
        let root_inv = cache.intern_invested(&init.invested);
        // limits sampled once — reading /proc/meminfo per action node costs
        // seconds on large builds
        s.build(
            init,
            root_inv,
            &mut cache,
            plan.node_limit,
            plan.heap_arena_limit_mb,
        )?;
        drop(cache);
        s.subtree_actors = compute_subtree_actors(&s.nodes, &s.children);
        if let Some(icm) = s.cfg.icm.clone() {
            s.icm = Some(Arc::new(icm::IcmTables::build(&s, &icm)));
        }
        if s.cfg.realization == "leafnet" {
            s.install_leaf_model()?;
            s.install_leaf3()?;
        }
        if let Some(leaf) = &s.leaf {
            debug_assert_eq!(est.gpu.leaf_terminals as usize, leaf.nodes.len());
        }
        if let Some(leaf3) = &s.leaf3 {
            debug_assert_eq!(est.gpu.leaf3_terminals as usize, leaf3.nodes.len());
        }
        debug_assert_eq!(est.arena_len, s.arena_len as u64);
        match plan.storage {
            TableStorage::Heap => {
                s.regrets = Arena::training(s.arena_len, false)?;
                s.strat_sum = Arena::training(s.arena_len, false)?;
            }
            TableStorage::File => {
                s.regrets = Arena::training(s.arena_len, true)?;
                s.strat_sum = Arena::training(s.arena_len, true)?;
            }
            TableStorage::CompactHeap => {
                s.compact = Some(compact_arena::CompactTables::new(&mut s.nodes, false)?);
            }
            TableStorage::CompactFile => {
                s.compact = Some(compact_arena::CompactTables::new(&mut s.nodes, true)?);
            }
        }
        Ok(s)
    }

    /// Learn on a rotating deterministic share of the 1,024 canonical multiway
    /// deals during `iterate()` / `try_iterate()`, matching the GPU server's
    /// `sample_rotation` schedule (`samples` must be a multiple of 32 in `32..1024`).
    /// Evaluation paths (`evs`, `gaps_and_evs`, `action_values`, `node_view`)
    /// always evaluate all 1,024 deals.
    pub fn learn_on_samples(&mut self, samples: u32, seed: u64) -> Result<(), String> {
        let s = samples as usize;
        if s == 0 || s >= multiway::SAMPLES || !s.is_multiple_of(multiway::ROTATION_WINDOW_STEP) {
            return Err(format!(
                "sample rotation takes whole steps of {} samples in 32..{}, not {samples}",
                multiway::ROTATION_WINDOW_STEP,
                multiway::SAMPLES
            ));
        }
        self.sample_rotation = Some((samples, seed, true));
        Ok(())
    }

    /// Enable or disable an installed CPU sample rotation without losing its
    /// configured `(samples, seed)`.
    pub fn set_rotating(&mut self, on: bool) {
        if let Some(rot) = self.sample_rotation.as_mut() {
            rot.2 = on;
        }
    }

    /// Active multiway sample count used during learning passes (1,024 when full).
    pub fn learning_samples(&self) -> u32 {
        match self.sample_rotation {
            Some((samples, _, true)) => samples,
            _ => multiway::SAMPLES as u32,
        }
    }

    /// Versioned payoff identity; old saves retain their original model.
    pub fn multiway_equity_model(&self) -> &'static str {
        if self.three_way.is_some() {
            three_way::MODEL
        } else if self.multiway.is_some() {
            multiway::MODEL
        } else {
            "legacy_product"
        }
    }

    /// Only change payoffs before learning. Saved arenas must never be resumed
    /// against a different terminal game.
    pub fn set_multiway_equity_model(&mut self, model: &str) -> Result<(), String> {
        if model != "legacy_product" && model != multiway::MODEL && model != three_way::MODEL {
            return Err(format!("unsupported multiway equity model: {model}"));
        }
        if model == self.multiway_equity_model() {
            return Ok(());
        }
        if self.iteration != 0 {
            return Err("rebuild the game before changing its multiway equity model".into());
        }
        if model == "legacy_product" {
            // the net's correction is added to the multiway model's check-down
            if self.cfg.leaf_net_3p.is_some() {
                return Err(
                    "a game with the three-player leaf net cannot use the legacy multiway model"
                        .into(),
                );
            }
            self.leaf3 = None;
        }
        self.multiway = if model == "legacy_product" {
            None
        } else {
            Some(multiway::CoupledDeck::shared())
        };
        self.three_way = if model == three_way::MODEL {
            Some(three_way::ThreeWayTable::shared())
        } else {
            None
        };
        Ok(())
    }

    /// three_way_table_v1 with a specific table (tests and research use
    /// coarse ones; the production table comes from the cache).
    pub fn set_three_way_table(
        &mut self,
        table: Arc<three_way::ThreeWayTable>,
    ) -> Result<(), String> {
        if self.iteration != 0 {
            return Err("rebuild the game before changing its multiway equity model".into());
        }
        self.multiway = Some(multiway::CoupledDeck::shared());
        self.three_way = Some(table);
        Ok(())
    }

    /// Showdown shares against normalized opponents in a pot with 3+ seats.
    fn multiway_shares(
        &self,
        model: &multiway::CoupledDeck,
        opponents: &[Vec<f32>],
    ) -> [f64; NUM_CLASSES] {
        #[cfg(test)]
        if self.rnr_active().is_some() && self.cfg.has_bounties() {
            MULTIWAY_SHARES_RNR_BOUNTY_HITS.with(|c| c.set(c.get() + 1));
        }
        match (&self.three_way, opponents) {
            (Some(table), [a, b]) => table.shares(a, b),
            _ => model.equities(opponents),
        }
    }

    /// Cached multiway showdown shares used inside tree traversals.
    pub(super) fn multiway_shares_cached(
        &self,
        scratch: &mut multiway::TraverseScratch,
        opp_seats: &[usize],
        reaches: &[Vec<f32>],
        keys: &multiway::ReachKeys,
    ) -> [f64; NUM_CLASSES] {
        #[cfg(test)]
        if self.rnr_active().is_some() && self.cfg.has_bounties() {
            MULTIWAY_SHARES_RNR_BOUNTY_HITS.with(|c| c.set(c.get() + 1));
        }
        let packed = multiway::PackedDeck::shared_ref();
        scratch.multiway_equities(packed, opp_seats, reaches, keys)
    }

    #[cfg(test)]
    pub(crate) fn reset_multiway_rnr_bounty_hits() {
        MULTIWAY_SHARES_RNR_BOUNTY_HITS.with(|c| c.set(0));
    }

    #[cfg(test)]
    pub(crate) fn take_multiway_rnr_bounty_hits() -> u64 {
        MULTIWAY_SHARES_RNR_BOUNTY_HITS.with(|c| c.replace(0))
    }

    /// Postflop acting order: seats with posts first (SB before BB by post
    /// size), then the rest in seat order (matches standard table layouts).
    /// Heads-up is the exception: the SB IS the button and acts LAST
    /// postflop, so the BB is OOP.
    pub fn postflop_order(&self) -> Vec<usize> {
        self.cfg.postflop_order()
    }

    fn live_count(&self, live: u32) -> usize {
        live.count_ones() as usize
    }

    /// Postflop acting order per live seat as a fraction in [-0.5, +0.5]
    /// (first to act = -0.5, last = +0.5; dead seats 0).
    fn pos_fracs(&self, live: u32) -> Vec<f32> {
        let mut out = vec![0f32; self.n];
        let order = self.postflop_order();
        let live_order: Vec<usize> = order
            .iter()
            .cloned()
            .filter(|&i| live & (1 << i) != 0)
            .collect();
        let m = live_order.len().max(1);
        for (rank, &seat) in live_order.iter().enumerate() {
            out[seat] = if m < 2 {
                0.0
            } else {
                (rank as f64 / (m - 1) as f64 - 0.5) as f32
            };
        }
        out
    }

    fn realization_weights(&self, live: u32, invested: &[f64], pot: f64) -> Vec<f32> {
        let mut r = vec![0f32; self.n];
        let spr = {
            let mut min_left = f64::MAX;
            for (i, &inv) in invested.iter().enumerate() {
                if live & (1 << i) != 0 {
                    min_left = min_left.min(self.cfg.left(i, inv));
                }
            }
            (min_left / pot).max(0.0)
        };
        let order = self.postflop_order();
        let live_order: Vec<usize> = order
            .iter()
            .cloned()
            .filter(|&i| live & (1 << i) != 0)
            .collect();
        let m = live_order.len().max(1);
        for (rank, &seat) in live_order.iter().enumerate() {
            let w = if self.cfg.realization == "raw" || spr <= 1e-9 || m < 2 {
                1.0
            } else {
                // positional skew: last to act (IP) over-realizes, first
                // under-realizes; grows with SPR, saturating at 8.
                let frac = rank as f64 / (m - 1) as f64 - 0.5; // -0.5 .. +0.5
                1.0 + 0.16 * frac * (spr.min(8.0) / 8.0)
            };
            r[seat] = w as f32;
        }
        r
    }

    fn next_actor(&self, st: &BuildState) -> Option<usize> {
        next_actor_of(&self.cfg, self.n, st)
    }

    fn build(
        &mut self,
        st: BuildState,
        invested_arc: ThinSeats<f64>,
        cache: &mut BuildCache,
        lim_nodes: u64,
        heap_lim_mb: Option<f64>,
    ) -> Result<u32, String> {
        let live = ((1u32 << self.n) - 1) & !st.folded;
        let pot = pot_of(&self.cfg, &st.invested);

        // fold-win terminal
        if self.live_count(live) == 1 {
            let winner = live.trailing_zeros() as u8;
            let idx = self.nodes.len() as u32;
            self.nodes.push(PNode {
                kind: KIND_FOLD_WIN,
                actor: winner,
                actions: Box::default(),
                child_start: 0,
                pot,
                invested: invested_arc,
                live,
                winner,
                r: cache.empty_f32.clone(),
                data_off: 0,
                aggressor: st.aggressor,
                posf: cache.empty_f32.clone(),
                bucket: 0,
                raises: st.raises,
                raised: st.raised,
                side_pots: ThinSidePots::default(),
            });
            return Ok(idx);
        }

        // action closed -> flop / showdown terminal
        let Some(actor) = self.next_actor(&st) else {
            let idx = self.nodes.len() as u32;
            let (invested, pot, side_pots) = match settle_pots(&self.cfg, &st.invested, live) {
                Some((inv, side_pots)) => {
                    let pot = pot_of(&self.cfg, &inv);
                    (
                        cache.intern_invested(&inv),
                        pot,
                        ThinSidePots::from_vec(side_pots),
                    )
                }
                None => (invested_arc, pot, ThinSidePots::default()),
            };
            let r_vec = self.realization_weights(live, &invested, pot);
            let r = cache.intern_r(&r_vec);
            let posf = cache.posf(live, || self.pos_fracs(live));
            self.nodes.push(PNode {
                kind: KIND_POT_SHARE,
                actor: 0,
                actions: Box::default(),
                child_start: 0,
                pot,
                invested,
                live,
                winner: 0,
                r,
                data_off: 0,
                aggressor: st.aggressor,
                posf,
                bucket: 0,
                raises: st.raises,
                raised: st.raised,
                side_pots,
            });
            return Ok(idx);
        };

        let acts = legal_actions_of(&self.cfg, &st, actor).into_boxed_slice();
        let idx = self.nodes.len() as u32;
        let na = acts.len();
        self.nodes.push(PNode {
            kind: KIND_ACTION,
            actor: actor as u8,
            actions: acts,
            child_start: 0,
            pot,
            invested: invested_arc.clone(),
            live,
            winner: 0,
            r: cache.empty_f32.clone(),
            data_off: self.arena_len,
            aggressor: st.aggressor,
            posf: cache.empty_f32.clone(),
            bucket: bucket_of(&st),
            raises: st.raises,
            raised: st.raised,
            side_pots: ThinSidePots::default(),
        });
        self.arena_len += na * NUM_CLASSES;
        if self.nodes.len() as u64 > lim_nodes
            || heap_lim_mb.is_some_and(|lim_mb| (self.arena_len as f64 * 8.0 / 1e6) > lim_mb)
        {
            return Err("preflop tree too large; reduce sizes/raise cap or limps".into());
        }

        let mut kids: Vec<u32> = Vec::with_capacity(na);
        for a in 0..na {
            let act = self.nodes[idx as usize].actions[a];
            let ns = next_state_of(&self.cfg, self.n, &st, actor, &act);
            let child_inv = if act.kind == ActionKind::Fold
                || (act.kind == ActionKind::Check
                    && ns.invested[actor].to_bits() == st.invested[actor].to_bits())
            {
                invested_arc.clone()
            } else {
                cache.intern_invested(&ns.invested)
            };
            kids.push(self.build(ns, child_inv, cache, lim_nodes, heap_lim_mb)?);
        }
        let cs = self.children.len() as u32;
        self.children.extend(kids);
        self.nodes[idx as usize].child_start = cs;
        Ok(idx)
    }

    // ----- strategies -----

    fn current_strategy(&self, node: usize, sigma: &mut [f32]) {
        let nd = &self.nodes[node];
        let na = nd.actions.len();
        if let Some(c) = &self.compact {
            // SAFETY: read-only view; concurrent writers only touch other subtrees
            unsafe { c.current_strategy(nd.data_off, na, sigma) };
            return;
        }
        // SAFETY: read-only view; concurrent writers only touch other subtrees
        let regrets = unsafe { self.regrets.block(nd.data_off, na * NUM_CLASSES) };
        for h in 0..NUM_CLASSES {
            let mut sum = 0f32;
            for a in 0..na {
                sum += regrets[a * NUM_CLASSES + h].max(0.0);
            }
            if sum > 1e-12 {
                for a in 0..na {
                    sigma[a * NUM_CLASSES + h] = regrets[a * NUM_CLASSES + h].max(0.0) / sum;
                }
            } else {
                let u = 1.0 / na as f32;
                for a in 0..na {
                    sigma[a * NUM_CLASSES + h] = u;
                }
            }
        }
    }

    /// Exact sigma a node is forced to (point lock or seat profile), if any.
    /// The hero is exempt from its own PROFILE (not from point locks): hero
    /// mode computes the seat's free max-exploit line.
    pub(crate) fn forced_sigma(&self, node: usize) -> Option<Vec<f32>> {
        if !self.point_locks.is_empty() {
            if let Some(l) = self.point_locks.get(&(node as u32)) {
                return Some(l.clone());
            }
        }
        let nd = &self.nodes[node];
        if self.hero == Some(nd.actor as usize) {
            return None;
        }
        if let Some(prof) = &self.seat_profiles[nd.actor as usize] {
            if nd.bucket == BUCKET_VS_LIMPS {
                let free = nd.actions.iter().any(|a| a.kind == "check");
                let limpers = (0..self.n)
                    .filter(|&i| {
                        i != nd.actor as usize
                            && nd.invested[i] > self.cfg.posts[i] + self.cfg.ante_of(i) + 1e-9
                    })
                    .count()
                    .clamp(1, 3) as u8;
                if let Some(c) = prof.response.as_ref().and_then(|r| {
                    r.limp_contexts
                        .iter()
                        .find(|c| c.free_check == free && c.limpers == limpers)
                }) {
                    return Some(self.policy_sigma(node, &c.policy));
                }
            }
            if nd.bucket >= BUCKET_VS_RAISE
                && prof
                    .response
                    .as_ref()
                    .and_then(|r| r.adaptive_from)
                    .is_some_and(|f| {
                        self.faced_to(node) + 1e-9 >= self.cfg.stack_of(nd.actor as usize) * f
                    })
            {
                return None;
            }
            if nd.bucket == BUCKET_VS_3BET {
                if let Some(version) = prof
                    .response
                    .as_ref()
                    .and_then(|r| r.contextual_reraise.as_deref())
                {
                    if let Some(policy) = self.contextual_policy(node, version) {
                        let sizing = if self.is_cold(nd) {
                            prof.response
                                .as_ref()
                                .and_then(|r| r.cold_reraise.as_ref())
                                .or_else(|| prof.buckets[BUCKET_VS_3BET as usize].as_ref())
                        } else {
                            prof.buckets[BUCKET_VS_3BET as usize].as_ref()
                        };
                        return Some(self.policy_sigma_with_sizes(
                            node,
                            &policy,
                            sizing.unwrap_or(&policy),
                        ));
                    }
                }
            }
            // A seat that LIMPED (or called) and now faces a raise plays its
            // limp-defence policy — built over its limp range at the
            // after-limping continue rate — not the cold VS RAISE policy.
            if (nd.bucket == BUCKET_VS_RAISE || nd.bucket == BUCKET_SQUEEZE) && !self.is_cold(nd) {
                // Earlier limpers retain their investment even after folding.
                let behind = (0..self.n)
                    .filter(|&i| self.cfg.acts_before(i, nd.actor as usize))
                    .any(|i| nd.invested[i] > self.cfg.posts[i] + self.cfg.ante_of(i) + 1e-9);
                let ld = if behind {
                    prof.limp_defense.as_ref()
                } else {
                    prof.response
                        .as_ref()
                        .and_then(|r| r.limp_unopened.as_ref())
                        .or(prof.limp_defense.as_ref())
                };
                if let Some(ld) = ld {
                    return Some(self.raise_sigma(node, prof, "limp_defense", ld));
                }
            }
            // Size-banded VS_RAISE response: facing a single raise, the band
            // covering the CURRENT faced TO-amount supersedes the single
            // bucket policy (real pools tighten vs big opens; a size-blind
            // policy overvalues large hero sizes in max-exploit studies).
            // Squeeze and re-raise buckets keep their single policies.
            if nd.bucket == BUCKET_VS_RAISE {
                if let Some(bands) = prof.vs_raise_bands.as_ref().filter(|b| !b.is_empty()) {
                    let faced = self.faced_to(node);
                    let pol = bands
                        .iter()
                        .find(|(max_to, _)| faced <= *max_to + 1e-9)
                        .map(|(_, p)| p)
                        .unwrap_or(&bands[bands.len() - 1].1);
                    return Some(self.raise_sigma(node, prof, "raise", pol));
                }
            }
            if let Some(pol) = prof
                .buckets
                .get(nd.bucket as usize)
                .and_then(|b| b.as_ref())
            {
                // VS 3-BET+ is written for a player who RAISED and now faces a
                // re-raise ("1 - fold-to-3bet" of the hands he raised with).
                // A seat that has not put a chip in yet and faces a raise plus
                // a re-raise COLD must first have entered: gate the policy by
                // the hands he would 3-bet a single raise with. Applying the
                // flat continue rate to his whole starting range made a 40/30
                // player cold-call 3-bets with 70% of all hands.
                if nd.bucket == BUCKET_VS_3BET && self.is_cold(nd) {
                    if let Some(p) = prof.response.as_ref().and_then(|r| r.cold_reraise.as_ref()) {
                        return Some(self.raise_sigma(node, prof, "cold_reraise", p));
                    }
                    if let Some(vr) = prof
                        .buckets
                        .get(BUCKET_VS_RAISE as usize)
                        .and_then(|b| b.as_ref())
                    {
                        return Some(self.policy_sigma(node, &cold_vs_3bet_policy(vr, pol)));
                    }
                }
                let key = match nd.bucket {
                    BUCKET_VS_RAISE => "raise",
                    BUCKET_SQUEEZE => "squeeze",
                    BUCKET_VS_3BET => "reraise",
                    _ => "",
                };
                return Some(self.raise_sigma(node, prof, key, pol));
            }
        }
        None
    }

    /// `policy_sigma` for an answer to a raise: a profile that measured how the
    /// answer moves with the raiser's seat and the size plays the moved policy.
    fn raise_sigma(
        &self,
        node: usize,
        prof: &SeatProfile,
        key: &str,
        pol: &BucketPolicy,
    ) -> Vec<f32> {
        match self.raise_tilt(node, prof, key) {
            Some((table, spot)) => self.policy_sigma(node, &dataset::tilt(pol, table, &spot)),
            None => self.policy_sigma(node, pol),
        }
    }

    fn raise_tilt<'a>(
        &self,
        node: usize,
        prof: &'a SeatProfile,
        key: &str,
    ) -> Option<(&'a [f32], dataset::RaiseSpot)> {
        let table = prof.response.as_ref()?.raise_tilts.get(key)?;
        let nd = &self.nodes[node];
        let (seat, raiser) = (nd.actor as usize, nd.aggressor as usize);
        if raiser >= self.n {
            return None;
        }
        let own = self.cfg.stack_of(seat);
        let covers = (0..self.n)
            .filter(|&i| i != seat && nd.live & (1 << i) != 0)
            .map(|i| self.cfg.stack_of(i))
            .fold(0.0, f64::max);
        let spot = dataset::RaiseSpot {
            heads_up: self.n == 2,
            role: dataset::DatasetModel::role_of(&self.cfg, seat),
            raiser: dataset::DatasetModel::role_of(&self.cfg, raiser),
            faced: self.faced_to(node).min(own),
            effective: own.min(covers),
        };
        Some((table, spot))
    }

    /// The actor has put nothing in voluntarily yet (blind/ante only).
    fn is_cold(&self, nd: &PNode) -> bool {
        let a = nd.actor as usize;
        nd.invested[a] <= self.cfg.posts[a] + self.cfg.ante_of(a) + 1e-9
    }

    /// TO-amount (bb) the actor at `node` must call: the call action carries
    /// the build state's `to_call` verbatim. Fallback (a menu with no call
    /// can't occur at a VS_RAISE node, but stay total): the biggest live
    /// investment is the raiser's TO plus the dead ante.
    fn faced_to(&self, node: usize) -> f64 {
        let nd = &self.nodes[node];
        nd.actions
            .iter()
            .find(|a| a.kind == "call")
            .map(|a| a.to)
            .unwrap_or_else(|| {
                // the big blind's own ante is not part of what anyone bet
                (0..self.n)
                    .map(|i| nd.invested[i] - self.cfg.bb_extra(i))
                    .fold(0.0, f64::max)
                    - self.cfg.ante
            })
    }

    pub fn contextual_input(&self, node: usize) -> Option<contextual::ContextualInput> {
        let nd = self.nodes.get(node)?;
        if nd.kind != KIND_ACTION || nd.bucket != BUCKET_VS_3BET {
            return None;
        }
        Some(contextual::ContextualInput {
            entry: if nd.raised & (1 << nd.actor) != 0 {
                contextual::Entry::Raised
            } else if self.is_cold(nd) {
                contextual::Entry::Cold
            } else {
                contextual::Entry::Called
            },
            raises: nd.raises,
            pot: nd.pot,
            invested: nd.invested[nd.actor as usize] - self.cfg.ante_of(nd.actor as usize),
            to_call: self.faced_to(node),
        })
    }

    fn contextual_policy(&self, node: usize, version: &str) -> Option<Arc<BucketPolicy>> {
        // No note allocation on the traversal path, including unsupported games.
        if version != contextual::MODEL_ID || !contextual::is_supported(&self.cfg) {
            return None;
        }
        let input = self.contextual_input(node)?;
        let seat = self.nodes[node].actor;
        let key = ContextualKey {
            seat,
            entry: input.entry,
            depth: input.raises >= 3,
            pot: input.pot.to_bits(),
            invested: input.invested.to_bits(),
            faced: input.to_call.to_bits(),
            stack: self.cfg.stack_of(seat as usize).to_bits(),
        };
        if let Some(policy) = self.contextual_cache.read().unwrap().get(&key) {
            return Some(policy.clone());
        }
        let policy = Arc::new(
            contextual::predict(version, &self.cfg, seat as usize, &input)
                .ok()?
                .policy?,
        );
        let mut cache = self.contextual_cache.write().unwrap();
        if cache.len() < 16_384 {
            cache.entry(key).or_insert_with(|| policy.clone());
        }
        Some(policy)
    }

    /// Diagnostic count; profiles absent/outside source support consume no cache.
    pub fn contextual_cache_entries(&self) -> usize {
        self.contextual_cache.read().unwrap().len()
    }

    pub fn contextual_status(&self, node: usize) -> Option<contextual::ContextualStatus> {
        let nd = self.nodes.get(node)?;
        let profile = self.seat_profiles.get(nd.actor as usize)?.as_ref()?;
        let response = profile.response.as_ref()?;
        let version = response.contextual_reraise.as_ref()?;
        let context = self.contextual_input(node)?;
        let remaining = self.cfg.stack_of(nd.actor as usize) - context.invested;
        let call = (context.to_call - context.invested).min(remaining);
        let nominal_price = Some(call / (context.pot + call));
        let override_note = if self.point_locks.contains_key(&(node as u32)) {
            Some("Point lock takes precedence over the contextual model.".into())
        } else if self.hero == Some(nd.actor as usize) {
            Some(
                "Hero mode learns its response instead of using its contextual opponent model."
                    .into(),
            )
        } else if response
            .adaptive_from
            .is_some_and(|f| context.to_call + 1e-9 >= self.cfg.stack_of(nd.actor as usize) * f)
        {
            Some(format!("Adaptive response: faced amount is at least {:.0}% of stack; the solver learns this response instead of forcing the contextual model.",response.adaptive_from.unwrap()*100.0))
        } else {
            contextual::support_note(&self.cfg)
        };
        if let Some(note) = override_note {
            return Some(contextual::ContextualStatus {
                version: version.clone(),
                active: false,
                context,
                nominal_price,
                note,
            });
        }
        let prediction = contextual::predict(version, &self.cfg, nd.actor as usize, &context);
        let (active,note) = match prediction {
            Ok(p) => (p.policy.is_some(),p.note),
            Err(e) => (false,format!("Contextual prediction unavailable ({e}); using the saved non-contextual policy.")),
        };
        Some(contextual::ContextualStatus {
            version: version.clone(),
            active,
            context,
            nominal_price,
            note,
        })
    }

    /// Compile a bucket policy into this node's concrete action menu.
    fn policy_sigma(&self, node: usize, pol: &BucketPolicy) -> Vec<f32> {
        self.policy_sigma_with_sizes(node, pol, pol)
    }

    fn policy_sigma_with_sizes(
        &self,
        node: usize,
        pol: &BucketPolicy,
        sizing: &BucketPolicy,
    ) -> Vec<f32> {
        let nd = &self.nodes[node];
        let na = nd.actions.len();
        let (mut i_fold, mut i_pass, mut i_jam) = (None, None, None);
        let mut raises: Vec<(f64, usize)> = Vec::new();
        for (i, a) in nd.actions.iter().enumerate() {
            match a.kind.as_str() {
                "fold" => i_fold = Some(i),
                "check" | "call" => i_pass = Some(i),
                "raise" => raises.push((a.to, i)),
                _ => i_jam = Some(i),
            }
        }
        raises.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let i_raise = if raises.is_empty() {
            None
        } else if sizing.raise_size == "min" {
            Some(raises[0].1)
        } else {
            Some(raises[raises.len() - 1].1)
        };
        let mut raise_weights = vec![0.0f64; na];
        let multiples = !sizing.raise_multiples.is_empty();
        let samples = if multiples {
            &sizing.raise_multiples
        } else {
            &sizing.raise_sizes
        };
        if !raises.is_empty() && !samples.is_empty() {
            let previous = if multiples { self.faced_to(node) } else { 1.0 };
            for &(size, weight) in samples {
                let target = raises
                    .iter()
                    .min_by(|a, b| {
                        // Work in log space without multiplying potentially large
                        // finite amounts. Size samples never map directly to jams.
                        let distance = |to: f64| {
                            let ratio = (to / previous) / size;
                            if ratio.is_finite() && ratio > 0.0 {
                                ratio.ln().abs()
                            } else {
                                (to.ln() - size.ln() - previous.ln()).abs()
                            }
                        };
                        distance(a.0)
                            .total_cmp(&distance(b.0))
                            .then(a.0.total_cmp(&b.0))
                    })
                    .unwrap()
                    .1;
                raise_weights[target] += weight;
            }
            let total: f64 = raise_weights.iter().sum();
            for w in &mut raise_weights {
                *w /= total;
            }
        }
        let distributed_raise = raise_weights.iter().any(|w| *w > 0.0);
        let jam_t = i_jam.or(i_raise).or(i_pass).or(i_fold);
        let raise_t = i_raise.or(i_jam).or(i_pass).or(i_fold);
        let pass_t = i_pass.or(i_fold); // raise-or-fold spot: passive mass folds
        let fold_t = i_fold.or(i_pass); // free check: fold mass checks
        let mut sigma = vec![0f32; na * NUM_CLASSES];
        for h in 0..NUM_CLASSES {
            let mut r = pol.raise.get(h).copied().unwrap_or(0.0).max(0.0);
            let mut j = pol.jam.get(h).copied().unwrap_or(0.0).max(0.0);
            let mut c = pol.call.get(h).copied().unwrap_or(0.0).max(0.0);
            let sum = r + j + c;
            if sum > 1.0 {
                r /= sum;
                j /= sum;
                c /= sum;
            }
            let f = (1.0 - (r + j + c)).max(0.0);
            if distributed_raise {
                for a in 0..na {
                    sigma[a * NUM_CLASSES + h] += (r as f64 * raise_weights[a]) as f32;
                }
            }
            for (target, mass) in [
                (raise_t, if distributed_raise { 0.0 } else { r }),
                (jam_t, j),
                (pass_t, c),
                (fold_t, f),
            ] {
                if let Some(a) = target {
                    if mass > 0.0 {
                        sigma[a * NUM_CLASSES + h] += mass;
                    }
                }
            }
            let tot: f32 = (0..na).map(|a| sigma[a * NUM_CLASSES + h]).sum();
            if tot > 1e-9 {
                for a in 0..na {
                    sigma[a * NUM_CLASSES + h] /= tot;
                }
            } else {
                let a = i_fold.or(i_pass).unwrap_or(0);
                sigma[a * NUM_CLASSES + h] = 1.0;
            }
        }
        sigma
    }

    /// True when any seat is frozen/ruled or a point lock exists.
    pub fn has_overrides(&self) -> bool {
        !self.point_locks.is_empty()
            || self.seat_frozen.iter().any(|&f| f)
            || self.seat_profiles.iter().any(|p| p.is_some())
    }

    /// Adaptive profiles converge within their fixed ordinary-action rules.
    /// Legacy fixed/frozen seats still report unrestricted bleed.
    pub(crate) fn constrained_br(&self, p: usize) -> bool {
        !self.seat_frozen[p]
            && self.hero != Some(p)
            && self.seat_profiles[p]
                .as_ref()
                .and_then(|p| p.response.as_ref())
                .and_then(|r| r.adaptive_from)
                .is_some()
    }

    /// Seats with learning decisions, including adaptive profile responses.
    pub fn live_seats(&self) -> Vec<bool> {
        if let Some(live) = self.rnr_live() {
            return live;
        }
        (0..self.n)
            .map(|i| {
                !self.seat_frozen[i]
                    && (self.hero == Some(i) || !fully_ruled(&self.seat_profiles[i]))
            })
            .collect()
    }

    /// Apply the table model: which seats are frozen, which play profiles.
    pub fn set_table(
        &mut self,
        frozen: Vec<bool>,
        profiles: Vec<Option<SeatProfile>>,
    ) -> Result<(), String> {
        self.set_table_impl(frozen, profiles, true)
    }

    /// `set_table` that KEEPS the learned strategy sums: for evaluating a
    /// strategy solved against one table against another (cross-exploit
    /// studies). Not for RE-SOLVE, which must start fresh (see below).
    pub fn set_table_keep(
        &mut self,
        frozen: Vec<bool>,
        profiles: Vec<Option<SeatProfile>>,
    ) -> Result<(), String> {
        self.set_table_impl(frozen, profiles, false)
    }

    fn set_table_impl(
        &mut self,
        frozen: Vec<bool>,
        profiles: Vec<Option<SeatProfile>>,
        reset: bool,
    ) -> Result<(), String> {
        if frozen.len() != self.n || profiles.len() != self.n {
            return Err("frozen/profiles must have one entry per seat".into());
        }
        validate_profiles(&profiles)?;
        // The TABLE's own frozen flags and iteration count. While hero mode
        // is on, `seat_frozen` holds the hero-induced mask (everyone but the
        // hero) and `iteration` counts the hero's exploit iterations; the
        // table's flags live in `pre_hero_frozen` and its count in the hero
        // backup. Compare against THOSE, or every tendencies-only re-send
        // made in hero mode (SAVE GAME, SOLVE, a no-op APPLY) reads as a
        // changed table and wipes the whole solve.
        let table_frozen: Vec<bool> = self
            .pre_hero_frozen
            .clone()
            .unwrap_or_else(|| self.seat_frozen.clone());
        // Freezing a seat pins it to its CURRENT average strategy. A seat that
        // a profile ruled never accumulated strategy mass at its forced nodes
        // (forced nodes are not learned), so "Frozen (as solved)" used to pin
        // such a seat to average_strategy's uniform fallback — silently, and
        // every other seat then exploited a random opponent. Pin its forced
        // nodes to what the profile actually played first; a seat with no
        // mass anywhere (never solved as a live seat) is refused, as before.
        for i in 0..self.n {
            if frozen[i] && !table_frozen[i] && self.seat_profiles[i].is_some() {
                self.pin_forced_nodes(i);
            }
        }
        for i in 0..self.n {
            if frozen[i]
                && !table_frozen[i]
                && !fully_ruled(&profiles[i])
                && !self.seat_has_average(i)
            {
                return Err(format!(
                    "solve first — seat {} has no solved strategy to freeze (freezing it now would pin a uniform random strategy)",
                    self.cfg.positions[i]
                ));
            }
        }
        // Re-applying an UNCHANGED table must not throw work away; a CHANGED
        // one must: without a reset, RE-SOLVE inherits the old table's
        // strategy-sum mass and the displayed averages barely move (DCFR's
        // old weight only decays as (T/(T+k))^2 — from iter 1000, 200 fresh
        // iterations still show 64% of the old strategy). Postflop tendencies
        // ride along for export only — they never touch the preflop solve —
        // and the profile name is cosmetic, so both are compared stripped.
        let strip = |ps: &[Option<SeatProfile>]| -> Vec<Option<SeatProfile>> {
            ps.iter()
                .map(|p| {
                    p.as_ref().map(|p| {
                        let mut q = p.clone();
                        q.name.clear();
                        q.postflop = None;
                        if let Some(r) = &mut q.response {
                            r.source_stats = None;
                        }
                        q
                    })
                })
                .collect()
        };
        let same = frozen == table_frozen
            && serde_json::to_string(&strip(&profiles)).ok()
                == serde_json::to_string(&strip(&self.seat_profiles)).ok();
        if same {
            // Unchanged table: hero mode (if any) and every arena stay as
            // they are; only the profile copies are refreshed so saves and
            // exports carry the edited tendencies / names.
            self.seat_profiles = profiles;
            return Ok(());
        }
        // A changed table supersedes hero mode. It is left WITHOUT restoring
        // the hero's pre-hero blocks: everything resets below anyway.
        self.hero = None;
        self.pre_hero_frozen = None;
        self.hero_backup = None;
        self.seat_frozen = frozen;
        self.seat_profiles = profiles;
        if reset {
            self.reset_learning();
        }
        Ok(())
    }

    /// Snapshot both arenas (regrets, strategy sums) — debugging and
    /// GPU-equivalence tooling.
    pub fn arena_snapshot(&self) -> (Vec<f32>, Vec<f32>) {
        // SAFETY: &self with no traversal running (callers hold the solver)
        unsafe {
            (
                self.regrets.slice().to_vec(),
                self.strat_sum.slice().to_vec(),
            )
        }
    }

    /// Wipe the learning state so a changed table converges fresh. Frozen
    /// seats keep their strategy sums — that average IS their play.
    fn reset_learning(&mut self) {
        if let Some(c) = &mut self.compact {
            c.reset_learning(&self.nodes, &self.seat_frozen);
            self.iteration = 0;
            return;
        }
        // SAFETY: &mut self — no traversal is running
        unsafe {
            for r in self.regrets.slice_mut().iter_mut() {
                *r = 0.0;
            }
            let ss = self.strat_sum.slice_mut();
            for node in &self.nodes {
                if node.kind != KIND_ACTION || self.seat_frozen[node.actor as usize] {
                    continue;
                }
                let len = node.actions.len() * NUM_CLASSES;
                for v in &mut ss[node.data_off..node.data_off + len] {
                    *v = 0.0;
                }
            }
        }
        self.iteration = 0;
    }

    /// Freeze everyone but `seat` (hero max-exploit mode). Entering hero
    /// mode backs up the hero's own arena blocks and resets its learning so
    /// the exploit chart converges fresh instead of blending into the old
    /// equilibrium average, and exempts the hero from its own seat profile
    /// (a fully-ruled hero could never learn — the "exploit" would be the
    /// profile itself). Leaving hero mode — or switching to another hero —
    /// restores the previous hero's pre-hero blocks and the table's
    /// iteration count, so that seat is frozen (or solved on) at its SOLVED
    /// table strategy, never at the max-exploit line it learned as hero;
    /// leaving also restores the frozen flags the table had before. A seat
    /// the TABLE froze (pinned "as solved") is refused as hero unless fully
    /// ruled — the entry reset would wipe the pinned average.
    pub fn set_hero(&mut self, seat: Option<usize>) -> Result<(), String> {
        match seat {
            Some(h) if h >= self.n => Err("no such seat".into()),
            // already the hero: nothing to redo (a no-op re-apply must not
            // zero the exploit solve again)
            Some(h) if self.hero == Some(h) => Ok(()),
            Some(h) => {
                // Check the TABLE's flags (pre_hero_frozen while hero mode is
                // active — every villain is hero-frozen, and switching hero
                // must stay legal). A fully-ruled seat is exempt, as in
                // set_table: its profile forces every node.
                let table_frozen: Vec<bool> = self
                    .pre_hero_frozen
                    .clone()
                    .unwrap_or_else(|| self.seat_frozen.clone());
                if self.seat_profiles.iter().enumerate().any(|(i, p)| {
                    i != h
                        && !table_frozen[i]
                        && p.as_ref()
                            .and_then(|p| p.response.as_ref())
                            .and_then(|r| r.adaptive_from)
                            .is_some()
                }) {
                    return Err("adaptive profiles need joint solving: leave HERO off and set your target seat to Solver".into());
                }
                if table_frozen[h] && !fully_ruled(&self.seat_profiles[h]) {
                    return Err(format!(
                        "seat {} is frozen — unfreeze it before making it hero; hero mode would discard its pinned average",
                        self.cfg.positions[h]
                    ));
                }
                // freezing an unsolved, unmodeled seat = uniform random play.
                // The TABLE's iteration count is what matters: in hero mode
                // `iteration` counts the hero's exploit iterations.
                let table_iter = self
                    .hero_backup
                    .as_ref()
                    .map(|b| b.iteration)
                    .unwrap_or(self.iteration);
                if table_iter == 0 {
                    for i in 0..self.n {
                        if i != h && !table_frozen[i] && !fully_ruled(&self.seat_profiles[i]) {
                            return Err("solve the table first — hero mode freezes the other seats at their CURRENT strategies, which are uniform random before a solve".into());
                        }
                    }
                }
                if self.hero.is_none() {
                    self.pre_hero_frozen = Some(self.seat_frozen.clone());
                } else {
                    // hero switch: the outgoing hero goes back on its solved
                    // table strategy before it is frozen for the new hero
                    self.restore_hero_backup();
                }
                self.hero_backup = Some(self.snapshot_seat(h, table_iter));
                self.seat_frozen = (0..self.n).map(|i| i != h).collect();
                self.hero = Some(h);
                self.zero_seat_blocks(h);
                self.iteration = 0;
                Ok(())
            }
            None => {
                if self.hero.is_some() {
                    // back on the solved table strategy and the table's
                    // iteration count, so RE-SOLVE continues the equilibrium
                    // rather than the exploit line
                    self.restore_hero_backup();
                    self.seat_frozen = self
                        .pre_hero_frozen
                        .take()
                        .unwrap_or_else(|| vec![false; self.n]);
                    self.hero = None;
                }
                Ok(())
            }
        }
    }

    /// True when the seat's strategy sums hold ANY mass — it has been solved
    /// as a live seat at some node. All-zero sums mean average_strategy would
    /// fall back to uniform everywhere.
    fn seat_has_average(&self, seat: usize) -> bool {
        if let Some(c) = &self.compact {
            return self.nodes.iter().any(|nd| {
                nd.kind == KIND_ACTION
                    && nd.actor as usize == seat
                    && unsafe { c.node_has_strat(nd.data_off) }
            });
        }
        // SAFETY: &self with no traversal running (callers hold the solver)
        unsafe {
            let ss = self.strat_sum.slice();
            self.seat_blocks(seat)
                .iter()
                .any(|&(off, len)| ss[off..off + len].iter().any(|v| *v > 0.0))
        }
    }

    /// Before a ruled seat is frozen "as solved": copy the forced sigma into
    /// the strategy sums of every node the profile (or a point lock) forces
    /// and that never accumulated mass, so the pin reproduces what the seat
    /// actually played there instead of average_strategy's uniform fallback.
    fn pin_forced_nodes(&mut self, seat: usize) {
        let nodes: Vec<usize> = (0..self.nodes.len())
            .filter(|&i| self.nodes[i].kind == KIND_ACTION && self.nodes[i].actor as usize == seat)
            .collect();
        for node in nodes {
            let Some(sig) = self.forced_sigma(node) else {
                continue;
            };
            let (off, len) = (
                self.nodes[node].data_off,
                self.nodes[node].actions.len() * NUM_CLASSES,
            );
            if sig.len() != len {
                continue;
            }
            if let Some(c) = &self.compact {
                unsafe { c.pin_forced_strat(off, self.nodes[node].actions.len(), &sig) };
            } else {
                // SAFETY: &mut self — no traversal is running
                unsafe {
                    let ss = self.strat_sum.slice_mut();
                    if ss[off..off + len].iter().all(|v| *v <= 0.0) {
                        ss[off..off + len].copy_from_slice(&sig);
                    }
                }
            }
        }
    }

    /// (data_off, len) of every action-node block owned by `seat`.
    pub(crate) fn seat_blocks(&self, seat: usize) -> Vec<(usize, usize)> {
        self.nodes
            .iter()
            .filter(|nd| nd.kind == KIND_ACTION && nd.actor as usize == seat)
            .map(|nd| (nd.data_off, nd.actions.len() * NUM_CLASSES))
            .collect()
    }

    fn snapshot_seat(&self, seat: usize, iteration: u32) -> HeroBackup {
        let blocks = self.seat_blocks(seat);
        let total: usize = blocks.iter().map(|b| b.1).sum();
        let (mut regrets, mut sums) = (Vec::with_capacity(total), Vec::with_capacity(total));
        // SAFETY: &self with no traversal running (callers hold the solver)
        unsafe {
            let rs = self.regrets.slice();
            let ss = self.strat_sum.slice();
            for &(off, len) in &blocks {
                regrets.extend_from_slice(&rs[off..off + len]);
                sums.extend_from_slice(&ss[off..off + len]);
            }
        }
        HeroBackup {
            seat,
            iteration,
            regrets,
            sums,
        }
    }

    /// Restore the backed-up hero blocks (if any) into the arenas and the
    /// table's iteration count. A hero-mode game saved before backups
    /// existed carries none: its hero keeps whatever its blocks hold.
    fn restore_hero_backup(&mut self) {
        let Some(b) = self.hero_backup.take() else {
            return;
        };
        let blocks = self.seat_blocks(b.seat);
        let total: usize = blocks.iter().map(|x| x.1).sum();
        if b.regrets.len() != total || b.sums.len() != total {
            return; // shape mismatch (foreign save): leave the arenas alone
        }
        let mut pos = 0usize;
        // SAFETY: &mut self — no traversal is running
        unsafe {
            let rs = self.regrets.slice_mut();
            let ss = self.strat_sum.slice_mut();
            for &(off, len) in &blocks {
                rs[off..off + len].copy_from_slice(&b.regrets[pos..pos + len]);
                ss[off..off + len].copy_from_slice(&b.sums[pos..pos + len]);
                pos += len;
            }
        }
        self.iteration = b.iteration;
    }

    fn zero_seat_blocks(&mut self, seat: usize) {
        if let Some(c) = &mut self.compact {
            c.reset_seat(&self.nodes, seat);
            return;
        }
        let blocks = self.seat_blocks(seat);
        // SAFETY: &mut self — no traversal is running
        unsafe {
            let rs = self.regrets.slice_mut();
            let ss = self.strat_sum.slice_mut();
            for &(off, len) in &blocks {
                rs[off..off + len].iter_mut().for_each(|v| *v = 0.0);
                ss[off..off + len].iter_mut().for_each(|v| *v = 0.0);
            }
        }
    }

    pub(crate) fn hero_backup_meta(&self) -> Option<(usize, u32)> {
        self.hero_backup.as_ref().map(|b| (b.seat, b.iteration))
    }

    pub(crate) fn set_hero_backup(&mut self, b: Option<HeroBackup>) {
        self.hero_backup = b;
    }

    /// Spot-specific lock at the node a path leads to. `policy` None freezes
    /// the node exactly as currently solved.
    pub fn lock_point(
        &mut self,
        path: &[usize],
        policy: Option<BucketPolicy>,
    ) -> Result<(), String> {
        let (node, _) = self.walk(path)?;
        if self.nodes[node].kind != KIND_ACTION {
            return Err("only action nodes can be locked".into());
        }
        let sigma = match policy {
            Some(pol) => {
                if !pol.valid_sizing() {
                    return Err("invalid or conflicting raise size distributions".into());
                }
                self.policy_sigma(node, &pol)
            }
            None => {
                // same footgun set_table/set_hero guard against: before any
                // solve the "current" average is uniform random
                if self.iteration == 0 && self.forced_sigma(node).is_none() {
                    return Err(
                        "solve first — locking a node before any solve would pin it to a uniform random strategy".into(),
                    );
                }
                self.average_strategy(node)
            }
        };
        self.point_locks.insert(node as u32, sigma);
        self.closing_cache.lock().unwrap().clear();
        Ok(())
    }

    pub fn unlock_point(&mut self, path: &[usize]) -> Result<bool, String> {
        let (node, _) = self.walk(path)?;
        let removed = self.point_locks.remove(&(node as u32)).is_some();
        if removed {
            self.closing_cache.lock().unwrap().clear();
        }
        Ok(removed)
    }

    pub fn average_strategy(&self, node: usize) -> Vec<f32> {
        if let Some(f) = self.forced_sigma(node) {
            return f;
        }
        let nd = &self.nodes[node];
        let na = nd.actions.len();
        let mut out = vec![0f32; na * NUM_CLASSES];
        if let Some(c) = &self.compact {
            // SAFETY: read-only view; concurrent writers only touch other subtrees
            unsafe { c.average_strategy(nd.data_off, na, &mut out) };
            return out;
        }
        // SAFETY: read-only view; concurrent writers only touch other subtrees
        let strat_sum = unsafe { self.strat_sum.slice() };
        for h in 0..NUM_CLASSES {
            let mut sum = 0f32;
            for a in 0..na {
                sum += strat_sum[nd.data_off + a * NUM_CLASSES + h];
            }
            if sum > 1e-12 {
                for a in 0..na {
                    out[a * NUM_CLASSES + h] = strat_sum[nd.data_off + a * NUM_CLASSES + h] / sum;
                }
            } else {
                let u = 1.0 / na as f32;
                for a in 0..na {
                    out[a * NUM_CLASSES + h] = u;
                }
            }
        }
        out
    }

    // ----- traversal -----

    /// Rake on `pot` under the documented convention: cap > 0 caps, cap = 0
    /// means uncapped — same as the postflop engine (tree.rs) and the UI.
    fn rake_of(&self, pot: f64) -> f64 {
        let r = pot * self.cfg.rake_pct / 100.0;
        if self.cfg.rake_cap > 0.0 {
            r.min(self.cfg.rake_cap)
        } else {
            r
        }
    }

    /// Rake charged at a fold-win terminal: nothing under no-flop-no-drop
    /// unless the 3-bet rule is on and the line had a 3-bet or more;
    /// otherwise the rake on the MATCHED pot only — the winner's uncalled
    /// chips are returned before the pot is raked (as the postflop fold
    /// terminal and every cardroom do), never raked as if they were called.
    pub fn fold_win_rake(&self, nd: &PNode) -> f64 {
        if self.cfg.no_flop_no_drop && !(self.cfg.rake_threebet && nd.raises >= 2) {
            return 0.0;
        }
        let w = nd.winner as usize;
        // Compare what the seats bet: every seat holds the per-seat ante,
        // but only the big blind holds the big blind ante.
        let bet = |q: usize| nd.invested[q] - self.cfg.bb_extra(q);
        let matched = (0..nd.invested.len())
            .filter(|&q| q != w)
            .map(bet)
            .fold(0.0, f64::max);
        let own = if w < nd.invested.len() { bet(w) } else { 0.0 };
        let uncalled = (own - matched).max(0.0);
        self.rake_of(nd.pot - uncalled)
    }

    /// Terminal values for traverser p (per class), times the product of the
    /// other players' reach mass: chip deltas, or prize-equity changes in bb
    /// equivalents when the game has ICM payouts. With card removal the mass
    /// is each class's own (see removal.rs).
    fn terminal_value(&self, node: usize, p: usize, reaches: &[Vec<f32>], out: &mut [f32]) {
        #[cfg(test)]
        checkpoint_tests::observe_terminal();
        if let Some(tables) = &self.icm {
            // the others' reach mass: one number, or one per class with card removal
            let mut prob = [1f64; NUM_CLASSES];
            let plain = if self.cfg.card_removal {
                removal::reach_chances(p, reaches, &mut prob)
            } else {
                let mut plain = 1f64;
                for (_, reach) in reaches.iter().enumerate().filter(|&(q, _)| q != p) {
                    plain *= reach.iter().sum::<f32>() as f64;
                }
                prob.fill(plain);
                plain
            };
            if plain <= 0.0 {
                out.iter_mut().for_each(|v| *v = 0.0);
                return;
            }
            self.icm_terminal_value(tables, node, p, reaches, &prob, out);
            return;
        }
        self.chip_terminal_value(node, p, reaches, out);
    }

    /// Terminal chip deltas for traverser p (per class), times the product of
    /// the other players' reach mass (with card removal: the mass left once
    /// the traverser's class holds its two cards, see removal.rs).
    fn chip_terminal_value(&self, node: usize, p: usize, reaches: &[Vec<f32>], out: &mut [f32]) {
        if self.cfg.card_removal {
            self.removal_terminal_value(node, p, reaches, out);
            return;
        }
        self.plain_terminal_value(node, p, reaches, out);
    }

    pub(super) fn chip_terminal_value_with_prob(
        &self,
        node: usize,
        p: usize,
        reaches: &[Vec<f32>],
        plain: f64,
        prob: &[f64; NUM_CLASSES],
        out: &mut [f32],
    ) {
        if self.cfg.card_removal {
            self.removal_terminal_value_with_prob(node, p, reaches, plain, prob, out);
            return;
        }
        self.plain_terminal_value(node, p, reaches, out);
    }

    /// Cached terminal evaluation used during `traverse_inner`.
    pub(super) fn terminal_value_cached(
        &self,
        node: usize,
        p: usize,
        reaches: &[Vec<f32>],
        keys: &multiway::ReachKeys,
        out: &mut [f32],
    ) {
        #[cfg(test)]
        checkpoint_tests::observe_terminal();
        multiway::with_traverse_scratch(|scratch| {
            let mut prob = [1f64; NUM_CLASSES];
            let plain = if self.cfg.card_removal {
                scratch.reach_chances(p, reaches, keys, &mut prob)
            } else {
                let mut plain = 1f64;
                for (q, reach) in reaches.iter().enumerate() {
                    if q != p {
                        plain *= scratch.reach_sum(q, reach, keys.reach_key[q]);
                    }
                }
                prob.fill(plain);
                plain
            };
            if plain.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                out.iter_mut().for_each(|v| *v = 0.0);
                return;
            }
            if let Some(tables) = &self.icm {
                self.icm_terminal_value_cached(
                    tables, node, p, reaches, keys, plain, &prob, scratch, out,
                );
                return;
            }
            let nd = &self.nodes[node];
            if nd.kind == KIND_POT_SHARE
                && (nd.live & (1 << p)) != 0
                && nd.live.count_ones() >= 3
                && nd.side_pots.is_empty()
                && self.multiway.is_some()
                && self.three_way.is_none()
            {
                let mut opp = [0usize; 8];
                let mut m = 0usize;
                for (q, reach) in reaches.iter().enumerate() {
                    if q != p && (nd.live & (1 << q)) != 0 {
                        let (s, _) = scratch.ensure_norm(q, reach, keys);
                        if s > 0.0 {
                            opp[m] = q;
                            m += 1;
                        }
                    }
                }
                let equities = self.multiway_shares_cached(scratch, &opp[..m], reaches, keys);
                let pot_eff = nd.pot - self.rake_of(nd.pot);
                let corr = self.leaf3_correction(node, p);
                let inv_p = nd.invested[p];
                if self.cfg.card_removal {
                    for h in 0..NUM_CLASSES {
                        let learned = corr.map_or(0.0, |c| nd.pot * c[h] as f64);
                        let pv = (plain * (pot_eff * equities[h] + learned - inv_p)) as f32;
                        out[h] = (pv as f64 / plain * prob[h]) as f32;
                    }
                } else {
                    for h in 0..NUM_CLASSES {
                        let learned = corr.map_or(0.0, |c| nd.pot * c[h] as f64);
                        out[h] = (plain * (pot_eff * equities[h] + learned - inv_p)) as f32;
                    }
                }
                return;
            }
            self.chip_terminal_value_with_prob(node, p, reaches, plain, &prob, out);
        });
    }

    /// The independent-class terminal value (no card removal).
    fn plain_terminal_value(&self, node: usize, p: usize, reaches: &[Vec<f32>], out: &mut [f32]) {
        let nd = &self.nodes[node];
        let mut prob = 1f64;
        for (q, reach_q) in reaches.iter().enumerate() {
            if q != p {
                let s: f32 = reach_q.iter().sum();
                prob *= s as f64;
            }
        }
        if prob <= 0.0 {
            out.iter_mut().for_each(|v| *v = 0.0);
            return;
        }
        let inv_p = nd.invested[p];
        match nd.kind {
            KIND_FOLD_WIN => {
                let rake = self.fold_win_rake(nd);
                let delta = if nd.winner as usize == p {
                    nd.pot - rake - inv_p
                } else {
                    -inv_p
                };
                out.iter_mut().for_each(|v| *v = (prob * delta) as f32);
            }
            KIND_POT_SHARE => {
                let rake = self.rake_of(nd.pot);
                let pot_eff = nd.pot - rake;
                if nd.live & (1 << p) == 0 {
                    out.iter_mut().for_each(|v| *v = (prob * -inv_p) as f32);
                    return;
                }
                if !nd.side_pots.is_empty() {
                    self.side_pot_value(nd, p, reaches, prob, out);
                    return;
                }
                // normalized opponent class distributions
                let mut dists: Vec<Vec<f32>> = Vec::new();
                for (q, reach_q) in reaches.iter().enumerate() {
                    if q != p && nd.live & (1 << q) != 0 {
                        let s: f32 = reach_q.iter().sum();
                        if s > 0.0 {
                            dists.push(reach_q.iter().map(|&x| x / s).collect());
                        }
                    }
                }
                if let (Some(model), true) = (&self.multiway, nd.live.count_ones() >= 3) {
                    let equities = self.multiway_shares(model, &dists);
                    // a flop three players see: the three-player net's correction, when it is on
                    let corr = self.leaf3_correction(node, p);
                    for h in 0..NUM_CLASSES {
                        let learned = corr.map_or(0.0, |c| nd.pot * c[h] as f64);
                        out[h] = (prob * (pot_eff * equities[h] + learned - inv_p)) as f32;
                    }
                    return;
                }
                if balanced_family(&self.cfg.realization) && nd.live.count_ones() == 2 {
                    let corr = self.leaf_correction(node, p);
                    let w = nd.r[p];
                    let blend = ((w - 1.0).abs() / 0.08).min(1.0);
                    let dist = &dists[0];
                    let tables = self.balanced_tables();
                    let rel_t = &tables.rel_t[if w < 1.0 { 0 } else { 1 }];
                    // every class's two sums over the opponent's classes at once (pairwise.rs)
                    let (raw_shares, relative_shares) =
                        pairwise::shares(dist, &tables.raw_t, rel_t);
                    for h in 0..NUM_CLASSES {
                        let (raw_share, relative_share) = (raw_shares[h], relative_shares[h]);
                        let share = raw_share + blend * (relative_share - raw_share);
                        let learned = corr.map_or(0.0, |c| nd.pot * c[h] as f64);
                        out[h] = (prob * (pot_eff * share as f64 + learned - inv_p)) as f32;
                    }
                    return;
                }
                let equities: Vec<[f32; NUM_CLASSES]> = dists
                    .iter()
                    .map(|dist| {
                        let mut values = [0.0; NUM_CLASSES];
                        self.eq.eqs_vs_dist(dist, &mut values);
                        values
                    })
                    .collect();
                // spr at this terminal (0 = everyone effectively all-in:
                // no postflop play; no realization adjustment)
                let mut min_left = f64::MAX;
                for i in 0..self.n {
                    if nd.live & (1 << i) != 0 {
                        min_left = min_left.min(self.cfg.left(i, nd.invested[i]));
                    }
                }
                let spr = (min_left / nd.pot).max(0.0);
                // Calibrated R: HU flop terminals with chips behind, priced as
                // MEASURED per-class realization x the mild positional weight.
                // The fit's context multiplier (initiative, range equity) is
                // deliberately NOT applied: those are equilibrium correlates,
                // and feeding them back causally lets the solver BUY the
                // aggressor premium — validation showed 100% open rates. The
                // fit was measured as net-of-rake EV over GROSS pot, so use
                // the gross pot and skip the rake deduction (no double
                // charge). Multiway terminals keep the static heuristic (the
                // postflop engine that produced the data is HU-only).
                if let (Some(fit), 2, true) = (self.fit.as_ref(), nd.live.count_ones(), spr > 1e-9)
                {
                    let posw = nd.r[p] as f64; // static positional weight
                    for h in 0..NUM_CLASSES {
                        let mut eqp = 1f64;
                        for values in &equities {
                            eqp *= values[h] as f64;
                        }
                        let r = fit.class_r(h, posw);
                        let share = nd.pot * eqp * r;
                        out[h] = (prob * (share - inv_p)) as f32;
                    }
                    return;
                }
                let rp = nd.r[p] as f64;
                for h in 0..NUM_CLASSES {
                    let mut eqp = 1f64;
                    for values in &equities {
                        eqp *= values[h] as f64;
                    }
                    let share = (pot_eff * eqp * rp).min(pot_eff);
                    out[h] = (prob * (share - inv_p)) as f32;
                }
            }
            _ => unreachable!(),
        }
    }

    /// Payoff at a terminal with side pots. Expectation is linear in the
    /// pots, so each pot pays its amount times the chance of holding the best
    /// hand among the seats eligible for it, whatever happens to the others.
    /// Rake comes off the whole pot once, shared in proportion to pot size.
    /// A side-pot terminal always has a live all-in seat (zero SPR), so it is
    /// priced as showdown equity under every realization model.
    fn side_pot_value(
        &self,
        nd: &PNode,
        p: usize,
        reaches: &[Vec<f32>],
        prob: f64,
        out: &mut [f32],
    ) {
        let scale = if nd.pot > 0.0 {
            (nd.pot - self.rake_of(nd.pot)) / nd.pot
        } else {
            0.0
        };
        let mut won = [0f64; NUM_CLASSES];
        for &(amount, mask) in &nd.side_pots {
            if mask & (1 << p) == 0 {
                continue;
            }
            let opponents: Vec<Vec<f32>> = (0..self.n)
                .filter(|&q| q != p && mask & (1 << q) != 0)
                .map(|q| {
                    let s: f32 = reaches[q].iter().sum();
                    reaches[q].iter().map(|&x| x / s).collect()
                })
                .collect();
            let shares = self.showdown_shares(&opponents);
            for h in 0..NUM_CLASSES {
                won[h] += amount * scale * shares[h];
            }
        }
        for h in 0..NUM_CLASSES {
            out[h] = (prob * (won[h] - nd.invested[p])) as f32;
        }
    }

    /// Each hero class's expected share of one pot against normalized
    /// opponent class distributions: the symmetrized pairwise table heads-up, the game's
    /// multiway model (coupled deck, or the legacy pairwise product) 3+ way.
    fn showdown_shares(&self, opponents: &[Vec<f32>]) -> [f64; NUM_CLASSES] {
        let mut out = [1.0f64; NUM_CLASSES];
        if opponents.is_empty() {
            return out;
        }
        if opponents.len() >= 2 {
            if let Some(model) = &self.multiway {
                return self.multiway_shares(model, opponents);
            }
        }
        if let [dist] = opponents {
            // Symmetrized so a two-way pot pays out exactly what is in it
            // despite sampling noise in the equity table.
            for (h, slot) in out.iter_mut().enumerate() {
                *slot = (0..NUM_CLASSES)
                    .map(|j| dist[j] as f64 * self.balanced_raw_equity(h, j) as f64)
                    .sum();
            }
            return out;
        }
        let mut values = [0.0f32; NUM_CLASSES];
        for dist in opponents {
            self.eq.eqs_vs_dist(dist, &mut values);
            for h in 0..NUM_CLASSES {
                out[h] *= values[h] as f64;
            }
        }
        out
    }

    /// CFR traversal for traverser `p`. `mode`: 0 = update regrets/strategy
    /// (current strategies), 1 = evaluate average strategies, 2 = best
    /// response vs average strategies.
    ///
    /// Down to PAR_DEPTH the per-action subtrees are processed in parallel:
    /// each action leads into a disjoint subtree, so mode-0 writes (regrets,
    /// strategy sums — always at nodes INSIDE the subtree being traversed)
    /// can never collide, and no traversal reads a node outside its own
    /// subtree. Each task takes its own copy of the reach vectors.
    fn traverse(
        &self,
        node: usize,
        p: usize,
        reaches: &mut [Vec<f32>],
        mode: u8,
        depth: u32,
    ) -> Vec<f32> {
        let mut keys = multiway::ReachKeys::new_pass(self.n);
        self.traverse_inner(node, p, reaches, &mut keys, mode, depth, true, false)
            .unwrap_or_else(|| vec![0f32; NUM_CLASSES])
    }

    #[allow(clippy::too_many_arguments)]
    fn traverse_inner(
        &self,
        node: usize,
        p: usize,
        reaches: &mut [Vec<f32>],
        keys: &mut multiway::ReachKeys,
        mode: u8,
        depth: u32,
        ancestors_fixed: bool,
        focus_prune: bool,
    ) -> Option<Vec<f32>> {
        let mut out = [0f32; NUM_CLASSES];
        if self.traverse_into(
            node,
            p,
            reaches,
            keys,
            mode,
            depth,
            ancestors_fixed,
            focus_prune,
            &mut out,
        ) {
            Some(out.to_vec())
        } else {
            None
        }
    }

    /// Zero-allocation recursive traversal writing counterfactual values into `out`.
    /// Uses stack buffers for `sigma`, `skipped`, saved reaches, and child values
    /// (falling back to heap only when `na > 8`), eliminating millions of per-node
    /// allocations on large 8-max trees while preserving bit-identical arithmetic.
    #[allow(clippy::too_many_arguments)]
    fn traverse_into(
        &self,
        node: usize,
        p: usize,
        reaches: &mut [Vec<f32>],
        keys: &mut multiway::ReachKeys,
        mode: u8,
        depth: u32,
        ancestors_fixed: bool,
        focus_prune: bool,
        out: &mut [f32; NUM_CLASSES],
    ) -> bool {
        #[cfg(test)]
        checkpoint_tests::observe_update(node);
        let kind = self.nodes[node].kind;
        if kind != KIND_ACTION {
            self.terminal_value_cached(node, p, reaches, keys, out);
            return true;
        }
        if depth < PAR_DEPTH && self.stop_requested() {
            return false;
        }
        let (actor, na, data_off, child_start) = {
            let nd = &self.nodes[node];
            (
                nd.actor as usize,
                nd.actions.len(),
                nd.data_off,
                nd.child_start as usize,
            )
        };
        let forced = if !self.point_locks.is_empty() || self.seat_profiles[actor].is_some() {
            self.forced_sigma(node)
        } else {
            None
        };
        let frozen = self.seat_frozen[actor];
        let mut sigma_stack = [0f32; 8 * NUM_CLASSES];
        let mut sigma_heap = Vec::new();
        let sigma: &mut [f32] = if na <= 8 {
            &mut sigma_stack[..na * NUM_CLASSES]
        } else {
            sigma_heap.resize(na * NUM_CLASSES, 0.0);
            &mut sigma_heap
        };
        match &forced {
            Some(f) => sigma.copy_from_slice(f),
            None if mode == 0 && !frozen => self.current_strategy(node, sigma),
            _ => sigma.copy_from_slice(&self.average_strategy(node)),
        }

        let updates_here = mode == 0 && forced.is_none() && !frozen;
        let focus_only = if focus_prune {
            self.closing_focus_path
                .get(depth as usize)
                .and_then(|&(anc, act)| (anc == node).then_some(act))
        } else {
            None
        };
        let skip_zero = (self.prune || forced.is_some()) && na > 1;
        let mut skipped_stack = [false; 16];
        let mut skipped_heap = Vec::new();
        let skipped: &mut [bool] = if na <= 16 {
            &mut skipped_stack[..na]
        } else {
            skipped_heap.resize(na, false);
            &mut skipped_heap
        };
        let own_no_prune = actor == p
            && (mode == 2
                || (mode == 3 && forced.is_none() && !frozen)
                || (updates_here
                    && (self.iteration < PRUNE_WARMUP
                        || self.iteration.is_multiple_of(PRUNE_REFRESH))));
        for (a, slot) in skipped.iter_mut().enumerate() {
            if focus_only.is_some_and(|only| a != only) {
                *slot = true;
            } else if !skip_zero || own_no_prune {
                *slot = false;
            } else {
                *slot = sigma[a * NUM_CLASSES..(a + 1) * NUM_CLASSES]
                    .iter()
                    .all(|&x| x == 0.0);
            }
        }

        let scaled = if actor == p { p } else { actor };
        let next_fixed = ancestors_fixed && (forced.is_some() || frozen);

        // Fast path for non-traverser sequential nodes: accumulate directly into
        // `out` with a single stack buffer for each child (zero per-action buffer).
        if actor != p && !(depth < par_depth_limit() && na > 1) {
            out.fill(0.0);
            let mut saved = [0f32; NUM_CLASSES];
            saved.copy_from_slice(&reaches[scaled]);
            let saved_rk = keys.reach_key[scaled];
            let saved_nk = keys.norm_key[scaled];
            let saved_depth = keys.depth[scaled];
            let next_depth = (depth + 1) as u16;
            let mut child_out = [0f32; NUM_CLASSES];
            for a in 0..na {
                if skipped[a] {
                    continue;
                }
                let child = self.children[child_start + a] as usize;
                let sig = &sigma[a * NUM_CLASSES..(a + 1) * NUM_CLASSES];
                let uniform_pos = is_uniform_pow2_positive(sig);
                let mut any_pos = false;
                let dst = &mut reaches[scaled];
                for h in 0..NUM_CLASSES {
                    let v = saved[h] * sig[h];
                    dst[h] = v;
                    any_pos |= v > 0.0;
                }
                if !any_pos && (self.subtree_actors[child] & (1u32 << p)) == 0 {
                    continue;
                }
                keys.norm_key[scaled] = saved_nk;
                keys.depth[scaled] = saved_depth;
                keys.set_child(scaled, child, next_depth, uniform_pos && any_pos);
                if !self.traverse_into(
                    child,
                    p,
                    reaches,
                    keys,
                    mode,
                    depth + 1,
                    next_fixed,
                    focus_prune,
                    &mut child_out,
                ) {
                    reaches[scaled].copy_from_slice(&saved);
                    keys.reach_key[scaled] = saved_rk;
                    keys.norm_key[scaled] = saved_nk;
                    keys.depth[scaled] = saved_depth;
                    return false;
                }
                for h in 0..NUM_CLASSES {
                    out[h] += child_out[h];
                }
            }
            reaches[scaled].copy_from_slice(&saved);
            keys.reach_key[scaled] = saved_rk;
            keys.norm_key[scaled] = saved_nk;
            keys.depth[scaled] = saved_depth;
            return true;
        }

        // Traverser sequential path with `na <= 8` and no closing joint override
        let mut joint_vals_opt = None;
        if actor == p && na == 2 {
            match joint_allin::closing_allin_cfv(self, node, reaches, ancestors_fixed) {
                Ok(Some(jv)) => joint_vals_opt = Some(jv),
                Err(_) => return false,
                Ok(None) => {}
            }
        }

        let mut vals_stack = [[0f32; NUM_CLASSES]; 8];
        let mut vals_heap: Vec<[f32; NUM_CLASSES]> = Vec::new();
        let vals: &mut [[f32; NUM_CLASSES]] = if na <= 8 {
            &mut vals_stack[..na]
        } else {
            vals_heap.resize(na, [0f32; NUM_CLASSES]);
            &mut vals_heap
        };

        if let Some(jv) = joint_vals_opt {
            for (dst, src) in vals.iter_mut().zip(jv) {
                dst.copy_from_slice(&src);
            }
        } else if depth < par_depth_limit() && na > 1 {
            let par_res = self.traverse_children(
                child_start,
                na,
                scaled,
                p,
                reaches,
                keys,
                sigma,
                skipped,
                mode,
                depth,
                next_fixed,
                focus_prune,
            );
            let Some(par_vals) = par_res else {
                return false;
            };
            for (dst, src) in vals.iter_mut().zip(par_vals) {
                dst.copy_from_slice(&src);
            }
        } else {
            let mut saved = [0f32; NUM_CLASSES];
            saved.copy_from_slice(&reaches[scaled]);
            let saved_rk = keys.reach_key[scaled];
            let saved_nk = keys.norm_key[scaled];
            let saved_depth = keys.depth[scaled];
            let next_depth = (depth + 1) as u16;
            for (a, val_slot) in vals.iter_mut().enumerate() {
                if skipped[a] {
                    val_slot.fill(0.0);
                    continue;
                }
                let child = self.children[child_start + a] as usize;
                let sig = &sigma[a * NUM_CLASSES..(a + 1) * NUM_CLASSES];
                let uniform_pos = is_uniform_pow2_positive(sig);
                let mut any_pos = false;
                let dst = &mut reaches[scaled];
                for h in 0..NUM_CLASSES {
                    let v = saved[h] * sig[h];
                    dst[h] = v;
                    any_pos |= v > 0.0;
                }
                if !any_pos && scaled != p && (self.subtree_actors[child] & (1u32 << p)) == 0 {
                    val_slot.fill(0.0);
                    continue;
                }
                keys.norm_key[scaled] = saved_nk;
                keys.depth[scaled] = saved_depth;
                keys.set_child(scaled, child, next_depth, uniform_pos && any_pos);
                if !self.traverse_into(
                    child,
                    p,
                    reaches,
                    keys,
                    mode,
                    depth + 1,
                    next_fixed,
                    focus_prune,
                    val_slot,
                ) {
                    reaches[scaled].copy_from_slice(&saved);
                    keys.reach_key[scaled] = saved_rk;
                    keys.norm_key[scaled] = saved_nk;
                    keys.depth[scaled] = saved_depth;
                    return false;
                }
            }
            reaches[scaled].copy_from_slice(&saved);
            keys.reach_key[scaled] = saved_rk;
            keys.norm_key[scaled] = saved_nk;
            keys.depth[scaled] = saved_depth;
        }

        if actor == p {
            if mode == 2 || (mode == 3 && forced.is_none() && !frozen) {
                for h in 0..NUM_CLASSES {
                    let mut best = f32::NEG_INFINITY;
                    for v in vals.iter() {
                        best = best.max(v[h]);
                    }
                    out[h] = best;
                }
                return true;
            }
            let write = updates_here && !(depth < PAR_DEPTH && self.stop_requested());
            // Even during warmup a dead action contributes exactly zero to
            // both weighted sums. Its *counterfactual* value is still needed
            // below: skipping the regret would prevent the action reviving.
            out.fill(0.0);
            for (a, va) in vals.iter().enumerate() {
                let sig = &sigma[a * NUM_CLASSES..(a + 1) * NUM_CLASSES];
                if skipped[a] || sig.iter().all(|&x| x == 0.0) {
                    continue;
                }
                for h in 0..NUM_CLASSES {
                    out[h] += sig[h] * va[h];
                }
                if write && self.compact.is_none() {
                    // SAFETY: this node belongs to one disjoint subtree (Arena).
                    unsafe {
                        for h in 0..NUM_CLASSES {
                            self.strat_sum
                                .add(data_off + a * NUM_CLASSES + h, reaches[p][h] * sig[h]);
                        }
                    }
                }
            }
            if write {
                if let Some(c) = &self.compact {
                    // SAFETY: this node belongs to one disjoint subtree (CompactTables).
                    unsafe {
                        let iter_seed = self.iteration as u64 + 1;
                        c.add_strat_sum(data_off, na, &reaches[p], sigma, iter_seed);
                        c.add_regrets(data_off, na, skipped, vals, out, iter_seed);
                    }
                } else {
                    // SAFETY: same exclusive node as for the strategy sums.
                    unsafe {
                        for (a, va) in vals.iter().enumerate() {
                            if skipped[a] {
                                continue;
                            }
                            for h in 0..NUM_CLASSES {
                                self.regrets
                                    .add(data_off + a * NUM_CLASSES + h, va[h] - out[h]);
                            }
                        }
                    }
                }
            }
            true
        } else {
            out.fill(0.0);
            for v in vals.iter() {
                for h in 0..NUM_CLASSES {
                    out[h] += v[h];
                }
            }
            true
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn traverse_children(
        &self,
        child_start: usize,
        na: usize,
        scaled: usize,
        p: usize,
        reaches: &mut [Vec<f32>],
        keys: &mut multiway::ReachKeys,
        sigma: &[f32],
        skipped: &[bool],
        mode: u8,
        depth: u32,
        next_fixed: bool,
        focus_prune: bool,
    ) -> Option<Vec<Vec<f32>>> {
        let next_depth = (depth + 1) as u16;
        if depth < par_depth_limit() && na > 1 {
            let base: &[Vec<f32>] = reaches;
            let base_keys = *keys;
            (0..na)
                .into_par_iter()
                .map(|a| {
                    if skipped[a] {
                        return Some(vec![0f32; NUM_CLASSES]);
                    }
                    let child = self.children[child_start + a] as usize;
                    let sig = &sigma[a * NUM_CLASSES..(a + 1) * NUM_CLASSES];
                    let uniform_pos = is_uniform_pow2_positive(sig);
                    let mut r: Vec<Vec<f32>> = base.to_vec();
                    let mut any_pos = false;
                    for h in 0..NUM_CLASSES {
                        let v = base[scaled][h] * sig[h];
                        r[scaled][h] = v;
                        any_pos |= v > 0.0;
                    }
                    if !any_pos && scaled != p && (self.subtree_actors[child] & (1u32 << p)) == 0 {
                        return Some(vec![0f32; NUM_CLASSES]);
                    }
                    let mut rk = base_keys;
                    rk.set_child(scaled, child, next_depth, uniform_pos && any_pos);
                    self.traverse_inner(
                        child,
                        p,
                        &mut r,
                        &mut rk,
                        mode,
                        depth + 1,
                        next_fixed,
                        focus_prune,
                    )
                })
                .collect()
        } else {
            let saved = reaches[scaled].clone();
            let saved_rk = keys.reach_key[scaled];
            let saved_nk = keys.norm_key[scaled];
            let saved_depth = keys.depth[scaled];
            let mut vals = Vec::with_capacity(na);
            for a in 0..na {
                if skipped[a] {
                    vals.push(vec![0f32; NUM_CLASSES]);
                    continue;
                }
                let child = self.children[child_start + a] as usize;
                let sig = &sigma[a * NUM_CLASSES..(a + 1) * NUM_CLASSES];
                let uniform_pos = is_uniform_pow2_positive(sig);
                let mut any_pos = false;
                for h in 0..NUM_CLASSES {
                    let v = saved[h] * sig[h];
                    reaches[scaled][h] = v;
                    any_pos |= v > 0.0;
                }
                if !any_pos && scaled != p && (self.subtree_actors[child] & (1u32 << p)) == 0 {
                    vals.push(vec![0f32; NUM_CLASSES]);
                    continue;
                }
                keys.norm_key[scaled] = saved_nk;
                keys.depth[scaled] = saved_depth;
                keys.set_child(scaled, child, next_depth, uniform_pos && any_pos);
                match self.traverse_inner(
                    child,
                    p,
                    reaches,
                    keys,
                    mode,
                    depth + 1,
                    next_fixed,
                    focus_prune,
                ) {
                    Some(v) => vals.push(v),
                    None => {
                        reaches[scaled].copy_from_slice(&saved);
                        keys.reach_key[scaled] = saved_rk;
                        keys.norm_key[scaled] = saved_nk;
                        keys.depth[scaled] = saved_depth;
                        return None;
                    }
                }
            }
            reaches[scaled].copy_from_slice(&saved);
            keys.reach_key[scaled] = saved_rk;
            keys.norm_key[scaled] = saved_nk;
            keys.depth[scaled] = saved_depth;
            Some(vals)
        }
    }

    fn root_reaches(&self) -> Vec<Vec<f32>> {
        (0..self.n)
            .map(|_| (0..NUM_CLASSES).map(class_prob).collect())
            .collect()
    }

    /// A frozen or fully-ruled seat's own traversal writes nothing (every
    /// regret/strategy update is gated off), so iterate() skips it outright
    /// — exact, and worth ~seat-count x in hero mode where everyone else is
    /// frozen.
    pub(crate) fn seat_static(&self, p: usize) -> bool {
        self.seat_frozen[p] || (self.hero != Some(p) && fully_ruled(&self.seat_profiles[p]))
    }

    /// Install (or clear) the cooperative stop flag consulted by `iterate`,
    /// `gaps_and_evs` and `try_gaps_and_evs`.
    pub fn set_stop_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.stop_flag = flag;
    }

    #[inline]
    fn stop_requested(&self) -> bool {
        self.stop_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    }

    /// Test-only uncached f64 reference DCFR iteration calling the original
    /// `terminal_value` path (without `PackedDeck`, `TraverseScratch`, or
    /// `subtree_actors` zero-reach skip) to verify strategy/EV agreement.
    #[cfg(test)]
    pub(crate) fn iterate_uncached_f64_reference(&mut self) {
        self.pf_free = None;
        for p in 0..self.n {
            if self.seat_static(p) {
                continue;
            }
            let mut reaches = self.root_reaches();
            self.traverse_uncached_ref(0, p, &mut reaches);
        }
        self.iteration += 1;
        let t = self.iteration as f64;
        let pos = (t.powf(DCFR_ALPHA) / (t.powf(DCFR_ALPHA) + 1.0)) as f32;
        let neg = 0.5f32;
        let sd = ((t / (t + 1.0)).powf(DCFR_GAMMA)) as f32;
        unsafe {
            for r in self.regrets.slice_mut().iter_mut() {
                *r *= if *r > 0.0 { pos } else { neg };
            }
            for s in self.strat_sum.slice_mut().iter_mut() {
                *s *= sd;
            }
        }
    }

    #[cfg(test)]
    fn traverse_uncached_ref(&self, node: usize, p: usize, reaches: &mut [Vec<f32>]) -> Vec<f32> {
        checkpoint_tests::observe_update(node);
        let kind = self.nodes[node].kind;
        if kind != KIND_ACTION {
            let mut out = vec![0f32; NUM_CLASSES];
            self.terminal_value(node, p, reaches, &mut out);
            return out;
        }
        let (actor, na, data_off, child_start) = {
            let nd = &self.nodes[node];
            (
                nd.actor as usize,
                nd.actions.len(),
                nd.data_off,
                nd.child_start as usize,
            )
        };
        let forced = self.forced_sigma(node);
        let frozen = self.seat_frozen[actor];
        let mut sigma = vec![0f32; na * NUM_CLASSES];
        match &forced {
            Some(f) => sigma.copy_from_slice(f),
            None if !frozen => self.current_strategy(node, &mut sigma),
            _ => sigma.copy_from_slice(&self.average_strategy(node)),
        }
        let updates_here = forced.is_none() && !frozen;
        let skip_zero = (self.prune || forced.is_some()) && na > 1;
        let skipped: Vec<bool> = (0..na)
            .map(|a| {
                if !skip_zero {
                    return false;
                }
                if actor == p
                    && updates_here
                    && (self.iteration < PRUNE_WARMUP
                        || self.iteration.is_multiple_of(PRUNE_REFRESH))
                {
                    return false;
                }
                sigma[a * NUM_CLASSES..(a + 1) * NUM_CLASSES]
                    .iter()
                    .all(|&x| x == 0.0)
            })
            .collect();
        let scaled = if actor == p { p } else { actor };
        let saved = reaches[scaled].clone();
        let mut vals = Vec::with_capacity(na);
        for a in 0..na {
            if skipped[a] {
                vals.push(vec![0f32; NUM_CLASSES]);
                continue;
            }
            for h in 0..NUM_CLASSES {
                reaches[scaled][h] = saved[h] * sigma[a * NUM_CLASSES + h];
            }
            let child = self.children[child_start + a] as usize;
            vals.push(self.traverse_uncached_ref(child, p, reaches));
        }
        reaches[scaled].copy_from_slice(&saved);
        if actor == p {
            let mut out = vec![0f32; NUM_CLASSES];
            for h in 0..NUM_CLASSES {
                let mut v = 0f32;
                for (a, va) in vals.iter().enumerate() {
                    v += sigma[a * NUM_CLASSES + h] * va[h];
                }
                out[h] = v;
            }
            if updates_here {
                unsafe {
                    for (a, va) in vals.iter().enumerate() {
                        if skipped[a] {
                            continue;
                        }
                        for h in 0..NUM_CLASSES {
                            self.regrets
                                .add(data_off + a * NUM_CLASSES + h, va[h] - out[h]);
                            self.strat_sum.add(
                                data_off + a * NUM_CLASSES + h,
                                reaches[p][h] * sigma[a * NUM_CLASSES + h],
                            );
                        }
                    }
                }
            }
            out
        } else {
            let mut out = vec![0f32; NUM_CLASSES];
            for va in &vals {
                for h in 0..NUM_CLASSES {
                    out[h] += va[h];
                }
            }
            out
        }
    }

    pub fn iterate(&mut self) {
        self.try_iterate();
    }

    /// One DCFR iteration. Returns false — with the iteration count and
    /// discounting untouched — when the stop flag was raised part-way: the
    /// seats already swept keep their (complete) updates, the rest just
    /// missed one pass, which CFR absorbs.
    pub fn try_iterate(&mut self) -> bool {
        let done = self.try_iterate_inner();
        if done && self.leaf_refresh_due(self.iteration) {
            self.refresh_leaf_values();
        }
        if done && self.leaf3_refresh_due(self.iteration) {
            self.refresh_leaf3_values();
        }
        done
    }

    /// True when `closing_focus` has at least one strict ancestor and EVERY strict
    /// ancestor is fixed (`forced_sigma.is_some() || seat_frozen[actor]`).
    /// Only then can off-path sibling subtrees of strict ancestors be skipped safely.
    pub(crate) fn focus_ancestors_all_fixed(&self) -> bool {
        self.closing_focus.is_some()
            && !self.closing_focus_path.is_empty()
            && self.closing_focus_path.iter().all(|&(anc, _)| {
                let actor = self.nodes[anc].actor as usize;
                self.forced_sigma(anc).is_some() || self.seat_frozen[actor]
            })
    }

    /// Collect all `KIND_ACTION` node indices in the subtree rooted at `root`.
    pub(crate) fn subtree_action_nodes(&self, root: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut stack = vec![root];
        while let Some(u) = stack.pop() {
            let nd = &self.nodes[u];
            if nd.kind != KIND_ACTION {
                continue;
            }
            out.push(u);
            let cs = nd.child_start as usize;
            for a in 0..nd.actions.len() {
                stack.push(self.children[cs + a] as usize);
            }
        }
        out
    }

    /// Bitmask of seats that own at least one mutable (unforced, unfrozen) action node
    /// in the subtree rooted at `root`.
    fn subtree_mutable_seats(&self, root: usize) -> u32 {
        let mut mask = 0u32;
        for u in self.subtree_action_nodes(root) {
            let actor = self.nodes[u].actor as usize;
            if !self.seat_frozen[actor] && self.forced_sigma(u).is_none() {
                mask |= 1u32 << actor;
            }
        }
        mask
    }

    /// Only the first mutable decision of each seat needs to start a CFV pass.
    /// Before it, share the prefix (including reach scaling) between seats. At
    /// actor A, finish all earlier seats below A, update A, then descend with
    /// A's new policy for later seats. Siblings write disjoint arena blocks;
    /// no seat can observe an out-of-order update on its own path.
    #[allow(clippy::too_many_arguments)]
    fn update_frontier(
        &self,
        node: usize,
        seats: u32,
        reaches: &mut [Vec<f32>],
        keys: multiway::ReachKeys,
        updated: &[u64; MAX_SEATS],
        depth: u32,
        ancestors_fixed: bool,
        focus_prune: bool,
    ) -> bool {
        if self.stop_requested() {
            return false;
        }
        let nd = &self.nodes[node];
        let actor = nd.actor as usize;
        let bit = 1u32 << actor;
        let forced = self.forced_sigma(node);
        let fixed = forced.is_some() || self.seat_frozen[actor];
        let update = !fixed && seats & bit != 0;
        #[cfg(test)]
        if !update {
            checkpoint_tests::observe_update(node);
        }
        let descend = |group: u32, reaches: &mut [Vec<f32>]| {
            if group == 0 {
                return true;
            }
            let na = nd.actions.len();
            let mut stack = [0.0; 8 * NUM_CLASSES];
            let mut heap = Vec::new();
            let sigma = if let Some(policy) = &forced {
                policy.as_slice()
            } else if self.seat_frozen[actor] {
                heap = self.average_strategy(node);
                &heap
            } else {
                let len = na * NUM_CLASSES;
                let dst = if len <= stack.len() {
                    &mut stack[..len]
                } else {
                    heap.resize(len, 0.0);
                    &mut heap[..]
                };
                self.current_strategy(node, dst);
                &*dst
            };
            let only = focus_prune
                .then(|| self.closing_focus_path.get(depth as usize))
                .flatten()
                .and_then(|&(anc, a)| (anc == node).then_some(a));
            let mut saved = [0.0; NUM_CLASSES];
            saved.copy_from_slice(&reaches[actor]);
            let visit = |a: usize, r: &mut [Vec<f32>]| {
                let child = self.child(node, a);
                let pending = group & self.subtree_actors[child];
                if pending == 0 || only.is_some_and(|x| x != a) {
                    return true;
                }
                let sig = &sigma[a * NUM_CLASSES..(a + 1) * NUM_CLASSES];
                if (self.prune || forced.is_some()) && na > 1 && sig.iter().all(|&x| x == 0.0) {
                    return true;
                }
                let mut any = false;
                for h in 0..NUM_CLASSES {
                    r[actor][h] = saved[h] * sig[h];
                    any |= r[actor][h] > 0.0;
                }
                let mut child_keys = keys;
                if !fixed && pending.trailing_zeros() as usize > actor {
                    child_keys.seat_pass[actor] = updated[actor];
                }
                child_keys.set_child(
                    actor,
                    child,
                    (depth + 1) as u16,
                    any && is_uniform_pow2_positive(sig),
                );
                self.update_frontier(
                    child,
                    pending,
                    r,
                    child_keys,
                    updated,
                    depth + 1,
                    ancestors_fixed && fixed,
                    focus_prune,
                )
            };
            if depth < par_depth_limit() && na > 1 {
                (0..na)
                    .into_par_iter()
                    .all(|a| visit(a, &mut reaches.to_vec()))
            } else {
                let ok = (0..na).all(|a| visit(a, reaches));
                reaches[actor].copy_from_slice(&saved);
                ok
            }
        };
        if !update {
            return descend(seats, reaches);
        }
        if !descend(seats & (bit - 1), reaches) {
            return false;
        }
        let mut pass = keys;
        pass.seat_pass[..actor].copy_from_slice(&updated[..actor]);
        if let Some((samples, seed, true)) = self.sample_rotation {
            pass.sample_window =
                multiway::SampleWindow::from_rotation(seed, self.iteration, actor, samples);
        }
        self.traverse_into(
            node,
            actor,
            reaches,
            &mut pass,
            0,
            depth,
            ancestors_fixed,
            focus_prune,
            &mut [0.0; NUM_CLASSES],
        ) && descend(seats & !(bit | (bit - 1)), reaches)
    }

    fn try_iterate_inner(&mut self) -> bool {
        if self.rnr_active().is_some() {
            return self.try_iterate_rnr();
        }
        self.pf_free = None;
        let focus_prune = self.focus_ancestors_all_fixed();
        let focus_seats = if focus_prune {
            self.subtree_mutable_seats(self.closing_focus.unwrap().0)
        } else {
            u32::MAX
        };
        let mut seats = focus_seats & self.subtree_actors[0];
        for p in 0..self.n {
            if self.seat_static(p) {
                seats &= !(1 << p);
            }
        }
        if seats != 0
            && !self.update_frontier(
                0,
                seats,
                &mut self.root_reaches(),
                multiway::ReachKeys::new_pass(self.n),
                &multiway::ReachKeys::next_seat_passes(self.n),
                0,
                true,
                focus_prune,
            )
        {
            return false;
        }
        if self.stop_requested() {
            return false;
        }
        self.iteration += 1;
        // DCFR discounting
        let t = self.iteration as f64;
        let pos = (t.powf(DCFR_ALPHA) / (t.powf(DCFR_ALPHA) + 1.0)) as f32;
        let neg = 0.5f32; // beta = 0
        let sd = ((t / (t + 1.0)).powf(DCFR_GAMMA)) as f32;
        if self.compact.is_some() {
            let focus_nodes =
                focus_prune.then(|| self.subtree_action_nodes(self.closing_focus.unwrap().0));
            if let Some(c) = self.compact.as_mut() {
                if let Some(focus_nodes) = focus_nodes {
                    c.discount_nodes(pos, neg, sd, &focus_nodes, &self.nodes, &self.seat_frozen);
                } else {
                    c.discount_all(pos, neg, sd, &self.nodes, &self.seat_frozen);
                }
            }
            return true;
        }
        // SAFETY: no traversal is running; &mut self guarantees exclusivity
        unsafe {
            if focus_prune {
                // Only discount nodes inside the focused subtree so skipped off-path
                // nodes do not decay their learned strategies toward uniform.
                let focus_nodes = self.subtree_action_nodes(self.closing_focus.unwrap().0);
                let regs = self.regrets.slice_mut();
                let ss = self.strat_sum.slice_mut();
                for u in focus_nodes {
                    let node = &self.nodes[u];
                    let len = node.actions.len() * NUM_CLASSES;
                    for r in &mut regs[node.data_off..node.data_off + len] {
                        *r *= if *r > 0.0 { pos } else { neg };
                    }
                    if !self.seat_frozen[node.actor as usize] {
                        for s in &mut ss[node.data_off..node.data_off + len] {
                            *s *= sd;
                        }
                    }
                }
            } else {
                for r in self.regrets.slice_mut().iter_mut() {
                    *r *= if *r > 0.0 { pos } else { neg };
                }
                if self.seat_frozen.iter().any(|&f| f) {
                    // Frozen seats' strategy sums receive no additions — that
                    // average IS their play (see reset_learning) — so discounting
                    // them would only decay the pinned averages until they
                    // underflow average_strategy's 1e-12 floor and flip to
                    // uniform. Skip their blocks.
                    let ss = self.strat_sum.slice_mut();
                    for node in &self.nodes {
                        if node.kind != KIND_ACTION || self.seat_frozen[node.actor as usize] {
                            continue;
                        }
                        let len = node.actions.len() * NUM_CLASSES;
                        for s in &mut ss[node.data_off..node.data_off + len] {
                            *s *= sd;
                        }
                    }
                } else {
                    for s in self.strat_sum.slice_mut().iter_mut() {
                        *s *= sd;
                    }
                }
            }
        }
        true
    }

    /// Per-player best-response gap (bb): how much player p gains by best
    /// responding to everyone else's average strategy. Adaptive profiles keep
    /// their forced actions when measuring this constrained convergence gap.
    pub fn br_gaps(&self) -> Vec<f64> {
        self.gaps_and_evs().0
    }

    /// Best-response gaps and average-strategy EVs. The paired traversal shares
    /// terminal evaluation but preserves each output's own pruning/reduction.
    /// Returns an error if the evaluation traversal did not complete (for
    /// example due to cancellation or a closing all-in EV calculation failure),
    /// even if the stop flag has since been cleared.
    pub fn try_gaps_and_evs(&self) -> Result<(Vec<f64>, Vec<f64>), String> {
        self.checkpoint_gaps_and_evs().ok_or_else(|| {
            if self.stop_requested() {
                "preflop gap and EV calculation stopped before completion".into()
            } else {
                "preflop gap and EV calculation did not complete".into()
            }
        })
    }

    /// Best-response gaps and average-strategy EVs. The paired traversal shares
    /// terminal evaluation but preserves each output's own pruning/reduction.
    pub fn gaps_and_evs(&self) -> (Vec<f64>, Vec<f64>) {
        // Preserve the public signature and pre-set-stop zero result. Callers
        // with a stop flag must discard canceled values, as the preflop worker
        // already does before publishing a checkpoint or declaring convergence.
        self.checkpoint_gaps_and_evs()
            .unwrap_or_else(|| (vec![0.0; self.n], vec![0.0; self.n]))
    }

    /// EV per player (bb) under the average strategy profile.
    pub fn evs(&self) -> Vec<f64> {
        self.gaps_and_evs().1
    }

    // ----- queries -----

    /// Child node index for action `a` of action node `node`.
    pub fn child(&self, node: usize, a: usize) -> usize {
        self.children[self.nodes[node].child_start as usize + a] as usize
    }

    /// Walk a path of action indices, tracking every player's reach under the
    /// average strategies. Returns (node, reaches).
    pub fn walk(&self, path: &[usize]) -> Result<(usize, Vec<Vec<f32>>), String> {
        let mut node = 0usize;
        let mut reaches = self.root_reaches();
        for &a in path {
            let nd = &self.nodes[node];
            if nd.kind != KIND_ACTION || a >= nd.actions.len() {
                return Err("bad path".into());
            }
            let sigma = self.average_strategy(node);
            let actor = nd.actor as usize;
            for h in 0..NUM_CLASSES {
                reaches[actor][h] *= sigma[a * NUM_CLASSES + h];
            }
            node = self.children[nd.child_start as usize + a] as usize;
        }
        Ok((node, reaches))
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PActionFreq {
    pub label: String,
    pub kind: String,
    pub to: f64,
    /// Combo-weighted aggregate frequency over the actor's reaching range.
    pub freq: f32,
}

/// One node along the walked line, for the Browse-style action ribbon:
/// every available action with its frequency, plus which one was taken.
#[derive(Debug, Clone, Serialize)]
pub struct PfHistoryStep {
    pub strategy_note: Option<String>,
    /// "action" | "fold_win" | "pot_share"
    pub kind: String,
    pub actor_pos: String,
    pub pot: f64,
    pub actions: Vec<PActionFreq>,
    pub chosen: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PreflopNodeView {
    /// Independent-class model probability, not a card-removal-adjusted deal probability.
    pub branch_probability: f64,
    pub low_reach: bool,
    /// Source of the policy actually used at this node, not a confidence score.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_evidence: Option<evidence::ModelEvidence>,
    /// Read-only accounting of the current HU terminal approximation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub continuation: Option<ContinuationEstimate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contextual_prediction: Option<contextual::ContextualStatus>,
    /// Present when strategy is unavailable; do not display action frequencies as a solution.
    pub strategy_note: Option<String>,
    /// "action" | "fold_win" | "pot_share"
    pub kind: String,
    pub actor: Option<usize>,
    pub actor_pos: Option<String>,
    pub positions: Vec<String>,
    pub pot: f64,
    pub invested: Vec<f64>,
    pub live: Vec<bool>,
    pub actions: Vec<PActionFreq>,
    /// Action nodes: the actor's average strategy, na x 169 flattened.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strategy: Option<Vec<f32>>,
    /// Fraction of each class's combos still in the actor's range (0..1).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reach: Option<Vec<f32>>,
    /// pot_share with exactly two live players: exportable to the postflop solver.
    pub exportable: bool,
    /// pot_share with exactly three live players: exportable to the 3-way solver.
    pub exportable3: bool,
    /// One entry per node along the path, plus the current node (chosen=None).
    pub history: Vec<PfHistoryStep>,
    /// Per-seat arriving range (fraction of each class's combos still held),
    /// for LIVE seats; empty vectors for folded seats. Lets the UI show the
    /// ranges that reach a terminal (e.g. the flop).
    pub reaches_all: Vec<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spr: Option<f64>,
    /// pot_share terminals with side pots: main pot first.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub side_pots: Vec<PfSidePot>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PfSidePot {
    pub amount: f64,
    /// Positions of the live seats that can win this pot.
    pub seats: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PreflopExport {
    pub pot_type: crate::query::PostflopPotType,
    pub oop_pos: String,
    pub ip_pos: String,
    pub range_oop: String,
    pub range_ip: String,
    pub pot_bb: f64,
    pub eff_stack_bb: f64,
    /// Carried over so the postflop solve rakes the same game.
    pub rake_pct: f64,
    pub rake_cap: f64,
    /// Tournament payouts, each flop player's chips behind and every other
    /// player's stack, when the preflop game pays ICM.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub icm: Option<crate::icm::postflop::PostflopIcm>,
}

/// A three-live flop exported to the 3-way postflop solver (postflop action
/// order: first to act first).
#[derive(Debug, Clone, Serialize)]
pub struct PreflopExport3 {
    pub positions: Vec<String>,
    pub ranges: Vec<String>,
    pub pot_bb: f64,
    pub stacks_bb: Vec<f64>,
    pub rake_pct: f64,
    pub rake_cap: f64,
    /// Tournament payouts and every other player's stack (ICM games).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub icm: Option<crate::icm::postflop::PostflopIcm>,
}

impl PreflopSolver {
    /// The postflop ICM settings for a flop node: the game's payouts, the
    /// flop players' chips behind (heads-up only; 3-way spots take them
    /// from the tree) and the stacks of everyone else, folded players at
    /// this table included.
    fn export_icm(
        &self,
        nd: &PNode,
        flop: &[usize],
        with_behind: bool,
    ) -> Option<crate::icm::postflop::PostflopIcm> {
        let icm = self.cfg.icm.as_ref()?;
        let mut others: Vec<f64> = (0..self.n)
            .filter(|i| !flop.contains(i))
            .map(|i| self.cfg.left(i, nd.invested[i]))
            .filter(|&x| x > 1e-9)
            .collect();
        others.extend(icm.field.iter().copied());
        // the players on the flop keep their bounties, the rest are together
        let bounties = icm.bounties.as_ref().map(|b| Bounties {
            seats: flop.iter().map(|&i| b.seats[i]).collect(),
            elsewhere: (0..self.n)
                .filter(|i| !flop.contains(i))
                .fold(b.elsewhere, |sum, i| sum + b.seats[i]),
            ..b.clone()
        });
        Some(crate::icm::postflop::PostflopIcm {
            payouts: icm.payouts.clone(),
            behind: with_behind.then(|| {
                flop.iter()
                    .map(|&i| self.cfg.left(i, nd.invested[i]))
                    .collect()
            }),
            others,
            field_groups: icm.field_groups.clone(),
            bounties,
        })
    }

    /// The payouts (and bounties) a flop leaf of [`Self::hu_flop_leaves`] is
    /// played for; `None` in a game for chips.
    pub fn leaf_payouts(&self, leaf: &FlopLeaf) -> Option<crate::icm::postflop::PostflopIcm> {
        let nd = &self.nodes[leaf.node];
        let seats: Vec<usize> = self
            .postflop_order()
            .into_iter()
            .filter(|&i| nd.live & (1 << i) != 0)
            .collect();
        self.export_icm(nd, &seats, true)
    }

    /// Reach-weighted aggregate frequency of each action at `node`.
    fn action_freqs(&self, node: usize, reaches: &[Vec<f32>]) -> Vec<PActionFreq> {
        let nd = &self.nodes[node];
        let actor = nd.actor as usize;
        let sigma = self.average_strategy(node);
        let na = nd.actions.len();
        let mut tot = 0f64;
        let mut freqs = vec![0f64; na];
        for h in 0..NUM_CLASSES {
            let w = reaches[actor][h] as f64;
            tot += w;
            for a in 0..na {
                freqs[a] += w * sigma[a * NUM_CLASSES + h] as f64;
            }
        }
        nd.actions
            .iter()
            .enumerate()
            .map(|(a, act)| PActionFreq {
                label: act.label(),
                kind: act.kind.as_str().to_string(),
                to: act.to,
                freq: if tot > 1e-12 {
                    (freqs[a] / tot) as f32
                } else {
                    0.0
                },
            })
            .collect()
    }

    fn kind_str(kind: u8) -> String {
        match kind {
            KIND_ACTION => "action",
            KIND_FOLD_WIN => "fold_win",
            _ => "pot_share",
        }
        .to_string()
    }

    fn strategy_note(&self, node: usize, unreachable: &Option<String>) -> Option<String> {
        if unreachable.is_some() {
            return unreachable.clone();
        }
        let nd = &self.nodes[node];
        if nd.kind != KIND_ACTION || self.forced_sigma(node).is_some() {
            return None;
        }
        let empty = if let Some(c) = &self.compact {
            unsafe { !c.node_has_strat(nd.data_off) }
        } else {
            // SAFETY: read-only query while the server holds the solver lock.
            let sums = unsafe { self.strat_sum.slice() };
            sums[nd.data_off..nd.data_off + nd.actions.len() * NUM_CLASSES]
                .iter()
                .all(|v| *v <= 0.0)
        };
        if empty {
            Some(format!("Not solved — {} has no accumulated strategy at this point. Re-solve after applying the player models.", self.cfg.positions[nd.actor as usize]))
        } else {
            None
        }
    }

    pub fn node_view(&self, path: &[usize]) -> Result<PreflopNodeView, String> {
        // walk the path, capturing a ribbon entry at every node passed
        let mut node = 0usize;
        let mut reaches = self.root_reaches();
        let mut history: Vec<PfHistoryStep> = Vec::with_capacity(path.len() + 1);
        let mut unreachable = None;
        for &a in path {
            let nd = &self.nodes[node];
            if nd.kind != KIND_ACTION || a >= nd.actions.len() {
                return Err("bad path".into());
            }
            history.push(PfHistoryStep {
                strategy_note: self.strategy_note(node, &unreachable),
                kind: Self::kind_str(nd.kind),
                actor_pos: self.cfg.positions[nd.actor as usize].clone(),
                pot: nd.pot,
                actions: self.action_freqs(node, &reaches),
                chosen: Some(a),
            });
            let sigma = self.average_strategy(node);
            let actor = nd.actor as usize;
            for h in 0..NUM_CLASSES {
                reaches[actor][h] *= sigma[a * NUM_CLASSES + h];
            }
            if unreachable.is_none() && reaches[actor].iter().all(|w| *w == 0.0) {
                unreachable = Some(format!("Unreachable branch — {} never takes {} with the range arriving here under the current model/strategy. Choose a used action, or change the model and re-solve.", self.cfg.positions[actor], nd.actions[a].label()));
            }
            node = self.child(node, a);
        }
        {
            let nd = &self.nodes[node];
            history.push(PfHistoryStep {
                strategy_note: self.strategy_note(node, &unreachable),
                kind: Self::kind_str(nd.kind),
                actor_pos: if nd.kind == KIND_ACTION {
                    self.cfg.positions[nd.actor as usize].clone()
                } else {
                    String::new()
                },
                pot: nd.pot,
                actions: if nd.kind == KIND_ACTION {
                    self.action_freqs(node, &reaches)
                } else {
                    Vec::new()
                },
                chosen: None,
            });
        }
        let nd = &self.nodes[node];
        let live: Vec<bool> = (0..self.n).map(|i| nd.live & (1 << i) != 0).collect();
        let kind = Self::kind_str(nd.kind);
        let (actions, strategy, reach, actor, actor_pos) = if nd.kind == KIND_ACTION {
            let actor = nd.actor as usize;
            let sigma = self.average_strategy(node);
            let actions = self.action_freqs(node, &reaches);
            let reach: Vec<f32> = (0..NUM_CLASSES)
                .map(|h| (reaches[actor][h] / class_prob(h)).min(1.0))
                .collect();
            (
                actions,
                Some(sigma),
                Some(reach),
                Some(actor),
                Some(self.cfg.positions[actor].clone()),
            )
        } else {
            (Vec::new(), None, None, None, None)
        };
        let strategy_note = self.strategy_note(node, &unreachable);
        // The postflop solvers start from one pot with chips behind every seat.
        let one_pot = nd.side_pots.is_empty();
        let exportable = unreachable.is_none()
            && nd.kind == KIND_POT_SHARE
            && nd.live.count_ones() == 2
            && one_pot;
        let exportable3 = unreachable.is_none()
            && nd.kind == KIND_POT_SHARE
            && nd.live.count_ones() == 3
            && one_pot
            && (0..self.n)
                .all(|i| nd.live & (1 << i) == 0 || self.cfg.left(i, nd.invested[i]) > 1e-9);
        let spr = if nd.kind == KIND_POT_SHARE {
            let mut min_left = f64::MAX;
            for i in 0..self.n {
                if nd.live & (1 << i) != 0 {
                    min_left = min_left.min(self.cfg.left(i, nd.invested[i]));
                }
            }
            Some((min_left / nd.pot).max(0.0))
        } else {
            None
        };
        let reaches_all: Vec<Vec<f32>> = (0..self.n)
            .map(|i| {
                if nd.live & (1 << i) != 0 {
                    (0..NUM_CLASSES)
                        .map(|h| (reaches[i][h] / class_prob(h)).min(1.0))
                        .collect()
                } else {
                    Vec::new()
                }
            })
            .collect();
        let branch_probability: f64 = reaches
            .iter()
            .map(|r| r.iter().map(|&w| w as f64).sum::<f64>())
            .product();
        Ok(PreflopNodeView {
            branch_probability,
            low_reach: !path.is_empty() && branch_probability < 1e-5,
            model_evidence: self.node_model_evidence(node, strategy_note.as_deref()),
            continuation: if unreachable.is_none() {
                self.continuation_estimate(node, &reaches)
            } else {
                None
            },
            contextual_prediction: self.contextual_status(node),
            strategy: if strategy_note.is_none() {
                strategy
            } else {
                None
            },
            strategy_note,
            kind,
            actor,
            actor_pos,
            positions: self.cfg.positions.clone(),
            pot: nd.pot,
            invested: nd.invested.to_vec(),
            live,
            actions,
            reach,
            exportable,
            exportable3,
            spr,
            history,
            reaches_all,
            side_pots: nd
                .side_pots
                .iter()
                .map(|&(amount, mask)| PfSidePot {
                    amount,
                    seats: (0..self.n)
                        .filter(|&i| mask & (1 << i) != 0)
                        .map(|i| self.cfg.positions[i].clone())
                        .collect(),
                })
                .collect(),
        })
    }

    /// Conditional ranges + pot/stack for a heads-up flop terminal, in the
    /// postflop solver's spot format.
    /// The ranges, pot and stacks at a flop with three live players, in
    /// postflop action order, for the 3-way postflop solver.
    pub fn export_spot_3way(&self, path: &[usize]) -> Result<PreflopExport3, String> {
        if let Some(note) = self.node_view(path)?.strategy_note {
            return Err(note);
        }
        let (node, reaches) = self.walk(path)?;
        let nd = &self.nodes[node];
        if nd.kind != KIND_POT_SHARE || nd.live.count_ones() != 3 {
            return Err("3-way export needs a flop node with exactly three live players".into());
        }
        let seats: Vec<usize> = self
            .postflop_order()
            .into_iter()
            .filter(|&i| nd.live & (1 << i) != 0)
            .collect();
        let range_of = |seat: usize| -> String {
            let mut parts: Vec<String> = Vec::new();
            for (h, &rw) in reaches[seat].iter().enumerate() {
                let w = (rw / class_prob(h)).min(1.0);
                if w > 0.995 {
                    parts.push(equity::class_label(h));
                } else if w > 0.005 {
                    parts.push(format!("{}:{:.3}", equity::class_label(h), w));
                }
            }
            parts.join(",")
        };
        Ok(PreflopExport3 {
            positions: seats
                .iter()
                .map(|&i| self.cfg.positions[i].clone())
                .collect(),
            ranges: seats.iter().map(|&i| range_of(i)).collect(),
            pot_bb: nd.pot,
            stacks_bb: seats
                .iter()
                .map(|&i| self.cfg.left(i, nd.invested[i]))
                .collect(),
            rake_pct: self.cfg.rake_pct,
            rake_cap: self.cfg.rake_cap,
            icm: self.export_icm(nd, &seats, false),
        })
    }

    pub fn export_spot(&self, path: &[usize]) -> Result<PreflopExport, String> {
        if let Some(note) = self.node_view(path)?.strategy_note {
            return Err(note);
        }
        let (node, reaches) = self.walk(path)?;
        let nd = &self.nodes[node];
        if nd.kind != KIND_POT_SHARE || nd.live.count_ones() != 2 {
            return Err("export needs a flop node with exactly two live players".into());
        }
        let order = self.postflop_order();
        let live_seats: Vec<usize> = order
            .into_iter()
            .filter(|&i| nd.live & (1 << i) != 0)
            .collect();
        let (oop, ip) = (live_seats[0], live_seats[1]);
        let range_of = |seat: usize| -> String {
            let mut parts: Vec<String> = Vec::new();
            for (h, &rw) in reaches[seat].iter().enumerate() {
                let w = (rw / class_prob(h)).min(1.0);
                if w > 0.995 {
                    parts.push(equity::class_label(h));
                } else if w > 0.005 {
                    parts.push(format!("{}:{:.3}", equity::class_label(h), w));
                }
            }
            parts.join(",")
        };
        Ok(PreflopExport {
            pot_type: match nd.raises {
                0 => crate::query::PostflopPotType::Limped,
                1 => crate::query::PostflopPotType::SingleRaised,
                _ => crate::query::PostflopPotType::ThreeBetPlus,
            },
            oop_pos: self.cfg.positions[oop].clone(),
            ip_pos: self.cfg.positions[ip].clone(),
            range_oop: range_of(oop),
            range_ip: range_of(ip),
            pot_bb: nd.pot,
            eff_stack_bb: self
                .cfg
                .left(oop, nd.invested[oop])
                .min(self.cfg.left(ip, nd.invested[ip])),
            rake_pct: self.cfg.rake_pct,
            rake_cap: self.cfg.rake_cap,
            icm: self.export_icm(nd, &[oop, ip], true),
        })
    }

    /// Reach-weighted per-seat, per-bucket, per-class propensities under the
    /// current average strategies: (weight, continue-mass, raise-mass). One
    /// full-tree pass; the raw material for equilibrium-distortion profiles.
    fn bucket_summaries(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let sz = self.n * NUM_BUCKETS * NUM_CLASSES;
        let mut w = vec![0f64; sz];
        let mut c = vec![0f64; sz];
        let mut r = vec![0f64; sz];
        let mut reaches = self.root_reaches();
        self.sum_walk(0, &mut reaches, &mut w, &mut c, &mut r);
        (w, c, r)
    }

    fn sum_walk(
        &self,
        node: usize,
        reaches: &mut [Vec<f32>],
        w: &mut [f64],
        c: &mut [f64],
        r: &mut [f64],
    ) {
        let nd = &self.nodes[node];
        if nd.kind != KIND_ACTION {
            return;
        }
        let actor = nd.actor as usize;
        let na = nd.actions.len();
        let sigma = self.average_strategy(node);
        let base = (actor * NUM_BUCKETS + nd.bucket as usize) * NUM_CLASSES;
        for h in 0..NUM_CLASSES {
            let wt = reaches[actor][h] as f64;
            if wt <= 0.0 {
                continue;
            }
            let mut fold = 0f64;
            let mut aggr = 0f64;
            for (a, act) in nd.actions.iter().enumerate() {
                let s = sigma[a * NUM_CLASSES + h] as f64;
                match act.kind.as_str() {
                    "fold" => fold += s,
                    "raise" | "jam" => aggr += s,
                    _ => {}
                }
            }
            w[base + h] += wt;
            c[base + h] += wt * (1.0 - fold);
            r[base + h] += wt * aggr;
        }
        let saved = reaches[actor].clone();
        for a in 0..na {
            for h in 0..NUM_CLASSES {
                reaches[actor][h] = saved[h] * sigma[a * NUM_CLASSES + h];
            }
            self.sum_walk(self.child(node, a), reaches, w, c, r);
        }
        reaches[actor].copy_from_slice(&saved);
    }

    /// Generate a seat profile from measured or custom targets. Generic ranges
    /// use the fixed reference ordering; optional datasets supply contextual
    /// entry rates or empirical opening policies directly. A baseline solve
    /// supplies bucket reach weights (iteration > 0), not the hand ordering.
    pub fn generate_profile(
        &self,
        seat: usize,
        stats: &HudStats,
        name: &str,
    ) -> Result<(SeatProfile, ImpliedStats), String> {
        if seat >= self.n {
            return Err("no such seat".into());
        }
        validate_stats(stats)?;
        let dataset_row = stats
            .dataset
            .as_ref()
            .map(|d| d.resolve(&self.cfg, seat))
            .transpose()?;
        // In unstraddled histories BB's unopened "policy" is only a free-check
        // placeholder. Facing a live straddle it is a paid decision. Generate
        // that unsupported entry from aggregate stats instead of copying 100% calls.
        let paid_bb_entry = self.cfg.has_straddle() && seat + 1 == self.n;
        if self.iteration == 0 {
            return Err("solve the unlocked game first — profiles distort that equilibrium".into());
        }
        let (w, c, _r) = self.bucket_summaries();
        let idx = |s: usize, b: usize, h: usize| (s * NUM_BUCKETS + b) * NUM_CLASSES + h;
        // Per-bucket reach mass for this seat and for the table average: how
        // much the baseline actually visits each bucket. Two failure modes
        // need fallbacks. (1) Structurally impossible seat/bucket pairs (the
        // first seat to act never faces limps; without limps it never faces
        // a single raise): the seat has zero mass while the table has plenty
        // — its share of the blend must go to the table no matter what the
        // naivete dial says. (2) Buckets NOBODY reaches (converged
        // equilibria never open-limp; HU has no squeeze spots): the
        // propensities are exact zeros or float noise, and ranking noise
        // fills ranges bottom-up (class-index order starts at 22/32o) — no
        // equilibrium to distort, so ordering and targets fade to card
        // appeal / human defaults. 1e-3 = ~0.1% of hands ever getting there.
        let mut m_mine = [0f64; NUM_BUCKETS];
        let mut m_table = [0f64; NUM_BUCKETS];
        for b in 0..NUM_BUCKETS {
            for h in 0..NUM_CLASSES {
                m_mine[b] += w[idx(seat, b, h)];
                for q in 0..self.n {
                    m_table[b] += w[idx(q, b, h)];
                }
            }
            m_table[b] /= self.n as f64;
        }
        let mine_conf: Vec<f64> = (0..NUM_BUCKETS)
            .map(|b| (m_mine[b] / 1e-3).min(1.0))
            .collect();
        let mine_share: Vec<f64> = (0..NUM_BUCKETS)
            .map(|b| (1.0 - stats.flatten) * mine_conf[b])
            .collect();
        let bucket_conf: Vec<f64> = (0..NUM_BUCKETS)
            .map(|b| {
                let mass = mine_share[b] * m_mine[b] + (1.0 - mine_share[b]) * m_table[b];
                (mass / 1e-3).min(1.0)
            })
            .collect();
        // per-class propensity, split by source
        let mine_table = |b: usize, h: usize, of: &Vec<f64>| -> (f64, f64) {
            let mine = if w[idx(seat, b, h)] > 1e-12 {
                of[idx(seat, b, h)] / w[idx(seat, b, h)]
            } else {
                0.0
            };
            let (mut tw, mut tv) = (0f64, 0f64);
            for q in 0..self.n {
                tw += w[idx(q, b, h)];
                tv += of[idx(q, b, h)];
            }
            let table = if tw > 1e-12 { tv / tw } else { 0.0 };
            (mine, table)
        };
        // combo-weighted baseline continue% of a bucket at an EXPLICIT
        // seat/table blend — ratios between buckets must compare the same
        // source, or a seat with no vs-raise data of its own ends up with
        // the table's (BB-defense-wide) numerator over its own tight
        // opening-rate denominator and defends more than its VPIP.
        let cont_share = |b: usize, ms: f64| -> f64 {
            let mut num = 0f64;
            for h in 0..NUM_CLASSES {
                let (mine, table) = mine_table(b, h, &c);
                num += class_combos(h) as f64 * (ms * mine + (1.0 - ms) * table);
            }
            num / 1326.0
        };
        let fourbet = stats.fourbet.unwrap_or(stats.threebet * 0.4);
        let mut targets = [(0f64, 0f64); NUM_BUCKETS]; // (continue, raise)
                                                       // Entry buckets: the measured first-in / vs-limpers rates when
                                                       // given; else PFR raises and the VPIP−PFR gap limps — the only
                                                       // reading of VPIP/PFR alone, and a poor one for regs, whose gap is
                                                       // calls (a 17/12 TAG open-limps ~2%, not 5%).
        let gap = ((stats.vpip - stats.pfr) / 100.0).max(0.0);
        let fi_raise = stats
            .open_raise
            .map(|v| v / 100.0)
            .unwrap_or(stats.pfr / 100.0);
        let fi_limp = stats.open_limp.map(|v| v / 100.0).unwrap_or(gap);
        targets[BUCKET_UNOPENED as usize] = ((fi_raise + fi_limp).min(1.0), fi_raise.min(1.0));
        let vl_raise = stats
            .iso_raise
            .map(|v| v / 100.0)
            .unwrap_or(stats.pfr / 100.0);
        let vl_limp = stats.limp_behind.map(|v| v / 100.0).unwrap_or(gap);
        targets[BUCKET_VS_LIMPS as usize] = ((vl_raise + vl_limp).min(1.0), vl_raise.min(1.0));
        // Continue-vs-aggression targets: the equilibrium's tightening ratio
        // (bucket continue% over unopened continue%, SAME data source for
        // both) applied to the player's VPIP, blended toward a plain human
        // default (a fraction of VPIP) by naiveté — naive players don't
        // tighten the way equilibrium economics say — and by bucket
        // confidence, so an unreached bucket stays sane when the profile is
        // saved and applied to a game where it IS live.
        let gated_cont = |b: u8, dflt_frac: f64, floor: f64| -> f64 {
            let bi = b as usize;
            // Both shares at the SAME seat/table blend, limited by the WEAKER
            // of the two seat-confidences: a seat with no data of its own in
            // either bucket (the last blind never acts in an unopened pot;
            // the first seat never faces limps) must fall back to the table
            // for both, or a real propensity gets divided by a structural
            // zero and the target saturates at 100%.
            let ms = mine_share[bi].min(mine_share[BUCKET_UNOPENED as usize]);
            let ratio = cont_share(bi, ms) / cont_share(BUCKET_UNOPENED as usize, ms).max(0.01);
            let obs = (ratio * stats.vpip / 100.0).min(1.0);
            let dflt = stats.vpip / 100.0 * dflt_frac;
            let w_eq = bucket_conf[bi] * (1.0 - stats.flatten);
            (w_eq * obs + (1.0 - w_eq) * dflt).clamp(floor, 1.0)
        };
        targets[BUCKET_VS_RAISE as usize] = (
            match (stats.cont_vs_raise, &stats.cont_vs_raise_bands) {
                (Some(c), _) => (c / 100.0).clamp(stats.threebet / 100.0, 1.0),
                // Bands without the single stat: anchor the band-less
                // fallback policy at the bands' mean — a mid response —
                // instead of a VPIP blend that never saw the measured data.
                (None, Some(bands)) => {
                    let mean = bands.iter().map(|(_, p)| p).sum::<f64>() / bands.len() as f64;
                    (mean / 100.0).clamp(stats.threebet / 100.0, 1.0)
                }
                (None, None) => gated_cont(BUCKET_VS_RAISE, 0.65, stats.threebet / 100.0),
            },
            stats.threebet / 100.0,
        );
        targets[BUCKET_SQUEEZE as usize] = (
            match stats.cont_squeeze {
                Some(c) => (c / 100.0).clamp(stats.squeeze / 100.0, 1.0),
                None => gated_cont(BUCKET_SQUEEZE, 0.5, stats.squeeze / 100.0),
            },
            stats.squeeze / 100.0,
        );
        targets[BUCKET_VS_3BET as usize] = (
            (1.0 - stats.fold_to_3bet / 100.0).clamp(0.0, 1.0),
            (fourbet / 100.0).clamp(0.0, 1.0),
        );
        // Position: one VPIP/PFR is the player's AVERAGE over the seats. A
        // fixed GTO prior says how much wider each seat opens than the table
        // mean (100bb cash RFI widths: 9-max UTG ~11% ... BTN ~42%, SB ~35%;
        // an n-handed table takes the LAST n-2 non-blind widths, so 6-max
        // UTG ~16%), and naivete says how much of that shape the player has
        // (0 = fully positional, 1 = the same width everywhere). Deliberately
        // NOT read off the baseline: with profiles installed the baseline is
        // seven identical ruled seats plus one exploiting hero, which is no
        // positional shape at all. Applied in full to the first-in bucket
        // and damped (sqrt) to the over-limpers bucket, where the multiway
        // pot flattens position.
        let prior: Vec<f64> = {
            const RFI: [f64; 7] = [11.0, 12.5, 14.0, 16.0, 19.5, 26.0, 42.0]; // 9-max UTG..BTN
            const SB_RFI: f64 = 35.0;
            let non_blind: Vec<usize> =
                (0..self.n).filter(|&q| !self.cfg.posted_blind(q)).collect();
            let mut p = vec![f64::NAN; self.n];
            for (j, &q) in non_blind.iter().rev().enumerate() {
                p[q] = RFI[RFI.len().saturating_sub(j + 1)]; // BTN = 42, then 26, ...; extras = 11
            }
            // blinds: a SB raises first-in ~35% when folded to; the last
            // blind (BB) never opens first-in and takes no shape
            let blinds: Vec<usize> = (0..self.n).filter(|&q| self.cfg.posted_blind(q)).collect();
            for (j, &q) in blinds.iter().enumerate() {
                p[q] = if j + 1 < blinds.len() {
                    SB_RFI
                } else {
                    f64::NAN
                };
            }
            let vals: Vec<f64> = p.iter().cloned().filter(|v| !v.is_nan()).collect();
            let mean = if vals.is_empty() {
                1.0
            } else {
                vals.iter().sum::<f64>() / vals.len() as f64
            };
            p.into_iter()
                .map(|v| {
                    if v.is_nan() {
                        1.0
                    } else {
                        (v / mean).clamp(0.3, 3.0)
                    }
                })
                .collect()
        };
        let pos_factor = |b: usize| -> f64 {
            let pos = if b == BUCKET_VS_LIMPS as usize {
                prior[seat].sqrt()
            } else {
                prior[seat]
            };
            (1.0 - stats.flatten) * pos + stats.flatten
        };
        for b in [BUCKET_UNOPENED as usize, BUCKET_VS_LIMPS as usize] {
            let (tc, tr) = targets[b];
            let f = pos_factor(b);
            let tc2 = (tc * f).min(1.0);
            let tr2 = (tr * f).min(tc2);
            targets[b] = (tc2, tr2);
        }
        // Dataset rows already contain positional/table-size effects. Applying
        // the legacy prior as well would double-count them.
        if let Some(r) = dataset_row {
            if !paid_bb_entry {
                targets[BUCKET_UNOPENED as usize] =
                    ((r.open_raise + r.open_limp) / 100.0, r.open_raise / 100.0);
            }
            targets[BUCKET_VS_LIMPS as usize] =
                ((r.iso_raise + r.limp_behind) / 100.0, r.iso_raise / 100.0);
        }

        // raw card appeal (equity vs random): how naive players rank hands —
        // high-card heavy, domination-blind
        let strength: Vec<f64> = (0..NUM_CLASSES)
            .map(|h| {
                (0..NUM_CLASSES)
                    .map(|j| class_prob(j) as f64 * self.eq.eq(h, j) as f64)
                    .sum()
            })
            .collect();
        let rank_positions = |score: &dyn Fn(usize) -> f64| -> Vec<f64> {
            let mut idxs: Vec<usize> = (0..NUM_CLASSES).collect();
            idxs.sort_by(|&x, &y| score(y).partial_cmp(&score(x)).unwrap());
            let mut rank = vec![0f64; NUM_CLASSES];
            for (pos, &h) in idxs.iter().enumerate() {
                rank[h] = pos as f64;
            }
            rank
        };
        let rank_str = rank_positions(&|h| strength[h]);

        // One bucket policy at an explicit (continue, raise) target over a
        // REACHING RANGE `weight` (combos of each class that actually reach
        // the bucket: the full deck for cold spots, the player's own raising
        // range when it faces a 3-bet, its limp range when a limp gets
        // raised). Targets are fractions of that range; the policy is the
        // per-class probability given the class is held. Used for every
        // per-bucket policy and again per VS_RAISE size band.
        let build_policy_w =
            |b: usize, t_cont: f64, t_raise: f64, weight: &[f64]| -> BucketPolicy {
                let total: f64 = weight.iter().sum();
                // Continuing range ordering: blend the equilibrium's playability
                // ranking with raw card appeal by naiveté. Equilibrium defense
                // vs raises is POLARIZED (calls 53s, folds Q9o — domination is
                // priced in); naive players do the opposite, so their ranges
                // must be appeal-ordered or whale call ranges come out absurd.
                // The GTO ordering comes from the reference solve
                // (reference.rs: a clean 9-max 100bb equilibrium), by bucket:
                // what it opens with for the entry buckets, what it defends
                // with (call + 3-bet) facing a raise. NOT the current solve —
                // with profiles installed that is the previous profile's own
                // policy (self-referential) or an exploiting hero, and an
                // unconverged one is noise. Re-raise buckets go by strength: a
                // human continues vs a 3-bet with his strongest hands.
                let vs_reraise = b == BUCKET_VS_3BET as usize;
                let ref_cont = |h: usize| -> f64 {
                    match b as u8 {
                        BUCKET_VS_RAISE | BUCKET_SQUEEZE => {
                            (reference::CALL_SCORE[h] + reference::THREEBET_SCORE[h]) as f64
                        }
                        _ => reference::OPEN_SCORE[h] as f64,
                    }
                };
                let rank_eq = rank_positions(&|h| ref_cont(h) + 1e-6 * strength[h]);
                let eq_share = if vs_reraise { 0.0 } else { 1.0 - stats.flatten };
                let key =
                    |h: usize| -> f64 { eq_share * rank_eq[h] + (1.0 - eq_share) * rank_str[h] };
                let mut order: Vec<usize> = (0..NUM_CLASSES).collect();
                order.sort_by(|&x, &y| {
                    key(x)
                        .partial_cmp(&key(y))
                        .unwrap()
                        .then(strength[y].partial_cmp(&strength[x]).unwrap())
                });
                let mut cont = vec![0f32; NUM_CLASSES];
                let mut acc = 0f64;
                for &h in &order {
                    if acc >= t_cont * total {
                        break;
                    }
                    let avail = weight[h];
                    if avail <= 1e-12 {
                        continue;
                    }
                    let take = (t_cont * total - acc).min(avail);
                    cont[h] = (take / avail) as f32;
                    acc += take;
                }
                // Raising slice within the continuing range: the reference
                // solve's opening order for first-in (76s before KTo — a
                // linear-by-equity raise range is what made every generated
                // opening range look the same), its 3-bet order facing a raise,
                // blended toward raw strength by naiveté (a whale raises KJo over
                // 76s). Over limpers only half the GTO order: iso-raising wants
                // domination (KTo) as much as playability. Re-raise buckets by
                // strength: a human 4-bets his strongest hands, full stop.
                let ref_raise = |h: usize| -> f64 {
                    match b as u8 {
                        BUCKET_VS_RAISE | BUCKET_SQUEEZE => reference::THREEBET_SCORE[h] as f64,
                        BUCKET_VS_3BET => 0.0,
                        _ => reference::OPEN_SCORE[h] as f64,
                    }
                };
                let rank_rr = rank_positions(&|h| ref_raise(h) + 1e-6 * strength[h]);
                // Half the GTO order for iso-raises (domination matters as much
                // as playability) and for 3-bets / squeezes (the reference
                // solve 3-bets JTs and A5s before AQs — fine for a solver, not
                // how micro or live regs build a 3-bet range).
                let r_share = if vs_reraise {
                    0.0
                } else if b == BUCKET_UNOPENED as usize {
                    1.0 - stats.flatten
                } else {
                    0.5 * (1.0 - stats.flatten)
                };
                let key_r =
                    |h: usize| -> f64 { r_share * rank_rr[h] + (1.0 - r_share) * rank_str[h] };
                let mut order_r: Vec<usize> = (0..NUM_CLASSES).collect();
                order_r.sort_by(|&x, &y| {
                    key_r(x)
                        .partial_cmp(&key_r(y))
                        .unwrap()
                        .then(strength[y].partial_cmp(&strength[x]).unwrap())
                });
                let mut raise = vec![0f32; NUM_CLASSES];
                let mut racc = 0f64;
                for &h in &order_r {
                    if racc >= t_raise * total {
                        break;
                    }
                    let avail = weight[h] * cont[h] as f64;
                    if avail <= 1e-12 {
                        continue;
                    }
                    let take = (t_raise * total - racc).min(avail);
                    raise[h] = (take / weight[h]) as f32;
                    racc += take;
                }
                let call: Vec<f32> = (0..NUM_CLASSES)
                    .map(|h| (cont[h] - raise[h]).max(0.0))
                    .collect();
                let jam = vec![0f32; NUM_CLASSES];
                let (raise, jam) = if stats.raise_size == "jam" {
                    (jam.clone(), raise)
                } else {
                    (raise, jam)
                };
                BucketPolicy {
                    raise_multiples: Vec::new(),
                    raise_sizes: Vec::new(),
                    call,
                    raise,
                    jam,
                    raise_size: if stats.raise_size == "jam" {
                        "max".into()
                    } else {
                        stats.raise_size.clone()
                    },
                }
            };
        let full: Vec<f64> = (0..NUM_CLASSES).map(|h| class_combos(h) as f64).collect();
        let build_policy = |b: usize, t_cont: f64, t_raise: f64| -> BucketPolicy {
            build_policy_w(b, t_cont, t_raise, &full)
        };
        let measured = |key: &str| -> Option<BucketPolicy> {
            let d = stats.dataset.as_ref()?;
            let i = dataset_row?.responses.get(key)?;
            let mut p = d.response_policies[*i].clone();
            p.raise_size = stats.raise_size.clone();
            if stats.raise_size == "jam" {
                for h in 0..NUM_CLASSES {
                    p.jam[h] += p.raise[h];
                    p.raise[h] = 0.0;
                }
                p.raise_size = "max".into();
                p.raise_sizes.clear();
                p.raise_multiples.clear();
            }
            Some(p)
        };
        let mut buckets: Vec<Option<BucketPolicy>> = Vec::with_capacity(NUM_BUCKETS);
        let free_limp =
            self.cfg.posts[seat] + 1e-9 >= self.cfg.posts.iter().copied().fold(0.0, f64::max);
        let mut limp_contexts = Vec::new();
        // Put the seat's actual check/call situation first for the editor.
        for free in [free_limp, !free_limp] {
            for limpers in 1..=3 {
                let key = format!("limps_{}_{limpers}", if free { "free" } else { "paid" });
                if let Some(policy) = measured(&key) {
                    limp_contexts.push(LimpContextPolicy {
                        limpers,
                        free_check: free,
                        policy,
                    });
                }
            }
        }
        // the player's raising range, for the re-raise bucket: what it raises
        // with in any of the entry buckets (built first — bucket order)
        let mut raise_range = vec![0f64; NUM_CLASSES];
        for (b, &(t_cont, t_raise)) in targets.iter().enumerate() {
            if b == BUCKET_VS_LIMPS as usize {
                if let Some(c) = limp_contexts
                    .iter()
                    .find(|c| c.free_check == free_limp && c.limpers == 1)
                {
                    buckets.push(Some(c.policy.clone()));
                    continue;
                }
            }
            if b != BUCKET_VS_3BET as usize {
                let key = match b as u8 {
                    BUCKET_VS_LIMPS => "limps",
                    BUCKET_VS_RAISE => "raise",
                    BUCKET_SQUEEZE => "squeeze",
                    _ => "",
                };
                if let Some(p) = measured(key) {
                    buckets.push(Some(p));
                    continue;
                }
            }
            if b == BUCKET_UNOPENED as usize && !paid_bb_entry {
                if let Some(p) = dataset_row.and_then(|r| r.opening.as_ref()) {
                    let mut p = p.clone();
                    p.raise_size = stats.raise_size.clone();
                    if stats.raise_size == "jam" {
                        for h in 0..NUM_CLASSES {
                            p.jam[h] += p.raise[h];
                            p.raise[h] = 0.0;
                        }
                        p.raise_size = "max".into();
                        p.raise_sizes.clear();
                        p.raise_multiples.clear();
                    }
                    buckets.push(Some(p));
                    continue;
                }
            }
            if b == BUCKET_VS_3BET as usize {
                // HUD "fold to 3-bet" is defined for the FIRST raiser: fill
                // the re-raise policy over the hands this seat OPENS with —
                // first-in or over limpers, weighted by how often the
                // baseline puts the seat in each spot (UTG never faces
                // limps; the BB never opens first-in). A seat that opens
                // nowhere falls back to its cold-raise ranges, then to the
                // deck. Limitation: the same policy serves a 3-bettor facing
                // a 4-bet, whose narrower range sits inside the continue
                // slice, so it rarely folds to 4-bets (fold-to-4-bet as its
                // own stat is a TODO).
                let tiers: [&[u8]; 2] = [
                    &[BUCKET_UNOPENED, BUCKET_VS_LIMPS],
                    &[BUCKET_VS_RAISE, BUCKET_SQUEEZE],
                ];
                for tier in tiers {
                    let mass: Vec<f64> = tier
                        .iter()
                        .map(|&eb| m_mine[eb as usize].max(0.0))
                        .collect();
                    let tot: f64 = mass.iter().sum();
                    if tot <= 1e-9 {
                        continue;
                    }
                    for h in 0..NUM_CLASSES {
                        let mut m = 0f64;
                        for (k, &eb) in tier.iter().enumerate() {
                            if let Some(p) = buckets[eb as usize].as_ref() {
                                m += mass[k] / tot * (p.raise[h] + p.jam[h]).min(1.0) as f64;
                            }
                        }
                        raise_range[h] = class_combos(h) as f64 * m;
                    }
                    if raise_range.iter().sum::<f64>() >= 1.0 {
                        break;
                    }
                }
                // "fold to 3-bet" is a share of the hands he RAISED, not of
                // the deck: filled over the raising range (falls back to the
                // deck for a player who never raises)
                let pol = if let Some(p) = measured("reraise") {
                    p
                } else if raise_range.iter().sum::<f64>() >= 1.0 {
                    build_policy_w(b, t_cont, t_raise, &raise_range)
                } else {
                    build_policy(b, t_cont, t_raise)
                };
                buckets.push(Some(pol));
            } else {
                buckets.push(Some(build_policy(b, t_cont, t_raise)));
            }
        }
        // Condition each defense on the range that actually reached it.
        // Taking the union inflated defense for the narrower first-in range.
        let defense_for = |entry: u8| {
            stats.cont_vs_raise_limped.and_then(|pct| {
                let p = buckets[entry as usize].as_ref()?;
                let wt: Vec<f64> = (0..NUM_CLASSES)
                    .map(|h| class_combos(h) as f64 * p.call[h].min(1.0) as f64)
                    .collect();
                if wt.iter().sum::<f64>() < 1.0 {
                    return None;
                }
                let t_cont = (pct / 100.0).clamp(0.0, 1.0);
                Some(build_policy_w(
                    BUCKET_VS_RAISE as usize,
                    t_cont,
                    0.03f64.min(t_cont),
                    &wt,
                ))
            })
        };
        let limp_unopened = measured("limp_defense").or_else(|| defense_for(BUCKET_UNOPENED));
        let limp_defense = measured("limp_defense").or_else(|| defense_for(BUCKET_VS_LIMPS));
        // Size-banded VS_RAISE: one policy per (max_faced_to_bb, continue%)
        // band, built by the same machinery at that band's continue target
        // (raise share stays the 3-bet stat). The legacy single policy above
        // remains the band-less fallback.
        let vs_raise_bands = if measured("raise").is_some() {
            // Published size estimates (or their explicitly pooled fallback)
            // must supersede the old reference-filled HUD bands in real play.
            Some(
                [
                    (2.5, "raise_2.5"),
                    (3.5, "raise_3.5"),
                    (5.0, "raise_5"),
                    (999.0, "raise_999"),
                ]
                .iter()
                .map(|&(to, key)| (to, measured(key).or_else(|| measured("raise")).unwrap()))
                .collect(),
            )
        } else {
            stats.cont_vs_raise_bands.as_ref().map(|bands| {
                bands
                    .iter()
                    .map(|&(max_to, pct)| {
                        let t_cont = (pct / 100.0).clamp(stats.threebet / 100.0, 1.0);
                        (
                            max_to,
                            build_policy(BUCKET_VS_RAISE as usize, t_cont, stats.threebet / 100.0),
                        )
                    })
                    .collect::<Vec<_>>()
            })
        };

        let combo_pct = |v: &Vec<f32>| -> f64 {
            (0..NUM_CLASSES)
                .map(|h| class_combos(h) as f64 * v[h] as f64)
                .sum::<f64>()
                / 1326.0
                * 100.0
        };
        let bp = |b: u8| buckets[b as usize].as_ref().unwrap();
        let cont_pct = |b: u8| {
            let p = bp(b);
            combo_pct(&p.call) + combo_pct(&p.raise) + combo_pct(&p.jam)
        };
        let aggr_pct = |b: u8| {
            let p = bp(b);
            combo_pct(&p.raise) + combo_pct(&p.jam)
        };
        let cont_vs_3bet = {
            let tot: f64 = raise_range.iter().sum();
            if tot >= 1.0 {
                let p = bp(BUCKET_VS_3BET);
                let c3: f64 = (0..NUM_CLASSES)
                    .map(|h| raise_range[h] * (p.call[h] + p.raise[h] + p.jam[h]) as f64)
                    .sum();
                c3 / tot * 100.0
            } else {
                cont_pct(BUCKET_VS_3BET)
            }
        };
        let implied = ImpliedStats {
            context_note: stats.dataset.as_ref().map(|d| d.note(&self.cfg)),
            vpip: cont_pct(BUCKET_UNOPENED),
            pfr: aggr_pct(BUCKET_UNOPENED),
            threebet: aggr_pct(BUCKET_VS_RAISE),
            cont_vs_raise: cont_pct(BUCKET_VS_RAISE),
            squeeze: aggr_pct(BUCKET_SQUEEZE),
            cont_vs_3bet,
        };
        Ok((
            SeatProfile {
                name: name.to_string(),
                buckets,
                vs_raise_bands,
                postflop: None,
                limp_defense,
                response: Some(ProfileResponse {
                    contextual_reraise: stats
                        .dataset
                        .as_ref()
                        .and_then(|d| d.contextual_reraise.clone()),
                    limp_unopened,
                    adaptive_from: None,
                    source_stats: Some(stats.clone()),
                    cold_reraise: measured("cold_reraise"),
                    limp_contexts,
                    // "every raise is a jam" is a what-if, not the measured play
                    raise_tilts: stats
                        .dataset
                        .as_ref()
                        .filter(|_| stats.raise_size != "jam")
                        .map(|d| d.raise_tilts.clone())
                        .unwrap_or_default(),
                }),
            },
            implied,
        ))
    }

    /// Estimated arena memory in MB (regrets + strategy sums).
    pub fn arena_mb(&self) -> f64 {
        (self.arena_len * 2 * 4) as f64 / 1e6
    }

    /// True when this solver stores regrets and strategy sums in quantized
    /// `CompactTables` (`CompactHeap` or `CompactFile`) instead of `f32` arenas.
    pub fn is_compact_tables(&self) -> bool {
        self.compact.is_some()
    }

    /// Convert an unstarted (`iteration == 0`) `f32` (`Heap` or `File`) solver
    /// to in-RAM quantized `CompactTables` (`CompactHeap`), validating host RAM
    /// admission (`AdmissionPolicy`) and freeing both `f32` arenas (including
    /// anonymous temporary files / mmaps for `Arena::File`) BEFORE allocating
    /// the ~4x smaller compact buffers so host RAM and temporary disk do not
    /// peak at `f32 + compact`.
    ///
    /// - Returns `Ok(false)` (no-op) if the solver already uses `CompactHeap`
    ///   or `CompactFile`.
    /// - Returns `Ok(true)` if the solver was converted from `Heap` or `File`
    ///   to `CompactHeap`.
    /// - Returns `Err(...)` without modifying `self` if `self.iteration > 0`
    ///   (to avoid discarding or lossily quantizing in-progress training
    ///   state), if `CompactHeap` exceeds the host RAM budget, or if hero
    ///   mode, the trust dial, or any frozen seat is active.
    pub fn try_convert_to_compact_heap(&mut self) -> Result<bool, String> {
        let policy = AdmissionPolicy::from_host();
        self.try_convert_to_compact_with_policy(&policy, false)
    }

    /// Convert an unstarted (`iteration == 0`) `f32` (`Heap` or `File`) solver
    /// to quantized `CompactTables`, preferring `CompactHeap` in RAM when it
    /// fits `AdmissionPolicy` and falling back to `CompactFile` (anonymous
    /// temporary mmap, ~4.7x smaller than `Arena::File`, supported directly by
    /// `CompactGpu` via 256 MiB chunked transfers) when host RAM is too tight
    /// for `CompactHeap`.
    ///
    /// Frees both `f32` arenas before allocating `CompactTables`. Returns
    /// `Ok(false)` if already compact, `Ok(true)` if converted, or `Err(...)`
    /// without mutating `self` if unsafe or neither compact layout fits.
    pub fn try_convert_to_compact(&mut self) -> Result<bool, String> {
        let policy = AdmissionPolicy::from_host();
        self.try_convert_to_compact_with_policy(&policy, true)
    }

    fn try_convert_to_compact_with_policy(
        &mut self,
        policy: &AdmissionPolicy,
        allow_file_fallback: bool,
    ) -> Result<bool, String> {
        if self.compact.is_some() {
            return Ok(false);
        }
        if self.iteration != 0 {
            return Err(format!(
                "cannot convert f32 tables to compact tables after {} iteration(s); conversion is only supported at iteration 0",
                self.iteration
            ));
        }
        if self.hero.is_some() || self.hero_backup.is_some() {
            return Err("cannot convert to compact tables while hero mode is active".into());
        }
        if self.trust.is_some() || self.pf_free.is_some() {
            return Err("cannot convert to compact tables while the trust dial is active".into());
        }
        if self.seat_frozen.iter().any(|&f| f) {
            return Err("cannot convert to compact tables while any seat is frozen".into());
        }

        // Validate compact layout sizes and host RAM/disk admission before
        // releasing the f32 arenas so any rejection leaves `self` intact.
        let sz = compact_arena::CompactTables::validate_layout_sizes(&self.nodes)?;
        let data_bytes = sz
            .total_data_bytes()
            .ok_or_else(|| "compact table size overflow".to_string())?;
        let compact_heap_ram = data_bytes
            .checked_add(sz.meta_ram_bytes)
            .ok_or_else(|| "compact table size overflow".to_string())?;

        let old_heap_bytes = self
            .regrets
            .heap_bytes()
            .saturating_add(self.strat_sum.heap_bytes());
        let old_file_bytes = self
            .regrets
            .file_bytes()
            .saturating_add(self.strat_sum.file_bytes());

        // Dropping `Arena::Heap` returns `old_heap_bytes` to host RAM before
        // `CompactTables` is allocated, so only the net increase (0 for
        // Heap -> CompactHeap, full compact size for File -> CompactHeap) draws
        // from currently available RAM.
        let heap_ram_budget = policy.resident_budget_bytes(TableStorage::CompactHeap);
        let additional_heap_ram = compact_heap_ram.saturating_sub(old_heap_bytes);
        let on_disk = if additional_heap_ram <= heap_ram_budget {
            false
        } else if !allow_file_fallback {
            return Err(format!(
                "cannot convert to compact heap: compact tables need {:.0} MB of RAM and the safe resident budget is {:.0} MB",
                compact_heap_ram as f64 / MIB as f64,
                heap_ram_budget as f64 / MIB as f64,
            ));
        } else {
            let profile = MemoryProfile::for_config(&self.cfg, self.n);
            let file_ram_budget = policy.resident_budget_bytes(TableStorage::CompactFile);
            let compact_file_resident = profile
                .resident_file_pages_bytes(data_bytes)
                .checked_add(sz.meta_ram_bytes)
                .ok_or_else(|| "compact table size overflow".to_string())?;
            let old_resident =
                old_heap_bytes.saturating_add(profile.resident_file_pages_bytes(old_file_bytes));
            let additional_file_ram = compact_file_resident.saturating_sub(old_resident);
            let additional_meta_ram = sz.meta_ram_bytes.saturating_sub(old_heap_bytes);
            if additional_meta_ram > file_ram_budget || additional_file_ram > file_ram_budget {
                return Err(format!(
                    "cannot convert to compact tables: compact heap needs {:.0} MB RAM and compact file metadata/pages exceed the {:.0} MB safe budget",
                    compact_heap_ram as f64 / MIB as f64,
                    file_ram_budget as f64 / MIB as f64,
                ));
            }
            let req_disk = disk_bytes_with_headroom(data_bytes)
                .ok_or_else(|| "compact table disk size overflow".to_string())?;
            if let Some(avail_disk) = policy.temp_disk_avail_bytes {
                // Dropping `Arena::File` releases `old_file_bytes` on the temp
                // volume before `CompactFile` writes its ~4.7x smaller files.
                if req_disk > avail_disk.saturating_add(old_file_bytes) {
                    return Err(format!(
                        "cannot convert to compact file: needs {:.2} GiB on temporary volume and only {:.2} GiB will be free after releasing f32 tables",
                        req_disk as f64 / GIB as f64,
                        avail_disk.saturating_add(old_file_bytes) as f64 / GIB as f64,
                    ));
                }
            }
            true
        };

        // Release both f32 arenas (Heap buffers or File mmaps + anonymous temp
        // files) BEFORE allocating CompactTables so peak RAM and temp disk drop
        // instead of temporarily overlapping.
        drop(std::mem::take(&mut self.regrets));
        drop(std::mem::take(&mut self.strat_sum));

        self.compact = Some(compact_arena::CompactTables::new(&mut self.nodes, on_disk)?);
        Ok(true)
    }
}

/// Structural checks plus the hard ECONOMIC invariants: every number finite,
/// no chip-minting rake, no over-stack sizes, a sane jam threshold.
///
/// Deliberately NOT enforced: a minimum open size (real-poker min-open =
/// biggest blind + last raise). "Any raise sizes" is an advertised study
/// feature (limps exist, min-raise conventions vary), and the builder handles
/// sub-minimum opens consistently — `next_state_of` recomputes `last_raise`
/// from the actual open and `legal_actions_of` clamps every RE-raise up to a
/// legal increment — so a 1.5bb open is an unusual config, not a broken one.
fn validate(cfg: &PreflopConfig) -> Result<usize, String> {
    let n = cfg.positions.len();
    if !(2..=9).contains(&n) {
        return Err("2..9 positions required".into());
    }
    if cfg.posts.len() != n {
        return Err("posts must align with positions".into());
    }
    if let Some(name) = cfg.leaf_net_3p.as_deref() {
        leaf3::shipped3(name)?;
        if cfg.realization != "leafnet" {
            return Err(
                "the three-player leaf net (leaf_net_3p) needs realization \"leafnet\"".into(),
            );
        }
        if cfg.icm.is_some() {
            return Err(
                "the three-player leaf net (leaf_net_3p) does not price tournament payouts".into(),
            );
        }
    }
    if let Some(name) = cfg.leaf_net_icm.as_deref() {
        leaf_icm::shipped_icm(name)?;
        if cfg.realization != "leafnet" || cfg.icm.is_none() {
            return Err(
                "the payout net (leaf_net_icm) needs realization \"leafnet\" and tournament payouts"
                    .into(),
            );
        }
    }
    if cfg.utg_straddle && cfg.straddle.is_some() {
        return Err("set `utg_straddle` or `straddle`, not both".into());
    }
    if cfg.utg_straddle
        && (n < 3
            || cfg.posts[n - 1] <= 0.0
            || cfg.posts[n - 2] <= 0.0
            || cfg.posts[n - 2] > cfg.posts[n - 1]
            || cfg.posts[0] < 2.0 * cfg.posts[n - 1]
            || cfg.posts[1..n - 2].iter().any(|p| *p != 0.0))
    {
        return Err("UTG straddle requires 3+ seats, SB/BB in the last two seats, and posts[0] at least twice BB".into());
    }
    if let Some(setup) = &cfg.straddle {
        let seats = &setup.seats;
        if n < 4 {
            return Err("this straddle needs 4 or more players".into());
        }
        if seats.is_empty()
            || seats.iter().any(|&q| q + 2 >= n)
            || (1..seats.len()).any(|i| seats[..i].contains(&seats[i]))
        {
            return Err("straddle seats must be different seats, none of them a blind".into());
        }
        if seats.len() == 1 && seats[0] == 0 {
            return Err("one straddle on the first seat is `utg_straddle`".into());
        }
        if setup.utg_first && seats.len() != 1 {
            return Err("the first seat can only start the action around a single straddle".into());
        }
        if cfg.posts[n - 1] <= 0.0
            || cfg.posts[n - 2] <= 0.0
            || cfg.posts[n - 2] > cfg.posts[n - 1]
            || (0..n - 2).any(|q| !seats.contains(&q) && cfg.posts[q] != 0.0)
        {
            return Err(
                "a straddle needs the small and big blind in the last two seats and no other posts"
                    .into(),
            );
        }
        let mut least = 2.0 * cfg.posts[n - 1];
        for &q in seats {
            // (NaN fails this too, so it never reaches the tree)
            if matches!(
                cfg.posts[q].partial_cmp(&(least - 1e-9)),
                None | Some(std::cmp::Ordering::Less)
            ) {
                return Err(format!(
                    "{}'s straddle must be at least {} bb, double the post before it",
                    cfg.positions[q], least
                ));
            }
            least = 2.0 * cfg.posts[q];
        }
    }
    if cfg.has_straddle() {
        // A first raise is at least double the last (biggest) straddle.
        let straddle = cfg
            .straddle_seats()
            .iter()
            .map(|&q| cfg.posts[q])
            .fold(0.0, f64::max);
        for sizes in
            std::iter::once(&cfg.open_raises).chain(cfg.open_raises_by_seat.iter().flatten())
        {
            if sizes
                .iter()
                .any(|&to| to < 2.0 * straddle - 1e-9 && to < cfg.max_stack() - 1e-9)
            {
                return Err(format!(
                    "With a {} bb {}straddle, opening raises must be at least {} bb (or all-in)",
                    straddle,
                    if cfg.utg_straddle { "UTG " } else { "" },
                    2.0 * straddle
                ));
            }
        }
    }
    // Finiteness before the range checks: NaN passes every ordinary
    // comparison (NaN <= x is false) and would sail through into the tree.
    if !cfg.stack.is_finite() {
        return Err(format!(
            "stack must be a finite bb amount, got {}",
            cfg.stack
        ));
    }
    if let Some(p) = cfg.posts.iter().find(|p| !p.is_finite() || **p < 0.0) {
        return Err(format!("posts must be finite and >= 0, got {p}"));
    }
    if !cfg.ante.is_finite() || cfg.ante < 0.0 {
        return Err(format!("ante must be finite and >= 0, got {}", cfg.ante));
    }
    if !cfg.bb_ante.is_finite() || cfg.bb_ante < 0.0 {
        return Err(format!(
            "bb_ante must be finite and >= 0, got {}",
            cfg.bb_ante
        ));
    }
    if !cfg.splash.is_finite() || cfg.splash < 0.0 {
        return Err(format!(
            "splash must be finite and >= 0, got {}",
            cfg.splash
        ));
    }
    if cfg.splash != 0.0 && cfg.icm.is_some() {
        // chips from outside the table would change every prize equity
        return Err("a splash pot cannot be combined with tournament payouts (ICM)".into());
    }
    let biggest_post = cfg.posts.iter().cloned().fold(0.0, f64::max);
    if let Some(stacks) = &cfg.stacks {
        if stacks.len() != n {
            return Err(format!("stacks must have one entry per seat ({n})"));
        }
        if let Some(v) = stacks.iter().find(|v| !v.is_finite()) {
            return Err(format!("stacks must be finite bb amounts, got {v}"));
        }
        if let Some(i) = (0..n).find(|&i| stacks[i] <= cfg.posts[i]) {
            return Err(format!(
                "{}'s {} bb stack must exceed its {} bb post",
                cfg.positions[i], stacks[i], cfg.posts[i]
            ));
        }
    }
    if cfg.max_stack() <= biggest_post {
        return Err("stack must exceed the biggest blind".into());
    }
    if let Some(&s) = cfg.call_only_seats.iter().find(|&&s| s >= n) {
        return Err(format!(
            "call_only_seats index {s} out of range for {n} seats"
        ));
    }
    for (name, per) in [
        ("open_raises_by_seat", &cfg.open_raises_by_seat),
        ("raise_mults_by_seat", &cfg.raise_mults_by_seat),
        ("fourbet_mults_by_seat", &cfg.fourbet_mults_by_seat),
    ] {
        if let Some(per) = per {
            if per.len() != n {
                return Err(format!("{name} must have one entry per seat ({n})"));
            }
            for sizes in per {
                if let Some(v) = sizes.iter().find(|v| !v.is_finite() || **v <= 0.0) {
                    return Err(format!("{name} sizes must be finite and > 0, got {v}"));
                }
            }
            if name == "open_raises_by_seat" {
                for sizes in per {
                    if let Some(v) = sizes.iter().find(|v| **v > cfg.max_stack()) {
                        return Err(format!(
                            "{name} size {v} exceeds the {} bb stack (enable add_allin for jams)",
                            cfg.max_stack()
                        ));
                    }
                }
            }
        }
    }
    if cfg.call_only_seats.len() == n && !cfg.limp {
        return Err("all seats call-only with no limp leaves no way to enter a pot".into());
    }
    for &o in &cfg.open_raises {
        if !o.is_finite() || o <= 0.0 {
            return Err(format!("open_raises sizes must be finite and > 0, got {o}"));
        }
        if o > cfg.max_stack() {
            return Err(format!(
                "open_raises size {o} exceeds the {} bb stack (enable add_allin for jams)",
                cfg.max_stack()
            ));
        }
    }
    for &m in cfg
        .raise_mults
        .iter()
        .chain(cfg.fourbet_mults.iter().flatten())
        .chain(cfg.raise_mults_oop.iter().flatten())
        .chain(cfg.fourbet_mults_oop.iter().flatten())
    {
        if !m.is_finite() || m <= 0.0 {
            return Err(format!("raise_mults must be finite and > 0, got {m}"));
        }
    }
    for (name, extra) in [
        ("limper_extra", cfg.limper_extra),
        ("caller_extra", cfg.caller_extra),
    ] {
        if !extra.is_finite() || extra < 0.0 {
            return Err(format!("{name} must be finite and >= 0, got {extra}"));
        }
    }
    // > 1 would let a raise land ABOVE the stack (the jam clamp could no
    // longer catch it): invested chips that don't exist. NaN fails the
    // first comparison.
    if !(cfg.allin_threshold > 0.0 && cfg.allin_threshold <= 1.0) {
        return Err(format!(
            "allin_threshold must be in (0, 1], got {}",
            cfg.allin_threshold
        ));
    }
    // NOTE: preflop rake_pct is a PERCENT (5.0 = 5%), unlike the postflop
    // engine's fraction. Negative rake mints chips at every raked terminal;
    // >= 100% makes effective pots non-positive.
    if !cfg.rake_pct.is_finite() || cfg.rake_pct < 0.0 || cfg.rake_pct >= 100.0 {
        return Err(format!(
            "rake_pct is a percent and must be in [0, 100), got {}",
            cfg.rake_pct
        ));
    }
    if !cfg.rake_cap.is_finite() || cfg.rake_cap < 0.0 {
        return Err(format!(
            "rake_cap must be finite and >= 0, got {}",
            cfg.rake_cap
        ));
    }
    // Opens at or below the biggest post are silently dropped by
    // `legal_actions_of` (and with max_raises = 0 no raise — jam included —
    // is ever offered); without a limp such a config would build a
    // fold-only root instead of anything the user meant.
    let has_open = cfg.max_raises > 0
        && (cfg.add_allin || cfg.open_raises.iter().any(|&o| o > biggest_post + 1e-9));
    if !cfg.limp && !has_open {
        return Err(
            "no legal opening actions: enable limp, all-in or an open raise above the biggest blind"
                .into(),
        );
    }
    if let Some(icm) = &cfg.icm {
        icm.validate(cfg, n)?;
    }
    Ok(n)
}

fn root_state(cfg: &PreflopConfig, n: usize) -> BuildState {
    BuildState {
        invested: (0..n).map(|i| cfg.posts[i] + cfg.ante_of(i)).collect(),
        folded: 0,
        allin: 0,
        needs: (1u32 << n) - 1,
        to_call: cfg.posts.iter().cloned().fold(0.0, f64::max),
        last_raise: cfg.posts.iter().cloned().fold(0.0, f64::max).max(1.0),
        raises: 0,
        raised: 0,
        limpers: 0,
        callers: 0,
        call_money: 0.0,
        next_seat: cfg.first_to_act(),
        aggressor: 255,
        acted: vec![-1.0; n],
    }
}

fn next_actor_of(cfg: &PreflopConfig, n: usize, st: &BuildState) -> Option<usize> {
    let mut s = st.next_seat;
    for _ in 0..n {
        let bit = 1u32 << s;
        if st.folded & bit == 0 && st.allin & bit == 0 && st.needs & bit != 0 {
            return Some(s);
        }
        s = cfg.next_to_act(s);
    }
    None
}

/// Legal actions for `actor` — the single source of truth shared by the
/// real tree builder and the size estimator (ante is dead money: only
/// invested-minus-ante counts toward matching the bet).
///
/// Stacks are per seat. A seat that cannot cover the bet calls all-in for
/// less. A raise is capped at the deepest stack still able to call it (the
/// rest would be returned uncalled), so it is offered only when someone
/// behind can still put in chips. A seat that already acted may not re-raise
/// an all-in for less than a full raise. With equal stacks every one of
/// these rules reduces to the single-stack tree.
fn legal_actions_of(cfg: &PreflopConfig, st: &BuildState, actor: usize) -> Vec<PAction> {
    let inv_live = st.invested[actor] - cfg.ante_of(actor);
    let own = cfg.stack_of(actor);
    let owed = (st.to_call - inv_live).max(0.0);
    let mut acts: Vec<PAction> = Vec::new();
    if owed > 1e-9 {
        acts.push(PAction {
            kind: ActionKind::Fold,
            label_meta: 0,
            to: 0.0,
        });
        // call (limp when no raise yet). A seat too short to cover the
        // blind can always call all-in: it has no raise to make instead.
        let short = own < st.to_call - 1e-9;
        if st.raises > 0 || cfg.limp || short {
            let to = st.to_call.min(own);
            let label_meta = if short {
                2
            } else if st.raises == 0 {
                1
            } else {
                0
            };
            acts.push(PAction {
                kind: ActionKind::Call,
                label_meta,
                to,
            });
        }
    } else {
        acts.push(PAction {
            kind: ActionKind::Check,
            label_meta: 0,
            to: st.to_call,
        });
    }
    // The most any other live seat could still match.
    let cover = (0..st.invested.len())
        .filter(|&q| q != actor && (st.folded | st.allin) & (1 << q) == 0)
        .map(|q| cfg.stack_of(q))
        .fold(0.0, f64::max);
    let cap = own.min(cover);
    let reopened = st.acted[actor] < 0.0 || st.to_call - st.acted[actor] >= st.last_raise - 1e-9;
    if st.raises < cfg.max_raises
        && !cfg.call_only_seats.contains(&actor)
        && reopened
        && cap > st.to_call + 1e-9
    {
        let mut tos: Vec<f64> = Vec::new();
        if st.raises == 0 {
            // Over limpers every open grows by a fixed amount per limper.
            let extra = cfg.limper_extra * st.limpers as f64;
            tos.extend(cfg.opens_of(actor).iter().map(|open| open + extra));
        } else {
            // A re-raise is a multiple of the raise it faces plus the money
            // of the players who called that raise, and may use its own
            // multipliers when the raiser has position.
            let oop = (cfg.raise_mults_oop.is_some() || cfg.fourbet_mults_oop.is_some())
                && cfg.out_of_position(actor, st.aggressor as usize);
            let extra = cfg.caller_extra * st.call_money;
            for m in cfg.mults_of(actor, st.raises, oop) {
                let to = (st.to_call * m + extra).max(st.to_call + st.last_raise);
                tos.push(to);
            }
        }
        if cfg.add_allin {
            tos.push(cap);
        }
        let mut seen: Vec<f64> = Vec::new();
        for mut to in tos {
            if to >= cfg.allin_threshold * cap {
                to = cap;
            }
            if to <= st.to_call + 1e-9 {
                continue;
            }
            if seen.iter().any(|&x| (x - to).abs() < 1e-9) {
                continue;
            }
            seen.push(to);
            let jam = (to - cap).abs() < 1e-9;
            acts.push(PAction {
                kind: if jam {
                    ActionKind::Jam
                } else {
                    ActionKind::Raise
                },
                label_meta: if jam { 0 } else { st.raises },
                to,
            });
        }
    }
    acts
}

/// State after `actor` takes `a` — shared by builder and estimator.
fn next_state_of(
    cfg: &PreflopConfig,
    n: usize,
    st: &BuildState,
    actor: usize,
    a: &PAction,
) -> BuildState {
    let mut ns = BuildState {
        invested: st.invested.clone(),
        folded: st.folded,
        allin: st.allin,
        needs: st.needs & !(1 << actor),
        to_call: st.to_call,
        last_raise: st.last_raise,
        raises: st.raises,
        raised: st.raised,
        limpers: st.limpers,
        callers: st.callers,
        call_money: st.call_money,
        next_seat: cfg.next_to_act(actor),
        aggressor: st.aggressor,
        acted: st.acted.clone(),
    };
    ns.acted[actor] = st.to_call;
    let own = cfg.stack_of(actor);
    match a.kind.as_str() {
        "fold" => {
            ns.folded |= 1 << actor;
        }
        "check" | "call" => {
            // `a.to` is the faced amount, or the whole stack when short.
            ns.invested[actor] = a.to + cfg.ante_of(actor);
            if (a.to - own).abs() < 1e-9 {
                ns.allin |= 1 << actor;
            }
            if a.kind == "call" {
                if st.raises == 0 {
                    ns.limpers += 1;
                } else {
                    ns.callers += 1;
                    ns.call_money += a.to;
                }
            }
        }
        _ => {
            ns.invested[actor] = a.to + cfg.ante_of(actor);
            let all_in = (a.to - own).abs() < 1e-9;
            // An all-in short of a full raise leaves the minimum raise as it was.
            if !all_in || a.to - st.to_call >= st.last_raise - 1e-9 {
                ns.last_raise = a.to - st.to_call;
            }
            ns.aggressor = actor as u8;
            ns.to_call = a.to;
            ns.raises = st.raises + 1;
            ns.raised |= 1 << actor;
            ns.callers = 0; // a raise starts a fresh calling round
            ns.call_money = 0.0;
            ns.acted[actor] = a.to;
            if all_in {
                ns.allin |= 1 << actor;
            }
            // a raise re-opens action for every live player behind
            ns.needs = (((1u32 << n) - 1) & !ns.folded & !ns.allin) & !(1 << actor);
        }
    }
    ns
}

/// The pot: what every seat has put in, plus the splash when there is one
/// (the test keeps a game without one on the sum it always had, bit for bit).
#[inline]
fn pot_of(cfg: &PreflopConfig, invested: &[f64]) -> f64 {
    let bets: f64 = invested.iter().sum();
    if cfg.splash != 0.0 {
        bets + cfg.splash
    } else {
        bets
    }
}

/// The settled pots: per-seat amounts to award, and (amount, eligible
/// live-seat mask) per pot.
type SettledPots = (Vec<f64>, Vec<(f64, u32)>);

/// Settle a POT_SHARE terminal's money: return the top contributor's
/// uncalled chips, then split the pot into a main pot and side pots by
/// all-in level. Returns None when nothing changes and there is one pot
/// (always so with equal stacks), so those terminals stay bit-identical.
///
/// Antes, a splash and folded seats' chips are dead money: antes and the
/// splash go to the main pot, folded chips to every pot their contribution
/// reaches. Each pot is (amount, mask of live seats eligible to win it).
fn settle_pots(cfg: &PreflopConfig, invested: &[f64], live: u32) -> Option<SettledPots> {
    let n = invested.len();
    let is_live = |i: usize| live & (1 << i) != 0;
    // What each seat bet, on the common base of the per-seat ante: only the
    // big blind holds the big blind ante, and it is never returned.
    let bet = |i: usize| invested[i] - cfg.bb_extra(i);
    let top = (0..n)
        .filter(|&i| is_live(i))
        .max_by(|&a, &b| bet(a).partial_cmp(&bet(b)).unwrap())?;
    let second = (0..n)
        .filter(|&q| q != top)
        .map(bet)
        .fold(f64::MIN, f64::max);
    let mut inv = invested.to_vec();
    let refunded = bet(top) > second + 1e-9;
    if refunded {
        inv[top] = second + cfg.bb_extra(top);
    }
    let mut levels: Vec<f64> = (0..n)
        .filter(|&i| is_live(i))
        .map(|i| inv[i] - cfg.ante_of(i))
        .collect();
    levels.sort_by(|a, b| a.partial_cmp(b).unwrap());
    levels.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    if levels.len() < 2 {
        return if refunded {
            Some((inv, Vec::new()))
        } else {
            None
        };
    }
    let mut pots = Vec::with_capacity(levels.len());
    let mut prev = 0.0;
    for (k, &level) in levels.iter().enumerate() {
        let mut amount: f64 = (0..n)
            .map(|i| (inv[i] - cfg.ante_of(i) - prev).clamp(0.0, level - prev))
            .sum();
        if k == 0 {
            amount += cfg.ante * n as f64 + cfg.bb_ante;
            if cfg.splash != 0.0 {
                amount += cfg.splash;
            }
        }
        let mask = (0..n)
            .filter(|&i| is_live(i) && inv[i] - cfg.ante_of(i) >= level - 1e-9)
            .fold(0u32, |m, i| m | (1 << i));
        pots.push((amount, mask));
        prev = level;
    }
    Some((inv, pots))
}

/// Available RAM in MB (Linux MemAvailable / Windows avail_phys; None elsewhere).
fn avail_mem_mb() -> Option<f64> {
    crate::sysmem::avail_mem_mb()
}

/// Tree-size limits, derived from THIS machine: the regret/strategy arenas
/// may take ~40% of currently available RAM (leaving room for the node
/// structures, the equity table, the postflop solver and the OS), and the
/// node cap scales with that (~830 nodes per arena-MB, the measured ratio).
/// PREFLOP_MAX_ARENA_MB / PREFLOP_MAX_NODES override.
pub fn limit_arena_mb() -> f64 {
    if let Some(v) = std::env::var("PREFLOP_MAX_ARENA_MB")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        return v;
    }
    avail_mem_mb().map(|a| a * 0.40).unwrap_or(2000.0)
}
pub fn limit_nodes() -> u64 {
    if let Some(v) = std::env::var("PREFLOP_MAX_NODES")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        return v;
    }
    (limit_arena_mb() * 830.0) as u64
}

#[derive(Debug, Clone, Serialize)]
pub struct TreeEstimate {
    pub nodes: u64,
    pub action_nodes: u64,
    /// f32 entries across both arenas is arena_len * 2; bytes = * 8.
    pub arena_len: u64,
    /// True when the walk stopped early (config absurdly large).
    pub truncated: bool,
    /// What the GPU engine's memory depends on beyond the counts above.
    pub gpu: GpuCounts,
}

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
/// Total solver resident RAM budget as a fraction of currently available RAM.
/// In heap mode, ~40% goes to the two arenas and ~15-20% to tree/ICM/runtime;
/// file-backed mode keeps the same 60% resident ceiling (40% OS/headroom).
const RESIDENT_RAM_FRACTION: f64 = 0.60;
/// Fallback available RAM (MiB) when the OS probe is unavailable (`5000 * 0.40 = 2000 MB`).
const FALLBACK_AVAIL_RAM_MIB: f64 = 5000.0;

#[inline]
const fn align16(bytes: u64) -> u64 {
    (bytes + 15) & !15
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TableStorage {
    Heap,
    File,
    CompactHeap,
    CompactFile,
}

impl TableStorage {
    fn is_file(self) -> bool {
        matches!(self, Self::File | Self::CompactFile)
    }
}

#[derive(Debug, Clone, Copy)]
struct MemoryProfile {
    seats: usize,
    has_icm: bool,
    has_bounties: bool,
    has_leafnet: bool,
    has_leaf_icm: bool,
    has_leaf3: bool,
    threads: usize,
}

impl MemoryProfile {
    fn for_config(cfg: &PreflopConfig, seats: usize) -> Self {
        let threads = std::env::var("SOLVER_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&t| t > 0)
            .unwrap_or_else(|| rayon::current_num_threads().max(1));
        let has_icm = cfg.icm.is_some();
        let has_leafnet = cfg.realization == "leafnet";
        let has_leaf_icm = has_leafnet
            && cfg.leaf_net_icm.is_some()
            && cfg
                .icm
                .as_ref()
                .is_some_and(|i| i.stack_off == icm::default_stack_off());
        let has_leaf3 = has_leafnet
            && !has_icm
            && (cfg.leaf_net_3p.is_some()
                || std::env::var("LEAF_NET_3P")
                    .ok()
                    .is_some_and(|p| !p.trim().is_empty()));
        Self {
            seats,
            has_icm,
            has_bounties: cfg.icm.as_ref().is_some_and(|i| i.bounties.is_some()),
            has_leafnet,
            has_leaf_icm,
            has_leaf3,
            threads,
        }
    }

    fn icm_fixed_bytes(&self, nodes: u64) -> u64 {
        if !self.has_icm {
            return 0;
        }
        // `representatives` cache (capped at 2M u32s = 8 MiB) + symmetrized `bal` (169^2 f32s).
        let reps = nodes.min(1 << 21) * size_of::<u32>() as u64;
        let bal = (NUM_CLASSES * NUM_CLASSES * size_of::<f32>()) as u64;
        reps + bal
    }

    /// Bytes per deduplicated flat `Term` in `IcmTables` (24 B Term + 16 B pot + ~4 flat outcomes +
    /// amortized flat `StackOff` + optional bounty split, zero per-term heap allocs).
    fn icm_bytes_per_terminal(&self) -> u64 {
        if !self.has_icm {
            return 0;
        }
        let outcome_vals = (self.seats as u64 * size_of::<f32>() as u64) + 1;
        24 + 16
            + outcome_vals * 4
            + 80
            + if self.has_bounties {
                self.seats as u64 * 4
            } else {
                0
            }
    }

    /// Fixed leafnet model weights (LeafNet ~36 MiB + optional LeafNet3 ~9 MiB + PayoutNet ~0.2 MiB).
    fn leafnet_fixed_bytes(&self) -> u64 {
        if !self.has_leafnet {
            return 0;
        }
        64 * MIB
    }

    /// Per-node index table(s) allocated by `install_leaf_net` (`LeafState::slot: Vec<u32>`)
    /// and `install_leaf3_net` (`Leaf3State::slot: Vec<u32>`).
    fn leafnet_bytes_per_node(&self) -> u64 {
        if !self.has_leafnet {
            return 0;
        }
        let hu = size_of::<u32>() as u64;
        let three_p = if self.has_leaf3 {
            size_of::<u32>() as u64
        } else {
            0
        };
        hu + three_p
    }

    /// Persistent per-terminal allocations in `LeafState` (and `LeafPayouts` when enabled):
    /// terminal lists (`nodes: Vec<u32>`, `seats: Vec<[u8; 2]>` with 2x Vec growth cap),
    /// `corr` and `latest` (`2 * 169 f32` each), plus `PayoutFlop` when the ICM payout net is active.
    fn leafnet_persistent_bytes_per_hu_terminal(&self) -> u64 {
        if !self.has_leafnet {
            return 0;
        }
        let pair_f32 = (2 * NUM_CLASSES * size_of::<f32>()) as u64;
        let lists = 2 * (size_of::<u32>() + size_of::<[u8; 2]>()) as u64;
        let payout = if self.has_leaf_icm {
            size_of::<leaf_icm::PayoutFlop>() as u64
        } else {
            0
        };
        lists + 2 * pair_f32 + payout
    }

    /// Peak transient allocations per eligible HU flop terminal during `refresh_leaf_values`
    /// while persistent `st.corr` and `st.latest` remain live:
    /// - `leaf_predictions` holds `leaves: Vec<Leaf>` (`x`, `balanced`, `norm[2]`, inline fields),
    ///   `corrs: Vec<Vec<f32>>`, and `result: Vec<Option<LeafPred>>` concurrently.
    /// - Blending in `refresh_leaf_values` holds the newly allocated `corr`/`latest` buffer
    ///   concurrently with `fresh: Vec<Option<LeafPred>>` (`corr` + `reach[2]`) and old
    ///   `st.corr` / `st.latest`.
    fn leafnet_refresh_peak_bytes_per_hu_terminal(&self) -> u64 {
        if !self.has_leafnet {
            return 0;
        }
        let pair_f32 = (2 * NUM_CLASSES * size_of::<f32>()) as u64;
        let single_f32 = (NUM_CLASSES * size_of::<f32>()) as u64;
        let pred_entry = leaf_model::LEAF_PRED_OPTION_BYTES as u64;
        let leaf_nested = align16((leafnet::INPUTS * size_of::<f32>()) as u64)
            + align16(pair_f32)
            + 2 * align16(single_f32)
            + align16(pair_f32);
        let pred_peak =
            192 + size_of::<Vec<f32>>() as u64 + pred_entry + leaf_nested + leaf_nested / 12;
        let fresh_nested = align16(pair_f32) + 2 * align16(single_f32);
        let blend_peak = pair_f32 + pred_entry + fresh_nested + fresh_nested / 12;
        pred_peak.max(blend_peak)
    }

    /// Persistent per-terminal allocations in `Leaf3State`: terminal lists + `corr` (`3 * 169 f32`).
    fn leafnet_persistent_bytes_per_3p_terminal(&self) -> u64 {
        if !self.has_leaf3 {
            return 0;
        }
        let trio_f32 = (3 * NUM_CLASSES * size_of::<f32>()) as u64;
        let lists = 2 * (size_of::<u32>() + size_of::<[u8; 3]>()) as u64;
        lists + trio_f32
    }

    /// Peak transient allocations per eligible 3-player flop terminal during `refresh_leaf3_values`
    /// while old `st.corr` remains live: `at: Vec<Option<[Vec<f32>; 3]>>`, `flat`, and new `corr`.
    fn leafnet_refresh_peak_bytes_per_3p_terminal(&self) -> u64 {
        if !self.has_leaf3 {
            return 0;
        }
        let trio_f32 = (3 * NUM_CLASSES * size_of::<f32>()) as u64;
        let single_f32 = (NUM_CLASSES * size_of::<f32>()) as u64;
        let at_nested = 3 * align16(single_f32);
        let at_entry = size_of::<Option<[Vec<f32>; 3]>>() as u64 + at_nested + at_nested / 12;
        at_entry + 2 * trio_f32
    }

    /// Total peak resident RAM for leafnet structures: fixed model weights, per-node `slot`
    /// table(s), persistent terminal arrays (`nodes`, `seats`, `corr`, `latest`, `payout.flops`),
    /// and the peak transient working set of the larger sequential refresh (`refresh_leaf_values`
    /// or `refresh_leaf3_values`).
    fn leafnet_bytes(&self, nodes: u64, leaf_terminals: u64, leaf3_terminals: u64) -> Option<u64> {
        if !self.has_leafnet {
            return Some(0);
        }
        let fixed = self.leafnet_fixed_bytes();
        let per_node = nodes.checked_mul(self.leafnet_bytes_per_node())?;
        let hu_persist =
            leaf_terminals.checked_mul(self.leafnet_persistent_bytes_per_hu_terminal())?;
        let p3_persist =
            leaf3_terminals.checked_mul(self.leafnet_persistent_bytes_per_3p_terminal())?;
        let hu_peak = leaf_terminals
            .min(leaf_model::LEAF_PRED_CHUNK as u64)
            .checked_mul(self.leafnet_refresh_peak_bytes_per_hu_terminal())?;
        let p3_peak =
            leaf3_terminals.checked_mul(self.leafnet_refresh_peak_bytes_per_3p_terminal())?;
        fixed
            .checked_add(per_node)?
            .checked_add(hu_persist)?
            .checked_add(p3_persist)?
            .checked_add(hu_peak.max(p3_peak))
    }

    /// Lower bound on per-node resident RAM in file-backed mode (compact `PNode`, `Box<[PAction]>`,
    /// deduplicated `invested` / `IcmTables`, and leafnet slot). Used to bound `file_node_limit`
    /// and `walk_cap`; full exact admission is still enforced by `TreeEstimate::admit`.
    fn min_bytes_per_node_file(&self) -> u64 {
        let top = (size_of::<PNode>() + size_of::<u32>() + size_of::<u32>()) as u64;
        // 16 B compact PAction per edge + ~8 B amortized Box<[PAction]> allocator overhead.
        let action_edge = size_of::<PAction>() as u64 + 8;
        // Lower bound for deduplicated ThinSeats<f64> invested (at least 1/8 of nodes allocate a new slice).
        let invested_arc = align16(16 + size_of::<ThinSeatsInner<f64>>() as u64) / 8;
        let nested = invested_arc + action_edge;
        let nested_with_alloc = nested + nested / 12;
        let icm = if self.has_icm {
            // 4 B per-node index + deduplicated flat Term share (at least 1/12 of nodes).
            size_of::<u32>() as u64 + self.icm_bytes_per_terminal() / 12
        } else {
            0
        };
        top + nested_with_alloc + icm + self.leafnet_bytes_per_node()
    }

    /// Fixed non-leafnet runtime allocations: CoupledDeck/EquityTable/state and per-thread
    /// traversal scratch.
    fn other_bytes(&self) -> u64 {
        let base = 16 * MIB;
        let scratch = (self.threads as u64).saturating_mul(8 * MIB);
        base.saturating_add(scratch)
    }

    fn resident_file_pages_bytes(&self, table_disk_bytes: u64) -> u64 {
        if table_disk_bytes == 0 {
            return 0;
        }
        // Active DFS traversal + sequential DCFR writeback working-set allowance.
        let base_ws = (128u64 + (self.threads as u64).min(32) * 64) * MIB;
        let ws = base_ws.saturating_add(table_disk_bytes / 16).min(4 * GIB);
        table_disk_bytes.min(ws)
    }
}

fn disk_bytes_with_headroom(table_disk_bytes: u64) -> Option<u64> {
    if table_disk_bytes == 0 {
        return Some(0);
    }
    // Keep headroom so temporary tables cannot fill the OS temp volume to zero bytes.
    let headroom = (table_disk_bytes / 20)
        .clamp(16 * MIB, 512 * MIB)
        .min(table_disk_bytes);
    table_disk_bytes.checked_add(headroom)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MemoryRequirements {
    storage: TableStorage,
    /// Top-level `nodes`, `children`, `subtree_actors` plus nested `PNode` heap allocations.
    tree_bytes: u64,
    /// ICM terminal index, tables, and construction scratch (0 without ICM).
    icm_bytes: u64,
    /// Leafnet weights, per-node slot index(es), terminal lists, `corr`/`latest`, and refresh peak.
    leafnet_bytes: u64,
    /// Committed heap tables (`Heap`) or active resident mmap working set (`File`).
    table_resident_bytes: u64,
    /// Temporary file bytes on disk (0 for `Heap`, `arena_len * 8` for `File`).
    table_disk_bytes: u64,
    /// CoupledDeck/EquityTable and per-thread traversal scratch.
    other_bytes: u64,
}

impl MemoryRequirements {
    fn total_resident_bytes(&self) -> Option<u64> {
        self.tree_bytes
            .checked_add(self.icm_bytes)?
            .checked_add(self.leafnet_bytes)?
            .checked_add(self.table_resident_bytes)?
            .checked_add(self.other_bytes)
    }

    fn required_disk_bytes(&self) -> Option<u64> {
        disk_bytes_with_headroom(self.table_disk_bytes)
    }
}

#[derive(Debug, Clone, Copy)]
struct AdmissionPolicy {
    avail_ram_bytes: u64,
    heap_arena_limit_mb: f64,
    heap_arena_override: bool,
    explicit_node_limit: Option<u64>,
    temp_disk_avail_bytes: Option<u64>,
}

impl AdmissionPolicy {
    fn from_host() -> Self {
        let env_arena = std::env::var("PREFLOP_MAX_ARENA_MB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok());
        let env_nodes = std::env::var("PREFLOP_MAX_NODES")
            .ok()
            .and_then(|v| v.parse::<u64>().ok());
        let avail_mib = avail_mem_mb().unwrap_or(FALLBACK_AVAIL_RAM_MIB);
        let avail_ram_bytes = (avail_mib.max(0.0) * MIB as f64) as u64;
        let heap_arena_limit_mb = env_arena.unwrap_or(avail_mib * 0.40);
        Self {
            avail_ram_bytes,
            heap_arena_limit_mb,
            heap_arena_override: env_arena.is_some(),
            explicit_node_limit: env_nodes,
            temp_disk_avail_bytes: crate::sysmem::avail_temp_disk_bytes(),
        }
    }

    #[cfg(test)]
    fn for_test(avail_ram_bytes: u64, temp_disk_avail_bytes: Option<u64>) -> Self {
        let avail_mib = avail_ram_bytes as f64 / MIB as f64;
        Self {
            avail_ram_bytes,
            heap_arena_limit_mb: avail_mib * 0.40,
            heap_arena_override: false,
            explicit_node_limit: None,
            temp_disk_avail_bytes,
        }
    }

    fn resident_budget_bytes(&self, storage: TableStorage) -> u64 {
        let base = (self.avail_ram_bytes as f64 * RESIDENT_RAM_FRACTION) as u64;
        if storage == TableStorage::Heap && self.heap_arena_override {
            // Respect explicit PREFLOP_MAX_ARENA_MB overrides on heap games (60% / 40% = 1.5x)
            // without shrinking resident headroom below what the host already has.
            let scaled = ((self.heap_arena_limit_mb.max(0.0) * 1e6) * 1.5) as u64;
            base.max(scaled)
        } else {
            base
        }
    }

    fn heap_node_limit(&self) -> u64 {
        self.explicit_node_limit
            .unwrap_or_else(|| (self.heap_arena_limit_mb.max(0.0) * 830.0) as u64)
    }

    fn file_node_limit(&self, profile: MemoryProfile) -> u64 {
        if let Some(lim) = self.explicit_node_limit {
            return lim.min(u32::MAX as u64);
        }
        let budget = self.resident_budget_bytes(TableStorage::File);
        let fixed = profile
            .other_bytes()
            .saturating_add(profile.leafnet_fixed_bytes())
            .saturating_add(profile.icm_fixed_bytes(1 << 21));
        let usable = budget.saturating_sub(fixed);
        (usable / profile.min_bytes_per_node_file()).min(u32::MAX as u64)
    }

    fn node_limit(&self, storage: TableStorage, profile: MemoryProfile) -> u64 {
        match storage {
            TableStorage::Heap => self.heap_node_limit(),
            TableStorage::File | TableStorage::CompactHeap | TableStorage::CompactFile => {
                self.file_node_limit(profile)
            }
        }
    }

    /// Counting cap wide enough to reach whichever storage mode can safely fit
    /// on this host without spending unbounded time on absurd configs.
    fn walk_cap(&self, profile: MemoryProfile) -> u64 {
        let lim = self.heap_node_limit().max(self.file_node_limit(profile));
        lim.saturating_add(lim / 10).max(3_000_000)
    }
}

#[derive(Debug, Clone, Copy)]
struct AdmittedPlan {
    storage: TableStorage,
    node_limit: u64,
    heap_arena_limit_mb: Option<f64>,
    #[cfg_attr(not(test), allow(dead_code))]
    requirements: MemoryRequirements,
}

impl TreeEstimate {
    fn file_tables(&self) -> bool {
        self.arena_len > u32::MAX as u64
    }

    /// Effective `na == 2` action-node count: exact from `count_tree`, or the mathematically
    /// tight lower bound `3 * action_nodes - edges` when a synthetic `TreeEstimate` omits it.
    fn effective_na2(&self) -> u64 {
        if self.gpu.action_nodes_na2 > 0 {
            self.gpu.action_nodes_na2.min(self.action_nodes)
        } else {
            let edges = self.nodes.saturating_sub(1);
            self.action_nodes
                .saturating_mul(3)
                .saturating_sub(edges)
                .min(self.action_nodes)
        }
    }

    /// Total temporary file length for f32 CPU training tables when `file_tables()` is true.
    /// Zero means heap storage. This is not a bound on resident memory.
    pub fn temporary_table_bytes(&self) -> Option<u64> {
        if self.truncated {
            None
        } else if self.file_tables() {
            self.arena_len.checked_mul(8)
        } else {
            Some(0)
        }
    }

    /// Total compact quantized table data bytes (regrets + strategy sums).
    pub fn compact_table_bytes(&self) -> Option<u64> {
        if self.truncated {
            None
        } else {
            compact_arena::compact_table_sizes(
                self.action_nodes,
                self.effective_na2(),
                self.arena_len,
            )?
            .total_data_bytes()
        }
    }

    /// Choose the best storage backend that safely fits this host's RAM and temporary disk:
    /// 1. `Heap` (f32 in RAM) — bit-exact default for all small/medium games.
    /// 2. `File` (f32 on disk) — bit-exact when RAM and temp disk both hold f32 tables.
    /// 3. `CompactHeap` (quantized in RAM) — fits large trees in RAM without disk I/O.
    /// 4. `CompactFile` (quantized on disk) — fits 34M-node trees like seed 9001 in <=10 GiB disk.
    fn select_storage(&self, profile: MemoryProfile, policy: &AdmissionPolicy) -> TableStorage {
        let force_compact = std::env::var("PREFLOP_COMPACT_ARENA")
            .ok()
            .is_some_and(|v| v == "1");
        if force_compact {
            if self
                .admit(TableStorage::CompactHeap, profile, policy)
                .is_ok()
            {
                return TableStorage::CompactHeap;
            }
            return TableStorage::CompactFile;
        }
        if !self.file_tables() && self.admit(TableStorage::Heap, profile, policy).is_ok() {
            return TableStorage::Heap;
        }
        if self.file_tables() && self.admit(TableStorage::File, profile, policy).is_ok() {
            return TableStorage::File;
        }
        let compact_worthwhile =
            self.file_tables() || self.arena_len.saturating_mul(8) >= 256 * MIB;
        if compact_worthwhile {
            if self
                .admit(TableStorage::CompactHeap, profile, policy)
                .is_ok()
            {
                return TableStorage::CompactHeap;
            }
            if self
                .admit(TableStorage::CompactFile, profile, policy)
                .is_ok()
            {
                return TableStorage::CompactFile;
            }
        }
        if self.file_tables() {
            TableStorage::CompactFile
        } else {
            TableStorage::Heap
        }
    }

    fn memory_requirements(
        &self,
        storage: TableStorage,
        profile: MemoryProfile,
    ) -> Result<MemoryRequirements, String> {
        let overflow = || "preflop tree too large for node indices or solver tables".to_string();
        let n = self.nodes;
        let edges = n.saturating_sub(1);
        let terminals = n.saturating_sub(self.action_nodes);
        let top_level = n
            .checked_mul((size_of::<PNode>() + size_of::<u32>()) as u64)
            .ok_or_else(overflow)?
            .checked_add(
                edges
                    .checked_mul(size_of::<u32>() as u64)
                    .ok_or_else(overflow)?,
            )
            .ok_or_else(overflow)?;
        // Deduplicated Arc<[f64]> invested slices (exact from CountWalk, or conservative `n`).
        let unique_inv = if self.gpu.unique_invested > 0 {
            self.gpu.unique_invested.min(n)
        } else {
            n
        };
        let invested = unique_inv
            .checked_mul(align16(16 + size_of::<ThinSeatsInner<f64>>() as u64))
            .ok_or_else(overflow)?;
        // Compact 16 B PAction per edge (zero heap Strings) + 16 B Box<[PAction]> allocator header per action node.
        let actions = edges
            .checked_mul(size_of::<PAction>() as u64)
            .ok_or_else(overflow)?
            .checked_add(self.action_nodes.checked_mul(16).ok_or_else(overflow)?)
            .ok_or_else(overflow)?;
        // `posf` has at most 2^seats unique masks; `r` is deduplicated via BuildCache (at most min(terminals, 65536)).
        let r_entries = terminals.min(65_536);
        let posf_entries = (1u64 << profile.seats.min(10)).min(terminals);
        let term_vecs = r_entries
            .checked_add(posf_entries)
            .ok_or_else(overflow)?
            .checked_mul(align16(16 + size_of::<ThinSeatsInner<f32>>() as u64))
            .ok_or_else(overflow)?;
        let nested = invested
            .checked_add(actions)
            .ok_or_else(overflow)?
            .checked_add(term_vecs)
            .ok_or_else(overflow)?;
        let nested_with_alloc = nested.checked_add(nested / 12).ok_or_else(overflow)?;
        let tree_bytes = top_level
            .checked_add(nested_with_alloc)
            .ok_or_else(overflow)?;

        let icm_bytes = if profile.has_icm {
            let index = n
                .checked_mul(size_of::<u32>() as u64)
                .ok_or_else(overflow)?;
            let unique_icm = if self.gpu.unique_icm_terms > 0 {
                self.gpu.unique_icm_terms.min(terminals)
            } else {
                terminals
            };
            let terms = unique_icm
                .checked_mul(profile.icm_bytes_per_terminal())
                .ok_or_else(overflow)?;
            index
                .checked_add(profile.icm_fixed_bytes(n))
                .ok_or_else(overflow)?
                .checked_add(terms)
                .ok_or_else(overflow)?
        } else {
            0
        };

        let leafnet_bytes = profile
            .leafnet_bytes(n, self.gpu.leaf_terminals, self.gpu.leaf3_terminals)
            .ok_or_else(overflow)?;

        let (table_resident_bytes, table_disk_bytes) = match storage {
            TableStorage::Heap => {
                let table_total = self.arena_len.checked_mul(8).ok_or_else(overflow)?;
                (table_total, 0)
            }
            TableStorage::File => {
                let table_total = self.arena_len.checked_mul(8).ok_or_else(overflow)?;
                (profile.resident_file_pages_bytes(table_total), table_total)
            }
            TableStorage::CompactHeap => {
                let sz = compact_arena::compact_table_sizes(
                    self.action_nodes,
                    self.effective_na2(),
                    self.arena_len,
                )
                .ok_or_else(overflow)?;
                let data = sz.total_data_bytes().ok_or_else(overflow)?;
                let res = data.checked_add(sz.meta_ram_bytes).ok_or_else(overflow)?;
                (res, 0)
            }
            TableStorage::CompactFile => {
                let sz = compact_arena::compact_table_sizes(
                    self.action_nodes,
                    self.effective_na2(),
                    self.arena_len,
                )
                .ok_or_else(overflow)?;
                let data = sz.total_data_bytes().ok_or_else(overflow)?;
                let res = profile
                    .resident_file_pages_bytes(data)
                    .checked_add(sz.meta_ram_bytes)
                    .ok_or_else(overflow)?;
                (res, data)
            }
        };
        let other_bytes = profile.other_bytes();

        Ok(MemoryRequirements {
            storage,
            tree_bytes,
            icm_bytes,
            leafnet_bytes,
            table_resident_bytes,
            table_disk_bytes,
            other_bytes,
        })
    }

    fn admit(
        &self,
        storage: TableStorage,
        profile: MemoryProfile,
        policy: &AdmissionPolicy,
    ) -> Result<AdmittedPlan, String> {
        let lim_n = policy.node_limit(storage, profile);
        if self.truncated {
            let reported_lim = match storage {
                TableStorage::Heap => lim_n.max(policy.file_node_limit(profile)),
                TableStorage::File | TableStorage::CompactHeap | TableStorage::CompactFile => lim_n,
            };
            return Err(format!(
                "preflop tree too large: >{} nodes exceeds the {reported_lim}-node limit \
                 (env PREFLOP_MAX_NODES raises it). Trim open sizes, raise \
                 multipliers, the raise cap, or limps.",
                self.nodes
            ));
        }
        if self.nodes == 0 || self.nodes > u32::MAX as u64 || self.arena_len > isize::MAX as u64 / 4
        {
            return Err("preflop tree too large for node indices or solver tables".into());
        }
        if self.nodes > lim_n {
            return Err(format!(
                "preflop tree too large: ~{} nodes exceeds the {lim_n}-node limit \
                 (env PREFLOP_MAX_NODES raises it). Trim open sizes, raise \
                 multipliers, the raise cap, or limps.",
                self.nodes
            ));
        }
        let req = self.memory_requirements(storage, profile)?;
        let total_resident = req.total_resident_bytes().ok_or_else(|| {
            "preflop tree too large for node indices or solver tables".to_string()
        })?;
        let resident_budget = policy.resident_budget_bytes(storage);

        match storage {
            TableStorage::Heap | TableStorage::CompactHeap => {
                if storage == TableStorage::Heap {
                    let mb = self.arena_len as f64 * 8.0 / 1e6;
                    if mb > policy.heap_arena_limit_mb {
                        return Err(format!(
                            "preflop tree too large: its solver tables need {mb:.0} MB of RAM and \
                             this computer can take {:.0} MB right now (env PREFLOP_MAX_ARENA_MB \
                             raises it). Trim open sizes, raise multipliers, the raise cap, or limps.",
                            policy.heap_arena_limit_mb
                        ));
                    }
                }
                if total_resident > resident_budget {
                    return Err(format!(
                        "preflop tree too large: resident RAM needs {:.0} MB (tree {:.0} MB, \
                         ICM {:.0} MB, leafnet {:.0} MB, tables {:.0} MB, runtime {:.0} MB) and \
                         the safe resident budget is {:.0} MB. Trim open sizes, raise multipliers, \
                         the raise cap, or limps.",
                        total_resident as f64 / MIB as f64,
                        req.tree_bytes as f64 / MIB as f64,
                        req.icm_bytes as f64 / MIB as f64,
                        req.leafnet_bytes as f64 / MIB as f64,
                        req.table_resident_bytes as f64 / MIB as f64,
                        req.other_bytes as f64 / MIB as f64,
                        resident_budget as f64 / MIB as f64,
                    ));
                }
            }
            TableStorage::File | TableStorage::CompactFile => {
                if total_resident > resident_budget {
                    return Err(format!(
                        "preflop tree too large: file-backed solve needs {:.0} MB of resident RAM \
                         (tree {:.0} MB, ICM {:.0} MB, leafnet {:.0} MB, resident file pages \
                         {:.0} MB, runtime {:.0} MB) and the safe resident budget is {:.0} MB. \
                         Trim open sizes, raise multipliers, the raise cap, or limps.",
                        total_resident as f64 / MIB as f64,
                        req.tree_bytes as f64 / MIB as f64,
                        req.icm_bytes as f64 / MIB as f64,
                        req.leafnet_bytes as f64 / MIB as f64,
                        req.table_resident_bytes as f64 / MIB as f64,
                        req.other_bytes as f64 / MIB as f64,
                        resident_budget as f64 / MIB as f64,
                    ));
                }
                let req_disk = req.required_disk_bytes().ok_or_else(|| {
                    "preflop tree too large for node indices or solver tables".to_string()
                })?;
                if let Some(avail_disk) = policy.temp_disk_avail_bytes {
                    if req_disk > avail_disk {
                        return Err(format!(
                            "preflop tree too large: file-backed solver tables need {:.2} GiB on \
                             the temporary volume ({} bytes plus headroom) and only {:.2} GiB is \
                             free. Free temporary disk space or trim open sizes, raise \
                             multipliers, the raise cap, or limps.",
                            req_disk as f64 / GIB as f64,
                            req.table_disk_bytes,
                            avail_disk as f64 / GIB as f64,
                        ));
                    }
                }
            }
        }

        Ok(AdmittedPlan {
            storage,
            node_limit: lim_n,
            heap_arena_limit_mb: (storage == TableStorage::Heap)
                .then_some(policy.heap_arena_limit_mb),
            requirements: req,
        })
    }

    fn evaluate_admission(
        &self,
        profile: MemoryProfile,
        policy: &AdmissionPolicy,
    ) -> TreeAdmission {
        let storage = self.select_storage(profile, policy);
        let lim_n = policy.node_limit(storage, profile);
        let limit_nodes = match (self.truncated, storage) {
            (true, TableStorage::Heap) => lim_n.max(policy.file_node_limit(profile)),
            _ => lim_n,
        };
        let req = self.memory_requirements(storage, profile).ok();
        let (ok, reason) = match self.admit(storage, profile, policy) {
            Ok(_) => (true, None),
            Err(e) => (false, Some(e)),
        };
        TreeAdmission {
            ok,
            file_backed: storage.is_file(),
            limit_nodes,
            limit_arena_mb: policy.heap_arena_limit_mb,
            resident_bytes: req.and_then(|r| r.total_resident_bytes()),
            resident_limit_bytes: policy.resident_budget_bytes(storage),
            disk_bytes: req.and_then(|r| r.required_disk_bytes()),
            disk_avail_bytes: policy.temp_disk_avail_bytes,
            reason,
        }
    }

    /// Reject even a partial count before reserving either buffer. Every non-root
    /// node has one incoming edge. Growing geometrically instead can nearly
    /// double the node storage and keeps both buffers live during a reallocation.
    fn reserve_tree_with(
        &self,
        storage: TableStorage,
        profile: MemoryProfile,
        policy: &AdmissionPolicy,
    ) -> Result<(Vec<PNode>, Vec<u32>, AdmittedPlan), String> {
        let plan = self.admit(storage, profile, policy)?;
        let mut nodes = Vec::new();
        let mut children = Vec::new();
        nodes
            .try_reserve_exact(self.nodes as usize)
            .map_err(|e| format!("cannot reserve preflop nodes: {e}"))?;
        children
            .try_reserve_exact(self.nodes as usize - 1)
            .map_err(|e| format!("cannot reserve preflop edges: {e}"))?;
        Ok((nodes, children, plan))
    }
}

/// CPU preflight admission verdict derived from the exact same storage model
/// and memory/disk checks as `PreflopSolver::new`.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeAdmission {
    /// Whether `PreflopSolver::new` would admit this tree on this host.
    pub ok: bool,
    /// True when training tables use temporary files on disk instead of heap RAM.
    pub file_backed: bool,
    /// Safe node limit for the selected storage model (file-backed or heap).
    pub limit_nodes: u64,
    /// Heap arena limit in MB (1e6 bytes), preserved for heap-mode reporting.
    pub limit_arena_mb: f64,
    /// Estimated peak resident RAM in bytes (tree + ICM + leafnet + tables/pages + runtime),
    /// or `None` when counts overflowed.
    pub resident_bytes: Option<u64>,
    /// Safe resident RAM budget in bytes for the selected storage model.
    pub resident_limit_bytes: u64,
    /// Required temporary disk space in bytes (tables + headroom), 0 in heap mode,
    /// or `None` when counts overflowed.
    pub disk_bytes: Option<u64>,
    /// Available temporary disk space in bytes on this host, if known.
    pub disk_avail_bytes: Option<u64>,
    /// Rejection reason when `ok` is false (identical to `PreflopSolver::new`).
    pub reason: Option<String>,
}

/// Counts from the estimate walk that size the GPU engine's tables, so the
/// lab can say before a build whether a game fits the graphics card
/// (`gpu::minimum_need_of`). They assume the default multiway model.
#[derive(Debug, Clone, Default, Serialize)]
pub struct GpuCounts {
    /// The widest even and odd action level below the root: action values
    /// are scratch that alternate levels share.
    pub level_widths: [u64; 2],
    /// Heads-up flop terminals with one pot, and those of them with chips
    /// behind (the ones learned flop values price).
    pub heads_up_terminals: u64,
    pub leaf_terminals: u64,
    /// Three-player flop terminals with one pot and chips behind (the ones
    /// the three-player leaf net prices, when the game names one).
    pub leaf3_terminals: u64,
    /// Terminals with side pots, their pots in total, and how many of the
    /// terminals are multiway.
    pub side_pot_terminals: u64,
    pub side_pots: u64,
    pub side_pot_multiway: u64,
    /// Multiway (3+ seats) flop terminals and the range tables they read:
    /// distinct tables, the sum of each seat's own count, and the largest
    /// single seat's count.
    pub multiway_terminals: u64,
    pub multiway_tables: u64,
    pub multiway_seat_tables: u64,
    pub multiway_max_seat_tables: u64,
    /// Action nodes with exactly 2 legal actions (exact compact table sizing).
    #[serde(skip)]
    pub(crate) action_nodes_na2: u64,
    /// Deduplicated `invested: Arc<[f64]>` allocations expected by `BuildCache`.
    #[serde(skip)]
    pub(crate) unique_invested: u64,
    /// Deduplicated ICM terminal entries expected by `IcmTables::build`.
    #[serde(skip)]
    pub(crate) unique_icm_terms: u64,
}

/// Count the tree a config would build — same enumeration logic as the
/// builder, no allocation. Fast enough to run on every keystroke. The walk
/// stops a little past this machine's node limit (env PREFLOP_MAX_NODES
/// included), so `truncated` always means "over the real limit" — absurd
/// configs still return quickly because counting stops there.
pub fn estimate_tree(cfg: &PreflopConfig) -> Result<TreeEstimate, String> {
    let n = validate(cfg)?;
    let policy = AdmissionPolicy::from_host();
    let profile = MemoryProfile::for_config(cfg, n);
    Ok(count_tree(cfg, n, true, policy.walk_cap(profile)))
}

/// Evaluate CPU admission for an existing `TreeEstimate` using the exact same
/// storage selection and memory/disk model as `PreflopSolver::new`.
pub fn admit_estimate(cfg: &PreflopConfig, est: &TreeEstimate) -> Result<TreeAdmission, String> {
    let n = validate(cfg)?;
    let policy = AdmissionPolicy::from_host();
    let profile = MemoryProfile::for_config(cfg, n);
    Ok(est.evaluate_admission(profile, &policy))
}

/// Count the tree and evaluate CPU admission against a single host memory/disk
/// snapshot, matching `PreflopSolver::new`.
pub fn estimate_tree_admission(
    cfg: &PreflopConfig,
) -> Result<(TreeEstimate, TreeAdmission), String> {
    let n = validate(cfg)?;
    let policy = AdmissionPolicy::from_host();
    let profile = MemoryProfile::for_config(cfg, n);
    let est = count_tree(cfg, n, true, policy.walk_cap(profile));
    let admission = est.evaluate_admission(profile, &policy);
    Ok((est, admission))
}

fn count_tree(cfg: &PreflopConfig, n: usize, gpu_counts: bool, cap: u64) -> TreeEstimate {
    let count_leaf = gpu_counts || cfg.realization == "leafnet";
    let count_leaf3 = gpu_counts
        || (cfg.realization == "leafnet"
            && cfg.icm.is_none()
            && (cfg.leaf_net_3p.is_some()
                || std::env::var("LEAF_NET_3P")
                    .ok()
                    .is_some_and(|p| !p.trim().is_empty())));
    let inv_slots = (cap as usize)
        .clamp(256, 1 << 20)
        .next_power_of_two()
        .min(1 << 20);
    let icm_slots = if cfg.icm.is_some() {
        (cap as usize)
            .clamp(256, 1 << 21)
            .next_power_of_two()
            .min(1 << 21)
    } else {
        0
    };
    let mut walk = CountWalk {
        cfg,
        n,
        cap,
        count_leaf,
        count_leaf3,
        count_icm: cfg.icm.is_some(),
        est: TreeEstimate {
            nodes: 0,
            action_nodes: 0,
            arena_len: 0,
            truncated: false,
            gpu: GpuCounts::default(),
        },
        levels: Vec::new(),
        tables: if gpu_counts {
            vec![Vec::new(); n]
        } else {
            Vec::new()
        },
        inv_hashes: vec![u64::MAX; inv_slots],
        icm_hashes: vec![u64::MAX; icm_slots],
    };
    // Each seat starts on its own root range table (0..n); an action writes
    // the actor a new one, numbered after the node it leads to.
    let mut sources = [0u32; MAX_SEATS];
    for (q, source) in sources.iter_mut().enumerate().take(n) {
        *source = q as u32;
    }
    let root = root_state(cfg, n);
    walk.note_invested(&root.invested);
    walk.visit(root, 0, sources);
    let mut est = walk.est;
    for (depth, &count) in walk.levels.iter().enumerate().skip(1) {
        let width = &mut est.gpu.level_widths[depth % 2];
        *width = (*width).max(count);
    }
    let words = walk.tables.iter().map(Vec::len).max().unwrap_or(0);
    for w in 0..words {
        let mut any = 0u64;
        for seat in &walk.tables {
            any |= seat.get(w).copied().unwrap_or(0);
        }
        est.gpu.multiway_tables += any.count_ones() as u64;
    }
    for seat in &walk.tables {
        let count: u64 = seat.iter().map(|w| w.count_ones() as u64).sum();
        est.gpu.multiway_seat_tables += count;
        est.gpu.multiway_max_seat_tables = est.gpu.multiway_max_seat_tables.max(count);
    }
    est
}

/// validate() allows 2..9 seats.
const MAX_SEATS: usize = 9;

struct CountWalk<'a> {
    cfg: &'a PreflopConfig,
    n: usize,
    cap: u64,
    count_leaf: bool,
    count_leaf3: bool,
    count_icm: bool,
    est: TreeEstimate,
    /// Action nodes per depth.
    levels: Vec<u64>,
    /// Per seat, the range tables of its opponents at multiway terminals
    /// (one bit per table). Empty for the CPU build preflight.
    tables: Vec<Vec<u64>>,
    /// Direct-mapped hash table mirroring `BuildCache::inv_cache` to count unique `invested` arcs.
    inv_hashes: Vec<u64>,
    /// Direct-mapped hash table mirroring `IcmTables::build` `representatives` to count unique ICM terms.
    icm_hashes: Vec<u64>,
}

impl CountWalk<'_> {
    #[inline]
    fn note_invested(&mut self, inv: &[f64]) {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for &x in inv {
            h ^= x.to_bits();
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        let tag = if h == u64::MAX { 0 } else { h };
        let mask = self.inv_hashes.len() - 1;
        let slot = ((h ^ (h >> 32)) as usize) & mask;
        if self.inv_hashes[slot] != tag {
            self.inv_hashes[slot] = tag;
            self.est.gpu.unique_invested += 1;
        }
    }

    #[inline]
    fn note_icm_term(&mut self, kind: u8, live: u32, winner: u8, inv: &[f64]) {
        let mut h = 0xCBF2_9CE4_8422_2325u64
            ^ ((kind as u64) << 56)
            ^ ((winner as u64) << 48)
            ^ (live as u64);
        for &x in inv {
            h = h.wrapping_mul(0x0000_0100_0000_01B3) ^ x.to_bits();
        }
        let tag = if h == u64::MAX { 0 } else { h };
        let mask = self.icm_hashes.len() - 1;
        let slot = ((h ^ (h >> 32)) as usize) & mask;
        if self.icm_hashes[slot] != tag {
            self.icm_hashes[slot] = tag;
            self.est.gpu.unique_icm_terms += 1;
        }
    }

    fn visit(&mut self, st: BuildState, depth: usize, sources: [u32; MAX_SEATS]) {
        if self.est.truncated {
            return;
        }
        self.est.nodes += 1;
        if self.est.nodes > self.cap {
            self.est.truncated = true;
            return;
        }
        let n = self.n;
        let live = ((1u32 << n) - 1) & !st.folded;
        if live.count_ones() == 1 {
            if self.count_icm {
                self.note_icm_term(
                    KIND_FOLD_WIN,
                    live,
                    live.trailing_zeros() as u8,
                    &st.invested,
                );
            }
            return; // fold-win terminal
        }
        let Some(actor) = next_actor_of(self.cfg, n, &st) else {
            if self.count_icm {
                if self.cfg.unequal_stacks() {
                    if let Some((settled_inv, _)) = settle_pots(self.cfg, &st.invested, live) {
                        self.note_invested(&settled_inv);
                        self.note_icm_term(KIND_POT_SHARE, live, 0, &settled_inv);
                    } else {
                        self.note_icm_term(KIND_POT_SHARE, live, 0, &st.invested);
                    }
                } else {
                    self.note_icm_term(KIND_POT_SHARE, live, 0, &st.invested);
                }
            }
            if !self.tables.is_empty() {
                self.pot_share(&st, live, &sources);
            } else if self.count_leaf {
                self.count_leaf_terminal(&st, live);
            }
            return;
        };
        let acts = legal_actions_of(self.cfg, &st, actor);
        self.est.action_nodes += 1;
        if acts.len() == 2 {
            self.est.gpu.action_nodes_na2 += 1;
        }
        self.est.arena_len += (acts.len() * NUM_CLASSES) as u64;
        if self.levels.len() <= depth {
            self.levels.resize(depth + 1, 0);
        }
        self.levels[depth] += 1;
        for a in &acts {
            let mut child = sources;
            // the child is the next node counted
            child[actor] = (n as u64 + self.est.nodes - 1) as u32;
            let ns = next_state_of(self.cfg, n, &st, actor, a);
            if a.kind != ActionKind::Fold
                && !(a.kind == ActionKind::Check
                    && ns.invested[actor].to_bits() == st.invested[actor].to_bits())
            {
                self.note_invested(&ns.invested);
            }
            self.visit(ns, depth + 1, child);
        }
    }

    fn count_leaf_terminal(&mut self, st: &BuildState, live: u32) {
        let live_count = live.count_ones();
        if live_count != 2 && !(live_count == 3 && self.count_leaf3) {
            return;
        }
        let (cfg, n) = (self.cfg, self.n);
        let settled = if cfg.unequal_stacks() {
            settle_pots(cfg, &st.invested, live)
        } else {
            None
        };
        if settled.as_ref().is_some_and(|(_, pots)| !pots.is_empty()) {
            return;
        }
        let invested = settled
            .as_ref()
            .map_or(&st.invested, |(invested, _)| invested);
        let pot = pot_of(cfg, invested);
        let left = (0..n)
            .filter(|&q| live & (1 << q) != 0)
            .map(|q| cfg.left(q, invested[q]))
            .fold(f64::MAX, f64::min);
        if left / pot > 1e-9 {
            if live_count == 2 {
                self.est.gpu.leaf_terminals += 1;
            } else {
                self.est.gpu.leaf3_terminals += 1;
            }
        }
    }

    fn pot_share(&mut self, st: &BuildState, live: u32, sources: &[u32; MAX_SEATS]) {
        let (cfg, n) = (self.cfg, self.n);
        let gpu = &mut self.est.gpu;
        // equal stacks always settle to one pot with nothing returned
        let settled = if cfg.unequal_stacks() {
            settle_pots(cfg, &st.invested, live)
        } else {
            None
        };
        let pots = settled.as_ref().map_or(0, |(_, pots)| pots.len());
        let multiway = live.count_ones() >= 3;
        if pots > 0 {
            gpu.side_pot_terminals += 1;
            gpu.side_pots += pots as u64;
            gpu.side_pot_multiway += u64::from(multiway);
        }
        if multiway {
            gpu.multiway_terminals += 1;
            if live.count_ones() == 3 && pots == 0 {
                let invested = settled
                    .as_ref()
                    .map_or(&st.invested, |(invested, _)| invested);
                let left = (0..n)
                    .filter(|&q| live & (1 << q) != 0)
                    .map(|q| cfg.left(q, invested[q]))
                    .fold(f64::MAX, f64::min);
                if left / pot_of(cfg, invested) > 1e-9 {
                    gpu.leaf3_terminals += 1;
                }
            }
            for p in (0..n).filter(|&p| live & (1 << p) != 0) {
                for q in (0..n).filter(|&q| q != p && live & (1 << q) != 0) {
                    let (word, bit) = (sources[q] as usize / 64, sources[q] % 64);
                    let seat = &mut self.tables[p];
                    if seat.len() <= word {
                        seat.resize(word + 1, 0);
                    }
                    seat[word] |= 1 << bit;
                }
            }
        } else if pots == 0 {
            gpu.heads_up_terminals += 1;
            let invested = settled
                .as_ref()
                .map_or(&st.invested, |(invested, _)| invested);
            let pot = pot_of(cfg, invested);
            let left = (0..n)
                .filter(|&q| live & (1 << q) != 0)
                .map(|q| cfg.left(q, invested[q]))
                .fold(f64::MAX, f64::min);
            if left / pot > 1e-9 {
                gpu.leaf_terminals += 1;
            }
        }
    }
}

/// HUD-style stats driving profile generation (percent units, 0..100).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HudStats {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<dataset::DatasetModel>,
    pub vpip: f64,
    pub pfr: f64,
    pub threebet: f64,
    pub fold_to_3bet: f64,
    #[serde(default)]
    pub squeeze: f64,
    #[serde(default)]
    pub fourbet: Option<f64>,
    /// Naiveté, 0..1. At 0 ranges are solver-shaped: positional (each seat
    /// distorts its own equilibrium) and ordered by playability (equilibrium
    /// defense prices in domination). At 1 the player "plays his cards":
    /// position-blind AND ordered by raw card appeal (equity vs random) —
    /// a fish calls Q9o long before 43s, the equilibrium does the reverse.
    #[serde(default)]
    pub flatten: f64,
    #[serde(default = "default_raise_size")]
    pub raise_size: String,
    /// Measured continue-vs-raise % (call + re-raise when facing a single
    /// raise). When present it overrides the VPIP-derived blend — the knob
    /// exists because real pools (and sticky limpers in particular) defend
    /// far outside what the blend can express.
    #[serde(default)]
    pub cont_vs_raise: Option<f64>,
    /// Size-banded continue-vs-raise: ascending (max_faced_to_bb,
    /// continue_pct) pairs, e.g. [(3.5, 22.9), (999.0, 17.9)] = continue
    /// 22.9% when the faced raise is TO <= 3.5bb and 17.9% above (the last
    /// band also catches anything past its threshold). When present it
    /// supersedes `cont_vs_raise` for band selection — the single stat (or,
    /// absent that, the bands' mean) still shapes the band-less fallback
    /// policy. Thresholds must be finite and strictly ascending; each
    /// continue% must lie in [threebet, 100]. Real pools tighten vs big
    /// opens; without bands a ruled villain defends a 5x open exactly like
    /// a 2x, overvaluing large hero sizes in max-exploit studies.
    #[serde(default)]
    pub cont_vs_raise_bands: Option<Vec<(f64, f64)>>,
    /// Measured continue % in squeeze spots; same override semantics.
    #[serde(default)]
    pub cont_squeeze: Option<f64>,
    /// Measured continue % facing a raise AFTER LIMPING (as a share of the
    /// limped hands). Limpers are far stickier than cold seats — the 2009
    /// micro pool folds 46% after limping vs 85% cold — so this gets its
    /// own policy over the limp range (`SeatProfile::limp_defense`).
    #[serde(default)]
    pub cont_vs_raise_limped: Option<f64>,
    /// First-in rates (percent of the times it was folded to him):
    /// open-raise and open-limp. Blank = PFR and VPIP − PFR, which
    /// over-limps regs (a 17/12 TAG open-limps ~2%, not 5%: his VPIP−PFR
    /// gap is calls and blind defence, not limps) and under-limps whales.
    #[serde(default)]
    pub open_raise: Option<f64>,
    #[serde(default)]
    pub open_limp: Option<f64>,
    /// Facing limpers with nothing invested: iso-raise and limp-behind
    /// rates (percent). Blank = PFR and VPIP − PFR.
    #[serde(default)]
    pub iso_raise: Option<f64>,
    #[serde(default)]
    pub limp_behind: Option<f64>,
}

/// Input validation for profile generation: every stat finite and in range,
/// errors naming the offending field. Garbage here (NaN percents, a 150%
/// continue) would otherwise flow silently into range fills and clamps.
fn validate_stats(stats: &HudStats) -> Result<(), String> {
    if let Some(d) = &stats.dataset {
        d.validate()?;
    }
    let pct = |name: &str, v: f64| -> Result<(), String> {
        if !v.is_finite() || !(0.0..=100.0).contains(&v) {
            return Err(format!("{name} must be a percent in [0, 100], got {v}"));
        }
        Ok(())
    };
    pct("vpip", stats.vpip)?;
    pct("pfr", stats.pfr)?;
    pct("threebet", stats.threebet)?;
    pct("fold_to_3bet", stats.fold_to_3bet)?;
    pct("squeeze", stats.squeeze)?;
    if let Some(f) = stats.fourbet {
        pct("fourbet", f)?;
    }
    if let Some(c) = stats.cont_vs_raise {
        pct("cont_vs_raise", c)?;
    }
    if let Some(c) = stats.cont_vs_raise_limped {
        pct("cont_vs_raise_limped", c)?;
    }
    for (name, v) in [
        ("open_raise", stats.open_raise),
        ("open_limp", stats.open_limp),
        ("iso_raise", stats.iso_raise),
        ("limp_behind", stats.limp_behind),
    ] {
        if let Some(c) = v {
            pct(name, c)?;
        }
    }
    if let Some(c) = stats.cont_squeeze {
        pct("cont_squeeze", c)?;
    }
    if !stats.flatten.is_finite() || !(0.0..=1.0).contains(&stats.flatten) {
        return Err(format!("flatten must be in [0, 1], got {}", stats.flatten));
    }
    if !matches!(stats.raise_size.as_str(), "min" | "max" | "jam") {
        return Err(format!(
            "raise_size must be \"min\", \"max\" or \"jam\", got {:?}",
            stats.raise_size
        ));
    }
    if let Some(bands) = &stats.cont_vs_raise_bands {
        if bands.is_empty() {
            return Err("cont_vs_raise_bands must not be empty (omit it instead)".into());
        }
        let mut prev = f64::NEG_INFINITY;
        for &(max_to, cont) in bands {
            if !max_to.is_finite() || max_to <= 0.0 {
                return Err(format!(
                    "cont_vs_raise_bands thresholds must be finite bb amounts > 0, got {max_to}"
                ));
            }
            if max_to <= prev {
                return Err(format!(
                    "cont_vs_raise_bands thresholds must be strictly ascending, got {max_to} after {prev}"
                ));
            }
            prev = max_to;
            // below the 3-bet stat the band could not even hold the raises
            if !cont.is_finite() || cont < stats.threebet || cont > 100.0 {
                return Err(format!(
                    "cont_vs_raise_bands continue% must be in [threebet ({}), 100], got {cont}",
                    stats.threebet
                ));
            }
        }
    }
    Ok(())
}

/// Stats the generated profile actually implies (readback for trust).
#[derive(Debug, Clone, Serialize)]
pub struct ImpliedStats {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_note: Option<String>,
    pub vpip: f64,
    pub pfr: f64,
    pub threebet: f64,
    pub cont_vs_raise: f64,
    pub squeeze: f64,
    pub cont_vs_3bet: f64,
}

/// Named archetypes: (name, stats). Starting points, all editable.
pub fn archetypes() -> Vec<(&'static str, HudStats)> {
    let mk = |vpip, pfr, threebet, f2b, squeeze, flatten, size: &str| HudStats {
        dataset: None,
        vpip,
        pfr,
        threebet,
        fold_to_3bet: f2b,
        squeeze,
        fourbet: None,
        flatten,
        raise_size: size.into(),
        cont_vs_raise: None,
        cont_vs_raise_bands: None,
        cont_squeeze: None,
        cont_vs_raise_limped: None,
        open_raise: None,
        open_limp: None,
        iso_raise: None,
        limp_behind: None,
    };
    // measured overrides (cvr = continue vs raise %, csq = continue vs squeeze %)
    let mkm = |vpip, pfr, threebet, f2b, squeeze, flatten, size: &str, cvr, csq| HudStats {
        cont_vs_raise: Some(cvr),
        cont_squeeze: Some(csq),
        ..mk(vpip, pfr, threebet, f2b, squeeze, flatten, size)
    };
    vec![
        (
            "Whale (loose-passive)",
            mk(60.0, 8.0, 2.0, 20.0, 2.0, 0.75, "min"),
        ),
        ("Nit / OMC", mk(12.0, 1.5, 1.0, 15.0, 0.5, 0.25, "max")),
        (
            "Calling station",
            mk(45.0, 10.0, 3.0, 15.0, 3.0, 0.6, "min"),
        ),
        ("TAG", mk(24.0, 19.0, 7.0, 55.0, 6.0, 0.1, "min")),
        ("LAG", mk(30.0, 25.0, 11.0, 45.0, 9.0, 0.1, "min")),
        ("Maniac", mk(55.0, 40.0, 20.0, 25.0, 15.0, 0.5, "max")),
        // CoinPoker micro-pool archetypes, measured 2026-07-20 from 10.6k
        // anonymized 6-max NLH hands (NL2-NL10): pool VPIP 29.4 / PFR 18.3 /
        // 3-bet 8.5, fold-to-3bet-as-raiser 47, squeeze 7.5, cont-vs-raise
        // 28.3, squeeze-spot continue 35; limpers limp-CALL 71% (hence the
        // sticky cont overrides); modal sizes 2.5x open, 3x 3-bet.
        (
            "CP Pool (anon avg)",
            mkm(29.0, 18.0, 8.5, 47.0, 7.5, 0.55, "min", 28.3, 35.0),
        ),
        (
            "CP Reg (raise-first)",
            mkm(23.0, 19.0, 9.0, 47.0, 6.0, 0.25, "min", 24.0, 28.0),
        ),
        (
            "CP Sticky Limper",
            mkm(42.0, 6.0, 4.0, 30.0, 4.5, 0.8, "min", 75.0, 72.0),
        ),
        (
            "CP Aggro 3-Bettor",
            mkm(32.0, 25.0, 16.0, 42.0, 14.0, 0.4, "max", 45.0, 40.0),
        ),
    ]
}

/// One archetype as shipped to the UI: the built-ins above plus any entry of
/// `cache/archetypes.json` (data-derived player types; see
/// docs/preflop_modeling_research.md and tools/derive_archetypes.py).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Archetype {
    pub name: String,
    pub stats: HudStats,
    pub postflop: crate::query::PostflopStats,
    /// Provenance / one-line description for the UI tooltip.
    #[serde(default)]
    pub note: String,
}

/// Every archetype: the hand-written built-ins, then the data-derived ones
/// from `cache/archetypes.json` (searched from the CWD, then relative to the
/// crate, like the realization fit). A file entry with a built-in's name
/// replaces it.
pub fn archetypes_all() -> Vec<Archetype> {
    let mut out: Vec<Archetype> = archetypes()
        .into_iter()
        .map(|(n, s)| Archetype {
            name: n.to_string(),
            postflop: archetype_postflop(n),
            stats: s,
            note: String::new(),
        })
        .collect();
    let file = std::env::var("ARCHETYPES_JSON").ok().or_else(|| {
        ["cache/archetypes.json", "../../cache/archetypes.json"]
            .iter()
            .find(|p| std::path::Path::new(p).exists())
            .map(|p| p.to_string())
    });
    if let Some(path) = file {
        if let Ok(text) = std::fs::read_to_string(&path) {
            match serde_json::from_str::<Vec<Archetype>>(&text) {
                Ok(list) => {
                    for a in list {
                        if validate_stats(&a.stats).is_err() {
                            eprintln!("archetypes.json: skipping {:?} (invalid stats)", a.name);
                            continue;
                        }
                        if let Some(slot) = out.iter_mut().find(|x| x.name == a.name) {
                            *slot = a;
                        } else {
                            out.push(a);
                        }
                    }
                }
                Err(e) => eprintln!("archetypes.json: {e}"),
            }
        }
    }
    out
}

/// Default postflop tendencies for each archetype, keyed by name prefix —
/// the postflop half of the same player (see `query::PostflopStats`).
pub fn archetype_postflop(name: &str) -> crate::query::PostflopStats {
    use crate::query::PostflopStats;
    // lead = betting into the last raiser, stab = betting once he has
    // checked; bet = the usual bet in percent of the pot (the nearest size on
    // the menu is used). These are judgment, not measured rates.
    let mk =
        |cbet: [f32; 3], fold_to_bet: [f32; 3], raise_bet: f32, lead: f32, stab: f32, bet: f32| {
            PostflopStats {
                cbet,
                fold_to_bet,
                raise_bet,
                // the one number older code read; kept between the two
                donk: (lead + stab) / 2.0,
                lead: Some(lead),
                stab: Some(stab),
                bet_size: "min".into(),
                bet_pct: Some(bet),
                contextual_betting: None,
            }
        };
    if name.starts_with("Whale") {
        // passive and sticky: rarely barrels, near-never folds or raises
        mk(
            [45.0, 34.0, 25.0],
            [28.0, 32.0, 38.0],
            4.0,
            12.0,
            25.0,
            33.0,
        )
    } else if name.starts_with("Nit") {
        // honest: bets when strong, folds when bet at, raises only the nuts
        mk([50.0, 38.0, 28.0], [55.0, 60.0, 65.0], 4.0, 3.0, 15.0, 66.0)
    } else if name.starts_with("Calling") {
        mk([40.0, 30.0, 22.0], [18.0, 22.0, 30.0], 3.0, 8.0, 20.0, 33.0)
    } else if name.starts_with("LAG") {
        mk(
            [75.0, 62.0, 50.0],
            [35.0, 38.0, 45.0],
            13.0,
            8.0,
            50.0,
            66.0,
        )
    } else if name.starts_with("Maniac") {
        mk(
            [90.0, 80.0, 70.0],
            [18.0, 22.0, 28.0],
            22.0,
            15.0,
            65.0,
            75.0,
        )
    } else {
        // TAG / default: near-solver aggression, honest-ish folds
        mk([65.0, 55.0, 45.0], [42.0, 45.0, 50.0], 9.0, 4.0, 40.0, 50.0)
    }
}

fn trim(x: f64) -> String {
    if (x - x.round()).abs() < 1e-9 {
        format!("{}", x.round() as i64)
    } else {
        format!("{:.1}", x)
    }
}

#[derive(Clone, Copy)]
struct CheckpointNeeds {
    br: bool,
    avg: bool,
}

#[derive(Default)]
struct CheckpointValues {
    // None is an unrequested/pruned positive-zero vector. Materialize only
    // outputs actually used; both upward reductions still include every action.
    br: Option<Vec<f32>>,
    avg: Option<Vec<f32>>,
}

impl PreflopSolver {
    /// Read-only paired evaluation. Learning traversal and its pruning/update
    /// semantics remain separate. None means canceled, never a completed zero.
    fn traverse_checkpoint(
        &self,
        node: usize,
        p: usize,
        reaches: &mut [Vec<f32>],
        br_mode: u8,
        needs: CheckpointNeeds,
        depth: u32,
    ) -> Option<CheckpointValues> {
        let mut keys = multiway::ReachKeys::new_pass(self.n);
        self.traverse_checkpoint_inner(node, p, reaches, &mut keys, br_mode, needs, depth, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn traverse_checkpoint_inner(
        &self,
        node: usize,
        p: usize,
        reaches: &mut [Vec<f32>],
        keys: &mut multiway::ReachKeys,
        br_mode: u8,
        needs: CheckpointNeeds,
        depth: u32,
        ancestors_fixed: bool,
    ) -> Option<CheckpointValues> {
        if !needs.br && !needs.avg {
            return Some(CheckpointValues::default());
        }
        #[cfg(test)]
        checkpoint_tests::observe_checkpoint_visit(self);
        if depth < PAR_DEPTH && self.stop_requested() {
            return None;
        }
        let nd = &self.nodes[node];
        if nd.kind != KIND_ACTION {
            let mut values = vec![0f32; NUM_CLASSES];
            self.terminal_value_cached(node, p, reaches, keys, &mut values);
            return Some(match (needs.br, needs.avg) {
                (true, true) => CheckpointValues {
                    br: Some(values.clone()),
                    avg: Some(values),
                },
                (true, false) => CheckpointValues {
                    br: Some(values),
                    avg: None,
                },
                (false, true) => CheckpointValues {
                    br: None,
                    avg: Some(values),
                },
                _ => unreachable!(),
            });
        }
        let actor = nd.actor as usize;
        let na = nd.actions.len();
        let child_start = nd.child_start as usize;
        let forced = self.forced_sigma(node);
        let has_forced = forced.is_some();
        let frozen = self.seat_frozen[actor];
        let sigma = forced.unwrap_or_else(|| self.average_strategy(node));
        assert_eq!(sigma.len(), na * NUM_CLASSES);
        let maximize = actor == p && (br_mode == 2 || (br_mode == 3 && !has_forced && !frozen));
        let child_needs: Vec<CheckpointNeeds> = (0..na)
            .map(|a| {
                let zero = (self.prune || has_forced)
                    && na > 1
                    && sigma[a * NUM_CLASSES..(a + 1) * NUM_CLASSES]
                        .iter()
                        .all(|&x| x == 0.0);
                CheckpointNeeds {
                    br: needs.br && (!zero || maximize),
                    avg: needs.avg && !zero,
                }
            })
            .collect();

        let next_fixed = ancestors_fixed && (has_forced || frozen);
        let vals: Vec<CheckpointValues> = if actor == p && na == 2 {
            match joint_allin::closing_allin_cfv(self, node, reaches, ancestors_fixed) {
                Ok(Some(joint_vals)) => (0..2)
                    .map(|a| CheckpointValues {
                        br: child_needs[a].br.then(|| joint_vals[a].clone()),
                        avg: child_needs[a].avg.then(|| joint_vals[a].clone()),
                    })
                    .collect(),
                Err(_) => return None,
                Ok(None) => self.traverse_checkpoint_children(
                    child_start,
                    na,
                    actor,
                    p,
                    reaches,
                    keys,
                    &sigma,
                    &child_needs,
                    br_mode,
                    depth,
                    next_fixed,
                )?,
            }
        } else {
            self.traverse_checkpoint_children(
                child_start,
                na,
                actor,
                p,
                reaches,
                keys,
                &sigma,
                &child_needs,
                br_mode,
                depth,
                next_fixed,
            )?
        };
        if depth < PAR_DEPTH && self.stop_requested() {
            return None;
        }
        let combine = |best_response: bool| {
            let mut out = vec![0f32; NUM_CLASSES];
            if actor == p {
                for h in 0..NUM_CLASSES {
                    if best_response && maximize {
                        let mut best = f32::NEG_INFINITY;
                        for child in &vals {
                            let v = child.br.as_ref().map_or(0.0, |v| v[h]);
                            best = best.max(v);
                        }
                        out[h] = best;
                    } else {
                        let mut value = 0f32;
                        for (a, child) in vals.iter().enumerate() {
                            let child = if best_response { &child.br } else { &child.avg };
                            value +=
                                sigma[a * NUM_CLASSES + h] * child.as_ref().map_or(0.0, |v| v[h]);
                        }
                        out[h] = value;
                    }
                }
            } else {
                for child in &vals {
                    let child = if best_response { &child.br } else { &child.avg };
                    for h in 0..NUM_CLASSES {
                        out[h] += child.as_ref().map_or(0.0, |v| v[h]);
                    }
                }
            }
            out
        };
        Some(CheckpointValues {
            br: needs.br.then(|| combine(true)),
            avg: needs.avg.then(|| combine(false)),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn traverse_checkpoint_children(
        &self,
        child_start: usize,
        na: usize,
        actor: usize,
        p: usize,
        reaches: &mut [Vec<f32>],
        keys: &mut multiway::ReachKeys,
        sigma: &[f32],
        child_needs: &[CheckpointNeeds],
        br_mode: u8,
        depth: u32,
        next_fixed: bool,
    ) -> Option<Vec<CheckpointValues>> {
        let next_depth = (depth + 1) as u16;
        if depth < par_depth_limit() && na > 1 {
            let base: &[Vec<f32>] = reaches;
            let base_keys = *keys;
            (0..na)
                .into_par_iter()
                .map(|a| {
                    let want = child_needs[a];
                    if !want.br && !want.avg {
                        return Some(CheckpointValues::default());
                    }
                    let child = self.children[child_start + a] as usize;
                    let sig = &sigma[a * NUM_CLASSES..(a + 1) * NUM_CLASSES];
                    let uniform_pos = is_uniform_pow2_positive(sig);
                    let mut r = base.to_vec();
                    let mut any_pos = false;
                    for h in 0..NUM_CLASSES {
                        let v = base[actor][h] * sig[h];
                        r[actor][h] = v;
                        any_pos |= v > 0.0;
                    }
                    let mut rk = base_keys;
                    rk.set_child(actor, child, next_depth, uniform_pos && any_pos);
                    self.traverse_checkpoint_inner(
                        child,
                        p,
                        &mut r,
                        &mut rk,
                        br_mode,
                        want,
                        depth + 1,
                        next_fixed,
                    )
                })
                .collect::<Option<Vec<_>>>()
        } else {
            let saved = reaches[actor].clone();
            let saved_rk = keys.reach_key[actor];
            let saved_nk = keys.norm_key[actor];
            let saved_depth = keys.depth[actor];
            let mut vals = Vec::with_capacity(na);
            for a in 0..na {
                let want = child_needs[a];
                if !want.br && !want.avg {
                    vals.push(CheckpointValues::default());
                    continue;
                }
                let child = self.children[child_start + a] as usize;
                let sig = &sigma[a * NUM_CLASSES..(a + 1) * NUM_CLASSES];
                let uniform_pos = is_uniform_pow2_positive(sig);
                let mut any_pos = false;
                for h in 0..NUM_CLASSES {
                    let v = saved[h] * sig[h];
                    reaches[actor][h] = v;
                    any_pos |= v > 0.0;
                }
                keys.norm_key[actor] = saved_nk;
                keys.depth[actor] = saved_depth;
                keys.set_child(actor, child, next_depth, uniform_pos && any_pos);
                match self.traverse_checkpoint_inner(
                    child,
                    p,
                    reaches,
                    keys,
                    br_mode,
                    want,
                    depth + 1,
                    next_fixed,
                ) {
                    Some(v) => vals.push(v),
                    None => {
                        reaches[actor].copy_from_slice(&saved);
                        keys.reach_key[actor] = saved_rk;
                        keys.norm_key[actor] = saved_nk;
                        keys.depth[actor] = saved_depth;
                        return None;
                    }
                }
            }
            reaches[actor].copy_from_slice(&saved);
            keys.reach_key[actor] = saved_rk;
            keys.norm_key[actor] = saved_nk;
            keys.depth[actor] = saved_depth;
            Some(vals)
        }
    }

    /// Completed best-response gaps and average EVs, or None when canceled.
    /// A canceled recursion is latched even if the stop flag is later cleared.
    fn checkpoint_gaps_and_evs(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        if self.stop_requested() {
            return None;
        }
        if self.rnr_active().is_some() && self.pf_free.is_some() {
            return self.rnr_gaps_and_evs();
        }
        let pairs = (0..self.n)
            .into_par_iter()
            .map(|p| {
                let mut reaches = self.root_reaches();
                let values = self.traverse_checkpoint(
                    0,
                    p,
                    &mut reaches,
                    if self.constrained_br(p) { 3 } else { 2 },
                    CheckpointNeeds {
                        br: true,
                        avg: true,
                    },
                    0,
                )?;
                let br = values.br.expect("requested BR root");
                let avg = values.avg.expect("requested average root");
                let (mut gap, mut ev) = (0f64, 0f64);
                for h in 0..NUM_CLASSES {
                    let weight = class_prob(h) as f64;
                    // Preserve subtraction in f32 before promotion, as in the
                    // original CPU checkpoint; separate f64 dots are not equivalent.
                    gap += weight * (br[h] - avg[h]) as f64;
                    ev += weight * avg[h] as f64;
                }
                Some((gap, ev))
            })
            .collect::<Option<Vec<_>>>();
        #[cfg(test)]
        checkpoint_tests::observe_checkpoint_after_collect(self, pairs.is_none());
        let pairs = pairs?;
        if self.stop_requested() {
            return None;
        }
        Some(pairs.into_iter().unzip())
    }

    /// What each action at `path`'s decision is worth to every hand class of
    /// the seat to act, in bb won or lost over the whole hand: `na x 169`,
    /// action-major like `PreflopNodeView::strategy`. The other seats play
    /// their average strategies; after the action the seat itself plays its
    /// best reply to them, so a class the solve never takes an action with
    /// still gets a value for it (its own average play behind that action
    /// was never trained). `None` for a class no opponent hand can sit
    /// beside. The difference between two actions of a class is what the
    /// worse one gives up; behind an action the range hardly takes the other
    /// seats' replies are not solved either, so its value is rough.
    ///
    /// On closed 3..=8 player non-linear ICM/PKO all-in Fold/Call nodes (zero
    /// rake/splash), values are computed jointly on one 52-card deck via a
    /// 40,000-draw paired Monte Carlo ratio estimator plus conditional
    /// refinement for sign-uncertain boundary classes (`|diff| < 1.5 * ci95`:
    /// exact `S_4` sweep for 3-way, stepped geometric paired MC pooling disjoint
    /// batches with Bonferroni stopping up to `65.536M` draws on macOS Metal or
    /// `1.28M` draws on CPU fallback for 4..=8-way). Non-boundary classes and
    /// 4..=8 intervals still straddling zero at the cap retain MC sampling
    /// variance; use [`Self::joint_closing_call`] or
    /// [`Self::joint_closing_call_class`] for exact 3-way or custom-budget
    /// single-hand evaluation with explicit `diff_ci95`.
    pub fn action_values(&self, path: &[usize]) -> Result<Vec<Option<f32>>, String> {
        let (node, reaches) = self.walk(path)?;
        let nd = &self.nodes[node];
        if nd.kind != KIND_ACTION {
            return Err("no decision at the end of this line".into());
        }
        if let Some(joint) = joint_allin::action_values_for_closing_allin(self, node, &reaches)? {
            return Ok(joint);
        }
        let p = nd.actor as usize;
        // the reach mass of the other seats each class's value is scaled by
        // (see terminal_value): one number, or one per class with card removal
        let mut mass = [1f64; NUM_CLASSES];
        if self.cfg.card_removal {
            removal::reach_chances(p, &reaches, &mut mass);
        } else {
            let mut plain = 1f64;
            for q in (0..self.n).filter(|&q| q != p) {
                plain *= reaches[q].iter().sum::<f32>() as f64;
            }
            mass = [plain; NUM_CLASSES];
        }
        let br_mode = if self.constrained_br(p) { 3 } else { 2 };
        let mut path_fixed = true;
        let mut cur = 0usize;
        for &a in path {
            let cnd = &self.nodes[cur];
            let c_actor = cnd.actor as usize;
            if self.forced_sigma(cur).is_none() && !self.seat_frozen[c_actor] {
                path_fixed = false;
                break;
            }
            cur = self.child(cur, a);
        }
        if path_fixed && self.forced_sigma(node).is_none() && !self.seat_frozen[p] {
            path_fixed = false;
        }
        let na = nd.actions.len();
        let mut out = Vec::with_capacity(na * NUM_CLASSES);
        let base_keys = multiway::ReachKeys::new_pass(self.n);
        for a in 0..na {
            let mut r = reaches.clone();
            let mut keys = base_keys;
            let values = self
                .traverse_checkpoint_inner(
                    self.child(node, a),
                    p,
                    &mut r,
                    &mut keys,
                    br_mode,
                    CheckpointNeeds {
                        br: true,
                        avg: false,
                    },
                    0,
                    path_fixed,
                )
                .ok_or("stopped before the values were worked out")?
                .br
                .expect("requested best-reply values");
            for h in 0..NUM_CLASSES {
                out.push((mass[h] > 1e-12).then(|| (values[h] as f64 / mass[h]) as f32));
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod bb_ante_tests;
#[cfg(test)]
mod checkpoint_tests;
#[cfg(test)]
mod equity_invariant_tests;
#[cfg(test)]
mod rake_tests;
#[cfg(test)]
mod removal_tests;
#[cfg(test)]
mod splash_tests;
#[cfg(test)]
mod stacks_tests;

#[cfg(test)]
mod realization_fit_cache_tests {
    use super::*;

    fn sample_fit_json(c0: f64) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "version": 5,
            "spr_edges": [2.5, 5.0],
            "class_base": vec![0.5; NUM_CLASSES],
            "ctx": {
                "c0": c0,
                "pos": 0.1,
                "spr0": -0.1,
                "spr1": 0.0,
                "spr2": 0.1,
                "range_eq": 1.0,
                "initiative": 0.2
            },
            "mult_clip": [0.8, 1.25],
            "clip": [0.2, 2.5]
        }))
        .unwrap()
    }

    #[test]
    fn load_default_shared_falls_back_when_local_cache_is_corrupted() {
        const CHILD_ENV: &str = "GTOPEN_TEST_FIT_FALLBACK_CHILD";
        if std::env::var_os(CHILD_ENV).is_some() {
            let fit_a = RealizationFit::load_default_shared().unwrap();
            let fit_b = RealizationFit::load_default_shared().unwrap();
            assert!(Arc::ptr_eq(&fit_a, &fit_b));
            assert!((fit_a.c0 - 0.77).abs() < 1e-6);

            // When both local and fallback copies are corrupted, loading fails.
            std::fs::write("../../cache/realization_fit.json", b"{broken fallback").unwrap();
            assert!(RealizationFit::load_default_shared().is_err());
            return;
        }

        let root =
            std::env::temp_dir().join(format!("gtopen-fit-fallback-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let work = root.join("a").join("b");
        std::fs::create_dir_all(work.join("cache")).unwrap();
        std::fs::create_dir_all(root.join("cache")).unwrap();

        std::fs::write(work.join("cache/realization_fit.json"), b"{corrupt local").unwrap();
        std::fs::write(
            root.join("cache/realization_fit.json"),
            sample_fit_json(0.77),
        )
        .unwrap();

        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("preflop::realization_fit_cache_tests::load_default_shared_falls_back_when_local_cache_is_corrupted")
            .arg("--nocapture")
            .current_dir(&work)
            .env(CHILD_ENV, "1")
            .env_remove("REALIZATION_FIT")
            .output()
            .unwrap();
        let _ = std::fs::remove_dir_all(&root);
        assert!(
            status.status.success(),
            "child test failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        );
    }
}

#[cfg(test)]
mod sequential_norm_key_tests {
    use super::*;

    fn f32_bits(slice: &[f32]) -> Vec<u32> {
        slice.iter().map(|x| x.to_bits()).collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn sequential_traversals_isolate_sibling_norm_keys_for_uniform_action() {
        let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
            "positions": ["BTN", "SB", "BB"],
            "posts": [0.0, 0.5, 1.0],
            "stack": 6.0,
            "limp": true,
            "open_raises": [2.0],
            "raise_mults": [],
            "max_raises": 1,
            "add_allin": true,
            "allin_threshold": 0.85,
            "rake_pct": 5.0,
            "rake_cap": 1.0,
            "card_removal": true,
            "realization": "raw"
        }))
        .unwrap();
        let mut s = PreflopSolver::new(cfg, Arc::new(EquityTable::build(256))).unwrap();

        // BTN limps (1), SB limps (1) -> BB faces 3 actions: Check, Raise 2, All-in 6.
        let (node, _) = s.walk(&[1, 1]).unwrap();
        let (actor, na, child_start) = {
            let nd = &s.nodes[node];
            (nd.actor as usize, nd.actions.len(), nd.child_start as usize)
        };
        assert_eq!(actor, 2);
        assert_eq!(na, 3);
        let c_check = s.children[child_start];
        let c_raise = s.children[child_start + 1];
        let c_jam = s.children[child_start + 2];
        assert_eq!(s.nodes[c_check as usize].kind, KIND_POT_SHARE);
        assert_eq!(s.nodes[c_check as usize].live.count_ones(), 3);

        // Evaluate from BTN's perspective so BB's reach distribution drives showdown equity
        // and card removal at every 3-way terminal.
        let p = 0usize;
        let mut base_reaches = s.root_reaches();
        for (h, weight) in base_reaches[actor].iter_mut().enumerate() {
            *weight *= 0.5 + 0.125 * (h % 5) as f32;
        }
        let parent_sum: f32 = base_reaches[actor].iter().sum();
        let expected_parent_norm: [f32; NUM_CLASSES] =
            std::array::from_fn(|h| base_reaches[actor][h] / parent_sum);

        // One action has constant frequency 0.5 across all classes; the other two split
        // the remaining 0.5 differently by hand class.
        let sig_uniform = [0.5f32; NUM_CLASSES];
        let mut sig_non_unif_a = [0.0f32; NUM_CLASSES];
        let mut sig_non_unif_b = [0.0f32; NUM_CLASSES];
        for h in 0..NUM_CLASSES {
            if h < 84 {
                sig_non_unif_a[h] = 0.4375;
                sig_non_unif_b[h] = 0.0625;
            } else {
                sig_non_unif_a[h] = 0.0625;
                sig_non_unif_b[h] = 0.4375;
            }
            assert_eq!(sig_uniform[h] + sig_non_unif_a[h] + sig_non_unif_b[h], 1.0);
        }
        assert!(is_uniform_pow2_positive(&sig_uniform));
        assert!(!is_uniform_pow2_positive(&sig_non_unif_a));
        assert!(!is_uniform_pow2_positive(&sig_non_unif_b));

        let build_sigma = |sigs: &[&[f32; NUM_CLASSES]; 3]| -> Vec<f32> {
            let mut out = Vec::with_capacity(3 * NUM_CLASSES);
            for sig in sigs {
                out.extend_from_slice(*sig);
            }
            out
        };

        // Uncached reference for the uniform action and for the full 3-action node.
        let mut ref_uniform = vec![0.0f32; NUM_CLASSES];
        {
            let mut r = base_reaches.clone();
            for weight in &mut r[actor] {
                *weight *= 0.5;
            }
            s.terminal_value(c_check as usize, p, &r, &mut ref_uniform);
        }
        s.children[child_start..child_start + 3].copy_from_slice(&[c_check, c_raise, c_jam]);
        s.point_locks.insert(
            node as u32,
            build_sigma(&[&sig_uniform, &sig_non_unif_a, &sig_non_unif_b]),
        );
        let ref_node = {
            let mut r = base_reaches.clone();
            s.traverse_uncached_ref(node, p, &mut r)
        };

        struct SiblingOrder<'a> {
            label: &'static str,
            children: [u32; 3],
            sigs: [&'a [f32; NUM_CLASSES]; 3],
            uniform_idx: usize,
        }

        // Sibling orders: uniform first, uniform after one non-uniform sibling,
        // and uniform last after both non-uniform siblings.
        let orders = [
            SiblingOrder {
                label: "uniform_first",
                children: [c_check, c_raise, c_jam],
                sigs: [&sig_uniform, &sig_non_unif_a, &sig_non_unif_b],
                uniform_idx: 0,
            },
            SiblingOrder {
                label: "non_uniform_before_uniform_middle",
                children: [c_raise, c_check, c_jam],
                sigs: [&sig_non_unif_a, &sig_uniform, &sig_non_unif_b],
                uniform_idx: 1,
            },
            SiblingOrder {
                label: "non_uniform_before_uniform_last",
                children: [c_raise, c_jam, c_check],
                sigs: [&sig_non_unif_a, &sig_non_unif_b, &sig_uniform],
                uniform_idx: 2,
            },
        ];

        let skipped = [false; 3];
        let child_needs = [CheckpointNeeds {
            br: true,
            avg: true,
        }; 3];

        // Parallel baseline (depth = 0 < PAR_DEPTH) on non-uniform-first order.
        s.children[child_start..child_start + 3].copy_from_slice(&orders[2].children);
        let sigma_last = build_sigma(&orders[2].sigs);
        s.point_locks.insert(node as u32, sigma_last.clone());

        let par_seq_uniform = {
            let mut r = base_reaches.clone();
            let mut keys = multiway::ReachKeys::new_pass(s.n);
            keys.depth[actor] = 2;
            let vals = s
                .traverse_children(
                    child_start,
                    na,
                    actor,
                    p,
                    &mut r,
                    &mut keys,
                    &sigma_last,
                    &skipped,
                    1,
                    0,
                    false,
                    false,
                )
                .unwrap();
            vals[2].clone()
        };
        let par_ckpt_uniform = {
            let mut r = base_reaches.clone();
            let mut keys = multiway::ReachKeys::new_pass(s.n);
            keys.depth[actor] = 2;
            let vals = s
                .traverse_checkpoint_children(
                    child_start,
                    na,
                    actor,
                    p,
                    &mut r,
                    &mut keys,
                    &sigma_last,
                    &child_needs,
                    2,
                    0,
                    false,
                )
                .unwrap();
            (vals[2].br.clone().unwrap(), vals[2].avg.clone().unwrap())
        };

        let mut baseline_seq_uniform: Option<Vec<f32>> = None;
        let mut baseline_ckpt_uniform: Option<(Vec<f32>, Vec<f32>)> = None;

        for order in orders {
            let SiblingOrder {
                label,
                children: children_order,
                sigs: sig_order,
                uniform_idx,
            } = order;
            s.children[child_start..child_start + 3].copy_from_slice(&children_order);
            let sigma = build_sigma(&sig_order);
            s.point_locks.insert(node as u32, sigma.clone());

            // 1) Sequential traversal (depth = PAR_DEPTH)
            let mut r = base_reaches.clone();
            let mut keys = multiway::ReachKeys::new_pass(s.n);
            keys.depth[actor] = 2;
            let parent_rk = keys.reach_key[actor];
            let parent_nk = keys.norm_key[actor];
            let parent_depth = keys.depth[actor];

            let seq_vals = s
                .traverse_children(
                    child_start,
                    na,
                    actor,
                    p,
                    &mut r,
                    &mut keys,
                    &sigma,
                    &skipped,
                    1,
                    PAR_DEPTH,
                    false,
                    false,
                )
                .unwrap();
            assert_eq!(keys.reach_key[actor], parent_rk);
            assert_eq!(keys.norm_key[actor], parent_nk);
            assert_eq!(keys.depth[actor], parent_depth);
            if uniform_idx == 2 {
                let cached_norm = multiway::with_traverse_scratch(|sc| *sc.norm_dist(actor));
                assert_eq!(
                    f32_bits(&cached_norm),
                    f32_bits(&expected_parent_norm),
                    "sequential traverse_children ({label}) must cache parent norm for uniform action"
                );
            }
            let seq_u = &seq_vals[uniform_idx];
            assert_eq!(
                f32_bits(seq_u),
                f32_bits(&par_seq_uniform),
                "sequential traverse_children ({label}) must match parallel branch"
            );
            if let Some(base) = &baseline_seq_uniform {
                assert_eq!(
                    f32_bits(seq_u),
                    f32_bits(base),
                    "sequential traverse_children ({label}) must be sibling-order independent"
                );
            } else {
                baseline_seq_uniform = Some(seq_u.clone());
            }
            let diff_seq_u = max_abs_diff(seq_u, &ref_uniform);
            assert!(
                diff_seq_u <= 1e-4,
                "sequential traverse_children ({label}) uniform action diff {diff_seq_u:.3e} vs uncached ref"
            );

            let seq_node = {
                let mut r_node = base_reaches.clone();
                let mut k_node = multiway::ReachKeys::new_pass(s.n);
                k_node.depth[actor] = 2;
                s.traverse_inner(
                    node,
                    p,
                    &mut r_node,
                    &mut k_node,
                    1,
                    PAR_DEPTH,
                    false,
                    false,
                )
                .unwrap()
            };
            let diff_seq_node = max_abs_diff(&seq_node, &ref_node);
            assert!(
                diff_seq_node <= 1e-4,
                "sequential traverse_inner ({label}) node diff {diff_seq_node:.3e} vs uncached ref"
            );

            // 2) Sequential checkpoint traversal (depth = PAR_DEPTH)
            let mut r_ck = base_reaches.clone();
            let mut k_ck = multiway::ReachKeys::new_pass(s.n);
            k_ck.depth[actor] = 2;
            let parent_rk_ck = k_ck.reach_key[actor];
            let parent_nk_ck = k_ck.norm_key[actor];
            let parent_depth_ck = k_ck.depth[actor];

            let ckpt_vals = s
                .traverse_checkpoint_children(
                    child_start,
                    na,
                    actor,
                    p,
                    &mut r_ck,
                    &mut k_ck,
                    &sigma,
                    &child_needs,
                    2,
                    PAR_DEPTH,
                    false,
                )
                .unwrap();
            assert_eq!(k_ck.reach_key[actor], parent_rk_ck);
            assert_eq!(k_ck.norm_key[actor], parent_nk_ck);
            assert_eq!(k_ck.depth[actor], parent_depth_ck);
            if uniform_idx == 2 {
                let cached_norm = multiway::with_traverse_scratch(|sc| *sc.norm_dist(actor));
                assert_eq!(
                    f32_bits(&cached_norm),
                    f32_bits(&expected_parent_norm),
                    "sequential traverse_checkpoint_children ({label}) must cache parent norm for uniform action"
                );
            }
            let ckpt_u_br = ckpt_vals[uniform_idx].br.as_ref().unwrap();
            let ckpt_u_avg = ckpt_vals[uniform_idx].avg.as_ref().unwrap();
            assert_eq!(
                f32_bits(ckpt_u_br),
                f32_bits(&par_ckpt_uniform.0),
                "sequential checkpoint BR ({label}) must match parallel branch"
            );
            assert_eq!(
                f32_bits(ckpt_u_avg),
                f32_bits(&par_ckpt_uniform.1),
                "sequential checkpoint AVG ({label}) must match parallel branch"
            );
            if let Some((base_br, base_avg)) = &baseline_ckpt_uniform {
                assert_eq!(
                    f32_bits(ckpt_u_br),
                    f32_bits(base_br),
                    "sequential checkpoint BR ({label}) must be sibling-order independent"
                );
                assert_eq!(
                    f32_bits(ckpt_u_avg),
                    f32_bits(base_avg),
                    "sequential checkpoint AVG ({label}) must be sibling-order independent"
                );
            } else {
                baseline_ckpt_uniform = Some((ckpt_u_br.clone(), ckpt_u_avg.clone()));
            }
            let diff_ckpt_br = max_abs_diff(ckpt_u_br, &ref_uniform);
            let diff_ckpt_avg = max_abs_diff(ckpt_u_avg, &ref_uniform);
            assert!(
                diff_ckpt_br <= 1e-4 && diff_ckpt_avg <= 1e-4,
                "sequential checkpoint ({label}) uniform action diff br={diff_ckpt_br:.3e} avg={diff_ckpt_avg:.3e} vs uncached ref"
            );

            let ckpt_node = {
                let mut r_node = base_reaches.clone();
                let mut k_node = multiway::ReachKeys::new_pass(s.n);
                k_node.depth[actor] = 2;
                s.traverse_checkpoint_inner(
                    node,
                    p,
                    &mut r_node,
                    &mut k_node,
                    2,
                    CheckpointNeeds {
                        br: true,
                        avg: true,
                    },
                    PAR_DEPTH,
                    false,
                )
                .unwrap()
            };
            let diff_ckpt_node = max_abs_diff(ckpt_node.avg.as_ref().unwrap(), &ref_node);
            assert!(
                diff_ckpt_node <= 1e-4,
                "sequential traverse_checkpoint_inner ({label}) node AVG diff {diff_ckpt_node:.3e} vs uncached ref"
            );
        }
    }

    #[test]
    fn cpu_sample_rotation_api_validation_determinism_and_full_eval() {
        let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
            "positions": ["CO", "BTN", "SB", "BB"],
            "stack": 12.0,
            "posts": [0.0, 0.0, 0.5, 1.0],
            "ante": 0.0,
            "limp": true,
            "open_raises": [2.0],
            "raise_mults": [],
            "max_raises": 1,
            "add_allin": true,
            "allin_threshold": 0.85,
            "rake_pct": 0.0,
            "rake_cap": 0.0,
            "card_removal": true,
            "realization": "raw"
        }))
        .unwrap();
        let eq = Arc::new(EquityTable::build(256));
        let mut s1 = PreflopSolver::new(cfg.clone(), Arc::clone(&eq)).unwrap();
        let mut s2 = PreflopSolver::new(cfg, eq).unwrap();

        assert_eq!(s1.learning_samples(), multiway::SAMPLES as u32);
        for bad in [0u32, 16, 33, 99, multiway::SAMPLES as u32] {
            assert!(
                s1.learn_on_samples(bad, 90211).is_err(),
                "expected invalid sample count {bad} to be rejected"
            );
        }
        assert_eq!(s1.learning_samples(), multiway::SAMPLES as u32);

        s1.learn_on_samples(64, 90211).unwrap();
        s2.learn_on_samples(64, 90211).unwrap();
        assert_eq!(s1.learning_samples(), 64);

        for _ in 0..4 {
            s1.iterate();
            s2.iterate();
        }
        assert_eq!(
            s1.arena_snapshot(),
            s2.arena_snapshot(),
            "CPU sample rotation must be bit-deterministic for the same (samples, seed)"
        );

        // Evaluation APIs (`evs`, `gaps_and_evs`, `action_values`) must always
        // read all 1,024 deals regardless of whether rotation is active.
        let evs_on = s1.evs();
        let av_on = s1.action_values(&[]).unwrap();
        s1.set_rotating(false);
        assert_eq!(s1.learning_samples(), multiway::SAMPLES as u32);
        let evs_off = s1.evs();
        let av_off = s1.action_values(&[]).unwrap();
        assert_eq!(evs_on, evs_off);
        assert_eq!(av_on, av_off);
    }
}
