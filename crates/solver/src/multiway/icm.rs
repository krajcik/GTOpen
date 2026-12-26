//! Tournament (ICM) payoffs for three-player postflop spots.
//!
//! Every terminal pays each player the change in its Malmuth–Harville prize
//! equity, in big-blind equivalents, measured from the root with the pot
//! split evenly (see `icm::postflop`). The terminal evaluator works with
//! payoff tables indexed by how each opponent's hand compares with the
//! traverser's (`payoff_table`), which fixes every player's chips. Under ICM
//! a player's prize also depends on the other players' stacks, so two cases
//! also need the order of the opponents' hands: both opponents beat the
//! traverser (or both lose to it, which matters when they contest a side
//! pot it is not in), and the traverser has folded while the other two show
//! down. For those the table holds the value when the second opponent wins,
//! and `order` the corrections when the first wins or they tie, which the
//! evaluator weights with exact ordered pair masses (`eval::order_masses`).
//!
//! Bounties fit the same tables: who takes one depends on the order of the
//! hands and nothing else.

use std::collections::HashMap;

use super::tree::{
    canonical_f64_bits, others, MwNode, MwTree, KIND_TERM_FOLD, KIND_TERM_SHOWDOWN, NP,
};
use crate::icm::postflop::{IcmPricer, PostflopIcm};

/// Net chips (won minus put) for every player at a terminal, given each
/// player's hand strength (higher wins), and for each live player who won the
/// last pot they were in, as a mask of bits. Pots are settled layer by
/// layer; folded players contribute but cannot win. No rake.
fn settle(live: u8, put: [f64; NP], strength: [i32; NP]) -> ([f64; NP], [u32; NP]) {
    let eps = 1e-12 * put.iter().copied().fold(1.0f64, f64::max);
    let mut levels: Vec<f64> = put.to_vec();
    levels.sort_by(f64::total_cmp);
    levels.dedup_by(|a, b| (*a - *b).abs() <= eps);
    let mut won = [0f64; NP];
    let mut last = [0u32; NP];
    let mut prev = 0.0;
    for &lv in &levels {
        let payers: Vec<usize> = (0..NP).filter(|&i| put[i] >= lv - eps).collect();
        let amount = (lv - prev) * payers.len() as f64;
        prev = lv;
        if amount <= 0.0 {
            continue;
        }
        let contenders: Vec<usize> = payers
            .iter()
            .copied()
            .filter(|&i| live & (1 << i) != 0)
            .collect();
        if contenders.is_empty() {
            // Only folded players paid this layer: give it back.
            for &i in &payers {
                won[i] += amount / payers.len() as f64;
            }
            continue;
        }
        let best = contenders.iter().map(|&i| strength[i]).max().unwrap();
        let winners: Vec<usize> = contenders
            .iter()
            .copied()
            .filter(|&i| strength[i] == best)
            .collect();
        for &i in &winners {
            won[i] += amount / winners.len() as f64;
        }
        for i in contenders {
            last[i] = winners.iter().fold(0, |m, w| m | 1 << w);
        }
    }
    (std::array::from_fn(|i| won[i] - put[i]), last)
}

/// Fallback lookup used only for terminal nodes without a valid compact
/// terminal state id (`actions_start == 0`, out-of-range id, or an in-memory
/// legacy `MwTree` whose exact contributions live only in `MwTree::exact_puts`).
///
/// Fallback terminals are still deduplicated by `(live, canonical_f64_bits(put))`
/// into `MwIcm::tables` / `MwIcm::exact_puts`, so legacy trees with colliding
/// `f32` `put` bits above 2^24 never overwrite or skip each other.
struct FallbackLookup {
    /// Read-only base address and length of `tree.nodes` at `MwIcm::build` time
    /// (never dereferenced) to identify `&tree.nodes[ni]` unambiguously when
    /// `actions_start == 0`.
    nodes_base: usize,
    nodes_len: usize,
    /// Number of fast-path `terminal_puts` slots built before fallback slots.
    fast_states: usize,
    /// `node_idx -> (live, f32_put_bits, slot)` for legacy terminals in `tree.nodes`.
    by_node_idx: HashMap<u32, (u8, [u32; NP], usize)>,
    /// `(live, f32_put_bits) -> Some(slot)` when unambiguous, or `None` when
    /// distinct exact states collided on the same rounded `f32` bits.
    by_f32_unique: HashMap<(u8, [u32; NP]), Option<usize>>,
}

impl FallbackLookup {
    fn new(tree: &MwTree) -> Self {
        Self {
            nodes_base: tree.nodes.as_ptr() as usize,
            nodes_len: tree.nodes.len(),
            fast_states: tree.terminal_puts.len(),
            by_node_idx: HashMap::new(),
            by_f32_unique: HashMap::new(),
        }
    }

    #[inline]
    fn slot_for_in_tree_node(&self, node: &MwNode) -> Option<usize> {
        let addr = std::ptr::from_ref(node) as usize;
        let stride = std::mem::size_of::<MwNode>();
        let offset = addr.checked_sub(self.nodes_base)?;
        if !offset.is_multiple_of(stride) {
            return None;
        }
        let idx = offset / stride;
        if idx >= self.nodes_len {
            return None;
        }
        let &(live, f32_bits, slot) = self.by_node_idx.get(&(idx as u32))?;
        (node.live == live && node.put.map(f32::to_bits) == f32_bits).then_some(slot)
    }

    #[inline]
    fn slot_for_unique_f32(&self, node: &MwNode) -> Option<usize> {
        let key = (node.live, node.put.map(f32::to_bits));
        self.by_f32_unique.get(&key).copied().flatten()
    }
}

/// Per-terminal ICM payoff tables for a three-player tree.
pub struct MwIcm {
    pricer: IcmPricer,
    reference: [f64; NP],
    /// Exact `f64` terminal contributions from `MwTree` indexed by each
    /// terminal's compact state id (`MwNode::terminal_state_id`), so `values()`
    /// avoids `f32` truncation noise and cache collisions above 2^24 chips.
    exact_puts: Vec<[f64; NP]>,
    /// Compact terminal state id -> per-player 3x3 table (as `payoff_table`)
    /// and order corrections (see `MwIcm::order`).
    tables: Vec<IcmTable>,
    /// Empty for every tree built by `MwTreeBuilder` and every deserialized
    /// legacy `MwTree` (whose `Deserialize` migrates `exact_puts` into
    /// `terminal_puts`).
    fallback: Option<Box<FallbackLookup>>,
}

/// One terminal's ICM prices per player: the 3x3 payoff table and the four
/// order corrections.
type IcmTable = [([[f64; 3]; 3], [f64; 4]); NP];

const EMPTY_TABLE: IcmTable = [([[0.0; 3]; 3], [0.0; 4]); NP];

/// Prices already worked out, by final stacks and who took each bounty.
pub type Priced = HashMap<([u64; NP], [u32; NP]), [f64; NP]>;

impl MwIcm {
    pub fn build(tree: &MwTree, icm: &PostflopIcm) -> Self {
        let cfg = &tree.config;
        let share = cfg.starting_pot / NP as f64;
        let reference: [f64; NP] = std::array::from_fn(|i| cfg.stacks[i] + share);
        let pricer = IcmPricer::new(icm, reference.to_vec());
        let n_states = tree.terminal_puts.len();
        let mut me = MwIcm {
            pricer,
            reference,
            exact_puts: vec![[0.0; NP]; n_states],
            tables: vec![EMPTY_TABLE; n_states],
            fallback: None,
        };
        let mut built = vec![false; n_states];
        let mut fallback_exact_slots: HashMap<(u8, [u64; NP]), usize> = HashMap::new();
        let mut cache = Priced::new();
        for (ni, node) in tree.nodes.iter().enumerate() {
            if node.kind != KIND_TERM_FOLD && node.kind != KIND_TERM_SHOWDOWN {
                continue;
            }
            let ni_u32 = ni as u32;
            let fast_sid = node
                .terminal_state_id()
                .filter(|&sid| (sid as usize) < n_states && !tree.exact_puts.contains_key(&ni_u32));
            if let Some(sid) = fast_sid {
                let idx = sid as usize;
                if built[idx] {
                    continue;
                }
                me.exact_puts[idx] = tree.exact_put(ni_u32);
                let t: IcmTable = std::array::from_fn(|p| me.table_for(node, p, &mut cache));
                me.tables[idx] = t;
                built[idx] = true;
                continue;
            }
            let ep = tree.exact_put(ni_u32);
            let exact_key = (node.live, ep.map(canonical_f64_bits));
            let f32_bits = node.put.map(f32::to_bits);
            let f32_key = (node.live, f32_bits);
            let (slot, needs_build) = match fallback_exact_slots.get(&exact_key) {
                Some(&slot) => (slot, false),
                None => {
                    let slot = me.tables.len();
                    me.exact_puts.push(ep);
                    me.tables.push(EMPTY_TABLE);
                    fallback_exact_slots.insert(exact_key, slot);
                    (slot, true)
                }
            };
            {
                let fb = me
                    .fallback
                    .get_or_insert_with(|| Box::new(FallbackLookup::new(tree)));
                fb.by_node_idx.insert(ni_u32, (node.live, f32_bits, slot));
                fb.by_f32_unique
                    .entry(f32_key)
                    .and_modify(|existing| {
                        if *existing != Some(slot) {
                            *existing = None;
                        }
                    })
                    .or_insert(Some(slot));
            }
            if needs_build {
                let t: IcmTable = std::array::from_fn(|p| me.table_for(node, p, &mut cache));
                me.tables[slot] = t;
            }
        }
        me
    }

    /// Big blinds per unit of prize.
    pub fn scale(&self) -> f64 {
        self.pricer.scale
    }

    pub fn start_equity(&self) -> &[f64] {
        self.pricer.start_equity()
    }

    #[inline]
    fn resolve_slot(&self, node: &MwNode) -> Option<usize> {
        if let Some(fb) = &self.fallback {
            if let Some(slot) = fb.slot_for_in_tree_node(node) {
                return Some(slot);
            }
            if let Some(sid) = node.terminal_state_id() {
                let idx = sid as usize;
                if idx < fb.fast_states {
                    return Some(idx);
                }
            }
            return fb.slot_for_unique_f32(node);
        }
        let sid = node.terminal_state_id()? as usize;
        (sid < self.tables.len()).then_some(sid)
    }

    #[inline]
    pub(crate) fn exact_put_for(&self, node: &MwNode) -> [f64; NP] {
        if let Some(slot) = self.resolve_slot(node) {
            return self.exact_puts[slot];
        }
        node.put.map(|x| x as f64)
    }

    #[inline]
    fn entry_for(&self, node: &MwNode) -> &IcmTable {
        let slot = self
            .resolve_slot(node)
            .expect("missing or ambiguous legacy terminal ICM table");
        &self.tables[slot]
    }

    /// Every player's ICM value for given hand strengths (higher wins).
    pub fn values(&self, node: &MwNode, strength: [i32; NP], cache: &mut Priced) -> [f64; NP] {
        let put = self.exact_put_for(node);
        let (net, last) = settle(node.live, put, strength);
        let after: [f64; NP] = std::array::from_fn(|i| self.reference[i] + net[i]);
        let out = self.pricer.knocked_out(&after);
        let takers: [u32; NP] = std::array::from_fn(|q| last[q] * (out >> q & 1));
        *cache
            .entry((after.map(f64::to_bits), takers))
            .or_insert_with(|| {
                let v = self.pricer.value(&after, |q| takers[q]);
                [v[0], v[1], v[2]]
            })
    }

    fn table_for(&self, node: &MwNode, p: usize, cache: &mut Priced) -> ([[f64; 3]; 3], [f64; 4]) {
        let (q, r) = others(p);
        let live = |i: usize| node.live & (1 << i) != 0;
        let both = live(q) && live(r);
        let mut value = |sq: i32, sr: i32| {
            let mut s = [0i32; NP];
            s[p] = 10;
            s[q] = sq;
            s[r] = sr;
            self.values(node, s, cache)[p]
        };
        let mut pay = [[0f64; 3]; 3];
        let mut order = [0f64; 4];
        if both && !live(p) {
            // Folded: only q against r matters. Table: r wins.
            let base = value(1, 2);
            pay = [[base; 3]; 3];
            order[0] = value(2, 1) - base;
            order[1] = value(1, 1) - base;
            return (pay, order);
        }
        // An opponent weaker than p sits at 5, tied at 10, stronger at 15.
        let at = |c: usize| 5 * (c as i32 + 1);
        for (cq, prow) in pay.iter_mut().enumerate() {
            for (cr, entry) in prow.iter_mut().enumerate() {
                let (x, y) = (at(cq), at(cr));
                if both && cq == cr && cq != 1 {
                    // Both above or both below p: r wins in the table.
                    let base = value(x, x + 1);
                    *entry = base;
                    let slot = if cq == 2 { 0 } else { 2 };
                    order[slot] = value(x + 1, x) - base;
                    order[slot + 1] = value(x, x) - base;
                } else {
                    *entry = value(x, y);
                }
            }
        }
        (pay, order)
    }

    /// Player p's payoff table at a terminal of the tree this was built for.
    pub fn table(&self, node: &MwNode, p: usize) -> [[f64; 3]; 3] {
        self.entry_for(node)[p].0
    }

    /// Player p's corrections for the opponents' order, added to the table
    /// value where it holds the second opponent (r) winning: [q beats r, q
    /// ties r] when both beat p, then the same when both lose to p. With p
    /// folded only the first pair is used, over all hands.
    pub fn order(&self, node: &MwNode, p: usize) -> [f64; 4] {
        self.entry_for(node)[p].1
    }

    #[cfg(test)]
    pub(crate) fn table_count(&self) -> usize {
        self.tables.len()
    }

    #[cfg(test)]
    pub(crate) fn has_fallback(&self) -> bool {
        self.fallback.is_some()
    }

    #[cfg(test)]
    pub(crate) fn cache_heap_bytes(&self) -> usize {
        fn hashmap_bytes<K, V>(cap: usize) -> usize {
            if cap == 0 {
                return 0;
            }
            let buckets = if cap < 4 {
                4
            } else if cap < 8 {
                8
            } else {
                (cap * 8 / 7).next_power_of_two()
            };
            buckets * (std::mem::size_of::<(K, V)>() + 1) + 16
        }
        let vec_bytes = self.exact_puts.capacity() * std::mem::size_of::<[f64; NP]>()
            + self.tables.capacity() * std::mem::size_of::<IcmTable>();
        let fb_bytes = self.fallback.as_ref().map_or(0, |fb| {
            std::mem::size_of::<FallbackLookup>()
                + hashmap_bytes::<u32, (u8, [u32; NP], usize)>(fb.by_node_idx.capacity())
                + hashmap_bytes::<(u8, [u32; NP]), Option<usize>>(fb.by_f32_unique.capacity())
        });
        vec_bytes + fb_bytes
    }

    #[cfg(test)]
    pub(crate) fn icm_table_size_bytes() -> usize {
        std::mem::size_of::<IcmTable>()
    }
}
