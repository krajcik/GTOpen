//! A `Spot` bundles everything needed to solve one postflop scenario:
//! the built tree, both players' hand lists, and precomputed river strengths.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    cards::*,
    evaluator::evaluate7,
    range::Range,
    store::Storage,
    tree::{Strictness, Tree, TreeBuilder, TreeConfig, SENTINEL},
};

#[derive(Debug, Clone)]
pub struct HandInfo {
    pub c1: Card,
    pub c2: Card,
    pub weight: f32,
    pub mask: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpotConfig {
    pub board: String,
    pub range_oop: String,
    pub range_ip: String,
    pub tree: TreeConfig,
}

/// Compact river hand entry (4 bytes) for L1-friendly showdown sweeps.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct CompactHand {
    pub idx: u16,
    pub c1: u8,
    pub c2: u8,
}

/// Precomputed merged strength-group step for a river board and hero player.
/// Eliminates all runtime strength comparisons during showdown sweeps.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct ShowdownStep {
    /// End index in opponent's `compact` of hands strictly weaker than this group.
    pub opp_lt_end: u16,
    /// End index in opponent's `compact` of hands tied with this group.
    pub opp_eq_end: u16,
    /// End index in hero's `compact` of hands in this strength group.
    pub mine_end: u16,
}

/// Compact per-hand card + branchless same-combo lookup (8 bytes) for fast fold terminals.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct FoldHand {
    pub c1: u8,
    pub c2: u8,
    /// Index in opponent's hand list, or 0 when absent (masked by `same_mask`).
    pub same: u16,
    /// `1.0` when the identical combo exists in opponent's range, `0.0` otherwise.
    pub same_mask: f32,
}

/// Per-river-board sorted hand strengths for both players.
/// Hands conflicting with the full 5-card board are excluded.
pub struct RiverBoardEval {
    /// (strength, index into Spot::hands[p]) sorted ascending by strength.
    pub sorted: [Vec<(u32, u16)>; 2],
    /// Same order as `sorted`, packed as 4-byte `(idx, c1, c2)` entries.
    pub(crate) compact: [Vec<CompactHand>; 2],
    /// Precomputed merged strength-group steps for each hero player `me`.
    pub(crate) steps: [Vec<ShowdownStep>; 2],
}

pub struct RiverTable {
    pub(crate) root_street: u8,
    /// root_street 0: indexed lo*52+hi (lo < hi); 1: indexed by river card; 2: index 0.
    pub(crate) entries: Vec<Option<Box<RiverBoardEval>>>,
}

impl RiverTable {
    /// Linear key for a set of dealt cards (see `entries` indexing).
    pub(crate) fn key(&self, dealt: &Dealt) -> usize {
        match self.root_street {
            2 => 0,
            1 => {
                debug_assert_eq!(dealt.len, 1);
                dealt.cards[0] as usize
            }
            _ => {
                debug_assert_eq!(dealt.len, 2);
                let (a, b) = (
                    dealt.cards[0].min(dealt.cards[1]),
                    dealt.cards[0].max(dealt.cards[1]),
                );
                a as usize * 52 + b as usize
            }
        }
    }

    pub fn get(&self, dealt: &Dealt) -> &RiverBoardEval {
        self.entries[self.key(dealt)]
            .as_deref()
            .expect("river eval missing")
    }
}

/// Board cards dealt during traversal (beyond the initial board).
#[derive(Debug, Copy, Clone, Default)]
pub struct Dealt {
    pub cards: [Card; 2],
    pub len: u8,
}

impl Dealt {
    pub fn push(mut self, c: Card) -> Self {
        self.cards[self.len as usize] = c;
        self.len += 1;
        self
    }
    pub fn contains(&self, c: Card) -> bool {
        (0..self.len as usize).any(|i| self.cards[i] == c)
    }
}

pub struct Spot {
    pub config: SpotConfig,
    pub board: Vec<Card>,
    pub board_mask: u64,
    pub tree: Tree,
    pub hands: [Vec<HandInfo>; 2],
    /// Initial range weights per hand (reach vector at the root).
    pub weights: [Vec<f32>; 2],
    /// For each hand of player p, index in the opponent's list holding the
    /// identical combo (SENTINEL if the opponent range lacks it).
    pub same_combo: [Vec<u32>; 2],
    pub river: RiverTable,
    /// Suit permutations under which the board (pointwise) and both ranges
    /// are invariant. Entry 0 is always the identity.
    pub suit_perms: Vec<[u8; 4]>,
    /// hand_perm[p][k][i] = index in hands[p] of suit_perms[k] applied to
    /// hands[p][i] (the permuted combo is guaranteed to exist in range).
    pub hand_perm: [Vec<Vec<u16>>; 2],
    /// Per-player terminal payoffs when the spot pays tournament prizes.
    pub icm: Option<std::sync::Arc<crate::icm::postflop::HuIcmPayoffs>>,
    /// Compact `(c1, c2)` per hand (2 bytes/hand) for fast card-indexed loops.
    pub(crate) hand_cards: [Vec<(u8, u8)>; 2],
    /// Compact `(c1, c2, same_u16)` per hand (4 bytes/hand) for fast fold CFV.
    pub(crate) fold_hands: [Vec<FoldHand>; 2],
    /// For each player and card `c`, hand indices in `hands[p]` containing `c`.
    pub(crate) card_hands: [[Vec<u16>; 52]; 2],
    /// Bitmask of players (`1 << p`) that have at least one action node in the
    /// subtree rooted at `node_idx`.
    pub(crate) subtree_actors: Vec<u8>,
    /// Total node count of the subtree rooted at `node_idx` (for Rayon thresholds).
    pub(crate) subtree_nodes: Vec<u32>,
}

impl Spot {
    pub fn new(config: SpotConfig) -> Result<Spot, String> {
        Spot::new_with_limit(config, None)
    }

    /// [`Spot::new`] with a tree node budget: construction aborts with an
    /// error once the tree grows past `max_nodes` nodes (None = no cap), so
    /// an oversized config errors out early instead of OOMing before the
    /// caller can size-check the finished spot.
    pub fn new_with_limit(config: SpotConfig, max_nodes: Option<usize>) -> Result<Spot, String> {
        Spot::new_impl(config, max_nodes, Strictness::Strict)
    }

    /// [`Spot::new`] in [`Strictness::LenientLoad`] mode, for rebuilding a
    /// spot from a SAVED config only (never for new builds): sizing quirks
    /// the pre-validation tree builder silently dropped (a raise-only "2.5x"
    /// in a bet/donk list) are dropped again instead of rejected, so the
    /// rebuilt tree layout is byte-identical to the one the save's arenas
    /// were written against and old .gto files keep loading.
    pub fn new_lenient(config: SpotConfig) -> Result<Spot, String> {
        Spot::new_impl(config, None, Strictness::LenientLoad)
    }

    /// [`Spot::new_lenient`] with a tree node budget (see
    /// [`Spot::new_with_limit`]); for save-vetting paths that rebuild the
    /// tree under a memory cap.
    pub fn new_lenient_with_limit(
        config: SpotConfig,
        max_nodes: Option<usize>,
    ) -> Result<Spot, String> {
        Spot::new_impl(config, max_nodes, Strictness::LenientLoad)
    }

    fn new_impl(
        mut config: SpotConfig,
        max_nodes: Option<usize>,
        strictness: Strictness,
    ) -> Result<Spot, String> {
        // Record the tree shape explicitly: every new build (and therefore
        // every new save header) says Some(false); only the save loaders
        // turn an ABSENT value into Some(true) for pre-fix files.
        config
            .tree
            .carry_aggressor_through_checks
            .get_or_insert(false);
        // fraction-vs-percent confusion charges the full cap on every pot
        if config.tree.rake_pct >= 1.0 {
            return Err(format!(
                "rake_pct is a FRACTION of the pot (0.05 = 5%), got {} — did you pass a percent?",
                config.tree.rake_pct
            ));
        }
        // negative rake would mint chips: every terminal would pay the
        // winner more than the opponent ever put in
        if config.tree.rake_pct < 0.0 {
            return Err(format!(
                "rake_pct must be >= 0, got {}",
                config.tree.rake_pct
            ));
        }
        if config.tree.rake_cap < 0.0 {
            return Err(format!(
                "rake_cap must be >= 0, got {}",
                config.tree.rake_cap
            ));
        }
        let board = parse_cards(&config.board)?;
        if !(3..=5).contains(&board.len()) {
            return Err("board must have 3 to 5 cards".to_string());
        }
        let mut board_mask = 0u64;
        for &c in &board {
            board_mask |= card_mask(c);
        }

        let ranges = [
            Range::parse(&config.range_oop)?,
            Range::parse(&config.range_ip)?,
        ];
        let mut hands: [Vec<HandInfo>; 2] = [Vec::new(), Vec::new()];
        for p in 0..2 {
            for (idx, &w) in ranges[p].weights.iter().enumerate() {
                if w <= 0.0 {
                    continue;
                }
                let (c1, c2) = combo_from_index(idx);
                let mask = card_mask(c1) | card_mask(c2);
                if mask & board_mask != 0 {
                    continue;
                }
                hands[p].push(HandInfo {
                    c1,
                    c2,
                    weight: w,
                    mask,
                });
            }
            if hands[p].is_empty() {
                return Err(format!(
                    "{} range has no combos left after board card removal",
                    if p == 0 { "OOP" } else { "IP" }
                ));
            }
            if hands[p].len() > u16::MAX as usize {
                return Err("range too large".to_string());
            }
        }

        // Ranges that pass the per-player checks can still be MUTUALLY
        // impossible: every OOP combo shares a card with every IP combo
        // (e.g. OOP=AsKs vs IP=AsQs — the As blocks the lot), so no deal
        // exists and every downstream aggregate — equity, EV, exploitability
        // — is a 0/0 that surfaces as null. Compute the compatible pair mass
        // with the terminals' blocker logic (disjoint card masks) and reject
        // it here, where the config is still on hand to fix.
        let mut pair_mass = 0f64;
        for h0 in &hands[0] {
            for h1 in &hands[1] {
                if h0.mask & h1.mask == 0 {
                    pair_mass += h0.weight as f64 * h1.weight as f64;
                }
            }
        }
        if pair_mass <= 0.0 {
            return Err(
                "OOP and IP ranges are mutually impossible: every OOP combo shares a card \
                 with every IP combo after board removal, so no deal exists (zero compatible \
                 pair mass) — every equity and EV would be 0/0"
                    .to_string(),
            );
        }

        // Cross-index identical combos.
        let mut same_combo: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        for p in 0..2 {
            let opp = &hands[1 - p];
            let mut map = std::collections::HashMap::with_capacity(opp.len());
            for (j, h) in opp.iter().enumerate() {
                map.insert(combo_index(h.c1, h.c2), j as u32);
            }
            same_combo[p] = hands[p]
                .iter()
                .map(|h| {
                    map.get(&combo_index(h.c1, h.c2))
                        .copied()
                        .unwrap_or(SENTINEL)
                })
                .collect();
        }

        let weights = [
            hands[0].iter().map(|h| h.weight).collect::<Vec<f32>>(),
            hands[1].iter().map(|h| h.weight).collect::<Vec<f32>>(),
        ];

        let tree = TreeBuilder::build_with_options(
            &config.tree,
            &board,
            [hands[0].len(), hands[1].len()],
            max_nodes,
            strictness,
        )?;
        let river = build_river_table(&board, board_mask, &hands);

        // Suit symmetry group: permutations fixing the board setwise (so paired
        // and trips boards can swap identical-rank board suits) and leaving
        // both ranges invariant (equal weights for permuted combos).
        let mut suit_perms: Vec<[u8; 4]> = Vec::new();
        let mut hand_perm: [Vec<Vec<u16>>; 2] = [Vec::new(), Vec::new()];
        let idx_of: [std::collections::HashMap<usize, u16>; 2] = [0, 1].map(|p| {
            hands[p]
                .iter()
                .enumerate()
                .map(|(i, h)| (combo_index(h.c1, h.c2), i as u16))
                .collect()
        });
        let mut perm4 = Vec::new();
        for a in 0..4u8 {
            for b in 0..4u8 {
                for c in 0..4u8 {
                    for d in 0..4u8 {
                        let pm = [a, b, c, d];
                        let mut seen = [false; 4];
                        if pm.iter().all(|&s| {
                            let f = !seen[s as usize];
                            seen[s as usize] = true;
                            f
                        }) {
                            perm4.push(pm);
                        }
                    }
                }
            }
        }
        'perm: for pm in perm4 {
            // board fixed setwise (each board card maps onto the board)
            for &c in &board {
                if (board_mask & (1u64 << permute_card(c, &pm))) == 0 {
                    continue 'perm;
                }
            }
            let mut tables: [Vec<u16>; 2] = [Vec::new(), Vec::new()];
            for p in 0..2 {
                for h in hands[p].iter() {
                    let pc = combo_index(permute_card(h.c1, &pm), permute_card(h.c2, &pm));
                    match idx_of[p].get(&pc) {
                        Some(&j) if (hands[p][j as usize].weight - h.weight).abs() < 1e-6 => {
                            tables[p].push(j)
                        }
                        _ => continue 'perm,
                    }
                }
            }
            suit_perms.push(pm);
            hand_perm[0].push(tables[0].clone());
            hand_perm[1].push(tables[1].clone());
        }
        // ensure identity is entry 0
        if let Some(id) = suit_perms.iter().position(|pm| *pm == [0, 1, 2, 3]) {
            suit_perms.swap(0, id);
            hand_perm[0].swap(0, id);
            hand_perm[1].swap(0, id);
        }

        let icm = match &config.tree.icm {
            Some(icm) => {
                icm.validate(2, config.tree.effective_stack, config.tree.rake_pct)?;
                Some(std::sync::Arc::new(
                    crate::icm::postflop::HuIcmPayoffs::build(&tree, icm),
                ))
            }
            None => None,
        };
        let hand_cards: [Vec<(u8, u8)>; 2] =
            std::array::from_fn(|p| hands[p].iter().map(|h| (h.c1, h.c2)).collect());
        let fold_hands: [Vec<FoldHand>; 2] = std::array::from_fn(|p| {
            hands[p]
                .iter()
                .zip(&same_combo[p])
                .map(|(h, &same)| {
                    if same == SENTINEL {
                        FoldHand {
                            c1: h.c1,
                            c2: h.c2,
                            same: 0,
                            same_mask: 0.0,
                        }
                    } else {
                        FoldHand {
                            c1: h.c1,
                            c2: h.c2,
                            same: same as u16,
                            same_mask: 1.0,
                        }
                    }
                })
                .collect()
        });
        let card_hands: [[Vec<u16>; 52]; 2] = std::array::from_fn(|p| {
            let mut by_card: [Vec<u16>; 52] = std::array::from_fn(|_| Vec::new());
            for (i, h) in hands[p].iter().enumerate() {
                by_card[h.c1 as usize].push(i as u16);
                by_card[h.c2 as usize].push(i as u16);
            }
            by_card
        });
        let num_nodes = tree.nodes.len();
        let mut subtree_actors = vec![0u8; num_nodes];
        let mut subtree_nodes = vec![1u32; num_nodes];
        for idx in (0..num_nodes).rev() {
            let node = &tree.nodes[idx];
            match node.kind {
                crate::tree::KIND_ACTION => {
                    let mut mask = 1u8 << node.player;
                    let mut cnt = 1u32;
                    let cs = node.children_start as usize;
                    for &c in &tree.children[cs..cs + node.num_children as usize] {
                        debug_assert!(c as usize > idx);
                        mask |= subtree_actors[c as usize];
                        cnt = cnt.saturating_add(subtree_nodes[c as usize]);
                    }
                    subtree_actors[idx] = mask;
                    subtree_nodes[idx] = cnt;
                }
                crate::tree::KIND_CHANCE => {
                    let mut mask = 0u8;
                    let mut cnt = 1u32;
                    let cs = node.children_start as usize;
                    for &c in &tree.children[cs..cs + node.num_children as usize] {
                        if c != SENTINEL {
                            debug_assert!(c as usize > idx);
                            mask |= subtree_actors[c as usize];
                            cnt = cnt.saturating_add(subtree_nodes[c as usize]);
                        }
                    }
                    subtree_actors[idx] = mask;
                    subtree_nodes[idx] = cnt;
                }
                _ => {}
            }
        }

        Ok(Spot {
            icm,
            config,
            board,
            board_mask,
            tree,
            hands,
            weights,
            same_combo,
            river,
            suit_perms,
            hand_perm,
            hand_cards,
            fold_hands,
            card_hands,
            subtree_actors,
            subtree_nodes,
        })
    }

    /// Player p's payoff at fold terminal `node_idx`: chips, or its ICM
    /// prize change in bb equivalents.
    #[inline]
    pub fn fold_payoff(&self, node_idx: u32, node: &crate::tree::Node, p: usize) -> f32 {
        match &self.icm {
            Some(t) if node.player as usize == p => t.lose[p][node_idx as usize],
            Some(t) => t.win[p][node_idx as usize],
            None if node.player as usize == p => node.t_lose as f32,
            None => node.t_win as f32,
        }
    }

    /// Player p's (win, lose, tie) payoffs at showdown terminal `node_idx`.
    #[inline]
    pub fn showdown_payoffs(
        &self,
        node_idx: u32,
        node: &crate::tree::Node,
        p: usize,
    ) -> (f32, f32, f32) {
        match &self.icm {
            Some(t) => {
                let i = node_idx as usize;
                (t.win[p][i], t.lose[p][i], t.tie[p][i])
            }
            None => (node.t_win as f32, node.t_lose as f32, node.t_tie as f32),
        }
    }

    /// Indices into suit_perms that fix every dealt card (the stabilizer of
    /// the cards revealed so far).
    pub fn perms_fixing(&self, dealt: &Dealt) -> Vec<usize> {
        let mut buf = [0usize; 24];
        let n = self.perms_fixing_into(dealt, &mut buf);
        buf[..n].to_vec()
    }

    /// Zero-allocation version of [`perms_fixing`], writing into a stack buffer.
    #[inline]
    pub(crate) fn perms_fixing_into(&self, dealt: &Dealt, out: &mut [usize; 24]) -> usize {
        let mut n = 0usize;
        let dlen = dealt.len as usize;
        for (k, pm) in self.suit_perms.iter().enumerate() {
            let mut fixes = true;
            for &c in dealt.cards.iter().take(dlen) {
                if permute_card(c, pm) != c {
                    fixes = false;
                    break;
                }
            }
            if fixes {
                out[n] = k;
                n += 1;
            }
        }
        n
    }

    /// Whether a suit symmetry of this spot moves a board card: the swap of
    /// the two suits of a paired board's pair, or of a trips board's three.
    /// Solvers before these swaps were accepted ran such boards with the
    /// card-by-card subgroup only, which matters when one of their saves is
    /// loaded (see `save.rs`).
    pub fn symmetry_moves_board(&self) -> bool {
        self.suit_perms
            .iter()
            .any(|pm| self.board.iter().any(|&c| permute_card(c, pm) != c))
    }

    /// Whether locks (node index, sigma) made with every card branch solved
    /// on its own mean the same once the shared-branch traversal is on: each
    /// locked node's sigma is the same for hands the symmetries mirror, and
    /// no locked node sits under a card that has a mirror card (the lock
    /// would spread to the mirror branch, or never be visited). `lock_node`
    /// keeps new locks symmetric itself; this is for a save from a solver
    /// that knew fewer symmetries on this board.
    pub fn locks_hold_with_symmetry(&self, locks: &[(u32, Vec<f32>)]) -> bool {
        if self.suit_perms.len() < 2 || locks.is_empty() {
            return true;
        }
        let want: std::collections::HashMap<u32, &Vec<f32>> =
            locks.iter().map(|(i, s)| (*i, s)).collect();
        let mut left = want.len();
        // (node, cards dealt so far, no card on the way has a mirror)
        let mut todo = vec![(0u32, Dealt::default(), true)];
        while let Some((i, dealt, alone)) = todo.pop() {
            if left == 0 {
                break;
            }
            let n = &self.tree.nodes[i as usize];
            let cs = n.children_start as usize;
            if n.kind == crate::tree::KIND_ACTION {
                if let Some(sigma) = want.get(&i) {
                    left -= 1;
                    let nh = self.hands[n.player as usize].len();
                    let na = n.num_children as usize;
                    if !alone || sigma.len() != na * nh {
                        return false;
                    }
                    for k in self.perms_fixing(&dealt) {
                        let tbl = &self.hand_perm[n.player as usize][k];
                        for a in 0..na {
                            for h in 0..nh {
                                let m = tbl[h] as usize;
                                if (sigma[a * nh + h] - sigma[a * nh + m]).abs() > 1e-4 {
                                    return false;
                                }
                            }
                        }
                    }
                }
                for a in 0..n.num_children as usize {
                    todo.push((self.tree.children[cs + a], dealt, alone));
                }
            } else if n.kind == crate::tree::KIND_CHANCE {
                let valid = self.perms_fixing(&dealt);
                for c in 0..52u8 {
                    let child = self.tree.children[cs + c as usize];
                    if child == crate::tree::SENTINEL || dealt.contains(c) {
                        continue;
                    }
                    let mirrored = valid
                        .iter()
                        .any(|&k| permute_card(c, &self.suit_perms[k]) != c);
                    todo.push((child, dealt.push(c), alone && !mirrored));
                }
            }
        }
        true
    }

    /// Estimated memory for solver arenas, in bytes (f32 storage).
    pub fn arena_bytes(&self) -> u64 {
        self.arena_bytes_for(Storage::F32)
    }

    /// Estimated memory for solver arenas under a given storage mode
    /// (regrets + strategy sums — what DCFR and CFR+ hold).
    pub fn arena_bytes_for(&self, storage: Storage) -> u64 {
        let entries = self.tree.data_size[0] + self.tree.data_size[1];
        match storage {
            Storage::F32 => entries * 2 * 4,
            // 2 bytes per entry plus four per-node f32 scale arrays
            Storage::Compressed => entries * 2 * 2 + self.tree.nodes.len() as u64 * 16,
        }
    }

    /// Extra bytes the PCFR+ prediction arenas add on top of
    /// `arena_bytes_for` (a third, regret-sized pair, allocated lazily on
    /// the first PCFR+ iteration); 0 for the other algorithms.
    pub fn pred_bytes_for(&self, storage: Storage, algo: crate::cfr::Algorithm) -> u64 {
        if algo != crate::cfr::Algorithm::PcfrPlus {
            return 0;
        }
        let entries = self.tree.data_size[0] + self.tree.data_size[1];
        match storage {
            Storage::F32 => entries * 4,
            // 2 bytes per entry plus two per-node f32 scale arrays
            Storage::Compressed => entries * 2 + self.tree.nodes.len() as u64 * 8,
        }
    }

    /// Arena memory for a given algorithm: `arena_bytes_for` plus the
    /// PCFR+ prediction arenas when applicable (1.5x the DCFR estimate).
    pub fn arena_bytes_for_algo(&self, storage: Storage, algo: crate::cfr::Algorithm) -> u64 {
        self.arena_bytes_for(storage) + self.pred_bytes_for(storage, algo)
    }

    /// Bytes held by the tree itself (nodes, child slots, actions) — the
    /// part of a spot's memory that exists before any arena is allocated.
    pub fn tree_bytes(&self) -> u64 {
        self.tree.bytes()
    }

    /// Rough VRAM needed to solve this spot on the GPU: per-node hand staging
    /// buffers, f32 regret+strategy arenas, and slack for river/lock tables.
    /// CPU-only (no CUDA), so the UI can show the estimate up front even
    /// when the `gpu` feature is off. Mirrors `gpu::GpuSolver`'s allocations.
    pub fn vram_estimate_bytes(&self) -> u64 {
        let n = self.tree.nodes.len() as u64;
        let nh0 = self.hands[0].len() as u64;
        let nh1 = self.hands[1].len() as u64;
        let nh_max = nh0.max(nh1);
        // Count every potential writer, including non-representative chance
        // branches. This conservatively covers either isomorphism setting.
        let mut reach_blocks = [1u64; 2];
        for node in &self.tree.nodes {
            match node.kind {
                crate::tree::KIND_ACTION => {
                    reach_blocks[node.player as usize] += node.num_children as u64;
                }
                crate::tree::KIND_CHANCE => {
                    let start = node.children_start as usize;
                    let children = self.tree.children[start..start + 52]
                        .iter()
                        .filter(|&&child| child != crate::tree::SENTINEL)
                        .count() as u64;
                    reach_blocks[0] += children;
                    reach_blocks[1] += children;
                }
                _ => {}
            }
        }
        let staging = (reach_blocks[0] * nh0 + reach_blocks[1] * nh1 + n * nh_max) * 4;
        let arenas = (self.tree.data_size[0] + self.tree.data_size[1]) * 2 * 4;
        staging + arenas + 512 * 1024 * 1024
    }

    pub fn num_action_nodes(&self) -> usize {
        self.tree
            .nodes
            .iter()
            .filter(|n| n.kind == crate::tree::KIND_ACTION)
            .count()
    }
}

fn build_river_table(board: &[Card], board_mask: u64, hands: &[Vec<HandInfo>; 2]) -> RiverTable {
    let root_street = (board.len() - 3) as u8;

    let eval_board = |extra: &[Card]| -> Box<RiverBoardEval> {
        let mut full = [0u8; 5];
        full[..board.len()].copy_from_slice(board);
        full[board.len()..board.len() + extra.len()].copy_from_slice(extra);
        debug_assert_eq!(board.len() + extra.len(), 5);
        let mut extra_mask = 0u64;
        for &c in extra {
            extra_mask |= card_mask(c);
        }
        let mut sorted: [Vec<(u32, u16)>; 2] = [Vec::new(), Vec::new()];
        let mut compact: [Vec<CompactHand>; 2] = [Vec::new(), Vec::new()];
        let mut cards7 = [0u8; 7];
        cards7[..5].copy_from_slice(&full);
        for p in 0..2 {
            let mut v: Vec<(u32, u16)> = Vec::with_capacity(hands[p].len());
            for (i, h) in hands[p].iter().enumerate() {
                if h.mask & extra_mask != 0 {
                    continue;
                }
                cards7[5] = h.c1;
                cards7[6] = h.c2;
                v.push((evaluate7(&cards7), i as u16));
            }
            v.sort_unstable();
            let mut vc: Vec<CompactHand> = Vec::with_capacity(v.len());
            for &(_, idx) in &v {
                let h = &hands[p][idx as usize];
                vc.push(CompactHand {
                    idx,
                    c1: h.c1,
                    c2: h.c2,
                });
            }
            sorted[p] = v;
            compact[p] = vc;
        }
        let build_steps = |mine: &[(u32, u16)], opps: &[(u32, u16)]| -> Vec<ShowdownStep> {
            let mut steps = Vec::with_capacity(mine.len());
            let mut j = 0usize;
            let mut k = 0usize;
            let n_mine = mine.len();
            let n_opps = opps.len();
            while k < n_mine {
                let stren = mine[k].0;
                let mut k_end = k + 1;
                while k_end < n_mine && mine[k_end].0 == stren {
                    k_end += 1;
                }
                while j < n_opps && opps[j].0 < stren {
                    j += 1;
                }
                let opp_lt_end = j as u16;
                while j < n_opps && opps[j].0 == stren {
                    j += 1;
                }
                steps.push(ShowdownStep {
                    opp_lt_end,
                    opp_eq_end: j as u16,
                    mine_end: k_end as u16,
                });
                k = k_end;
            }
            steps
        };
        let steps = [
            build_steps(&sorted[0], &sorted[1]),
            build_steps(&sorted[1], &sorted[0]),
        ];
        Box::new(RiverBoardEval {
            sorted,
            compact,
            steps,
        })
    };

    let entries: Vec<Option<Box<RiverBoardEval>>> = match root_street {
        2 => vec![Some(eval_board(&[]))],
        1 => {
            let mut slots: Vec<Option<Box<RiverBoardEval>>> = (0..52).map(|_| None).collect();
            let computed: Vec<(usize, Box<RiverBoardEval>)> = (0..52u8)
                .into_par_iter()
                .filter(|&c| board_mask & card_mask(c) == 0)
                .map(|c| (c as usize, eval_board(&[c])))
                .collect();
            for (i, e) in computed {
                slots[i] = Some(e);
            }
            slots
        }
        _ => {
            let mut slots: Vec<Option<Box<RiverBoardEval>>> = (0..52 * 52).map(|_| None).collect();
            let pairs: Vec<(u8, u8)> = {
                let mut v = Vec::new();
                for a in 0..52u8 {
                    if board_mask & card_mask(a) != 0 {
                        continue;
                    }
                    for b in (a + 1)..52 {
                        if board_mask & card_mask(b) != 0 {
                            continue;
                        }
                        v.push((a, b));
                    }
                }
                v
            };
            let computed: Vec<(usize, Box<RiverBoardEval>)> = pairs
                .into_par_iter()
                .map(|(a, b)| (a as usize * 52 + b as usize, eval_board(&[a, b])))
                .collect();
            for (i, e) in computed {
                slots[i] = Some(e);
            }
            slots
        }
    };

    RiverTable {
        root_street,
        entries,
    }
}

// ---------------------------------------------------------------------------
// Terminal node evaluation
// ---------------------------------------------------------------------------

/// Counterfactual value at a fold terminal: `amount` per unit of compatible
/// opponent reach.
pub fn fold_cfv(
    hands_me: &[HandInfo],
    hands_opp: &[HandInfo],
    reach_opp: &[f32],
    same_combo_me: &[u32],
    amount: f32,
    out: &mut [f32],
) {
    let mut t = 0f64;
    let mut s = [0f64; 52];
    for (h, &rf) in hands_opp.iter().zip(reach_opp) {
        let r = rf as f64;
        t += r;
        s[h.c1 as usize] += r;
        s[h.c2 as usize] += r;
    }
    if t == 0.0 || amount == 0.0 {
        out[..hands_me.len()].fill(0.0);
        return;
    }
    let amt = amount as f64;
    for ((h, &same), dst) in hands_me.iter().zip(same_combo_me).zip(out.iter_mut()) {
        let same_r = if same != SENTINEL {
            reach_opp[same as usize] as f64
        } else {
            0.0
        };
        // Restore the double-blocked combo before narrowing.
        let valid = t - s[h.c1 as usize] - s[h.c2 as usize] + same_r;
        *dst = (amt * valid) as f32;
    }
}

/// Fast branchless fold CFV using `Spot`'s compact card tables. `out` must be
/// zeroed by the caller (left zero on zero opponent reach or zero payoff).
#[inline]
pub(crate) fn fold_cfv_spot(
    spot: &Spot,
    me: usize,
    reach_opp: &[f32],
    amount: f32,
    out: &mut [f32],
) {
    if amount == 0.0 {
        return;
    }
    let opp_cards = &spot.hand_cards[1 - me];
    let fold_me = &spot.fold_hands[me];
    debug_assert!(reach_opp.len() >= opp_cards.len());
    debug_assert!(out.len() >= fold_me.len());
    let mut t = 0f64;
    let mut s = [0f64; 52];
    for (&(c1, c2), &rf) in opp_cards.iter().zip(reach_opp) {
        let r = rf as f64;
        t += r;
        unsafe {
            *s.get_unchecked_mut(c1 as usize) += r;
            *s.get_unchecked_mut(c2 as usize) += r;
        }
    }
    if t == 0.0 {
        return;
    }
    let amt = amount as f64;
    for (fh, dst) in fold_me.iter().zip(out.iter_mut()) {
        unsafe {
            let same_r = (*reach_opp.get_unchecked(fh.same as usize) * fh.same_mask) as f64;
            let valid =
                t - *s.get_unchecked(fh.c1 as usize) - *s.get_unchecked(fh.c2 as usize) + same_r;
            *dst = (amt * valid) as f32;
        }
    }
}

/// Accumulating version of [`fold_cfv_spot`]: adds fold CFV directly into `out`.
#[inline]
pub(crate) fn fold_cfv_add_spot(
    spot: &Spot,
    me: usize,
    reach_opp: &[f32],
    amount: f32,
    out: &mut [f32],
) {
    if amount == 0.0 {
        return;
    }
    let opp_cards = &spot.hand_cards[1 - me];
    let fold_me = &spot.fold_hands[me];
    debug_assert!(reach_opp.len() >= opp_cards.len());
    debug_assert!(out.len() >= fold_me.len());
    let mut t = 0f64;
    let mut s = [0f64; 52];
    for (&(c1, c2), &rf) in opp_cards.iter().zip(reach_opp) {
        let r = rf as f64;
        t += r;
        unsafe {
            *s.get_unchecked_mut(c1 as usize) += r;
            *s.get_unchecked_mut(c2 as usize) += r;
        }
    }
    if t == 0.0 {
        return;
    }
    let amt = amount as f64;
    for (fh, dst) in fold_me.iter().zip(out.iter_mut()) {
        unsafe {
            let same_r = (*reach_opp.get_unchecked(fh.same as usize) * fh.same_mask) as f64;
            let valid =
                t - *s.get_unchecked(fh.c1 as usize) - *s.get_unchecked(fh.c2 as usize) + same_r;
            *dst += (amt * valid) as f32;
        }
    }
}

/// Dual-accumulating fold CFV for fused `br_and_avg_into`.
#[inline]
pub(crate) fn fold_cfv_add_pair_spot(
    spot: &Spot,
    me: usize,
    reach_opp: &[f32],
    amount: f32,
    out_a: &mut [f32],
    out_b: &mut [f32],
) {
    if amount == 0.0 {
        return;
    }
    let opp_cards = &spot.hand_cards[1 - me];
    let fold_me = &spot.fold_hands[me];
    debug_assert!(reach_opp.len() >= opp_cards.len());
    debug_assert!(out_a.len() >= fold_me.len() && out_b.len() >= fold_me.len());
    let mut t = 0f64;
    let mut s = [0f64; 52];
    for (&(c1, c2), &rf) in opp_cards.iter().zip(reach_opp) {
        let r = rf as f64;
        t += r;
        unsafe {
            *s.get_unchecked_mut(c1 as usize) += r;
            *s.get_unchecked_mut(c2 as usize) += r;
        }
    }
    if t == 0.0 {
        return;
    }
    let amt = amount as f64;
    for ((fh, da), db) in fold_me.iter().zip(out_a.iter_mut()).zip(out_b.iter_mut()) {
        unsafe {
            let same_r = (*reach_opp.get_unchecked(fh.same as usize) * fh.same_mask) as f64;
            let valid =
                t - *s.get_unchecked(fh.c1 as usize) - *s.get_unchecked(fh.c2 as usize) + same_r;
            let v = (amt * valid) as f32;
            *da += v;
            *db += v;
        }
    }
}

/// Accumulating version of [`showdown_cfv`]: adds showdown CFV directly into `out`
/// (eliminating temporary buffer zeroing and `out += child_out` passes at opponent nodes).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn showdown_cfv_add(
    eval: &RiverBoardEval,
    me: usize,
    reach_opp: &[f32],
    same_combo_me: &[u32],
    win: f32,
    lose: f32,
    tie: f32,
    out: &mut [f32],
) {
    let mine = &eval.compact[me];
    let opps = &eval.compact[1 - me];
    let n_opps = opps.len();
    if mine.is_empty() || n_opps == 0 {
        return;
    }
    let mut r_buf = [std::mem::MaybeUninit::<f32>::uninit(); NUM_COMBOS];
    let mut t_all = 0f64;
    let mut s_all = [0f64; 52];
    for (j, o) in opps.iter().enumerate() {
        unsafe {
            let rf = *reach_opp.get_unchecked(o.idx as usize);
            r_buf.get_unchecked_mut(j).write(rf);
            let r = rf as f64;
            t_all += r;
            *s_all.get_unchecked_mut(o.c1 as usize) += r;
            *s_all.get_unchecked_mut(o.c2 as usize) += r;
        }
    }
    if t_all == 0.0 {
        return;
    }
    let r_ord: &[f32] = unsafe { std::slice::from_raw_parts(r_buf.as_ptr().cast(), n_opps) };
    let win = win as f64;
    let lose = lose as f64;
    let tie = tie as f64;
    let steps = &eval.steps[me];
    if tie == 0.0 {
        let mut t_pay = t_all * lose;
        for x in &mut s_all {
            *x *= lose;
        }
        let s_pay = &mut s_all;
        let diff = win - lose;
        let mut j = 0usize;
        let mut k = 0usize;
        for step in steps {
            let lt_end = step.opp_lt_end as usize;
            while j < lt_end {
                unsafe {
                    let o = *opps.get_unchecked(j);
                    let dr = *r_ord.get_unchecked(j) as f64 * diff;
                    t_pay += dr;
                    *s_pay.get_unchecked_mut(o.c1 as usize) += dr;
                    *s_pay.get_unchecked_mut(o.c2 as usize) += dr;
                }
                j += 1;
            }
            let eq_start = j;
            let eq_end = step.opp_eq_end as usize;
            if eq_end > eq_start {
                while j < eq_end {
                    unsafe {
                        let o = *opps.get_unchecked(j);
                        let lr = *r_ord.get_unchecked(j) as f64 * lose;
                        t_pay -= lr;
                        *s_pay.get_unchecked_mut(o.c1 as usize) -= lr;
                        *s_pay.get_unchecked_mut(o.c2 as usize) -= lr;
                    }
                    j += 1;
                }
            }
            let m_end = step.mine_end as usize;
            while k < m_end {
                unsafe {
                    let m = *mine.get_unchecked(k);
                    let v = t_pay
                        - *s_pay.get_unchecked(m.c1 as usize)
                        - *s_pay.get_unchecked(m.c2 as usize);
                    *out.get_unchecked_mut(m.idx as usize) += v as f32;
                }
                k += 1;
            }
            if eq_end > eq_start {
                for jj in eq_start..eq_end {
                    unsafe {
                        let o = *opps.get_unchecked(jj);
                        let wr = *r_ord.get_unchecked(jj) as f64 * win;
                        t_pay += wr;
                        *s_pay.get_unchecked_mut(o.c1 as usize) += wr;
                        *s_pay.get_unchecked_mut(o.c2 as usize) += wr;
                    }
                }
            }
        }
        return;
    }
    // General tie != 0.0 fallback via pooled scratch buffer.
    let mut tmp = crate::scratch::Buf::zeroed(out.len());
    showdown_cfv_from_pass0(
        eval,
        me,
        reach_opp,
        same_combo_me,
        r_ord,
        t_all,
        s_all,
        win,
        lose,
        tie,
        &mut tmp,
    );
    for (d, &v) in out.iter_mut().zip(tmp.iter()) {
        *d += v;
    }
}

/// Dual-accumulating showdown CFV for fused `br_and_avg_into`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn showdown_cfv_add_pair(
    eval: &RiverBoardEval,
    me: usize,
    reach_opp: &[f32],
    same_combo_me: &[u32],
    win: f32,
    lose: f32,
    tie: f32,
    out_a: &mut [f32],
    out_b: &mut [f32],
) {
    let mine = &eval.compact[me];
    let opps = &eval.compact[1 - me];
    let n_opps = opps.len();
    if mine.is_empty() || n_opps == 0 {
        return;
    }
    let mut r_buf = [std::mem::MaybeUninit::<f32>::uninit(); NUM_COMBOS];
    let mut t_all = 0f64;
    let mut s_all = [0f64; 52];
    for (j, o) in opps.iter().enumerate() {
        unsafe {
            let rf = *reach_opp.get_unchecked(o.idx as usize);
            r_buf.get_unchecked_mut(j).write(rf);
            let r = rf as f64;
            t_all += r;
            *s_all.get_unchecked_mut(o.c1 as usize) += r;
            *s_all.get_unchecked_mut(o.c2 as usize) += r;
        }
    }
    if t_all == 0.0 {
        return;
    }
    let r_ord: &[f32] = unsafe { std::slice::from_raw_parts(r_buf.as_ptr().cast(), n_opps) };
    let win = win as f64;
    let lose = lose as f64;
    let tie = tie as f64;
    let steps = &eval.steps[me];
    if tie == 0.0 {
        let mut t_pay = t_all * lose;
        for x in &mut s_all {
            *x *= lose;
        }
        let s_pay = &mut s_all;
        let diff = win - lose;
        let mut j = 0usize;
        let mut k = 0usize;
        for step in steps {
            let lt_end = step.opp_lt_end as usize;
            while j < lt_end {
                unsafe {
                    let o = *opps.get_unchecked(j);
                    let dr = *r_ord.get_unchecked(j) as f64 * diff;
                    t_pay += dr;
                    *s_pay.get_unchecked_mut(o.c1 as usize) += dr;
                    *s_pay.get_unchecked_mut(o.c2 as usize) += dr;
                }
                j += 1;
            }
            let eq_start = j;
            let eq_end = step.opp_eq_end as usize;
            if eq_end > eq_start {
                while j < eq_end {
                    unsafe {
                        let o = *opps.get_unchecked(j);
                        let lr = *r_ord.get_unchecked(j) as f64 * lose;
                        t_pay -= lr;
                        *s_pay.get_unchecked_mut(o.c1 as usize) -= lr;
                        *s_pay.get_unchecked_mut(o.c2 as usize) -= lr;
                    }
                    j += 1;
                }
            }
            let m_end = step.mine_end as usize;
            while k < m_end {
                unsafe {
                    let m = *mine.get_unchecked(k);
                    let v = (t_pay
                        - *s_pay.get_unchecked(m.c1 as usize)
                        - *s_pay.get_unchecked(m.c2 as usize)) as f32;
                    let idx = m.idx as usize;
                    *out_a.get_unchecked_mut(idx) += v;
                    *out_b.get_unchecked_mut(idx) += v;
                }
                k += 1;
            }
            if eq_end > eq_start {
                for jj in eq_start..eq_end {
                    unsafe {
                        let o = *opps.get_unchecked(jj);
                        let wr = *r_ord.get_unchecked(jj) as f64 * win;
                        t_pay += wr;
                        *s_pay.get_unchecked_mut(o.c1 as usize) += wr;
                        *s_pay.get_unchecked_mut(o.c2 as usize) += wr;
                    }
                }
            }
        }
        return;
    }
    let mut tmp = crate::scratch::Buf::zeroed(out_a.len());
    showdown_cfv_from_pass0(
        eval,
        me,
        reach_opp,
        same_combo_me,
        r_ord,
        t_all,
        s_all,
        win,
        lose,
        tie,
        &mut tmp,
    );
    for ((da, db), &v) in out_a.iter_mut().zip(out_b.iter_mut()).zip(tmp.iter()) {
        *da += v;
        *db += v;
    }
}

/// Core showdown sweep given already-accumulated `(t_all, s_all)` and gathered
/// `r_ord[j] = reach_opp[opps[j].idx]` for `opps = &eval.compact[1 - me]`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn showdown_cfv_from_pass0(
    eval: &RiverBoardEval,
    me: usize,
    reach_opp: &[f32],
    same_combo_me: &[u32],
    r_ord: &[f32],
    t_all: f64,
    mut s_all: [f64; 52],
    win: f64,
    lose: f64,
    tie: f64,
    out: &mut [f32],
) {
    let mine = &eval.compact[me];
    let opps = &eval.compact[1 - me];
    let steps = &eval.steps[me];

    if tie == 0.0 {
        // Fast path for HU PKO, HU ICM, and unraked cash (`tie == 0.0`):
        // single 416-byte payoff accumulator `s_pay[52]`, 0 multiplies in hero loop.
        let mut t_pay = t_all * lose;
        for x in &mut s_all {
            *x *= lose;
        }
        let s_pay = &mut s_all;
        let diff = win - lose;
        let mut j = 0usize;
        let mut k = 0usize;
        for step in steps {
            let lt_end = step.opp_lt_end as usize;
            while j < lt_end {
                unsafe {
                    let o = *opps.get_unchecked(j);
                    let dr = *r_ord.get_unchecked(j) as f64 * diff;
                    t_pay += dr;
                    *s_pay.get_unchecked_mut(o.c1 as usize) += dr;
                    *s_pay.get_unchecked_mut(o.c2 as usize) += dr;
                }
                j += 1;
            }
            let eq_start = j;
            let eq_end = step.opp_eq_end as usize;
            if eq_end > eq_start {
                while j < eq_end {
                    unsafe {
                        let o = *opps.get_unchecked(j);
                        let lr = *r_ord.get_unchecked(j) as f64 * lose;
                        t_pay -= lr;
                        *s_pay.get_unchecked_mut(o.c1 as usize) -= lr;
                        *s_pay.get_unchecked_mut(o.c2 as usize) -= lr;
                    }
                    j += 1;
                }
            }
            let m_end = step.mine_end as usize;
            while k < m_end {
                unsafe {
                    let m = *mine.get_unchecked(k);
                    let v = t_pay
                        - *s_pay.get_unchecked(m.c1 as usize)
                        - *s_pay.get_unchecked(m.c2 as usize);
                    *out.get_unchecked_mut(m.idx as usize) = v as f32;
                }
                k += 1;
            }
            if eq_end > eq_start {
                for jj in eq_start..eq_end {
                    unsafe {
                        let o = *opps.get_unchecked(jj);
                        let wr = *r_ord.get_unchecked(jj) as f64 * win;
                        t_pay += wr;
                        *s_pay.get_unchecked_mut(o.c1 as usize) += wr;
                        *s_pay.get_unchecked_mut(o.c2 as usize) += wr;
                    }
                }
            }
        }
        return;
    }

    // General path (`tie != 0.0`, e.g. raked cash): interleaved `s[c] = [lt, gt]`.
    let mut s = [[0f64; 2]; 52];
    for c in 0..52 {
        s[c][1] = s_all[c];
    }
    let mut t_gt = t_all;
    let mut t_lt = 0f64;
    let mut j = 0usize;
    let mut k = 0usize;
    for step in steps {
        let lt_end = step.opp_lt_end as usize;
        while j < lt_end {
            unsafe {
                let o = *opps.get_unchecked(j);
                let r = *r_ord.get_unchecked(j) as f64;
                t_lt += r;
                t_gt -= r;
                let e1 = s.get_unchecked_mut(o.c1 as usize);
                e1[0] += r;
                e1[1] -= r;
                let e2 = s.get_unchecked_mut(o.c2 as usize);
                e2[0] += r;
                e2[1] -= r;
            }
            j += 1;
        }
        let eq_start = j;
        let eq_end = step.opp_eq_end as usize;
        while j < eq_end {
            unsafe {
                let o = *opps.get_unchecked(j);
                let r = *r_ord.get_unchecked(j) as f64;
                t_gt -= r;
                s.get_unchecked_mut(o.c1 as usize)[1] -= r;
                s.get_unchecked_mut(o.c2 as usize)[1] -= r;
            }
            j += 1;
        }
        let eq_len = eq_end - eq_start;
        let m_end = step.mine_end as usize;
        if eq_len == 0 {
            while k < m_end {
                unsafe {
                    let m = *mine.get_unchecked(k);
                    let e1 = *s.get_unchecked(m.c1 as usize);
                    let e2 = *s.get_unchecked(m.c2 as usize);
                    let lo = t_lt - e1[0] - e2[0];
                    let hi = t_gt - e1[1] - e2[1];
                    *out.get_unchecked_mut(m.idx as usize) = (win * lo + lose * hi) as f32;
                }
                k += 1;
            }
        } else if eq_len <= 4 {
            while k < m_end {
                unsafe {
                    let m = *mine.get_unchecked(k);
                    let c1 = m.c1;
                    let c2 = m.c2;
                    let e1 = *s.get_unchecked(c1 as usize);
                    let e2 = *s.get_unchecked(c2 as usize);
                    let lo = t_lt - e1[0] - e2[0];
                    let hi = t_gt - e1[1] - e2[1];
                    let mut eq = 0f64;
                    for jj in eq_start..eq_end {
                        let o = *opps.get_unchecked(jj);
                        if c1 != o.c1 && c1 != o.c2 && c2 != o.c1 && c2 != o.c2 {
                            eq += *r_ord.get_unchecked(jj) as f64;
                        }
                    }
                    *out.get_unchecked_mut(m.idx as usize) =
                        (win * lo + lose * hi + tie * eq) as f32;
                }
                k += 1;
            }
        } else {
            let mut t_eq = 0f64;
            let mut s_eq = [0f64; 52];
            for jj in eq_start..eq_end {
                unsafe {
                    let o = *opps.get_unchecked(jj);
                    let r = *r_ord.get_unchecked(jj) as f64;
                    t_eq += r;
                    *s_eq.get_unchecked_mut(o.c1 as usize) += r;
                    *s_eq.get_unchecked_mut(o.c2 as usize) += r;
                }
            }
            while k < m_end {
                unsafe {
                    let m = *mine.get_unchecked(k);
                    let c1 = m.c1 as usize;
                    let c2 = m.c2 as usize;
                    let idx = m.idx as usize;
                    let e1 = *s.get_unchecked(c1);
                    let e2 = *s.get_unchecked(c2);
                    let lo = t_lt - e1[0] - e2[0];
                    let hi = t_gt - e1[1] - e2[1];
                    let same = *same_combo_me.get_unchecked(idx);
                    let same_r = if same != SENTINEL {
                        *reach_opp.get_unchecked(same as usize) as f64
                    } else {
                        0.0
                    };
                    let eq = t_eq - *s_eq.get_unchecked(c1) - *s_eq.get_unchecked(c2) + same_r;
                    *out.get_unchecked_mut(idx) = (win * lo + lose * hi + tie * eq) as f32;
                }
                k += 1;
            }
        }
        for jj in eq_start..eq_end {
            unsafe {
                let o = *opps.get_unchecked(jj);
                let r = *r_ord.get_unchecked(jj) as f64;
                t_lt += r;
                s.get_unchecked_mut(o.c1 as usize)[0] += r;
                s.get_unchecked_mut(o.c2 as usize)[0] += r;
            }
        }
    }
}

/// Fused fold + showdown terminal evaluation for river bet/raise-facing nodes
/// where child 0 is `KIND_TERM_FOLD` and child 1 is `KIND_TERM_SHOWDOWN` with
/// identical `reach_opp` (already masked for any dealt cards).
/// Computes Pass 0 (`t_all`, `s_all[52]`, `r_ord`) once and serves both outputs.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn fold_and_showdown_cfv_spot(
    spot: &Spot,
    eval: &RiverBoardEval,
    me: usize,
    reach_opp: &[f32],
    fold_amt: f32,
    win: f32,
    lose: f32,
    tie: f32,
    out_fold: &mut [f32],
    out_show: &mut [f32],
) {
    let opps = &eval.compact[1 - me];
    let n_opps = opps.len();
    if n_opps == 0 {
        return;
    }
    let fold_me = &spot.fold_hands[me];
    debug_assert!(reach_opp.len() >= spot.hands[1 - me].len());
    debug_assert!(out_fold.len() >= fold_me.len());
    debug_assert!(out_show.len() >= fold_me.len());

    let mut r_buf = [std::mem::MaybeUninit::<f32>::uninit(); NUM_COMBOS];
    let mut t_all = 0f64;
    let mut s_all = [0f64; 52];
    for (j, o) in opps.iter().enumerate() {
        unsafe {
            let rf = *reach_opp.get_unchecked(o.idx as usize);
            r_buf.get_unchecked_mut(j).write(rf);
            let r = rf as f64;
            t_all += r;
            *s_all.get_unchecked_mut(o.c1 as usize) += r;
            *s_all.get_unchecked_mut(o.c2 as usize) += r;
        }
    }
    if t_all == 0.0 {
        return;
    }
    // 1. Fold output directly from `(t_all, s_all)` — zero extra opponent loop!
    if fold_amt != 0.0 {
        let amt = fold_amt as f64;
        for (fh, dst) in fold_me.iter().zip(out_fold.iter_mut()) {
            unsafe {
                let same_r = (*reach_opp.get_unchecked(fh.same as usize) * fh.same_mask) as f64;
                let valid = t_all
                    - *s_all.get_unchecked(fh.c1 as usize)
                    - *s_all.get_unchecked(fh.c2 as usize)
                    + same_r;
                *dst = (amt * valid) as f32;
            }
        }
    }
    // 2. Showdown output reusing `(r_ord, t_all, s_all)`.
    if !eval.compact[me].is_empty() {
        let r_ord: &[f32] = unsafe { std::slice::from_raw_parts(r_buf.as_ptr().cast(), n_opps) };
        showdown_cfv_from_pass0(
            eval,
            me,
            reach_opp,
            &spot.same_combo[me],
            r_ord,
            t_all,
            s_all,
            win as f64,
            lose as f64,
            tie as f64,
            out_show,
        );
    }
}

/// Counterfactual value at a showdown. `out` must be zeroed by the caller;
/// only hands valid on this river board are written.
#[allow(clippy::too_many_arguments)]
pub fn showdown_cfv(
    eval: &RiverBoardEval,
    me: usize,
    _hands_me: &[HandInfo],
    _hands_opp: &[HandInfo],
    reach_opp: &[f32],
    same_combo_me: &[u32],
    win: f32,
    lose: f32,
    tie: f32,
    out: &mut [f32],
) {
    let mine = &eval.compact[me];
    let opps = &eval.compact[1 - me];
    let n_opps = opps.len();
    if mine.is_empty() || n_opps == 0 {
        return;
    }
    assert!(reach_opp.len() >= _hands_opp.len());
    assert!(out.len() >= _hands_me.len());
    assert!(same_combo_me.len() >= _hands_me.len());

    let mut r_buf = [std::mem::MaybeUninit::<f32>::uninit(); NUM_COMBOS];
    let mut t_all = 0f64;
    let mut s_all = [0f64; 52];
    for (j, o) in opps.iter().enumerate() {
        unsafe {
            let rf = *reach_opp.get_unchecked(o.idx as usize);
            r_buf.get_unchecked_mut(j).write(rf);
            let r = rf as f64;
            t_all += r;
            *s_all.get_unchecked_mut(o.c1 as usize) += r;
            *s_all.get_unchecked_mut(o.c2 as usize) += r;
        }
    }
    if t_all == 0.0 {
        return;
    }
    // SAFETY: indices `0..n_opps` were initialized in the loop above.
    let r_ord: &[f32] = unsafe { std::slice::from_raw_parts(r_buf.as_ptr().cast(), n_opps) };
    showdown_cfv_from_pass0(
        eval,
        me,
        reach_opp,
        same_combo_me,
        r_ord,
        t_all,
        s_all,
        win as f64,
        lose as f64,
        tie as f64,
        out,
    );
}

/// Accumulate win/tie/valid opponent reach per hand for equity calculation.
#[allow(clippy::too_many_arguments)]
pub fn sweep_buckets(
    eval: &RiverBoardEval,
    me: usize,
    _hands_me: &[HandInfo],
    _hands_opp: &[HandInfo],
    reach_opp: &[f32],
    same_combo_me: &[u32],
    acc_win: &mut [f64],
    acc_tie: &mut [f64],
    acc_valid: &mut [f64],
) {
    let mine = &eval.compact[me];
    let opps = &eval.compact[1 - me];
    let n_opps = opps.len();
    if mine.is_empty() || n_opps == 0 {
        return;
    }
    assert!(reach_opp.len() >= _hands_opp.len());
    assert!(same_combo_me.len() >= _hands_me.len());
    assert!(acc_win.len() >= _hands_me.len());
    assert!(acc_tie.len() >= _hands_me.len());
    assert!(acc_valid.len() >= _hands_me.len());

    let mut r_buf = [std::mem::MaybeUninit::<f32>::uninit(); NUM_COMBOS];
    let mut t_gt = 0f64;
    let mut s = [[0f64; 2]; 52];
    for (j, o) in opps.iter().enumerate() {
        unsafe {
            let rf = *reach_opp.get_unchecked(o.idx as usize);
            r_buf.get_unchecked_mut(j).write(rf);
            let r = rf as f64;
            t_gt += r;
            s.get_unchecked_mut(o.c1 as usize)[1] += r;
            s.get_unchecked_mut(o.c2 as usize)[1] += r;
        }
    }
    if t_gt == 0.0 {
        return;
    }
    let r_ord: &[f32] = unsafe { std::slice::from_raw_parts(r_buf.as_ptr().cast(), n_opps) };

    let mut t_lt = 0f64;
    let mut j = 0usize;
    let mut k = 0usize;
    for step in &eval.steps[me] {
        let lt_end = step.opp_lt_end as usize;
        while j < lt_end {
            unsafe {
                let o = *opps.get_unchecked(j);
                let r = *r_ord.get_unchecked(j) as f64;
                t_lt += r;
                t_gt -= r;
                let e1 = s.get_unchecked_mut(o.c1 as usize);
                e1[0] += r;
                e1[1] -= r;
                let e2 = s.get_unchecked_mut(o.c2 as usize);
                e2[0] += r;
                e2[1] -= r;
            }
            j += 1;
        }
        let eq_start = j;
        let eq_end = step.opp_eq_end as usize;
        while j < eq_end {
            unsafe {
                let o = *opps.get_unchecked(j);
                let r = *r_ord.get_unchecked(j) as f64;
                t_gt -= r;
                s.get_unchecked_mut(o.c1 as usize)[1] -= r;
                s.get_unchecked_mut(o.c2 as usize)[1] -= r;
            }
            j += 1;
        }
        let eq_len = eq_end - eq_start;
        let m_end = step.mine_end as usize;

        if eq_len == 0 {
            while k < m_end {
                unsafe {
                    let m = *mine.get_unchecked(k);
                    let e1 = *s.get_unchecked(m.c1 as usize);
                    let e2 = *s.get_unchecked(m.c2 as usize);
                    let lo = t_lt - e1[0] - e2[0];
                    let hi = t_gt - e1[1] - e2[1];
                    let idx = m.idx as usize;
                    *acc_win.get_unchecked_mut(idx) += lo;
                    *acc_valid.get_unchecked_mut(idx) += lo + hi;
                }
                k += 1;
            }
        } else if eq_len <= 4 {
            while k < m_end {
                unsafe {
                    let m = *mine.get_unchecked(k);
                    let c1 = m.c1;
                    let c2 = m.c2;
                    let e1 = *s.get_unchecked(c1 as usize);
                    let e2 = *s.get_unchecked(c2 as usize);
                    let lo = t_lt - e1[0] - e2[0];
                    let hi = t_gt - e1[1] - e2[1];
                    let mut eq = 0f64;
                    for jj in eq_start..eq_end {
                        let o = *opps.get_unchecked(jj);
                        if c1 != o.c1 && c1 != o.c2 && c2 != o.c1 && c2 != o.c2 {
                            eq += *r_ord.get_unchecked(jj) as f64;
                        }
                    }
                    let idx = m.idx as usize;
                    *acc_win.get_unchecked_mut(idx) += lo;
                    *acc_tie.get_unchecked_mut(idx) += eq;
                    *acc_valid.get_unchecked_mut(idx) += lo + eq + hi;
                }
                k += 1;
            }
        } else {
            let mut t_eq = 0f64;
            let mut s_eq = [0f64; 52];
            for jj in eq_start..eq_end {
                unsafe {
                    let o = *opps.get_unchecked(jj);
                    let r = *r_ord.get_unchecked(jj) as f64;
                    t_eq += r;
                    *s_eq.get_unchecked_mut(o.c1 as usize) += r;
                    *s_eq.get_unchecked_mut(o.c2 as usize) += r;
                }
            }
            while k < m_end {
                unsafe {
                    let m = *mine.get_unchecked(k);
                    let c1 = m.c1 as usize;
                    let c2 = m.c2 as usize;
                    let idx = m.idx as usize;
                    let e1 = *s.get_unchecked(c1);
                    let e2 = *s.get_unchecked(c2);
                    let lo = t_lt - e1[0] - e2[0];
                    let hi = t_gt - e1[1] - e2[1];
                    let same = *same_combo_me.get_unchecked(idx);
                    let same_r = if same != SENTINEL {
                        *reach_opp.get_unchecked(same as usize) as f64
                    } else {
                        0.0
                    };
                    let eq = t_eq - *s_eq.get_unchecked(c1) - *s_eq.get_unchecked(c2) + same_r;
                    *acc_win.get_unchecked_mut(idx) += lo;
                    *acc_tie.get_unchecked_mut(idx) += eq;
                    *acc_valid.get_unchecked_mut(idx) += lo + eq + hi;
                }
                k += 1;
            }
        }

        for jj in eq_start..eq_end {
            unsafe {
                let o = *opps.get_unchecked(jj);
                let r = *r_ord.get_unchecked(jj) as f64;
                t_lt += r;
                s.get_unchecked_mut(o.c1 as usize)[0] += r;
                s.get_unchecked_mut(o.c2 as usize)[0] += r;
            }
        }
    }
}
