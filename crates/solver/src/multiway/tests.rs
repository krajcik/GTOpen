use std::sync::Arc;

use super::{
    eval::{terminal_cfv, terminal_cfv_brute},
    game::{MwSpot, MwSpotConfig},
    solver::{Dealt, MwSolver},
    tree::*,
};
use crate::{
    cfr::Algorithm,
    store::Storage,
    tree::{parse_sizes, Action},
};

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn cfg(
    board: &str,
    ranges: [&str; 3],
    pot: f64,
    stacks: [f64; 3],
    bets: &str,
    raises: &str,
) -> MwSpotConfig {
    let mut t = MwTreeConfig::uniform(
        pot,
        stacks[0],
        &parse_sizes(bets).unwrap(),
        &parse_sizes(raises).unwrap(),
    );
    t.stacks = stacks;
    MwSpotConfig {
        board: board.into(),
        ranges: ranges.map(String::from),
        tree: t,
        seats: None,
    }
}

const R0: &str = "AA,KK,QQ,JJ,TT,99,AK,AQ,KQ,QJ,JT,T9s,98s,87s,A5s";
const R1: &str = "QQ-77,AQ,AJ,KQ,KJs,QJs,JTs,T9s,98s,A4s,A3s";
const R2: &str = "AA-88,AK,AQ,AJs,KQs,KJs,QJs,JTs,65s,54s";

/// Walks the tree collecting (terminal node, dealt cards) pairs, sampling a
/// few cards per chance node.
fn collect_terminals(
    spot: &MwSpot,
    idx: u32,
    dealt: Dealt,
    out: &mut Vec<(u32, Dealt)>,
    budget: &mut usize,
) {
    let n = &spot.tree.nodes[idx as usize];
    match n.kind {
        KIND_ACTION => {
            for a in 0..n.num_children as usize {
                collect_terminals(spot, spot.tree.child(n, a), dealt, out, budget);
            }
        }
        KIND_CHANCE => {
            let mut taken = 0;
            for c in 0..52u8 {
                let ch = spot.tree.children[n.children_start as usize + c as usize];
                if ch == crate::tree::SENTINEL || dealt.contains(c) {
                    continue;
                }
                if c % 7 == 3 && taken < 2 {
                    taken += 1;
                    collect_terminals(spot, ch, dealt.push(c), out, budget);
                }
            }
        }
        _ => {
            if *budget > 0 {
                *budget -= 1;
                out.push((idx, dealt));
            }
        }
    }
}

fn check_terminals(c: MwSpotConfig, seed: u64) {
    let spot = MwSpot::new(c).unwrap();
    let mut terms = Vec::new();
    let mut budget = 400;
    collect_terminals(&spot, 0, Dealt::default(), &mut terms, &mut budget);
    assert!(terms.len() > 10);
    let mut rng = Rng(seed);
    let mut kinds = [0usize; 2];
    for (idx, dealt) in terms {
        let node = &spot.tree.nodes[idx as usize];
        kinds[(node.kind == KIND_TERM_SHOWDOWN) as usize] += 1;
        let mut dm = 0u64;
        for &c in dealt.as_slice() {
            dm |= 1u64 << c;
        }
        let reach: [Vec<f32>; 3] = std::array::from_fn(|o| {
            spot.hands[o]
                .iter()
                .map(|h| if h.mask & dm != 0 { 0.0 } else { rng.f() })
                .collect()
        });
        let rr = [&reach[0][..], &reach[1][..], &reach[2][..]];
        for p in 0..3 {
            let mut out = vec![0f32; spot.hands[p].len()];
            terminal_cfv(&spot, node, dealt.as_slice(), p, rr, &mut out);
            let want = terminal_cfv_brute(&spot, node, dealt.as_slice(), p, rr);
            for (i, h) in spot.hands[p].iter().enumerate() {
                if h.mask & dm != 0 {
                    continue;
                }
                let tol = 1e-3 * (1.0 + want[i].abs());
                assert!(
                    (out[i] as f64 - want[i]).abs() < tol,
                    "node {idx} kind {} live {:b} p {p} hand {i}: got {} want {}",
                    node.kind,
                    node.live,
                    out[i],
                    want[i]
                );
            }
        }
    }
    assert!(
        kinds[0] > 0 && kinds[1] > 0,
        "need fold and showdown terminals: {kinds:?}"
    );
}

#[test]
fn river_terminals_match_brute_force() {
    check_terminals(
        cfg(
            "Ks9d4c7h2s",
            [R0, R1, R2],
            30.0,
            [100.0; 3],
            "50 100",
            "100",
        ),
        7,
    );
}

#[test]
fn turn_terminals_match_brute_force_with_ties() {
    // Paired, connected board: many split pots.
    check_terminals(
        cfg("9h9d8c8s", [R0, R1, R2], 30.0, [60.0; 3], "75", "100"),
        11,
    );
}

#[test]
fn side_pot_terminals_match_brute_force() {
    check_terminals(
        cfg(
            "Ks9d4c7h",
            [R0, R1, R2],
            30.0,
            [20.0, 120.0, 60.0],
            "50 a",
            "a",
        ),
        13,
    );
}

#[test]
fn raked_terminals_match_brute_force() {
    let mut c = cfg("Qs8d3c5h2d", [R0, R1, R2], 40.0, [100.0; 3], "33 75", "100");
    c.tree.rake_pct = 0.05;
    c.tree.rake_cap = 3.0;
    check_terminals(c, 17);
}

/// The three players' net results always sum to minus the rake.
#[test]
fn payoffs_are_zero_sum_up_to_rake() {
    let spot = MwSpot::new({
        let mut c = cfg(
            "Ks9d4c7h2s",
            [R0, R1, R2],
            30.0,
            [20.0, 120.0, 60.0],
            "50 a",
            "a",
        );
        c.tree.rake_pct = 0.05;
        c
    })
    .unwrap();
    let mut rng = Rng(3);
    for node in spot
        .tree
        .nodes
        .iter()
        .filter(|n| n.kind == KIND_TERM_SHOWDOWN || n.kind == KIND_TERM_FOLD)
    {
        for _ in 0..8 {
            let ranks: [u32; 3] = std::array::from_fn(|_| (rng.f() * 4.0) as u32);
            let mut sum = 0.0;
            for p in 0..3 {
                let (q, r) = others(p);
                let cat = |o: usize| {
                    if ranks[o] < ranks[p] {
                        0
                    } else if ranks[o] == ranks[p] {
                        1
                    } else {
                        2
                    }
                };
                sum += payoff_table(node, p, 0.05, 0.0)[cat(q)][cat(r)];
            }
            let put: f64 = node.put.iter().map(|&x| x as f64).sum();
            assert!(
                sum <= 1e-4 && sum >= -0.05 * put - 1e-3,
                "sum {sum} put {put} live {:b}",
                node.live
            );
        }
    }
}

#[test]
fn tree_continues_heads_up_after_a_fold() {
    let spot = MwSpot::new(cfg(
        "Ks9d4c7h2s",
        [R0, R1, R2],
        30.0,
        [100.0; 3],
        "50",
        "100",
    ))
    .unwrap();
    let root = &spot.tree.nodes[0];
    let acts = spot.tree.node_actions(root);
    assert_eq!(acts[0], Action::Check);
    // Bet, then the next player folds: the third player still acts.
    let bet = spot.tree.child(root, 1);
    let n1 = &spot.tree.nodes[bet as usize];
    assert_eq!(n1.player, 1);
    let fold = spot.tree.child(n1, 0);
    let n2 = &spot.tree.nodes[fold as usize];
    assert_eq!(n2.kind, KIND_ACTION);
    assert_eq!(n2.player, 2);
    assert_eq!(n2.live, 0b101);
}

fn solve(
    c: MwSpotConfig,
    iters: u32,
    storage: Storage,
    iso: bool,
    algo: Algorithm,
) -> (MwSolver, f64) {
    let spot = Arc::new(MwSpot::new(c).unwrap());
    let mut s = MwSolver::new(spot, storage);
    s.use_isomorphism = iso;
    s.algo = algo;
    for _ in 0..iters {
        s.iterate();
    }
    let pr = s.progress(0.0);
    (s, pr.exploit_pct_pot)
}

#[test]
fn river_solve_converges() {
    let c = cfg(
        "Ks9d4c7h2s",
        [R0, R1, R2],
        30.0,
        [100.0; 3],
        "50 100",
        "100",
    );
    let (_, e10) = solve(c.clone(), 10, Storage::F32, true, Algorithm::Dcfr);
    let (s, e) = solve(c, 300, Storage::F32, true, Algorithm::Dcfr);
    assert!(e < e10, "{e} !< {e10}");
    assert!(e < 0.5, "river exploitability {e}% pot");
    let (evs, _) = s.exploitability();
    let pot = 30.0;
    // EVs are net of the root contribution and sum to zero without rake.
    assert!(evs.iter().sum::<f64>().abs() < 0.02 * pot, "{evs:?}");
}

#[test]
fn isomorphism_matches_full_traversal() {
    let r = "AA,KK,QQ,JJ,AKs,AKo,KQs,QJs";
    // One-suit flop cards plus turn: the three off suits are symmetric. Then
    // boards whose own cards swap: a pair, two pairs, trips.
    for (board, swaps) in [
        ("AhKhQh2h", 6),
        ("9c9dKhQs", 2),
        ("9h9d8c8s", 4),
        ("9h9d9cQs", 6),
    ] {
        let c = cfg(board, [r, r, r], 20.0, [40.0; 3], "75", "a");
        let (mut a, ea) = solve(c.clone(), 3, Storage::F32, true, Algorithm::Dcfr);
        let (b, eb) = solve(c.clone(), 3, Storage::F32, false, Algorithm::Dcfr);
        assert_eq!(a.spot.suit_perms.len(), swaps, "{board}");
        assert!(
            (ea - eb).abs() < 1e-3 * (1.0 + eb.abs()),
            "{board}: {ea} vs {eb}"
        );
        // Regret matching is discontinuous near zero regrets, so float-order
        // differences eventually grow; compare early iterations exactly. Root
        // street nodes only: deeper nodes also hold (unused) values for hands
        // blocked by the dealt cards.
        a.ensure_symmetric();
        for (i, n) in a.spot.tree.nodes.iter().enumerate() {
            if n.kind == KIND_ACTION && n.street == a.spot.tree.root_street {
                let x = a.average_strategy(i as u32);
                let y = b.average_strategy(i as u32);
                for (u, v) in x.iter().zip(&y) {
                    assert!((u - v).abs() < 1e-3, "{board} node {i}: {u} vs {v}");
                }
            }
        }
        // The branches filled in from their twins are the ones the full
        // traversal walked: its accuracy check reads every one of them.
        let (_, gaps) = a.exploitability();
        a.use_isomorphism = false;
        let (_, all) = a.exploitability();
        for p in 0..3 {
            assert!((gaps[p] - all[p]).abs() < 1e-3, "{board}: {gaps:?} {all:?}");
        }
        // Compressed blocks move to their twins as they are.
        let (mut q, _) = solve(c, 3, Storage::Compressed, true, Algorithm::Dcfr);
        let before = q.exploitability().1;
        q.ensure_symmetric();
        q.use_isomorphism = false;
        let after = q.exploitability().1;
        for p in 0..3 {
            assert!(
                (before[p] - after[p]).abs() < 1e-3,
                "{board}: {before:?} {after:?}"
            );
        }
    }
}

#[test]
fn compressed_and_pcfr_turn_solves_converge() {
    let c = cfg("Ks9d4c7h", [R0, R1, R2], 30.0, [90.0; 3], "66", "a");
    let (_, e) = solve(
        c.clone(),
        120,
        Storage::Compressed,
        true,
        Algorithm::PcfrPlus,
    );
    assert!(e < 1.5, "compressed pcfr+ turn exploitability {e}% pot");
    let (_, e) = solve(c, 120, Storage::F32, true, Algorithm::Dcfr);
    assert!(e < 1.5, "dcfr turn exploitability {e}% pot");
}

#[test]
fn save_load_round_trip_and_browse() {
    use super::query::{class_index, class_label, exploit_view, node_view};
    use crate::query::PathStep;
    let act = |index| PathStep::Action { index };
    let c = cfg("Ks9d4c7h", [R0, R1, R2], 30.0, [90.0; 3], "66", "a");
    let (mut s, e) = solve(c, 20, Storage::Compressed, true, Algorithm::Dcfr);
    s.ensure_symmetric();
    let mut bytes = Vec::new();
    super::save::save(&s, Some(e), &mut bytes).unwrap();
    assert_eq!(super::save::peek(&bytes[..]).unwrap().iteration, 20);
    let (t, hdr) = super::save::load(&bytes[..], Storage::F32).unwrap();
    assert_eq!(hdr.exploit_pct_pot, Some(e));
    for (i, n) in s.spot.tree.nodes.iter().enumerate() {
        if n.kind == KIND_ACTION {
            let (x, y) = (s.average_strategy(i as u32), t.average_strategy(i as u32));
            for (u, v) in x.iter().zip(&y) {
                assert!((u - v).abs() < 1e-4);
            }
        }
    }
    assert_eq!(class_label(class_index(48, 49)), "AA");
    assert_eq!(class_label(class_index(51, 47)), "AKs");
    assert_eq!(class_label(class_index(50, 47)), "AKo");

    // Range-average EV of a player: per-hand EVs weighted by reach x valid.
    let avg_ev = |v: &super::query::MwNodeView, p: usize| {
        let (mut w, mut x) = (0f64, 0f64);
        for h in &v.players[p].hands {
            if let Some(ev) = h.ev {
                w += h.reach as f64 * h.valid as f64;
                x += h.reach as f64 * h.valid as f64 * ev as f64;
            }
        }
        x / w
    };

    // The root, in the shape the Browse page reads.
    let root = node_view(&t, &[]).unwrap();
    assert_eq!(root.node_type, "action");
    assert_eq!(root.player, Some(0));
    assert_eq!(root.live, [true; 3]);
    assert_eq!(root.history.len(), 1);
    assert!(root.ev_skipped.is_none());
    assert!((root.pot - 30.0).abs() < 1e-6);
    // Without rake the three range EVs add up to the pot.
    let total: f64 = (0..3).map(|p| avg_ev(&root, p)).sum();
    assert!((total - 30.0).abs() < 0.02, "EVs sum to {total}");
    for (p, pl) in root.players.iter().enumerate() {
        for h in &pl.hands {
            assert_eq!(h.strategy.is_some(), p == 0);
            assert!(
                h.eq.is_some_and(|x| (0.0..=1.0).contains(&x)),
                "{} eq {:?}",
                h.combo,
                h.eq
            );
            if let (Some(sg), Some(evs), Some(ev)) = (&h.strategy, &h.evs, h.ev) {
                assert!((sg.iter().sum::<f32>() - 1.0).abs() < 1e-4);
                let mix: f32 = sg.iter().zip(evs).map(|(a, b)| a * b.unwrap()).sum();
                assert!((mix - ev).abs() < 1e-3, "{}: {mix} vs {ev}", h.combo);
            }
        }
    }
    // Three-way equities add up to one pot as well.
    let eq_total: f64 = (0..3)
        .map(|p| {
            let (mut w, mut x) = (0f64, 0f64);
            for h in &root.players[p].hands {
                w += h.reach as f64 * h.valid as f64;
                x += h.reach as f64 * h.valid as f64 * h.eq.unwrap() as f64;
            }
            x / w
        })
        .sum();
    assert!((eq_total - 1.0).abs() < 1e-3, "equities sum to {eq_total}");

    // Best response: no hand loses by it, the bettor's options are scored.
    let ex = exploit_view(&t, &[], 0).unwrap();
    assert_eq!(ex.exploiter, 0);
    assert!(ex.avg_gain.unwrap() >= -1e-4);
    for h in &ex.hands {
        assert!(
            h.gain.is_none_or(|g| g >= -2e-3),
            "{} gain {:?}",
            h.combo,
            h.gain
        );
        assert!((h.br_strategy.as_ref().unwrap().iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }
    let ex1 = exploit_view(&t, &[], 1).unwrap();
    assert!(ex1.hands.iter().all(|h| h.br_strategy.is_none()));
    assert!((ex1.avg_cur_ev.unwrap() as f64 - avg_ev(&root, 1)).abs() < 1e-3);
    assert!(exploit_view(&t, &[], 3).is_err());

    // A bet and a fold: the folded player has no equity and no EV.
    let bet = root.actions.iter().position(|a| a.kind == "bet").unwrap();
    let folded = node_view(&t, &[act(bet), act(0)]).unwrap();
    assert_eq!(folded.history[1].actions[0].kind, "fold");
    assert_eq!(folded.live, [true, false, true]);
    assert_eq!(folded.player, Some(2));
    assert!(folded.players[1]
        .hands
        .iter()
        .all(|h| h.eq.is_none() && h.ev.is_none()));
    assert!(folded.players[0]
        .hands
        .iter()
        .any(|h| h.eq.is_some() && h.ev.is_some()));

    // Check, check, check, then a river card.
    let path = [act(0), act(0), act(0)];
    let ch = node_view(&t, &path).unwrap();
    assert_eq!(ch.node_type, "chance");
    assert_eq!(ch.history.last().unwrap().kind, "card");
    let cards = ch.available_cards.unwrap();
    assert_eq!(cards.len(), 48);
    let mut path = path.to_vec();
    path.push(PathStep::Card {
        card: cards[0].clone(),
    });
    let river = node_view(&t, &path).unwrap();
    assert_eq!(river.board.len(), 5);
    assert_eq!(river.player, Some(0));
    assert_eq!(river.history.len(), 5);
    let total: f64 = (0..3).map(|p| avg_ev(&river, p)).sum();
    assert!((total - 30.0).abs() < 0.02, "river EVs sum to {total}");
}

/// Equity by brute force: every opponent hand pair, every runout.
fn equity_brute(spot: &MwSpot, live: u8, dealt: &[u8], p: usize, reach: [&[f32]; NP]) -> Vec<f64> {
    use crate::cards::combo_index;
    let (q, r) = others(p);
    let dead = dealt.iter().fold(spot.board_mask, |m, &c| m | (1u64 << c));
    let free: Vec<u8> = (0..52u8).filter(|&c| dead & (1u64 << c) == 0).collect();
    let need = 5 - spot.board.len() - dealt.len();
    let mut runouts: Vec<Vec<u8>> = Vec::new();
    match need {
        0 => runouts.push(dealt.to_vec()),
        1 => runouts.extend(free.iter().map(|&c| [dealt, &[c]].concat())),
        _ => {
            for (i, &a) in free.iter().enumerate() {
                runouts.extend(free[i + 1..].iter().map(|&b| vec![a, b]));
            }
        }
    }
    spot.hands[p]
        .iter()
        .map(|h| {
            let (mut num, mut den) = (0f64, 0f64);
            for (jq, hq) in spot.hands[q].iter().enumerate() {
                if hq.mask & (h.mask | dead) != 0 || h.mask & dead != 0 {
                    continue;
                }
                for (jr, hr) in spot.hands[r].iter().enumerate() {
                    if hr.mask & (h.mask | hq.mask | dead) != 0 {
                        continue;
                    }
                    let w = reach[q][jq] as f64 * reach[r][jr] as f64;
                    if w == 0.0 {
                        continue;
                    }
                    for d in &runouts {
                        let rm = d.iter().fold(0u64, |m, &c| m | (1u64 << c));
                        if rm & (h.mask | hq.mask | hr.mask) != 0 {
                            continue;
                        }
                        let rank = &spot.river.get(d).rank;
                        let mine = rank[combo_index(h.c1, h.c2)];
                        let mut ties = 1.0;
                        let mut best = true;
                        for (o, ho) in [(q, hq), (r, hr)] {
                            if live & (1 << o) != 0 {
                                let theirs = rank[combo_index(ho.c1, ho.c2)];
                                if theirs > mine {
                                    best = false;
                                } else if theirs == mine {
                                    ties += 1.0;
                                }
                            }
                        }
                        den += w;
                        if best {
                            num += w / ties;
                        }
                    }
                }
            }
            if den > 0.0 {
                num / den
            } else {
                f64::NAN
            }
        })
        .collect()
}

#[test]
fn equity_matches_brute_force() {
    use super::eval::{compatible_mass, showdown_equity};
    // (board, ranges, cards dealt below the root): two cards to come, one
    // to come (from a flop and from a turn root) and none.
    let small = [
        "AA,KK,AKs,QJs,T9s",
        "QQ,JJ,AQs,KQs,98s,A5s",
        "TT,99,AKo,KJs,JTs",
    ];
    let cases: [(&str, [&str; 3], &[u8]); 5] = [
        ("Ks9d4c", small, &[]),
        ("Ks9d4c", small, &[21]),
        ("Ks9d4c", small, &[21, 2]),
        ("Ks9d4c7h", [R0, R1, R2], &[]),
        ("Ks9d4c7h", [R0, R1, R2], &[0]),
    ];
    let mut rng = Rng(77);
    for (board, ranges, dealt) in cases {
        let spot = MwSpot::new(cfg(board, ranges, 30.0, [90.0; 3], "66", "a")).unwrap();
        let dm = dealt.iter().fold(0u64, |m, &c| m | (1u64 << c));
        assert_eq!(dm & spot.board_mask, 0);
        let reach: [Vec<f32>; 3] = std::array::from_fn(|o| {
            spot.hands[o]
                .iter()
                .map(|h| if h.mask & dm != 0 { 0.0 } else { rng.f() })
                .collect()
        });
        let rr = [&reach[0][..], &reach[1][..], &reach[2][..]];
        for live in [0b111u8, 0b011, 0b101, 0b110] {
            for p in 0..3 {
                let mut mass = vec![0f32; spot.hands[p].len()];
                compatible_mass(&spot, p, rr, &mut mass);
                let fast = showdown_equity(&spot, live, dealt, p, rr, &mass);
                if live & (1 << p) == 0 {
                    assert!(fast.iter().all(|x| x.is_nan()));
                    continue;
                }
                let slow = equity_brute(&spot, live, dealt, p, rr);
                for (i, (a, b)) in fast.iter().zip(&slow).enumerate() {
                    if b.is_nan() {
                        assert!(
                            a.is_nan() || mass[i] <= 1e-6,
                            "{board} {dealt:?} live {live:b} p{p} hand {i}: {a}"
                        );
                    } else {
                        assert!(
                            (*a as f64 - b).abs() < 2e-4,
                            "{board} {dealt:?} live {live:b} p{p} hand {i}: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }
}

// --- Tournament (ICM) payoffs -------------------------------------------

fn icm_cfg(payouts: &[f64], others: &[f64]) -> crate::icm::postflop::PostflopIcm {
    crate::icm::postflop::PostflopIcm {
        payouts: payouts.to_vec(),
        behind: None,
        others: others.to_vec(),
        field_groups: vec![],
        bounties: None,
    }
}

#[test]
fn icm_winner_take_all_tables_are_chips() {
    let mut c = cfg(
        "Ks9d4c7h",
        [R0, R1, R2],
        30.0,
        [20.0, 120.0, 60.0],
        "50 a",
        "a",
    );
    c.tree.icm = Some(icm_cfg(&[1.0], &[40.0, 75.0]));
    let spot = MwSpot::new(c).unwrap();
    let mut n = 0;
    for node in spot
        .tree
        .nodes
        .iter()
        .filter(|n| n.kind == KIND_TERM_SHOWDOWN || n.kind == KIND_TERM_FOLD)
    {
        for p in 0..3 {
            let (icm, chips) = (spot.payoff_table(node, p), payoff_table(node, p, 0.0, 0.0));
            for x in 0..3 {
                for y in 0..3 {
                    assert!(
                        (icm[x][y] - chips[x][y]).abs() < 1e-6,
                        "live {:b} p {p}: {icm:?} vs {chips:?}",
                        node.live
                    );
                }
            }
        }
        n += 1;
    }
    assert!(n > 20);
}

#[test]
fn icm_terminals_match_brute_force() {
    // Final-table payouts, side pots and a short stack that can bust.
    let mut c = cfg(
        "Ks9d4c7h",
        [R0, R1, R2],
        30.0,
        [20.0, 120.0, 60.0],
        "50 a",
        "a",
    );
    c.tree.icm = Some(icm_cfg(&[40.0, 25.0, 15.0, 10.0, 10.0], &[40.0, 75.0]));
    check_terminals(c, 19);
}

#[test]
fn icm_river_terminals_match_exact_three_hand_icm() {
    // Deep, uneven stacks: who wins between the other two decides who busts.
    let mut c = cfg(
        "Ks9d4c7h2s",
        [R0, R1, R2],
        30.0,
        [25.0, 140.0, 60.0],
        "50 a",
        "a",
    );
    c.tree.icm = Some(icm_cfg(&[50.0, 30.0, 20.0], &[]));
    check_terminals(c, 23);
}

#[test]
fn icm_river_solve_converges() {
    let mut c = cfg(
        "Ks9d4c7h2s",
        [R0, R1, R2],
        6.0,
        [12.0, 30.0, 20.0],
        "50",
        "a",
    );
    c.tree.add_allin = true;
    c.tree.icm = Some(icm_cfg(&[50.0, 30.0, 20.0], &[15.0]));
    let (_, e10) = solve(c.clone(), 10, Storage::F32, true, Algorithm::Dcfr);
    let (s, e) = solve(c, 300, Storage::F32, true, Algorithm::Dcfr);
    let (evs, _) = s.exploitability();
    eprintln!("3-way ICM river: {e10:.3}% -> {e:.3}% pot, EVs {evs:?}");
    assert!(e < e10 && e < 1.0, "ICM river exploitability {e}% pot");
    // Prize equity is conserved, but the players outside the hand gain when
    // someone busts, so the three EVs sum to at most zero.
    assert!(evs.iter().sum::<f64>() < 1e-3, "{evs:?}");
}

/// Three players, side pots and every order of the hands: each player's price
/// against prizes and bounties counted by hand, with the pots settled here in
/// their own way. At a final table nothing is made or lost.
#[test]
fn bounties_follow_the_side_pots() {
    let (pot, stacks, behind_all) = (30.0, [20.0, 120.0, 60.0], [40.0, 75.0]);
    let payouts = [40.0, 25.0, 15.0, 10.0, 10.0];
    let heads = [9.0, 3.0, 6.0];
    for (others, paid) in [(&behind_all[..], 0.5), (&[][..], 1.0)] {
        let mut c = cfg("Ks9d4c7h", [R0, R1, R2], pot, stacks, "50 a", "a");
        let mut icm = icm_cfg(&payouts, others);
        let elsewhere = 5.0 * others.len() as f64;
        icm.bounties = Some(crate::icm::bounty::Bounties {
            start: 0.0,
            seats: heads.to_vec(),
            elsewhere,
            paid,
        });
        c.tree.icm = Some(icm);
        let spot = MwSpot::new(c).unwrap();
        let mw = spot.icm.as_ref().unwrap();
        let root = stacks.map(|x| x + pot / 3.0);
        let groups: Vec<crate::icm::Group> = others
            .iter()
            .map(|&stack| crate::icm::Group { stack, count: 1 })
            .collect();
        let chips = pot + stacks.iter().sum::<f64>() + others.iter().sum::<f64>();
        let pool = heads.iter().sum::<f64>() + elsewhere;
        let start = crate::icm::malmuth_harville_groups(&root, &groups, &payouts).0;
        let prizes: f64 = payouts.iter().take(3 + others.len()).sum();
        let scale = chips / (prizes + pool);
        assert!((mw.scale() - scale).abs() < 1e-12);
        let mut busts = 0;
        for node in spot
            .tree
            .nodes
            .iter()
            .filter(|n| n.kind == KIND_TERM_SHOWDOWN || n.kind == KIND_TERM_FOLD)
        {
            let mut cache = crate::multiway::icm::Priced::new();
            for order in 0..27 {
                let strength = [order % 3, order / 3 % 3, order / 9];
                // every player against every other: who is ahead takes the
                // chips they matched from everyone behind, level by level
                let put = node.put.map(f64::from);
                let mut left: [f64; 3] = std::array::from_fn(|i| root[i] - put[i]);
                let mut in_play = put;
                let mut taker = [0u32; 3];
                while in_play.iter().any(|&x| x > 1e-4) {
                    let level = in_play
                        .iter()
                        .copied()
                        .filter(|&x| x > 1e-4)
                        .fold(f64::MAX, f64::min);
                    let payers: Vec<usize> = (0..3).filter(|&i| in_play[i] > 1e-4).collect();
                    let can_win: Vec<usize> = payers
                        .iter()
                        .copied()
                        .filter(|i| node.live >> i & 1 == 1)
                        .collect();
                    let best = can_win.iter().map(|&i| strength[i]).max().unwrap();
                    let win: Vec<usize> = can_win
                        .iter()
                        .copied()
                        .filter(|&i| strength[i] == best)
                        .collect();
                    for &i in &payers {
                        in_play[i] -= level;
                        taker[i] = win.iter().map(|w| 1 << w).sum();
                    }
                    for &i in &win {
                        left[i] += level * payers.len() as f64 / win.len() as f64;
                    }
                }
                let fin = left.map(|x| if x < 1e-3 { 0.0 } else { x });
                let mut money = [0f64; 3];
                let mut unpaid = pool;
                for q in (0..3).filter(|&q| fin[q] == 0.0) {
                    busts += 1;
                    unpaid -= paid * heads[q];
                    for (w, m) in money.iter_mut().enumerate() {
                        if taker[q] >> w & 1 == 1 {
                            *m += paid * heads[q] / taker[q].count_ones() as f64;
                        }
                    }
                }
                let eq = crate::icm::icm_after_hand(&root, &fin, &groups, &payouts).0;
                let got = mw.values(node, strength, &mut cache);
                for p in 0..3 {
                    let after = eq[p] + money[p] + unpaid * fin[p] / chips;
                    let before = start[p] + pool * root[p] / chips;
                    let want = (after - before) * scale;
                    assert!(
                        (got[p] - want).abs() < 1e-3,
                        "live {:b} put {put:?} {strength:?} p{p}: {} vs {want}",
                        node.live,
                        got[p]
                    );
                }
                if others.is_empty() {
                    assert!(got.iter().sum::<f64>().abs() < 1e-3, "{got:?}");
                }
            }
        }
        assert!(busts > 50, "{busts}");
        check_terminals(
            {
                let mut c = cfg("Ks9d4c7h2s", [R0, R1, R2], pot, stacks, "50 a", "a");
                c.tree.icm = spot.config.tree.icm.clone();
                c
            },
            29,
        );
    }
}

/// Regression: above 2^24 chips, two terminals in the same tree can share an
/// identical `live` mask and identical rounded `f32` `put` bits while differing
/// by 1 chip in exact `f64` contributions (1 chip left vs busted at 0).
/// Both cache population orders must price `values`, `table`, and `order`
/// identically to an independent exact reference.
#[test]
fn icm_large_stacks_no_f32_cache_collision() {
    use super::icm::{MwIcm, Priced};
    use crate::cards::parse_cards;
    use crate::icm::{bounty::Bounties, icm_after_hand, malmuth_harville_groups, Group};
    use crate::tree::{BetSize as B, StreetSizing};

    let board = parse_cards("Ks9d4c7h2s").unwrap();
    let bmask: u64 = board.iter().fold(0, |m, &c| m | (1u64 << c));

    let pot = 6_000_000.0;
    let share = pot / 3.0; // 2_000_000.0 exact
    let stacks = [24_000_000.0, 18_000_001.0, 21_000_000.0];
    let root = stacks.map(|s| s + share); // [26_000_000, 20_000_001, 23_000_000]
    let others = [19_000_000.0, 27_000_000.0];
    let payouts = [50.0, 30.0, 15.0, 10.0, 5.0];
    let heads = [400.0, 1200.0, 800.0];
    let elsewhere = 1600.0;
    let paid = 0.5;

    let mut icm = icm_cfg(&payouts, &others);
    icm.bounties = Some(Bounties {
        start: 0.0,
        seats: heads.to_vec(),
        elsewhere,
        paid,
    });

    // Independent exact reference (no MwIcm / IcmPricer calls).
    let groups: Vec<Group> = others
        .iter()
        .map(|&stack| Group { stack, count: 1 })
        .collect();
    let total_chips: f64 = root.iter().sum::<f64>() + others.iter().sum::<f64>();
    let bounty_pool: f64 = heads.iter().sum::<f64>() + elsewhere;
    let total_prizes: f64 = payouts.iter().take(NP + others.len()).sum();
    let scale = total_chips / (total_prizes + bounty_pool);
    let start_eq = malmuth_harville_groups(&root, &groups, &payouts).0;

    let exact_values = |live: u8, exact_put: [f64; NP], strength: [i32; NP]| -> [f64; NP] {
        let mut rem = exact_put;
        let mut fin: [f64; NP] = std::array::from_fn(|i| root[i] - exact_put[i]);
        let mut last_winners = [0u32; NP];
        while rem.iter().any(|&x| x > 1e-9) {
            let lv = rem
                .iter()
                .copied()
                .filter(|&x| x > 1e-9)
                .fold(f64::MAX, f64::min);
            let payers: Vec<usize> = (0..NP).filter(|&i| rem[i] > 1e-9).collect();
            let contenders: Vec<usize> = payers
                .iter()
                .copied()
                .filter(|&i| live & (1 << i) != 0)
                .collect();
            let layer = lv * payers.len() as f64;
            for &i in &payers {
                rem[i] -= lv;
            }
            if contenders.is_empty() {
                for &i in &payers {
                    fin[i] += layer / payers.len() as f64;
                }
                continue;
            }
            let best = contenders.iter().map(|&i| strength[i]).max().unwrap();
            let winners: Vec<usize> = contenders
                .iter()
                .copied()
                .filter(|&i| strength[i] == best)
                .collect();
            let mask: u32 = winners.iter().fold(0, |m, &w| m | (1 << w));
            for &i in &winners {
                fin[i] += layer / winners.len() as f64;
            }
            for &i in &contenders {
                last_winners[i] = mask;
            }
        }
        let fin = fin.map(|x| if x < 1e-9 { 0.0 } else { x });
        let mut cash = [0.0f64; NP];
        let mut unpaid = bounty_pool;
        for q in 0..NP {
            if fin[q] == 0.0 && last_winners[q] != 0 {
                let award = paid * heads[q];
                unpaid -= award;
                let n = last_winners[q].count_ones() as f64;
                for (w, c) in cash.iter_mut().enumerate() {
                    if last_winners[q] & (1 << w) != 0 {
                        *c += award / n;
                    }
                }
            }
        }
        let eq = icm_after_hand(&root, &fin, &groups, &payouts).0;
        std::array::from_fn(|p| {
            let after = eq[p] + cash[p] + unpaid * fin[p] / total_chips;
            let before = start_eq[p] + bounty_pool * root[p] / total_chips;
            (after - before) * scale
        })
    };

    let exact_table_and_order =
        |live: u8, exact_put: [f64; NP], p: usize| -> ([[f64; 3]; 3], [f64; 4]) {
            let (q, r) = super::tree::others(p);
            let is_live = |i: usize| live & (1 << i) != 0;
            let both = is_live(q) && is_live(r);
            let val = |sq: i32, sr: i32| {
                let mut s = [0i32; NP];
                s[p] = 10;
                s[q] = sq;
                s[r] = sr;
                exact_values(live, exact_put, s)[p]
            };
            let mut pay = [[0.0f64; 3]; 3];
            let mut ord = [0.0f64; 4];
            if both && !is_live(p) {
                let base = val(1, 2);
                pay = [[base; 3]; 3];
                ord[0] = val(2, 1) - base;
                ord[1] = val(1, 1) - base;
                return (pay, ord);
            }
            let at = |c: usize| 5 * (c as i32 + 1);
            for (cq, prow) in pay.iter_mut().enumerate() {
                for (cr, entry) in prow.iter_mut().enumerate() {
                    let (x, y) = (at(cq), at(cr));
                    if both && cq == cr && cq != 1 {
                        let base = val(x, x + 1);
                        *entry = base;
                        let slot = if cq == 2 { 0 } else { 2 };
                        ord[slot] = val(x + 1, x) - base;
                        ord[slot + 1] = val(x, x) - base;
                    } else {
                        *entry = val(x, y);
                    }
                }
            }
            (pay, ord)
        };

    let empty = StreetSizing {
        bet: vec![],
        raise: vec![],
        donk: vec![],
    };
    let s_300 = StreetSizing {
        bet: vec![B::PotPct(300.0)], // 18_000_000 -> total put 20_000_000 (1 chip left for P1)
        raise: vec![],
        donk: vec![],
    };
    let s_allin = StreetSizing {
        bet: vec![B::AllIn], // 18_000_001 -> total put 20_000_001 (0 chips left for P1)
        raise: vec![],
        donk: vec![],
    };
    let s_both = StreetSizing {
        bet: vec![B::PotPct(300.0), B::AllIn],
        raise: vec![],
        donk: vec![],
    };

    // Order 1: alive terminal (1 chip left) appears BEFORE bust terminal (0 chips left).
    // Order 2: bust terminal (0 chips left) appears BEFORE alive terminal (1 chip left).
    let cases = [
        (
            "alive_before_bust",
            [empty.clone(), s_both.clone(), empty.clone()],
            true,
        ),
        (
            "bust_before_alive",
            [s_300.clone(), s_allin.clone(), empty.clone()],
            false,
        ),
    ];

    for (label, river_sizing, expect_alive_first) in cases {
        let mut tcfg = MwTreeConfig::uniform(pot, stacks[0], &[], &[]);
        tcfg.stacks = stacks;
        tcfg.allin_threshold = 1.0;
        tcfg.max_raises = 1;
        tcfg.icm = Some(icm.clone());
        tcfg.sizing =
            std::array::from_fn(|p| [empty.clone(), empty.clone(), river_sizing[p].clone()]);

        let base_tree = MwTreeBuilder::build(&tcfg, bmask, 2, [1, 1, 1], None).unwrap();

        // Build two legacy variants of the same tree (actions_start == 0 on all
        // terminals, empty terminal_puts, exact f64 contributions only in exact_puts):
        // (1) in-memory legacy tree passed directly to MwIcm::build, and
        // (2) legacy JSON deserialized through serde_json::from_str::<MwTree>.
        let make_in_memory_legacy = || -> MwTree {
            let mut legacy = base_tree.clone();
            legacy.exact_puts.clear();
            for (ni, nd) in legacy.nodes.iter_mut().enumerate() {
                if nd.kind == KIND_TERM_FOLD || nd.kind == KIND_TERM_SHOWDOWN {
                    let ep = base_tree.exact_put(ni as u32);
                    nd.actions_start = 0;
                    legacy.exact_puts.insert(ni as u32, ep);
                }
            }
            legacy.terminal_puts.clear();
            legacy
        };
        let legacy_in_memory = make_in_memory_legacy();
        let legacy_json = serde_json::to_string(&legacy_in_memory).unwrap();
        let legacy_deserialized: MwTree = serde_json::from_str(&legacy_json).unwrap();

        for (mode, tree, expect_fallback) in [
            ("fresh", &base_tree, false),
            ("legacy_deserialized", &legacy_deserialized, false),
            ("legacy_in_memory", &legacy_in_memory, true),
        ] {
            let mw_icm = MwIcm::build(tree, &icm);
            assert_eq!(
                mw_icm.has_fallback(),
                expect_fallback,
                "{label}/{mode}: unexpected fallback state"
            );

            let find_term = |target_put: f64| -> usize {
                tree.nodes
                    .iter()
                    .enumerate()
                    .find(|(ni, nd)| {
                        if nd.kind != KIND_TERM_SHOWDOWN || nd.live != 0b111 {
                            return false;
                        }
                        let ep = tree.exact_put(*ni as u32);
                        ep.iter().all(|&x| (x - target_put).abs() < 1e-9)
                    })
                    .map(|(ni, _)| ni)
                    .unwrap_or_else(|| {
                        panic!("{label}/{mode}: missing terminal with put {target_put}")
                    })
            };

            let idx_alive = find_term(20_000_000.0);
            let idx_bust = find_term(20_000_001.0);
            if expect_alive_first {
                assert!(
                    idx_alive < idx_bust,
                    "{label}/{mode}: expected idx_alive ({idx_alive}) < idx_bust ({idx_bust})"
                );
            } else {
                assert!(
                    idx_bust < idx_alive,
                    "{label}/{mode}: expected idx_bust ({idx_bust}) < idx_alive ({idx_alive})"
                );
            }

            let node_alive = &tree.nodes[idx_alive];
            let node_bust = &tree.nodes[idx_bust];
            let ep_alive = tree.exact_put(idx_alive as u32);
            let ep_bust = tree.exact_put(idx_bust as u32);

            // Both terminals have identical live masks and identical f32 put bits,
            // while differing by exactly 1 chip in exact f64 contributions.
            assert_eq!(node_alive.live, 0b111);
            assert_eq!(node_bust.live, 0b111);
            assert_eq!(
                node_alive.put.map(f32::to_bits),
                node_bust.put.map(f32::to_bits),
                "{label}/{mode}: f32 put bits must collide above 2^24"
            );
            for p in 0..NP {
                assert!(
                    (ep_bust[p] - ep_alive[p] - 1.0).abs() < 1e-12,
                    "{label}/{mode} p{p}: expected 1-chip exact difference, got {} vs {}",
                    ep_bust[p],
                    ep_alive[p]
                );
            }

            // Compare values (all 27 strength orderings), table (3x3), and order (4)
            // against the independent exact reference for both terminals.
            let mut priced = Priced::new();
            for (tag, node, ep) in [
                ("alive_1chip", node_alive, ep_alive),
                ("bust_0chip", node_bust, ep_bust),
            ] {
                for code in 0..27 {
                    let strength = [code % 3, (code / 3) % 3, code / 9];
                    let got = mw_icm.values(node, strength, &mut priced);
                    let want = exact_values(node.live, ep, strength);
                    for p in 0..NP {
                        assert!(
                            (got[p] - want[p]).abs() < 1e-5,
                            "{label}/{mode}/{tag} values {strength:?} p{p}: got {} want {}",
                            got[p],
                            want[p]
                        );
                    }
                }
                for p in 0..NP {
                    let got_tab = mw_icm.table(node, p);
                    let got_ord = mw_icm.order(node, p);
                    let (want_tab, want_ord) = exact_table_and_order(node.live, ep, p);
                    for cq in 0..3 {
                        for cr in 0..3 {
                            assert!(
                                (got_tab[cq][cr] - want_tab[cq][cr]).abs() < 1e-5,
                                "{label}/{mode}/{tag} table p{p}[{cq}][{cr}]: got {} want {}",
                                got_tab[cq][cr],
                                want_tab[cq][cr]
                            );
                        }
                    }
                    for k in 0..4 {
                        assert!(
                            (got_ord[k] - want_ord[k]).abs() < 1e-5,
                            "{label}/{mode}/{tag} order p{p}[{k}]: got {} want {}",
                            got_ord[k],
                            want_ord[k]
                        );
                    }
                }
            }

            // Explicit bounty-survival vs bounty-award checks:
            // P0 > P2 > P1: at bust_0chip P0 wins P1's bounty; at alive_1chip P1 keeps it alive.
            let v_alive_p0 = mw_icm.values(node_alive, [3, 1, 2], &mut priced);
            let v_bust_p0 = mw_icm.values(node_bust, [3, 1, 2], &mut priced);
            assert!(
                v_bust_p0[0] - v_alive_p0[0] > 1_000_000.0,
                "{label}/{mode}: P0 must win P1's bounty only at 0 chips left ({} vs {})",
                v_bust_p0[0],
                v_alive_p0[0]
            );
            assert!(
                v_bust_p0[2] < v_alive_p0[2],
                "{label}/{mode}: P2 must not receive P1's bounty when P0 wins ({} vs {})",
                v_bust_p0[2],
                v_alive_p0[2]
            );
            assert!(
                v_alive_p0[1] > v_bust_p0[1] + 0.5,
                "{label}/{mode}: 1 remaining chip must keep P1 alive above busting ({} vs {})",
                v_alive_p0[1],
                v_bust_p0[1]
            );
            // For P2 (q=P0, r=P1) when both opponents beat P2, order[0] moves the win from P1 to P0,
            // which busts P1 only at bust_0chip and changes P2's order correction substantially.
            assert!(
                (mw_icm.order(node_bust, 2)[0] - mw_icm.order(node_alive, 2)[0]).abs() > 100_000.0,
                "{label}/{mode}: order[0] for P2 must reflect P1 busting only at 0 chips left ({} vs {})",
                mw_icm.order(node_bust, 2)[0],
                mw_icm.order(node_alive, 2)[0]
            );

            // P2 > P0 > P1: at bust_0chip P2 wins P1's bounty, not P0.
            let v_alive_p2 = mw_icm.values(node_alive, [2, 1, 3], &mut priced);
            let v_bust_p2 = mw_icm.values(node_bust, [2, 1, 3], &mut priced);
            assert!(
                v_bust_p2[2] - v_alive_p2[2] > 1_000_000.0,
                "{label}/{mode}: P2 must win P1's bounty only at 0 chips left ({} vs {})",
                v_bust_p2[2],
                v_alive_p2[2]
            );
            assert!(
                v_bust_p2[0] < v_alive_p2[0],
                "{label}/{mode}: P0 must not receive P1's bounty when P2 wins ({} vs {})",
                v_bust_p2[0],
                v_alive_p2[0]
            );

            // P0 = P2 > P1: at bust_0chip P0 and P2 split P1's bounty equally.
            let v_alive_split = mw_icm.values(node_alive, [2, 1, 2], &mut priced);
            let v_bust_split = mw_icm.values(node_bust, [2, 1, 2], &mut priced);
            assert!(
                v_bust_split[0] - v_alive_split[0] > 500_000.0
                    && v_bust_split[2] - v_alive_split[2] > 500_000.0,
                "{label}/{mode}: P0 and P2 must split P1's bounty at 0 chips left ({v_bust_split:?} vs {v_alive_split:?})"
            );
        }
    }
}

fn hashmap_heap_bytes<K, V>(cap: usize) -> usize {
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

/// Focused check: typical-stack trees preserve exact ICM table sharing across
/// thousands of terminals without increasing `MwNode` size (40 bytes) or cache
/// heap memory.
#[test]
fn icm_table_sharing_and_node_size() {
    use super::icm::{MwIcm, Priced};
    use std::collections::{HashMap, HashSet};

    assert_eq!(std::mem::size_of::<MwNode>(), 40);

    let mut c = cfg(
        "Ks9d4c7h",
        [R0, R1, R2],
        30.0,
        [20.0, 120.0, 60.0],
        "50 a",
        "a",
    );
    c.tree.icm = Some(icm_cfg(&[40.0, 25.0, 15.0, 10.0, 10.0], &[40.0, 75.0]));
    let spot = MwSpot::new(c).unwrap();
    let mw = spot.icm.as_ref().unwrap();

    let mut total_terms = 0usize;
    let mut exact_keys: HashSet<(u8, [u64; NP])> = HashSet::new();
    let mut f32_keys: HashSet<(u8, [u32; NP])> = HashSet::new();
    let mut by_exact: HashMap<(u8, [u64; NP]), Vec<usize>> = HashMap::new();

    for (ni, node) in spot.tree.nodes.iter().enumerate() {
        if node.kind != KIND_TERM_FOLD && node.kind != KIND_TERM_SHOWDOWN {
            continue;
        }
        total_terms += 1;
        assert!(spot.tree.node_actions(node).is_empty());
        assert!(node.terminal_state_id().is_some());
        let ep = spot.tree.exact_put(ni as u32);
        let ek = (
            node.live,
            ep.map(|x| if x == 0.0 { 0 } else { x.to_bits() }),
        );
        exact_keys.insert(ek);
        f32_keys.insert((node.live, node.put.map(f32::to_bits)));
        by_exact.entry(ek).or_default().push(ni);
    }

    assert!(
        total_terms > 10_000,
        "expected many terminals, got {total_terms}"
    );
    assert_eq!(mw.table_count(), exact_keys.len());
    assert_eq!(mw.table_count(), f32_keys.len());
    assert!(
        mw.table_count() * 100 < total_terms,
        "expected strong table sharing: {} tables for {} terminals",
        mw.table_count(),
        total_terms
    );
    assert!(!mw.has_fallback());

    // Deterministic memory non-regression against original HashMap<(u8, [u32; NP]), ...>.
    type TableEntry = [([[f64; 3]; 3], [f64; 4]); NP];
    let mut orig_exact_puts: HashMap<(u8, [u32; NP]), [f64; NP]> = HashMap::new();
    let mut orig_tables: HashMap<(u8, [u32; NP]), TableEntry> = HashMap::new();
    let mut orig_tree_exact: HashMap<u32, [f64; NP]> = HashMap::new();
    for (ni, node) in spot.tree.nodes.iter().enumerate() {
        if node.kind != KIND_TERM_FOLD && node.kind != KIND_TERM_SHOWDOWN {
            continue;
        }
        let ep = spot.tree.exact_put(ni as u32);
        orig_tree_exact.insert(ni as u32, ep);
        let key = (node.live, node.put.map(f32::to_bits));
        orig_exact_puts.entry(key).or_insert(ep);
        orig_tables
            .entry(key)
            .or_insert_with(|| std::array::from_fn(|p| (mw.table(node, p), mw.order(node, p))));
    }
    let orig_icm_heap =
        hashmap_heap_bytes::<(u8, [u32; NP]), [f64; NP]>(orig_exact_puts.capacity())
            + hashmap_heap_bytes::<(u8, [u32; NP]), TableEntry>(orig_tables.capacity());
    let orig_tree_heap = hashmap_heap_bytes::<u32, [f64; NP]>(orig_tree_exact.capacity());
    assert_eq!(
        MwIcm::icm_table_size_bytes(),
        std::mem::size_of::<TableEntry>()
    );
    assert!(
        mw.cache_heap_bytes() < orig_icm_heap,
        "expected MwIcm cache heap ({}) < original HashMap heap ({orig_icm_heap})",
        mw.cache_heap_bytes()
    );
    assert!(
        spot.tree.exact_put_heap_bytes() < orig_tree_heap,
        "expected MwTree exact-put heap ({}) < original HashMap heap ({orig_tree_heap})",
        spot.tree.exact_put_heap_bytes()
    );

    // Distinct terminals with identical exact states share one state id and
    // return bit-identical tables, order corrections, and values.
    let shared_group = by_exact
        .values()
        .find(|idxs| idxs.len() >= 2)
        .expect("expected shared terminal state across river runouts");
    let a = &spot.tree.nodes[shared_group[0]];
    let b = &spot.tree.nodes[shared_group[1]];
    assert_eq!(a.terminal_state_id(), b.terminal_state_id());
    let mut priced = Priced::new();
    assert_eq!(
        mw.values(a, [3, 2, 1], &mut priced),
        mw.values(b, [3, 2, 1], &mut priced)
    );
    for p in 0..NP {
        assert_eq!(mw.table(a, p), mw.table(b, p));
        assert_eq!(mw.order(a, p), mw.order(b, p));
    }
}

/// Reproducible release benchmark comparing cache heap memory and repeated
/// lookup time between the original `HashMap<(u8, [u32; NP]), ...>` cache
/// and the compact terminal-state-id `MwIcm` on identical typical turn spots.
/// Run with:
/// `cargo test --release -p solver --lib multiway::tests::icm_cache_memory_and_lookup_bench -- --ignored --nocapture`
#[test]
#[ignore]
fn icm_cache_memory_and_lookup_bench() {
    use super::icm::{MwIcm, Priced};
    use crate::icm::bounty::Bounties;
    use std::collections::HashMap;
    use std::hint::black_box;
    use std::time::Instant;

    type TableEntry = [([[f64; 3]; 3], [f64; 4]); NP];

    struct OrigF32Cache {
        exact_puts: HashMap<(u8, [u32; NP]), [f64; NP]>,
        tables: HashMap<(u8, [u32; NP]), TableEntry>,
    }

    impl OrigF32Cache {
        fn build(tree: &MwTree, mw: &MwIcm) -> (Self, usize) {
            let mut exact_puts = HashMap::new();
            let mut tables = HashMap::new();
            let mut tree_exact: HashMap<u32, [f64; NP]> = HashMap::new();
            for (ni, node) in tree.nodes.iter().enumerate() {
                if node.kind != KIND_TERM_FOLD && node.kind != KIND_TERM_SHOWDOWN {
                    continue;
                }
                let ep = tree.exact_put(ni as u32);
                tree_exact.insert(ni as u32, ep);
                let key = (node.live, node.put.map(f32::to_bits));
                if tables.contains_key(&key) {
                    continue;
                }
                exact_puts.insert(key, ep);
                tables.insert(
                    key,
                    std::array::from_fn(|p| (mw.table(node, p), mw.order(node, p))),
                );
            }
            let tree_exact_heap = hashmap_heap_bytes::<u32, [f64; NP]>(tree_exact.capacity());
            (Self { exact_puts, tables }, tree_exact_heap)
        }

        #[inline]
        fn table(&self, node: &MwNode, p: usize) -> [[f64; 3]; 3] {
            self.tables[&(node.live, node.put.map(f32::to_bits))][p].0
        }

        #[inline]
        fn order(&self, node: &MwNode, p: usize) -> [f64; 4] {
            self.tables[&(node.live, node.put.map(f32::to_bits))][p].1
        }

        #[inline]
        fn exact_put(&self, node: &MwNode) -> [f64; NP] {
            self.exact_puts
                .get(&(node.live, node.put.map(f32::to_bits)))
                .copied()
                .unwrap_or_else(|| node.put.map(f64::from))
        }

        fn cache_heap_bytes(&self) -> usize {
            hashmap_heap_bytes::<(u8, [u32; NP]), [f64; NP]>(self.exact_puts.capacity())
                + hashmap_heap_bytes::<(u8, [u32; NP]), TableEntry>(self.tables.capacity())
        }
    }

    let spots: [(&str, MwSpotConfig); 2] = [
        ("turn_sidepot", {
            let mut c = cfg(
                "Ks9d4c7h",
                [R0, R1, R2],
                30.0,
                [20.0, 120.0, 60.0],
                "50 a",
                "a",
            );
            c.tree.icm = Some(icm_cfg(&[40.0, 25.0, 15.0, 10.0, 10.0], &[40.0, 75.0]));
            c
        }),
        ("turn_2sizes_bounty", {
            let mut c = cfg(
                "Ks9d4c7h",
                [R0, R1, R2],
                30.0,
                [30.0, 80.0, 60.0],
                "50 100",
                "a",
            );
            c.tree.add_allin = true;
            let mut icm = icm_cfg(&[40.0, 25.0, 15.0, 10.0, 10.0], &[40.0, 75.0]);
            icm.bounties = Some(Bounties {
                start: 0.0,
                seats: vec![9.0, 3.0, 6.0],
                elsewhere: 10.0,
                paid: 0.5,
            });
            c.tree.icm = Some(icm);
            c
        }),
    ];

    println!(
        "size_of::<MwNode>() = {}B, size_of::<MwIcm>() = {}B",
        std::mem::size_of::<MwNode>(),
        std::mem::size_of::<MwIcm>()
    );
    println!(
        "| spot | nodes | terms | tables (orig/new) | icm_heap (orig/new) | tree_exact_heap (orig/new) | table+order ns/op (orig/new) | exact_put ns/op (orig/new) | values ns/op (new) |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");

    for (name, c) in spots {
        let spot = MwSpot::new(c).unwrap();
        let mw = spot.icm.as_ref().unwrap();
        let (orig, orig_tree_heap) = OrigF32Cache::build(&spot.tree, mw);
        let terms: Vec<&MwNode> = spot
            .tree
            .nodes
            .iter()
            .filter(|n| n.kind == KIND_TERM_FOLD || n.kind == KIND_TERM_SHOWDOWN)
            .collect();

        // Confirm identical lookup outputs across every terminal.
        for &node in &terms {
            for p in 0..NP {
                assert_eq!(mw.table(node, p), orig.table(node, p));
                assert_eq!(mw.order(node, p), orig.order(node, p));
            }
        }

        let sweeps: usize = (200_000 / terms.len().max(1)).max(5);
        let total_to_ops = (sweeps * terms.len() * NP * 2) as f64;
        let total_ep_ops = (sweeps * terms.len()) as f64;

        fn bench_median(mut f: impl FnMut() -> f64) -> (f64, f64, f64) {
            black_box(f()); // warm-up
            let mut samples = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                black_box(f());
                samples.push(t0.elapsed().as_nanos() as f64);
            }
            samples.sort_by(f64::total_cmp);
            (samples[3], samples[0], samples[6])
        }

        let (orig_to_med, orig_to_min, orig_to_max) = bench_median(|| {
            let mut acc = 0.0f64;
            for _ in 0..sweeps {
                for &node in &terms {
                    for p in 0..NP {
                        acc += black_box(orig.table(black_box(node), p))[2][2];
                        acc += black_box(orig.order(black_box(node), p))[0];
                    }
                }
            }
            acc
        });
        let (new_to_med, new_to_min, new_to_max) = bench_median(|| {
            let mut acc = 0.0f64;
            for _ in 0..sweeps {
                for &node in &terms {
                    for p in 0..NP {
                        acc += black_box(mw.table(black_box(node), p))[2][2];
                        acc += black_box(mw.order(black_box(node), p))[0];
                    }
                }
            }
            acc
        });

        let (orig_ep_med, orig_ep_min, orig_ep_max) = bench_median(|| {
            let mut acc = 0.0f64;
            for _ in 0..sweeps {
                for &node in &terms {
                    acc += black_box(orig.exact_put(black_box(node)))[0];
                }
            }
            acc
        });
        let (new_ep_med, new_ep_min, new_ep_max) = bench_median(|| {
            let mut acc = 0.0f64;
            for _ in 0..sweeps {
                for &node in &terms {
                    acc += black_box(mw.exact_put_for(black_box(node)))[0];
                }
            }
            acc
        });

        let mut priced = Priced::new();
        for &node in &terms {
            black_box(mw.values(node, [3, 2, 1], &mut priced));
        }
        let val_sweeps: usize = (100_000 / terms.len().max(1)).max(3);
        let total_val_ops = (val_sweeps * terms.len()) as f64;
        let (new_val_med, new_val_min, new_val_max) = bench_median(|| {
            let mut acc = 0.0f64;
            for _ in 0..val_sweeps {
                for &node in &terms {
                    acc += black_box(mw.values(black_box(node), [3, 2, 1], &mut priced))[0];
                }
            }
            acc
        });

        assert_eq!(mw.table_count(), orig.tables.len());
        assert!(mw.cache_heap_bytes() < orig.cache_heap_bytes());
        assert!(spot.tree.exact_put_heap_bytes() < orig_tree_heap);

        println!(
            "| {name} | {} | {} | {}/{} | {}B / {}B | {}B / {}B | {:.2} [{:.2}..{:.2}] / {:.2} [{:.2}..{:.2}] | {:.2} [{:.2}..{:.2}] / {:.2} [{:.2}..{:.2}] | {:.2} [{:.2}..{:.2}] |",
            spot.tree.nodes.len(),
            terms.len(),
            orig.tables.len(),
            mw.table_count(),
            orig.cache_heap_bytes(),
            mw.cache_heap_bytes(),
            orig_tree_heap,
            spot.tree.exact_put_heap_bytes(),
            orig_to_med / total_to_ops,
            orig_to_min / total_to_ops,
            orig_to_max / total_to_ops,
            new_to_med / total_to_ops,
            new_to_min / total_to_ops,
            new_to_max / total_to_ops,
            orig_ep_med / total_ep_ops,
            orig_ep_min / total_ep_ops,
            orig_ep_max / total_ep_ops,
            new_ep_med / total_ep_ops,
            new_ep_min / total_ep_ops,
            new_ep_max / total_ep_ops,
            new_val_med / total_val_ops,
            new_val_min / total_val_ops,
            new_val_max / total_val_ops,
        );
    }
}

#[test]
fn single_hand_query_matches_node_values_and_node_view_with_icm_bounties_and_iso() {
    use super::eval::{compatible_mass, compatible_mass_for_hand};
    use super::query;
    use crate::icm::bounty::Bounties;
    use crate::icm::postflop::PostflopIcm;
    use crate::preflop::icm::FieldGroup;
    use crate::query::PathStep;

    let ranges = [
        "AA,KK,QQ,AKs,QJs,98s,65s",
        "TT,99,AQs,KJs,87s,AQo",
        "88,77,AJs,QTs,76s,KQo",
    ];
    let flop_s = crate::tree::StreetSizing {
        bet: crate::tree::parse_sizes("50,a").unwrap(),
        raise: crate::tree::parse_sizes("a").unwrap(),
        donk: crate::tree::parse_sizes("50,a").unwrap(),
    };
    let turn_s = crate::tree::StreetSizing {
        bet: crate::tree::parse_sizes("a").unwrap(),
        raise: vec![],
        donk: vec![],
    };
    let icm = PostflopIcm {
        payouts: vec![50.0, 30.0, 20.0, 10.0],
        behind: None,
        others: vec![20.0, 18.0],
        field_groups: vec![FieldGroup {
            count: 5,
            stack: 20.0,
        }],
        bounties: Some(Bounties {
            start: 5.0,
            seats: vec![5.0, 7.5, 6.0],
            elsewhere: 30.0,
            paid: 0.5,
        }),
    };
    let cfg = MwSpotConfig {
        board: "AhKh7c".to_string(),
        ranges: ranges.map(str::to_string),
        tree: MwTreeConfig {
            starting_pot: 6.0,
            stacks: [15.0, 20.0, 12.0],
            sizing: std::array::from_fn(|_| {
                [
                    flop_s.clone(),
                    turn_s.clone(),
                    crate::tree::StreetSizing::default(),
                ]
            }),
            allin_threshold: 1.0,
            add_allin: false,
            max_raises: 1,
            rake_pct: 0.0,
            rake_cap: 0.0,
            icm: Some(icm),
        },
        seats: None,
    };
    let spot = Arc::new(MwSpot::new(cfg).unwrap());
    assert!(
        spot.suit_perms.len() > 1,
        "AhKh7c must exercise suit isomorphism"
    );

    let paths: Vec<(&str, Vec<PathStep>)> = vec![
        ("root", vec![]),
        ("after_check", vec![PathStep::Action { index: 0 }]),
        (
            "after_check_bet",
            vec![PathStep::Action { index: 0 }, PathStep::Action { index: 1 }],
        ),
        (
            "turn_card",
            vec![
                PathStep::Action { index: 0 },
                PathStep::Action { index: 0 },
                PathStep::Action { index: 0 },
                PathStep::Card {
                    card: "5d".to_string(),
                },
            ],
        ),
    ];

    for storage in [Storage::F32, Storage::Compressed] {
        for use_iso in [true, false] {
            let mut solver = MwSolver::new(Arc::clone(&spot), storage);
            solver.use_isomorphism = use_iso;
            for _ in 0..2 {
                solver.iterate();
            }
            if use_iso {
                solver.ensure_symmetric();
            }
            // Also verify locked strategy nodes when !use_iso.
            if !use_iso && storage == Storage::F32 {
                let n0 = &spot.tree.nodes[0];
                let na = n0.num_children as usize;
                let nh = spot.hands[n0.player as usize].len();
                let mut lock = vec![0f32; na * nh];
                for i in 0..nh {
                    lock[i] = 0.7;
                    lock[nh + i] = 0.3;
                }
                solver.locks.insert(0, lock);
            }

            for (label, path) in &paths {
                let (idx, reach, dealt) = query::walk(&solver, path).unwrap();
                let node = &spot.tree.nodes[idx as usize];
                let player = node.player as usize;
                let na = node.num_children as usize;
                let nh = spot.hands[player].len();
                let rr = [&reach[0][..], &reach[1][..], &reach[2][..]];

                let mut mass_all = vec![0f32; nh];
                compatible_mass(&spot, player, rr, &mut mass_all);
                let nv = query::node_view(&solver, path).unwrap();
                let nv_hands = &nv.players[player].hands;

                for best_response in [false, true] {
                    let mut full_cfvs = Vec::with_capacity(na);
                    for a in 0..na {
                        full_cfvs.push(solver.node_values(
                            spot.tree.child(node, a),
                            player,
                            rr,
                            dealt,
                            best_response,
                        ));
                    }
                    // Check every unblocked hand in the acting player's range (all suit classes).
                    for hi in 0..nh {
                        if reach[player][hi] == 0.0 {
                            continue;
                        }
                        let h = &spot.hands[player][hi];
                        let m_one = compatible_mass_for_hand(&spot, player, hi, rr);
                        assert!(
                            (m_one - mass_all[hi]).abs() <= 1e-5,
                            "mass mismatch ({storage:?} iso={use_iso} {label} hi={hi}): {m_one} vs {}",
                            mass_all[hi]
                        );
                        for (a, full_cfv) in full_cfvs.iter().enumerate() {
                            let one = solver.node_value_for_hand(
                                spot.tree.child(node, a),
                                player,
                                hi,
                                rr,
                                dealt,
                                best_response,
                            );
                            let full = full_cfv[hi];
                            if mass_all[hi] > 0.0 {
                                let ev_one = one as f64 / mass_all[hi] as f64;
                                let ev_full = full as f64 / mass_all[hi] as f64;
                                assert!(
                                    (ev_one - ev_full).abs() < 1e-5,
                                    "EV mismatch ({storage:?} iso={use_iso} br={best_response} {label} hi={hi} a={a}): {ev_one} vs {ev_full}"
                                );
                            } else {
                                assert!(
                                    (one - full).abs() < 1e-5,
                                    "zero-mass cfv mismatch: {one} vs {full}"
                                );
                            }
                        }
                        if !best_response && hi % 5 == 0 {
                            let hv = query::hand_view(&solver, path, h.c2, h.c1).unwrap();
                            assert_eq!(hv.hand_idx, hi);
                            assert_eq!(hv.player, player);
                            assert_eq!(hv.actions.len(), na);
                            assert!((hv.valid - nv_hands[hi].valid).abs() < 1e-5);
                            assert!((hv.reach - nv_hands[hi].reach).abs() < 1e-6);
                            let ref_strat = nv_hands[hi].strategy.as_ref().unwrap();
                            let ref_evs = nv_hands[hi].evs.as_ref().unwrap();
                            for a in 0..na {
                                assert!(
                                    (hv.strategy[a] - ref_strat[a]).abs() < 1e-6,
                                    "strategy mismatch: {} vs {}",
                                    hv.strategy[a],
                                    ref_strat[a]
                                );
                                match (hv.evs[a], ref_evs[a]) {
                                    (Some(x), Some(y)) => assert!(
                                        (x - y).abs() < 1e-5,
                                        "hand_view ev mismatch ({storage:?} iso={use_iso} {label} hi={hi} a={a}): {x} vs {y}"
                                    ),
                                    (None, None) => {}
                                    other => panic!("hand_view ev Option mismatch: {other:?}"),
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn sparse_incremental_eval_matches_brute_force_and_single_hand_strict() {
    use super::eval::{terminal_cfv, terminal_cfv_brute, terminal_cfv_for_hand};
    use crate::icm::bounty::Bounties;
    use crate::icm::postflop::PostflopIcm;

    // Asymmetric stacks create side pots so live players exercise both
    // `need_hi` (opponents above) and `need_lo` (opponents below), while
    // folded players exercise `p_folded` order terms.
    let mut c = cfg(
        "Ks9d4c7h",
        [
            "AA,KK,QQ,JJ,TT,AKs,AQs,KQs,QJs,98s,AKo",
            "KK,QQ,JJ,TT,99,AQs,AJs,KJs,QTs,87s,AQo",
            "QQ,JJ,TT,99,88,AJs,ATs,KTs,J9s,76s,KQo",
        ],
        10.0,
        [12.0, 25.0, 18.0],
        "a",
        "a",
    );
    c.tree.icm = Some(PostflopIcm {
        payouts: vec![50.0, 30.0, 20.0],
        behind: None,
        others: vec![22.0],
        field_groups: Vec::new(),
        bounties: Some(Bounties {
            start: 5.0,
            seats: vec![6.0, 8.0, 5.0],
            elsewhere: 10.0,
            paid: 0.5,
        }),
    });
    let spot = MwSpot::new(c).unwrap();
    let mut terms = Vec::new();
    let mut budget = 24;
    collect_terminals(&spot, 0, Dealt::default(), &mut terms, &mut budget);
    assert!(terms.len() > 10);

    let mut rng = Rng(0x5A17_BEEF);
    let mut saw_showdown_live = false;
    let mut saw_showdown_folded = false;
    let mut saw_fold = false;

    for (ti, (idx, dealt)) in terms.into_iter().enumerate() {
        let node = &spot.tree.nodes[idx as usize];
        let mut dm = 0u64;
        for &card in dealt.as_slice() {
            dm |= 1u64 << card;
        }
        // Vary sparsity across terminals: dense, 50% sparse, ~15% sparse, and single-hand.
        let keep_prob = match ti % 4 {
            0 => 1.0f32,
            1 => 0.5,
            2 => 0.15,
            _ => 0.05,
        };
        let reach: [Vec<f32>; 3] = std::array::from_fn(|o| {
            let mut v: Vec<f32> = spot.hands[o]
                .iter()
                .map(|h| {
                    if h.mask & dm != 0 || rng.f() > keep_prob {
                        0.0
                    } else {
                        rng.f()
                    }
                })
                .collect();
            // Ensure at least one unblocked hand has positive reach when testing sparse cases.
            if ti % 4 == 3 && v.iter().all(|&x| x == 0.0) {
                if let Some((j, _)) = spot.hands[o]
                    .iter()
                    .enumerate()
                    .find(|(_, h)| h.mask & dm == 0)
                {
                    v[j] = 0.75;
                }
            }
            v
        });
        let rr = [&reach[0][..], &reach[1][..], &reach[2][..]];
        for p in 0..3 {
            if node.kind == KIND_TERM_SHOWDOWN {
                if node.live & (1 << p) != 0 {
                    saw_showdown_live = true;
                } else {
                    saw_showdown_folded = true;
                }
            } else {
                saw_fold = true;
            }
            let mut got = vec![0f32; spot.hands[p].len()];
            terminal_cfv(&spot, node, dealt.as_slice(), p, rr, &mut got);
            let want = terminal_cfv_brute(&spot, node, dealt.as_slice(), p, rr);
            for (i, h) in spot.hands[p].iter().enumerate() {
                if h.mask & dm != 0 {
                    continue;
                }
                let tol = 1e-5 * (1.0 + want[i].abs());
                assert!(
                    (got[i] as f64 - want[i]).abs() < tol,
                    "strict brute mismatch node={idx} kind={} live={:b} p={p} hand={i}: got={} want={}",
                    node.kind,
                    node.live,
                    got[i],
                    want[i]
                );
                if i % 7 == 0 {
                    let single = terminal_cfv_for_hand(&spot, node, dealt.as_slice(), p, i, rr);
                    assert!(
                        (got[i] - single).abs() < tol as f32,
                        "single-hand mismatch node={idx} p={p} hand={i}: vec={} single={}",
                        got[i],
                        single
                    );
                }
            }
        }
    }
    assert!(saw_showdown_live && saw_showdown_folded && saw_fold);
}

#[test]
fn fused_exploitability_matches_separate_traversals_exact() {
    use crate::icm::bounty::Bounties;
    use crate::icm::postflop::PostflopIcm;

    let mut c = cfg(
        "AhKhQh2h",
        [
            "AA,KK,QQ,JJ,AKs,QJs,98s",
            "KK,QQ,JJ,TT,AQs,KJs,87s",
            "QQ,JJ,TT,99,AJs,QTs,76s",
        ],
        10.0,
        [20.0, 25.0, 15.0],
        "50,a",
        "a",
    );
    c.tree.icm = Some(PostflopIcm {
        payouts: vec![50.0, 30.0, 20.0],
        behind: None,
        others: vec![20.0],
        field_groups: Vec::new(),
        bounties: Some(Bounties {
            start: 5.0,
            seats: vec![5.0, 7.5, 6.0],
            elsewhere: 10.0,
            paid: 0.5,
        }),
    });
    let spot = Arc::new(MwSpot::new(c).unwrap());
    assert!(spot.suit_perms.len() > 1);

    for storage in [Storage::F32, Storage::Compressed] {
        let mut s = MwSolver::new(Arc::clone(&spot), storage);
        for _ in 0..4 {
            s.iterate();
        }
        // Also test with a root lock so both free and locked branches of eval_both_into run.
        let n0 = &spot.tree.nodes[0];
        let na = n0.num_children as usize;
        let nh = spot.hands[n0.player as usize].len();
        let mut lock = vec![0f32; na * nh];
        for i in 0..nh {
            lock[i] = 0.6;
            lock[nh + i] = 0.4;
        }
        s.locks.insert(0, lock);

        let (evs, gaps) = s.exploitability();
        let w = &spot.weights;
        let reach = [&w[0][..], &w[1][..], &w[2][..]];
        let denom = spot.root_triple_mass();
        for p in 0..3 {
            let dot = |v: &[f32]| {
                w[p].iter()
                    .zip(v)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>()
                    / denom
            };
            let br = dot(&s.node_values(0, p, reach, Dealt::default(), true));
            let ev = dot(&s.node_values(0, p, reach, Dealt::default(), false));
            let gap = (br - ev).max(0.0);
            assert!(
                (ev - evs[p]).abs() < 1e-6,
                "{storage:?} p={p} ev mismatch: fused={} sep={ev}",
                evs[p]
            );
            assert!(
                (gap - gaps[p]).abs() < 1e-6,
                "{storage:?} p={p} gap mismatch: fused={} sep={gap}",
                gaps[p]
            );
        }
    }
}

#[test]
fn zero_reach_cfr_skip_matches_full_traversal() {
    use crate::icm::bounty::Bounties;
    use crate::icm::postflop::PostflopIcm;

    let mut c = cfg(
        "Ks9d4c7h",
        ["AA,KK,QQ,AKs,QJs", "JJ,TT,99,AQs,KJs", "88,77,AJs,QTs,98s"],
        10.0,
        [20.0, 25.0, 15.0],
        "50,a",
        "a",
    );
    c.tree.icm = Some(PostflopIcm {
        payouts: vec![50.0, 30.0, 20.0],
        behind: None,
        others: vec![20.0],
        field_groups: Vec::new(),
        bounties: Some(Bounties {
            start: 5.0,
            seats: vec![5.0, 7.5, 6.0],
            elsewhere: 10.0,
            paid: 0.5,
        }),
    });
    let spot = Arc::new(MwSpot::new(c).unwrap());
    let n0 = &spot.tree.nodes[0];
    let na0 = n0.num_children as usize;
    let nh0 = spot.hands[n0.player as usize].len();
    assert!(na0 >= 3);

    // Lock root player 0 to put exact 0.0 on action 1 and action 2 in `s_zero`
    // (forcing `cfr_zero_opp` and `subtree_actors` skip for players 1 and 2),
    // and compare against `s_eps` where action 1 & 2 get 1e-20 (forcing full
    // `cfr` traversal with negligible ~1e-18 CFVs).
    let mut lock_zero = vec![0f32; na0 * nh0];
    let mut lock_eps = vec![0f32; na0 * nh0];
    let eps = 1e-20f32;
    for i in 0..nh0 {
        lock_zero[i] = 1.0;
        lock_eps[i] = 1.0 - 2.0 * eps;
        lock_eps[nh0 + i] = eps;
        lock_eps[2 * nh0 + i] = eps;
    }

    for (storage, algo) in [
        (Storage::F32, Algorithm::Dcfr),
        (Storage::F32, Algorithm::PcfrPlus),
        (Storage::Compressed, Algorithm::Dcfr),
        (Storage::Compressed, Algorithm::PcfrPlus),
    ] {
        let mut s_zero = MwSolver::new(Arc::clone(&spot), storage);
        let mut s_eps = MwSolver::new(Arc::clone(&spot), storage);
        s_zero.algo = algo;
        s_eps.algo = algo;
        // Warm up 3 iterations unlocked so every subtree has O(1) regrets
        // before locking player 0 to 0.0 vs 1e-20 (avoiding scale-invariant
        // regret-matching flips at exact zero regret).
        for _ in 0..3 {
            s_zero.iterate();
            s_eps.iterate();
        }
        s_zero.locks.insert(0, lock_zero.clone());
        s_eps.locks.insert(0, lock_eps.clone());

        for _ in 0..5 {
            s_zero.iterate();
            s_eps.iterate();
        }
        let (ev_z, gap_z) = s_zero.exploitability();
        let (ev_e, gap_e) = s_eps.exploitability();
        for p in 0..3 {
            assert!(
                (ev_z[p] - ev_e[p]).abs() < 1e-5,
                "{storage:?} {algo:?} p={p} EV mismatch: {} vs {}",
                ev_z[p],
                ev_e[p]
            );
            assert!(
                (gap_z[p] - gap_e[p]).abs() < 1e-5,
                "{storage:?} {algo:?} p={p} gap mismatch: {} vs {}",
                gap_z[p],
                gap_e[p]
            );
        }
        // Check that action nodes inside the zero-reach subtrees still received
        // identical strategy-sum updates and regret discounts!
        // (For Compressed i16, skip nodes whose regret block had scale == 0.0,
        // where a 1e-20 perturbation in `s_eps` rescales the entire i16 block.)
        for (ni, node) in spot.tree.nodes.iter().enumerate() {
            if node.kind == KIND_ACTION && ni != 0 {
                if storage == Storage::Compressed {
                    let act = node.player as usize;
                    if let crate::store::Store::I16 { scale, .. } = &s_zero.regrets[act] {
                        if unsafe { scale.read_at(ni) } == 0.0 {
                            continue;
                        }
                    }
                }
                let sz = s_zero.average_strategy(ni as u32);
                let se = s_eps.average_strategy(ni as u32);
                for (a, b) in sz.iter().zip(&se) {
                    assert!(
                        (a - b).abs() < 1e-5,
                        "{storage:?} {algo:?} node {ni} strat mismatch: {a} vs {b}"
                    );
                }
            }
        }
    }
}
