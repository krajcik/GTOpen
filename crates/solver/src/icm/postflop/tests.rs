//! Postflop ICM: winner-take-all is chip EV, and a bubble river jam spot
//! solves to tighter calls than chip EV.
use std::sync::Arc;

use super::*;
use crate::{
    cfr::Solver,
    game::{Spot, SpotConfig},
    tree::{BetSize, StreetSizing, TreeConfig, KIND_TERM_FOLD, KIND_TERM_SHOWDOWN},
};

fn sizing(bet: &[f64], raise: &[f64]) -> [StreetSizing; 3] {
    let s = StreetSizing {
        bet: bet.iter().map(|&p| BetSize::PotPct(p)).collect(),
        raise: raise.iter().map(|&p| BetSize::PotPct(p)).collect(),
        donk: vec![],
    };
    [s.clone(), s.clone(), s]
}

fn spot(board: &str, oop: &str, ip: &str, tree: TreeConfig) -> Arc<Spot> {
    Arc::new(
        Spot::new(SpotConfig {
            board: board.into(),
            range_oop: oop.into(),
            range_ip: ip.into(),
            tree,
        })
        .unwrap(),
    )
}

#[test]
fn winner_take_all_pays_chips() {
    let tree = TreeConfig {
        starting_pot: 12.0,
        effective_stack: 30.0,
        oop: sizing(&[50.0], &[100.0]),
        ip: sizing(&[33.0, 75.0], &[100.0]),
        add_allin: true,
        max_raises: 2,
        icm: Some(PostflopIcm {
            payouts: vec![100.0],
            behind: Some(vec![30.0, 47.5]),
            others: vec![20.0, 15.0],
            field_groups: vec![FieldGroup {
                stack: 25.0,
                count: 4,
            }],
            bounties: None,
        }),
        ..TreeConfig::default()
    };
    let s = spot("Ks7d2c4h", "AA,KQ,76s", "QQ,AK,98s", tree);
    let icm = s.icm.as_ref().unwrap();
    let (mut folds, mut shows) = (0, 0);
    for (ni, node) in s.tree.nodes.iter().enumerate() {
        let close = |a: f32, b: f64| {
            assert!(
                (a as f64 - b).abs() < 1e-4,
                "node {ni}: icm {a} vs chips {b}"
            )
        };
        match node.kind {
            KIND_TERM_FOLD => {
                folds += 1;
                for p in 0..2 {
                    let chips = if node.player as usize == p {
                        node.t_lose
                    } else {
                        node.t_win
                    };
                    close(s.fold_payoff(ni as u32, node, p), chips);
                }
            }
            KIND_TERM_SHOWDOWN => {
                shows += 1;
                for p in 0..2 {
                    let (w, l, t) = s.showdown_payoffs(ni as u32, node, p);
                    close(w, node.t_win);
                    close(l, node.t_lose);
                    close(t, node.t_tie);
                }
            }
            _ => {}
        }
    }
    assert!(folds > 3 && shows > 3, "{folds} folds, {shows} showdowns");
    // Bigger stacks hold more of a winner-take-all prize.
    assert!(icm.start_equity[1] > icm.start_equity[0]);
}

#[test]
fn bad_icm_configs_are_rejected() {
    let base = PostflopIcm {
        payouts: vec![50.0, 30.0, 20.0],
        behind: None,
        others: vec![10.0],
        field_groups: vec![],
        bounties: None,
    };
    assert!(base.validate(2, 20.0, 0.0).is_ok());
    assert!(base.validate(2, 20.0, 0.05).is_err());
    let short = PostflopIcm {
        behind: Some(vec![20.0, 15.0]),
        ..base.clone()
    };
    assert!(short.validate(2, 20.0, 0.0).is_err());
    let negative = PostflopIcm {
        payouts: vec![50.0, -1.0],
        ..base.clone()
    };
    assert!(negative.validate(2, 20.0, 0.0).is_err());
    let empty = PostflopIcm {
        others: vec![0.0],
        ..base
    };
    assert!(empty.validate(2, 20.0, 0.0).is_err());
}

/// IP's chance of calling OOP's river jam with its range, and the solve's
/// exploitability.
fn jam_call_rate(icm: Option<PostflopIcm>) -> (f64, f64) {
    let tree = TreeConfig {
        starting_pot: 10.0,
        effective_stack: 20.0,
        oop: sizing(&[], &[]),
        ip: sizing(&[], &[]),
        add_allin: true,
        icm,
        ..TreeConfig::default()
    };
    let s = spot(
        "AsKd7c4h2s",
        "AA,KK,77,QJs,JTs,T9s,98s,65s",
        "AQ,AJ,AT,KQ",
        tree,
    );
    let mut solver = Solver::new(s.clone());
    for _ in 0..1500 {
        solver.iterate();
    }
    let expl = solver.exploitability();
    // Root: OOP checks or jams; IP then calls or folds the jam.
    let tree = &s.tree;
    let root = &tree.nodes[0];
    let jam = (0..root.num_children as usize)
        .find(|&a| {
            matches!(
                tree.actions[root.actions_start as usize + a],
                crate::tree::Action::Bet(_)
            )
        })
        .unwrap();
    let facing = &tree.nodes[tree.children[root.children_start as usize + jam] as usize];
    let call = (0..facing.num_children as usize)
        .find(|&a| {
            matches!(
                tree.actions[facing.actions_start as usize + a],
                crate::tree::Action::Call(_)
            )
        })
        .unwrap();
    let nh = s.hands[1].len();
    let mut sigma = vec![0f32; facing.num_children as usize * nh];
    solver.solved_strategy_into(facing, &mut sigma);
    let (mut called, mut mass) = (0f64, 0f64);
    for (i, h) in s.hands[1].iter().enumerate() {
        called += h.weight as f64 * sigma[call * nh + i] as f64;
        mass += h.weight as f64;
    }
    (called / mass, expl)
}

#[test]
fn bubble_calls_tighter_than_chips() {
    let (chips, chip_expl) = jam_call_rate(None);
    // Three left, two paid, the third player covers neither: losing the
    // all-in busts on the bubble.
    let bubble = PostflopIcm {
        payouts: vec![50.0, 50.0],
        behind: None,
        others: vec![30.0],
        field_groups: vec![],
        bounties: None,
    };
    let (icm, icm_expl) = jam_call_rate(Some(bubble));
    eprintln!("call rate vs river jam: chips {chips:.3} (expl {chip_expl:.4}), bubble {icm:.3} (expl {icm_expl:.4})");
    assert!(
        icm_expl.is_finite() && icm_expl < 0.05,
        "bubble exploitability {icm_expl}"
    );
    assert!(
        icm < chips - 0.05,
        "bubble call rate {icm} vs chips {chips}"
    );
}

#[test]
fn icm_saves_round_trip_under_their_own_magic() {
    let tree = TreeConfig {
        starting_pot: 10.0,
        effective_stack: 20.0,
        oop: sizing(&[], &[]),
        ip: sizing(&[], &[]),
        add_allin: true,
        icm: Some(PostflopIcm {
            payouts: vec![50.0, 50.0],
            behind: Some(vec![20.0, 26.0]),
            others: vec![30.0],
            field_groups: vec![],
            bounties: None,
        }),
        ..TreeConfig::default()
    };
    let s = spot("AsKd7c4h2s", "AA,KK,QJs", "AQ,KQ", tree);
    let mut solver = Solver::new(s.clone());
    for _ in 0..20 {
        solver.iterate();
    }
    let dir = std::env::temp_dir().join(format!("gtopen-icm-save-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("icm.gto");
    let path = path.to_str().unwrap();
    solver.save(path).unwrap();
    assert!(std::fs::read(path).unwrap().starts_with(b"GTOSOLVE3\n"));
    let back = Solver::load(path).unwrap();
    assert_eq!(back.spot.config.tree.icm, s.config.tree.icm);
    assert!((back.exploitability() - solver.exploitability()).abs() < 1e-9);
    std::fs::remove_dir_all(&dir).ok();
}

/// A river jam between the short stack and the player who covers it, every
/// payoff counted by hand: the prizes, the bounty taken, what goes on the
/// winner's own head and a split pot, which knocks nobody out.
#[test]
fn a_bounty_goes_to_whoever_wins_the_stack() {
    let (pot, short, deep, field) = (10.0, 20.0, 32.0, 28.0);
    let payouts = vec![50.0, 30.0, 20.0];
    let bounties = Bounties {
        start: 0.0,
        seats: vec![12.0, 6.0],
        elsewhere: 4.0,
        paid: 0.5,
    };
    let s = spot(
        "AsKd7c4h2s",
        "AA,KK,QJs",
        "AQ,KQ",
        TreeConfig {
            starting_pot: pot,
            effective_stack: short,
            oop: sizing(&[50.0], &[]),
            ip: sizing(&[], &[]),
            add_allin: true,
            icm: Some(PostflopIcm {
                payouts: payouts.clone(),
                behind: Some(vec![short, deep]),
                others: vec![field],
                field_groups: vec![],
                bounties: Some(bounties),
            }),
            ..TreeConfig::default()
        },
    );
    let icm = s.icm.as_ref().unwrap();
    let (chips, pool) = (pot + short + deep + field, 22.0);
    let scale = chips / (100.0 + pool);
    assert!((icm.scale - scale).abs() < 1e-12);
    let root = [short + pot / 2.0, deep + pot / 2.0];
    let prize = |stacks: [f64; 2], p: usize| {
        icm_after_hand(
            &root,
            &stacks,
            &[Group {
                stack: field,
                count: 1,
            }],
            &payouts,
        )
        .0[p]
    };
    let worth = |stacks: [f64; 2], cash: [f64; 2], p: usize| {
        let left = pool - cash[0] - cash[1];
        prize(stacks, p) + cash[p] + left * stacks[p] / chips
    };
    let change = |stacks, cash, p| (worth(stacks, cash, p) - worth(root, [0.0; 2], p)) * scale;
    let (mut jams, mut small, mut folds) = (0, 0, 0);
    for (ni, node) in s.tree.nodes.iter().enumerate() {
        let put = node.put;
        let won = |w: usize| {
            let mut x = [root[0] - put[0], root[1] - put[1]];
            x[w] += put[0] + put[1];
            x
        };
        let near = |a: f32, b: f64| assert!((a as f64 - b).abs() < 1e-5, "node {ni}: {a} vs {b}");
        match node.kind {
            KIND_TERM_SHOWDOWN => {
                let all_in = put[0] > root[0] - 1e-9;
                // OOP is the short stack: only its bounty can be taken
                let oop_out = if all_in { [0.0, 6.0] } else { [0.0; 2] };
                for p in 0..2 {
                    let (w, l, t) = s.showdown_payoffs(ni as u32, node, p);
                    let of = |winner: usize| {
                        change(won(winner), if winner == 1 { oop_out } else { [0.0; 2] }, p)
                    };
                    near(w, of(p));
                    near(l, of(1 - p));
                    near(t, 0.0);
                }
                if all_in {
                    jams += 1
                } else {
                    small += 1
                }
            }
            KIND_TERM_FOLD => {
                folds += 1;
                for p in 0..2 {
                    let w = 1 - node.player as usize;
                    near(
                        s.fold_payoff(ni as u32, node, p),
                        change(won(w), [0.0; 2], p),
                    );
                }
            }
            _ => {}
        }
    }
    assert!(jams > 0 && small > 0 && folds > 0, "{jams} {small} {folds}");
}

/// A player who covers a river jam needs less equity to call it when the
/// jammer has a bounty, and the game still solves. (How often they call
/// barely moves: that is set by what the jammer's bluffs risk.)
#[test]
fn a_bounty_lowers_the_price_of_calling_a_jam() {
    let icm = |bounties: Option<Bounties>| PostflopIcm {
        payouts: vec![50.0, 30.0, 20.0],
        behind: Some(vec![20.0, 32.0]),
        others: vec![28.0],
        field_groups: vec![],
        bounties,
    };
    let bounties = Bounties {
        start: 0.0,
        seats: vec![30.0, 10.0],
        elsewhere: 10.0,
        paid: 0.5,
    };
    // the caller has 32 behind of a pot of 10, and the jam is for 20
    let price = |icm: &PostflopIcm| {
        let p = IcmPricer::new(icm, vec![25.0, 37.0]);
        let ip = |oop: f64, ip: f64| p.value_heads_up([oop, ip])[1];
        let (fold, win, lose) = (ip(30.0, 32.0), ip(0.0, 62.0), ip(50.0, 12.0));
        (fold - lose) / (win - lose)
    };
    let (without, with) = (price(&icm(None)), price(&icm(Some(bounties.clone()))));
    eprintln!("equity needed to call: payouts {without:.3}, with bounties {with:.3}");
    assert!(with < without - 0.05, "{with} vs {without}");
    let (called, expl) = jam_call_rate(Some(icm(Some(bounties))));
    assert!(expl.is_finite() && expl < 0.05, "exploitability {expl}");
    assert!(called > 0.0 && called < 1.0, "{called}");
}

#[test]
fn flop_prices_are_chips_for_one_prize_and_show_the_bounty() {
    let mut icm = PostflopIcm {
        payouts: vec![100.0],
        behind: Some(vec![17.5, 24.0]),
        others: vec![20.0, 38.5],
        field_groups: vec![],
        bounties: None,
    };
    let (pot, stack) = (5.0, 17.5);
    for p in icm.flop_prices(pot, stack) {
        let want = [2.5, -2.5, 20.0, -20.0, 2.5 + 0.999 * 17.5];
        for (got, want) in p.iter().zip(want) {
            assert!((got - want).abs() < 1e-9, "{got} for {want}");
        }
    }
    // the short player can be knocked out, the deep one keeps 6.5 bb
    let heads = [10.0, 30.0];
    icm.payouts = vec![50.0, 30.0, 20.0];
    icm.bounties = Some(Bounties {
        start: 0.0,
        seats: heads.to_vec(),
        elsewhere: 60.0,
        paid: 1.0,
    });
    let chips = 17.5 + 24.0 + 5.0 + 20.0 + 38.5;
    let scale = chips / (100.0 + 100.0);
    let [short, deep] = icm.flop_prices(pot, stack);
    let jump = |p: [f64; 5]| (p[2] - p[4]) / scale;
    assert!(jump(short).abs() < 0.5, "nobody is out: {}", jump(short));
    let less_shared = heads[0] * (24.0 + 2.5 + 20.0) / chips;
    assert!(
        (jump(deep) - (heads[0] - less_shared)).abs() < 0.5,
        "the bounty, less its share by chips: {}",
        jump(deep)
    );
}

/// Regression for the PKO 1-live-chip coverage blocker (`wiki/pko-one-chip.md`):
/// OOP has 1 chip (or 1/40000 BB) behind after IP calls all-in — OOP is NOT
/// busted and awards NO bounty. Verifies all 24 HU combinations (d = 0,1,2,3,10,100
/// × 50%/54% × chips/BB) via `IcmPricer` (both `knocked_out` mask and `value`)
/// and `Solver::node_view` after 100 DCFR iterations.
#[test]
fn one_live_chip_preserves_bounty_hu_chips_and_bb() {
    use crate::query::{LockMode, PathStep};

    const PAYOUTS: [f64; 8] = [
        3288.23, 3280.08, 2496.92, 1902.47, 1453.45, 1114.26, 858.02, 664.45,
    ];
    // Independent exact-rational references from wiki/pko-one-chip.md (total 5,800,000 chips):
    // (d, delta_50pct, delta_54pct)
    const REFS: [(f64, f64, f64); 6] = [
        (0.0, 103.18766354, 262.85294342),
        (1.0, -139.26927846, 0.99944203),
        (2.0, -139.26932390, 0.99938891),
        (3.0, -139.26936933, 0.99933579),
        (10.0, -139.26968741, 0.99896397),
        (100.0, -139.27377710, 0.99418328),
    ];
    let mut max_err = 0.0f64;

    for div in [1.0f64, 40_000.0f64] {
        let pot = 100_000.0 / div;
        let eff = 600_000.0 / div;
        for &(d, want_50, want_54) in &REFS {
            let icm = PostflopIcm {
                payouts: PAYOUTS.to_vec(),
                behind: Some(vec![(600_000.0 + d) / div, eff]),
                others: vec![
                    490_000.0 / div,
                    610_000.0 / div,
                    660_000.0 / div,
                    720_000.0 / div,
                    900_000.0 / div,
                    (1_120_000.0 - d) / div,
                ],
                field_groups: vec![],
                bounties: Some(Bounties {
                    start: 0.0,
                    seats: vec![1250.0, 700.0],
                    elsewhere: 5800.0,
                    paid: 0.5,
                }),
            };
            let reference = vec![(650_000.0 + d) / div, 650_000.0 / div];
            let pricer = IcmPricer::new(&icm, reference);

            // Check knocked_out mask explicitly on all three outcomes:
            let s_fold = [(700_000.0 + d) / div, 600_000.0 / div];
            let s_win = [d / div, 1_300_000.0 / div];
            let s_lose = [(1_300_000.0 + d) / div, 0.0];
            assert_eq!(pricer.knocked_out(&s_fold), 0, "fold mask div={div} d={d}");
            assert_eq!(
                pricer.knocked_out(&s_win),
                if d == 0.0 { 0b01 } else { 0 },
                "win mask div={div} d={d}"
            );
            assert_eq!(
                pricer.knocked_out(&s_lose),
                0b10,
                "lose mask div={div} d={d}"
            );

            // Check exact prize values via value_heads_up:
            let ip_prize =
                |s: [f64; 2]| pricer.value_heads_up(s)[1] / pricer.scale + pricer.start_equity()[1];
            let v_fold = ip_prize(s_fold);
            let v_win = ip_prize(s_win);
            let v_lose = ip_prize(s_lose);
            if d == 1.0 {
                assert!((v_fold - 2557.07828453).abs() < 1e-4, "Vfold={v_fold}");
                assert!((v_win - 4171.16801215).abs() < 1e-4, "Vwin={v_win}");
                assert!((v_lose - 664.45).abs() < 1e-6, "Vlose={v_lose}");
            }
            for (p_win, want) in [(0.50, want_50), (0.54, want_54)] {
                let delta = p_win * v_win + (1.0 - p_win) * v_lose - v_fold;
                let err = (delta - want).abs();
                max_err = max_err.max(err);
                assert!(
                    err < 1e-3,
                    "HU IcmPricer div={div} d={d} p={p_win}: got {delta:.6} vs {want:.6}"
                );
            }

            // Full Solver::node_view (100 DCFR iterations) on d = 0, 1, 2 for both 50% and 54%:
            if d <= 2.0 {
                for (oop_range, want, expect_call) in [
                    ("8s3c:0.5,KdKc:0.5", want_50, d == 0.0),
                    ("8s3c:0.54,KdKc:0.46", want_54, true),
                ] {
                    let s_river = StreetSizing {
                        bet: vec![BetSize::AllIn],
                        raise: vec![],
                        donk: vec![],
                    };
                    let sp = spot(
                        "Jh9d4h2s2c",
                        oop_range,
                        "AsJc",
                        TreeConfig {
                            starting_pot: pot,
                            effective_stack: eff,
                            rake_pct: 0.0,
                            rake_cap: 0.0,
                            oop: [s_river.clone(), s_river.clone(), s_river.clone()],
                            ip: [s_river.clone(), s_river.clone(), s_river],
                            add_allin: true,
                            max_raises: 1,
                            allin_threshold: 0.0,
                            icm: Some(icm.clone()),
                            ..TreeConfig::default()
                        },
                    );
                    let mut solver = Solver::new(sp);
                    solver
                        .lock_node(
                            &[],
                            LockMode::Range {
                                freqs: vec![0.0, 1.0],
                            },
                            "oop_jam".into(),
                        )
                        .unwrap();
                    for _ in 0..100 {
                        solver.iterate();
                    }
                    let nv = solver.node_view(&[PathStep::Action { index: 1 }]).unwrap();
                    let hand = &nv.players[1].hands[0];
                    let evs = hand.evs.as_ref().unwrap();
                    let ev_fold = evs[0].unwrap() as f64;
                    let ev_call = evs[1].unwrap() as f64;
                    let delta_prize = (ev_call - ev_fold) / pricer.scale;
                    assert!(
                        (delta_prize - want).abs() < 0.01,
                        "Solver div={div} d={d} range={oop_range}: got {delta_prize:.5} vs {want:.5}"
                    );
                    let call_freq = hand.strategy.as_ref().unwrap()[1];
                    if expect_call {
                        assert!(
                            call_freq > 0.95,
                            "Solver div={div} d={d} range={oop_range}: expected call > 0.95, got {call_freq}"
                        );
                    } else {
                        assert!(
                            call_freq < 0.05,
                            "Solver div={div} d={d} range={oop_range}: expected fold (call < 0.05), got {call_freq}"
                        );
                    }
                }
            }
        }
    }
    eprintln!("HU 24-check max_err = {max_err:.8}");
}

/// Regression for 3-way side pot 1-live-chip coverage (`wiki/pko-one-chip.md`):
/// Verifies all 56 checks (d = 0,1,2,3,4,8,100 × 4 hand orders × chips/BB) via
/// `MwIcm::values`, plus a non-divisible-by-3 pot (`100_000`) proving `f32`
/// truncation residuals never falsely save a truly busted `d = 0` player while
/// a live 1-chip remainder or uncalled 1-chip return keeps the player alive.
#[test]
fn one_live_chip_preserves_bounty_three_way_side_pot_56_checks() {
    use crate::cards::parse_cards;
    use crate::multiway::{
        icm::{MwIcm, Priced},
        tree::{MwTreeBuilder, MwTreeConfig, KIND_TERM_SHOWDOWN},
    };
    use crate::tree::BetSize as B;

    const PAYOUTS: [f64; 8] = [
        3288.23, 3280.08, 2496.92, 1902.47, 1453.45, 1114.26, 858.02, 664.45,
    ];
    // Independent exact-rational references for player B (seat 1) after hand:
    // (d, [C>B>A, B>C>A, B=C>A, A=B=C])
    const REFS: [(f64, [f64; 4]); 7] = [
        (
            0.0,
            [3241.30353764, 5609.70658026, 4334.85989504, 2712.53138277],
        ),
        (
            1.0,
            [2680.95828732, 5159.27533036, 3829.47169243, 2712.53127949],
        ),
        (
            2.0,
            [2680.95786459, 5159.27511493, 3829.47142086, 2712.53117620],
        ),
        (
            3.0,
            [2680.95744185, 5159.27489951, 3829.47114928, 2712.53107292],
        ),
        (
            4.0,
            [2680.95701912, 5159.27468409, 3829.47087771, 2712.53096964],
        ),
        (
            8.0,
            [2680.95532822, 5159.27382241, 3829.46979143, 2712.53055651],
        ),
        (
            100.0,
            [2680.91644323, 5159.25400528, 3829.44480932, 2712.52105570],
        ),
    ];
    const ORDERS: [[i32; 3]; 4] = [
        [1, 2, 3], // C > B > A
        [1, 3, 2], // B > C > A
        [1, 2, 2], // B = C > A
        [2, 2, 2], // A = B = C
    ];

    let board = parse_cards("Jh9d4h2s2c").unwrap();
    let bmask: u64 = board.iter().fold(0, |m, &c| m | (1u64 << c));
    let mut max_err = 0.0f64;
    let mut checked = 0usize;

    for div in [1.0f64, 40_000.0f64] {
        let pot = 120_000.0 / div;
        for &(d, want_b) in &REFS {
            let icm = PostflopIcm {
                payouts: PAYOUTS.to_vec(),
                behind: Some(vec![
                    (600_000.0 + d) / div,
                    600_000.0 / div,
                    300_000.0 / div,
                ]),
                others: vec![
                    490_000.0 / div,
                    610_000.0 / div,
                    660_000.0 / div,
                    720_000.0 / div,
                    (1_700_000.0 - d) / div,
                ],
                field_groups: vec![],
                bounties: Some(Bounties {
                    start: 0.0,
                    seats: vec![1250.0, 700.0, 850.0],
                    elsewhere: 4950.0,
                    paid: 0.5,
                }),
            };
            let s_allin = StreetSizing {
                bet: vec![B::AllIn],
                raise: vec![B::AllIn],
                donk: vec![],
            };
            let mut tcfg = MwTreeConfig::uniform(pot, 600_000.0 / div, &[], &[]);
            tcfg.stacks = [(600_000.0 + d) / div, 600_000.0 / div, 300_000.0 / div];
            tcfg.sizing = [
                [s_allin.clone(), s_allin.clone(), s_allin.clone()],
                [s_allin.clone(), s_allin.clone(), s_allin.clone()],
                [s_allin.clone(), s_allin.clone(), s_allin],
            ];
            tcfg.max_raises = 2;
            tcfg.icm = Some(icm.clone());
            let tree = MwTreeBuilder::build(&tcfg, bmask, 2, [1, 1, 1], None).unwrap();
            let mw_icm = MwIcm::build(&tree, &icm);

            // Locate the 3-way all-in terminal (all 3 live, B put = 600k + share, C put = 300k + share).
            let share = pot / 3.0;
            let term = tree
                .nodes
                .iter()
                .enumerate()
                .find(|(ni, nd)| {
                    if nd.kind != KIND_TERM_SHOWDOWN || nd.live != 0b111 {
                        return false;
                    }
                    let ep = tree.exact_put(*ni as u32);
                    (ep[1] - (600_000.0 / div + share)).abs() < 1e-6
                        && (ep[2] - (300_000.0 / div + share)).abs() < 1e-6
                        && ep[0] >= (600_000.0 / div + share) - 1e-6
                })
                .map(|(_, nd)| nd)
                .expect("3-way all-in terminal");

            let mut cache = Priced::new();
            for (oi, &ord) in ORDERS.iter().enumerate() {
                let vals = mw_icm.values(term, ord, &mut cache);
                let got_b = vals[1] / mw_icm.scale() + mw_icm.start_equity()[1];
                let err = (got_b - want_b[oi]).abs();
                max_err = max_err.max(err);
                checked += 1;
                assert!(
                    err < 1e-4,
                    "3-way MwIcm div={div} d={d} order={oi}: got {got_b:.8} vs {:.8} (err={err:.8})",
                    want_b[oi]
                );
            }
        }
    }
    assert_eq!(checked, 56);
    eprintln!("3-way 56-check max_err = {max_err:.8}");

    // Non-divisible-by-3 pot (100_000 -> share = 33_333.3333...):
    // prove f32 truncation noise does NOT falsely save a truly busted d = 0 player
    // AND an uncalled 1-chip return at d = 1 still preserves A's survival and bounty.
    for div in [1.0f64, 40_000.0f64] {
        let pot = 100_000.0 / div;
        let eval_b_for = |d: f64| -> f64 {
            let icm = PostflopIcm {
                payouts: PAYOUTS.to_vec(),
                behind: Some(vec![
                    (600_000.0 + d) / div,
                    600_000.0 / div,
                    300_000.0 / div,
                ]),
                others: vec![
                    490_000.0 / div,
                    610_000.0 / div,
                    660_000.0 / div,
                    720_000.0 / div,
                    (1_720_000.0 - d) / div,
                ],
                field_groups: vec![],
                bounties: Some(Bounties {
                    start: 0.0,
                    seats: vec![1250.0, 700.0, 850.0],
                    elsewhere: 4950.0,
                    paid: 0.5,
                }),
            };
            let s_allin = StreetSizing {
                bet: vec![B::AllIn],
                raise: vec![B::AllIn],
                donk: vec![],
            };
            let mut tcfg = MwTreeConfig::uniform(pot, 600_000.0 / div, &[], &[]);
            tcfg.stacks = [(600_000.0 + d) / div, 600_000.0 / div, 300_000.0 / div];
            tcfg.sizing = [
                [s_allin.clone(), s_allin.clone(), s_allin.clone()],
                [s_allin.clone(), s_allin.clone(), s_allin.clone()],
                [s_allin.clone(), s_allin.clone(), s_allin],
            ];
            tcfg.max_raises = 2;
            tcfg.icm = Some(icm.clone());
            let tree = MwTreeBuilder::build(&tcfg, bmask, 2, [1, 1, 1], None).unwrap();
            let mw_icm = MwIcm::build(&tree, &icm);
            let share = pot / 3.0;
            let term = tree
                .nodes
                .iter()
                .enumerate()
                .find(|(ni, nd)| {
                    if nd.kind != KIND_TERM_SHOWDOWN || nd.live != 0b111 {
                        return false;
                    }
                    let ep = tree.exact_put(*ni as u32);
                    (ep[1] - (600_000.0 / div + share)).abs() < 1e-6
                        && (ep[2] - (300_000.0 / div + share)).abs() < 1e-6
                })
                .map(|(_, nd)| nd)
                .expect("3-way all-in terminal for pot=100k");
            let mut cache = Priced::new();
            let vals = mw_icm.values(term, [1, 2, 3], &mut cache);
            vals[1] / mw_icm.scale() + mw_icm.start_equity()[1]
        };
        let b_d0 = eval_b_for(0.0);
        let b_d1 = eval_b_for(1.0);
        let b_d2 = eval_b_for(2.0);
        // At d=0, B wins A's 625 cash bounty (~560 net jump over d=1); d=1 and d=2 match within < 0.01.
        assert!(
            b_d0 - b_d1 > 500.0,
            "pot=100k div={div}: d=0 must bust A (b_d0={b_d0:.4}, b_d1={b_d1:.4})"
        );
        assert!(
            (b_d1 - b_d2).abs() < 0.01,
            "pot=100k div={div}: d=1 must survive like d=2 (b_d1={b_d1:.4}, b_d2={b_d2:.4})"
        );
    }
}
