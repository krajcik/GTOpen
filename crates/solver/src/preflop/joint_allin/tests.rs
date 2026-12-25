use std::sync::{Arc, OnceLock};

use super::*;
use crate::cards::{card_from_str, parse_cards};
use crate::preflop::BucketPolicy;

const RANGE_A: &str = "22+,A2s+,A8o+,K8s+,KTo+,Q9s+,QJo,J9s+,T9s,98s";
const RANGE_B: &str = "66+,ATs+,AJo+,KQs";
const PAYOUTS_FT: [f64; 8] = [
    3288.23, 3280.08, 2496.92, 1902.47, 1453.45, 1114.26, 858.02, 664.45,
];
const STACKS_3WAY: [f64; 8] = [10.0, 15.0, 20.0, 25.0, 37.8, 6.0, 12.0, 18.0];
const STACKS_2_8: [f64; 8] = [6.0, 6.0, 12.0, 12.0, 18.0, 18.0, 24.0, 47.8];
const BOUNTIES_2_8: [f64; 8] = [1250.0, 100.0, 950.0, 1200.0, 850.0, 900.0, 1650.0, 850.0];

fn exact_eq() -> Arc<EquityTable> {
    static T: OnceLock<Arc<EquityTable>> = OnceLock::new();
    T.get_or_init(|| {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
        let path = format!("{root}{}", super::super::equity::EXACT_PATH);
        Arc::new(EquityTable::load_or_build_exact(&path))
    })
    .clone()
}

fn class_mask(s: &str) -> Vec<f32> {
    let r = Range::parse(s).unwrap();
    let mut out = vec![0.0f32; NUM_CLASSES];
    for c1 in 0..52u8 {
        for c2 in (c1 + 1)..52u8 {
            if r.weights[combo_index(c1, c2)] > 0.0 {
                out[class_index(c1 / 4, c2 / 4, c1 % 4 == c2 % 4)] = 1.0;
            }
        }
    }
    out
}

fn fold_policy() -> BucketPolicy {
    BucketPolicy {
        raise_multiples: vec![],
        raise_sizes: vec![],
        call: vec![0.0; NUM_CLASSES],
        raise: vec![0.0; NUM_CLASSES],
        jam: vec![0.0; NUM_CLASSES],
        raise_size: "max".into(),
    }
}

fn jam_policy(jam: Vec<f32>) -> BucketPolicy {
    BucketPolicy {
        raise_multiples: vec![],
        raise_sizes: vec![],
        call: vec![0.0; NUM_CLASSES],
        raise: vec![0.0; NUM_CLASSES],
        jam,
        raise_size: "max".into(),
    }
}

fn wiki_3way_solver(bounty_a: f64, bounty_b: f64) -> (PreflopSolver, Vec<usize>) {
    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions": ["UTG", "UTG1", "LJ", "HJ", "CO", "BTN", "SB", "BB"],
        "stack": 37.8,
        "stacks": STACKS_3WAY,
        "posts": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0],
        "ante": 0.15,
        "limp": false,
        "open_raises": [],
        "raise_mults": [],
        "max_raises": 4,
        "add_allin": true,
        "allin_threshold": 1.0,
        "rake_pct": 0.0,
        "rake_cap": 0.0,
        "card_removal": true,
        "realization": "raw",
        "icm": {
            "payouts": PAYOUTS_FT,
            "bounties": {
                "seats": [850.0, 900.0, 1050.0, 1250.0, 1650.0, bounty_a, bounty_b, 700.0],
                "paid": 0.5
            }
        }
    }))
    .unwrap();
    let mut s = PreflopSolver::new(cfg, exact_eq()).unwrap();
    let mut path = Vec::new();
    for _ in 0..5 {
        let v = s.node_view(&path).unwrap();
        let f = v.actions.iter().position(|a| a.kind == "fold").unwrap();
        s.lock_point(&path, Some(fold_policy())).unwrap();
        path.push(f);
    }
    let v = s.node_view(&path).unwrap();
    let ja = v.actions.iter().position(|a| a.kind == "jam").unwrap();
    s.lock_point(&path, Some(jam_policy(class_mask(RANGE_A))))
        .unwrap();
    path.push(ja);

    let v = s.node_view(&path).unwrap();
    let jb = v.actions.iter().position(|a| a.kind == "jam").unwrap();
    s.lock_point(&path, Some(jam_policy(class_mask(RANGE_B))))
        .unwrap();
    path.push(jb);

    (s, path)
}

#[test]
fn six_wiki_rows_exact_and_action_values_match_full_enumeration() {
    let kqs = (card_from_str("Ks").unwrap(), card_from_str("Qs").unwrap());
    let ajs = (card_from_str("As").unwrap(), card_from_str("Js").unwrap());
    let s77 = (card_from_str("7s").unwrap(), card_from_str("7h").unwrap());
    let s66 = (card_from_str("6s").unwrap(), card_from_str("6h").unwrap());

    let (mut s_1250, path) = wiki_3way_solver(1250.0, 100.0);
    let (s_100, path_100) = wiki_3way_solver(100.0, 1250.0);
    assert!(s_1250.is_closing_allin(&path).unwrap());

    // Exact joint_closing_call on all 6 wiki rows (0.0000 sampling error)
    let exact_opts = JointAllInOptions {
        exact_three_way: true,
        ..Default::default()
    };
    let rows = [
        (
            "KsQs 1250/100",
            &s_1250,
            &path,
            kqs,
            -7.7588,
            Some(28_918_797_138u64),
        ),
        (
            "KsQs 100/1250",
            &s_100,
            &path_100,
            kqs,
            0.8544,
            Some(28_918_797_138u64),
        ),
        (
            "AsJs 1250/100",
            &s_1250,
            &path,
            ajs,
            8.6943,
            Some(25_581_011_148u64),
        ),
        (
            "AsJs 100/1250",
            &s_100,
            &path_100,
            ajs,
            11.1925,
            Some(25_581_011_148u64),
        ),
        ("7s7h 1250/100", &s_1250, &path, s77, 42.3726, None),
        ("6s6h 1250/100", &s_1250, &path, s66, -55.2287, None),
    ];
    for (label, solver, p, hand, want, want_deals) in rows {
        let r = solver.joint_closing_call(p, hand, exact_opts).unwrap();
        assert!(r.exact, "{label}");
        assert_eq!(r.diff_ci95, 0.0, "{label}");
        assert!(
            (r.diff_ev - want).abs() < 0.002,
            "{label}: got {:.4} vs want {want:.4}",
            r.diff_ev
        );
        assert_eq!(r.diff_ev.signum(), want.signum(), "{label} sign");
        assert_eq!(r.fold_refund, Some((6, 6.0)), "{label} fold refund");
        assert_eq!(r.call_refund, None, "{label} call refund");
        assert_eq!(r.call_pots.len(), 2, "{label} side pots");
        assert!((r.call_pots[0].0 - 19.2).abs() < 1e-9);
        assert!((r.call_pots[1].0 - 12.0).abs() < 1e-9);
        assert_eq!(r.fold_pots.len(), 1);
        assert!((r.fold_pots[0].0 - 14.2).abs() < 1e-9);
        if let Some(d) = want_deals {
            assert_eq!(r.samples, d, "{label} exact weight sum");
        }
    }

    // Verify PreflopSolver::action_values(&path) matches signs and tight accuracy,
    // is invariant across 4 iterations, and leaves average_strategy untouched.
    let (node_idx, _) = s_1250.walk(&path).unwrap();
    let strat_before = s_1250.average_strategy(node_idx);
    let av_1250 = s_1250.action_values(&path).unwrap();
    assert_eq!(s_1250.average_strategy(node_idx), strat_before);

    let av_100 = s_100.action_values(&path_100).unwrap();
    let scale = s_1250.icm_summary().unwrap().bb_per_prize;
    let v = s_1250.node_view(&path).unwrap();
    let fi = v.actions.iter().position(|a| a.kind == "fold").unwrap();
    let ci = v.actions.iter().position(|a| a.kind == "call").unwrap();

    let diff_of = |av: &[Option<f32>], cls: usize| -> f64 {
        (av[ci * NUM_CLASSES + cls].unwrap() - av[fi * NUM_CLASSES + cls].unwrap()) as f64 / scale
    };
    let cls_kqs = class_index(11, 10, true);
    let cls_ajs = class_index(12, 9, true);
    let cls_77 = class_index(5, 5, false);
    let cls_66 = class_index(4, 4, false);

    // Boundary classes (KQs, AJs) get exact refinement; 77/66 get tight joint MC.
    for (label, got, want, tol) in [
        (
            "av KQs 1250/100",
            diff_of(&av_1250, cls_kqs),
            -7.7588f64,
            0.05f64,
        ),
        ("av KQs 100/1250", diff_of(&av_100, cls_kqs), 0.8544, 0.05),
        ("av AJs 1250/100", diff_of(&av_1250, cls_ajs), 8.6943, 0.05),
        ("av AJs 100/1250", diff_of(&av_100, cls_ajs), 11.1925, 0.05),
        ("av 77 1250/100", diff_of(&av_1250, cls_77), 42.3726, 15.0),
        ("av 66 1250/100", diff_of(&av_1250, cls_66), -55.2287, 15.0),
    ] {
        assert_eq!(
            got.signum(),
            want.signum(),
            "{label}: got {got:.2} vs {want:.2}"
        );
        assert!(
            (got - want).abs() <= tol,
            "{label}: got {got:.2} vs {want:.2} (tol {tol})"
        );
    }

    // 4-iteration invariance on locked terminal branch (< 0.00005 prize units)
    for _ in 0..4 {
        s_1250.iterate();
    }
    let av_after = s_1250.action_values(&path).unwrap();
    for h in 0..NUM_CLASSES {
        let d0 = diff_of(&av_1250, h);
        let d1 = diff_of(&av_after, h);
        assert!((d0 - d1).abs() < 5e-5, "class {h}: {d0} vs {d1}");
    }

    // Both coupled_deck_v1 and three_way_table_v1 produce identical joint closing-call action_values.
    let (mut s_tw, path_tw) = wiki_3way_solver(100.0, 1250.0);
    s_tw.set_three_way_table(super::super::three_way::tests::small())
        .unwrap();
    assert_eq!(s_tw.multiway_equity_model(), super::super::three_way::MODEL);
    let av_tw = s_tw.action_values(&path_tw).unwrap();
    let d_tw_kqs = diff_of(&av_tw, cls_kqs);
    let d_tw_ajs = diff_of(&av_tw, cls_ajs);
    assert!((d_tw_kqs - 0.8544).abs() < 0.05, "3way KQs: {d_tw_kqs:.4}");
    assert!((d_tw_ajs - 11.1925).abs() < 0.05, "3way AJs: {d_tw_ajs:.4}");
}

#[test]
fn joint_outcomes_two_to_eight_players_match_wiki() {
    let kqs = (card_from_str("Ks").unwrap(), card_from_str("Qs").unwrap());
    let ra = Range::parse(RANGE_A).unwrap();
    let rb = Range::parse(RANGE_B).unwrap();
    let start: Vec<f64> = STACKS_2_8.iter().map(|s| s + 0.15).collect();
    let antes = vec![0.15; 8];
    let icm = IcmConfig {
        payouts: PAYOUTS_FT.to_vec(),
        field: vec![],
        field_groups: vec![],
        stack_off: 0.4,
        bounties: Some(Bounties {
            start: 0.0,
            seats: BOUNTIES_2_8.to_vec(),
            elsewhere: 0.0,
            paid: 0.5,
        }),
    };

    let expected = [
        (2usize, -225.77, -3.951, true),
        (3, -2.12, -1.720, true),
        (4, 138.39, -0.329, false),
        (5, 278.36, 0.178, false),
        (6, 355.44, 0.237, false),
        (7, 368.83, 0.018, false),
        (8, 444.19, -0.366, false),
    ];

    for (n_live, want_prize, want_chip, want_exact) in expected {
        let first = 8 - n_live;
        let call_live: u32 = (first..8).fold(0, |m, i| m | (1 << i));
        let fold_live: u32 = (first..7).fold(0, |m, i| m | (1 << i));
        let mut call_invested = antes.clone();
        let mut fold_invested = antes.clone();
        for i in first..7 {
            call_invested[i] += STACKS_2_8[i];
            fold_invested[i] += STACKS_2_8[i];
        }
        call_invested[7] += 24.0;
        fold_invested[7] += 1.0;

        let opponent_ranges: Vec<(usize, Range)> = (first..7)
            .map(|seat| (seat, if seat == 6 { rb.clone() } else { ra.clone() }))
            .collect();

        let spot = ClosingCallSpot {
            start_stacks: start.clone(),
            antes: antes.clone(),
            call_invested,
            call_live,
            fold_invested,
            fold_live,
            hero: 7,
            icm: icm.clone(),
            opponent_ranges,
        };
        let opts = JointAllInOptions {
            samples: 200_000,
            seed: 20261225 + n_live as u64,
            exact_three_way: true,
        };
        let res = evaluate_closing_call(&spot, kqs, Some(&exact_eq()), opts).unwrap();
        assert_eq!(res.exact, want_exact, "N={n_live}");
        let tol = if want_exact {
            2.0
        } else {
            2.5 * res.diff_ci95 + 3.0
        };
        assert!(
            (res.diff_ev - want_prize).abs() <= tol,
            "N={n_live}: got {:.2} ± {:.2} vs want {want_prize:.2}",
            res.diff_ev,
            res.diff_ci95
        );
        assert_eq!(res.diff_ev.signum(), want_prize.signum(), "N={n_live} sign");
        assert!(
            (res.chip_diff_bb - want_chip).abs() < 0.2,
            "N={n_live}: chip got {:.3} vs {want_chip:.3}",
            res.chip_diff_bb
        );
        if n_live == 8 {
            // Opposite signs of chip EV (-0.366 BB) and prize EV (+444.19)
            assert!(res.chip_diff_bb < 0.0 && res.diff_ev > 0.0);
            assert_eq!(res.fold_refund, Some((6, 6.0)));
            assert_eq!(res.call_pots.len(), 4);
            let call_sum: f64 = res.call_pots.iter().map(|p| p.0).sum();
            let fold_sum: f64 = res.fold_pots.iter().map(|p| p.0).sum();
            assert!((call_sum - 121.2).abs() < 1e-9, "{call_sum}");
            assert!((fold_sum - 92.2).abs() < 1e-9, "{fold_sum}");
        }
    }
}

#[test]
fn fixed_hands_ties_bounties_and_four_side_pots() {
    // 1. Equal-stack 3-way AK tie: 1,334,736 ties, 12,006 sole wins each, bounty = 0.4379 (NOT 16.67).
    let icm_ak = IcmConfig {
        payouts: vec![100.0],
        field: vec![],
        field_groups: vec![],
        stack_off: 0.4,
        bounties: Some(Bounties {
            start: 0.0,
            seats: vec![50.0, 50.0, 50.0],
            elsewhere: 0.0,
            paid: 0.5,
        }),
    };
    let h0 = (card_from_str("As").unwrap(), card_from_str("Kd").unwrap());
    let h1 = (card_from_str("Ad").unwrap(), card_from_str("Kh").unwrap());
    let h2 = (card_from_str("Ah").unwrap(), card_from_str("Ks").unwrap());
    let res = evaluate_fixed_hands(
        &[10.0, 10.0, 10.0],
        &[0.0, 0.0, 0.0],
        &[10.0, 10.0, 10.0],
        0b111,
        &[(0, h0), (1, h1), (2, h2)],
        &icm_ak,
    )
    .unwrap();
    assert_eq!(res.boards, 1_370_754);
    let want_cash = 50.0 * 12_006.0 / 1_370_754.0;
    for seat in 0..3 {
        assert!((res.main_pot_share[seat] - 1.0 / 3.0).abs() < 1e-9);
        assert!(
            (res.seat_cash_bounty[seat] - want_cash).abs() < 1e-9,
            "seat {seat}: {} vs {want_cash}",
            res.seat_cash_bounty[seat]
        );
    }

    // 2. Exact 8-way 4-side-pot specific board from wiki/pko-allins.md:
    // 9c8c, QhQc, Ad4d, 2h2c, 5s5c, 6h6c, 7s7d, KsQs on 8d Kc Jc 9s Ac.
    let board = parse_cards("8dKcJc9sAc").unwrap();
    let hands_str = [
        "9c8c", "QhQc", "Ad4d", "2h2c", "5s5c", "6h6c", "7s7d", "KsQs",
    ];
    let mut ranks = [0u32; 8];
    for (i, hs) in hands_str.iter().enumerate() {
        let h = parse_cards(hs).unwrap();
        ranks[i] = evaluate7(&[board[0], board[1], board[2], board[3], board[4], h[0], h[1]]);
    }
    let start: Vec<f64> = STACKS_2_8.iter().map(|s| s + 0.15).collect();
    let antes = vec![0.15; 8];
    let mut inv = antes.clone();
    for i in 0..7 {
        inv[i] += STACKS_2_8[i];
    }
    inv[7] += 24.0;
    let settled = settle_showdown_pots(&antes, &inv, 0xFF).unwrap();
    assert_eq!(settled.pots.len(), 4);
    assert!((settled.pots[0].0 - 49.2).abs() < 1e-9);
    assert!((settled.pots[1].0 - 36.0).abs() < 1e-9);
    assert!((settled.pots[2].0 - 24.0).abs() < 1e-9);
    assert!((settled.pots[3].0 - 12.0).abs() < 1e-9);
    let icm8 = IcmConfig {
        payouts: PAYOUTS_FT.to_vec(),
        field: vec![],
        field_groups: vec![],
        stack_off: 0.4,
        bounties: Some(Bounties {
            start: 0.0,
            seats: BOUNTIES_2_8.to_vec(),
            elsewhere: 0.0,
            paid: 0.5,
        }),
    };
    let pricer = BranchPricer::new(&start, &settled, &icm8, 7).unwrap();
    let key = WonKey::from_ranks(&settled.pots, &ranks);
    // Winners: UTG (0), LJ (2), BB (7), BB (7)
    assert_eq!(&key.masks[..4], &[1 << 0, 1 << 2, 1 << 7, 1 << 7]);
    let (_, cash, fin) = pricer.eval_all_seats(key);
    assert!((fin[7] - 59.8).abs() < 1e-9, "BB stack {}", fin[7]);
    assert!((cash[0] - 50.0).abs() < 1e-9);
    assert!((cash[2] - 600.0).abs() < 1e-9);
    assert!((cash[7] - 1700.0).abs() < 1e-9);
    assert!((cash.iter().sum::<f64>() - 2350.0).abs() < 1e-9);

    // 3. Two winners tie and bust a third player -> bounty splits 50/50 between the two winners.
    let mut pricer3 = BranchPricer::new(
        &[10.0, 10.0, 10.0],
        &settle_showdown_pots(&[0.0; 3], &[10.0; 3], 0b111).unwrap(),
        &icm_ak,
        0,
    )
    .unwrap();
    let k_split_bust = WonKey::from_ranks(&pricer3.pots, &[2, 2, 1]);
    let (_, cash_sb, fin_sb) = pricer3.eval_all_seats(k_split_bust);
    assert!((fin_sb[0] - 15.0).abs() < 1e-9 && (fin_sb[1] - 15.0).abs() < 1e-9 && fin_sb[2] == 0.0);
    assert!(
        (cash_sb[0] - 12.5).abs() < 1e-9 && (cash_sb[1] - 12.5).abs() < 1e-9 && cash_sb[2] == 0.0
    );
    let _ = pricer3.eval_key(k_split_bust);

    // 4. 8-player fixed hands exact board count C(36, 5) = 376,992.
    let pairs = [
        "AsAh", "KcKd", "QsQh", "JcJd", "TsTh", "9c9d", "8s8h", "7c7d",
    ];
    let fixed8: Vec<(usize, (Card, Card))> = pairs
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let c = parse_cards(s).unwrap();
            (i, (c[0], c[1]))
        })
        .collect();
    let res8 = evaluate_fixed_hands(&start, &antes, &inv, 0xFF, &fixed8, &icm8).unwrap();
    assert_eq!(res8.boards, 376_992);
    assert!((res8.main_pot_share.iter().sum::<f64>() - 1.0).abs() < 1e-9);

    // 5. BB ante is dead money: does not trigger a bogus uncalled return for BB.
    let bb_ante_settled =
        settle_showdown_pots(&[0.0, 0.0, 1.0], &[10.0, 6.0, 11.0], 0b111).unwrap();
    assert_eq!(bb_ante_settled.refund, None);
    assert_eq!(bb_ante_settled.pots.len(), 2);
    assert!((bb_ante_settled.pots[0].0 - 19.0).abs() < 1e-9);
    assert!((bb_ante_settled.pots[1].0 - 8.0).abs() < 1e-9);
}

#[test]
fn distinguishes_closed_allin_from_unclosed_and_handles_edge_cases() {
    // Unclosed betting (chips behind after call -> postflop play remains): must reject!
    let open_cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions": ["BTN", "SB", "BB"],
        "stack": 20.0,
        "posts": [0.0, 0.5, 1.0],
        "ante": 0.15,
        "limp": false,
        "open_raises": [2.0],
        "raise_mults": [],
        "max_raises": 1,
        "add_allin": false,
        "rake_pct": 0.0,
        "card_removal": true,
        "realization": "raw",
        "icm": {
            "payouts": [50.0, 30.0, 20.0],
            "bounties": { "seats": [12.0, 5.0, 8.0], "paid": 0.5 }
        }
    }))
    .unwrap();
    let s_open = PreflopSolver::new(open_cfg, exact_eq()).unwrap();
    // Root has Fold + Raise 2 -> not closing all-in
    assert!(!s_open.is_closing_allin(&[]).unwrap());
    // BTN opens 2, SB calls 2, BB faces Fold / Call 2 with 18 BB behind -> unclosed postflop!
    let r0 = s_open
        .node_view(&[])
        .unwrap()
        .actions
        .iter()
        .position(|a| a.kind == "raise")
        .unwrap();
    let c1 = s_open
        .node_view(&[r0])
        .unwrap()
        .actions
        .iter()
        .position(|a| a.kind == "call")
        .unwrap();
    assert!(!s_open.is_closing_allin(&[r0, c1]).unwrap());
    let kqs = (card_from_str("Ks").unwrap(), card_from_str("Qs").unwrap());
    assert!(s_open
        .joint_closing_call(&[r0, c1], kqs, JointAllInOptions::default())
        .is_err());

    // Impossible card overlap: hero holds AA while both opponents are pinned to AA (6 Aces > 4).
    let aa_range = Range::parse("AA").unwrap();
    let aa_hero = (card_from_str("As").unwrap(), card_from_str("Ah").unwrap());
    let icm3 = IcmConfig {
        payouts: vec![50.0, 30.0, 20.0],
        field: vec![],
        field_groups: vec![],
        stack_off: 0.4,
        bounties: Some(Bounties {
            start: 0.0,
            seats: vec![10.0, 10.0, 10.0],
            elsewhere: 0.0,
            paid: 0.5,
        }),
    };
    let impossible = ClosingCallSpot {
        start_stacks: vec![10.0, 10.0, 10.0],
        antes: vec![0.0; 3],
        call_invested: vec![10.0, 10.0, 10.0],
        call_live: 0b111,
        fold_invested: vec![10.0, 10.0, 1.0],
        fold_live: 0b011,
        hero: 2,
        icm: icm3.clone(),
        opponent_ranges: vec![(0, aa_range.clone()), (1, aa_range)],
    };
    assert!(evaluate_closing_call(
        &impossible,
        aa_hero,
        Some(&exact_eq()),
        JointAllInOptions {
            exact_three_way: true,
            ..Default::default()
        }
    )
    .is_err());
    assert!(evaluate_closing_call(
        &impossible,
        aa_hero,
        Some(&exact_eq()),
        JointAllInOptions {
            exact_three_way: false,
            samples: 100,
            seed: 1,
        }
    )
    .is_err());

    // Suit-asymmetric single-combo ranges must match evaluate_fixed_hands exactly!
    let ra_asym = Range::parse("AsKd").unwrap();
    let rb_asym = Range::parse("AdKh").unwrap();
    let hc = (card_from_str("Ah").unwrap(), card_from_str("Ks").unwrap());
    let asym_spot = ClosingCallSpot {
        start_stacks: vec![10.0, 10.0, 10.0],
        antes: vec![0.0; 3],
        call_invested: vec![10.0, 10.0, 10.0],
        call_live: 0b111,
        fold_invested: vec![10.0, 10.0, 1.0],
        fold_live: 0b011,
        hero: 2,
        icm: icm3.clone(),
        opponent_ranges: vec![(0, ra_asym), (1, rb_asym)],
    };
    let got_asym = evaluate_closing_call(
        &asym_spot,
        hc,
        Some(&exact_eq()),
        JointAllInOptions {
            exact_three_way: true,
            ..Default::default()
        },
    )
    .unwrap();
    let fixed_ref = evaluate_fixed_hands(
        &[10.0, 10.0, 10.0],
        &[0.0; 3],
        &[10.0, 10.0, 10.0],
        0b111,
        &[
            (
                0,
                (card_from_str("As").unwrap(), card_from_str("Kd").unwrap()),
            ),
            (
                1,
                (card_from_str("Ad").unwrap(), card_from_str("Kh").unwrap()),
            ),
            (2, hc),
        ],
        &icm3,
    )
    .unwrap();
    assert!((got_asym.call_ev - fixed_ref.seat_ev[2]).abs() < 1e-6);
    assert!((got_asym.mean_call_cash_bounty - fixed_ref.seat_cash_bounty[2]).abs() < 1e-6);

    // Weighted fractional ranges (AsKd:0.25, 2c2d:0.75) match exact weighted combination!
    let r_mix = Range::parse("AsKd:0.25,2c2d:0.75").unwrap();
    let rb_one = Range::parse("AdKh").unwrap();
    let mix_spot = ClosingCallSpot {
        opponent_ranges: vec![(0, r_mix), (1, rb_one)],
        ..asym_spot.clone()
    };
    let got_mix = evaluate_closing_call(
        &mix_spot,
        hc,
        Some(&exact_eq()),
        JointAllInOptions {
            exact_three_way: true,
            ..Default::default()
        },
    )
    .unwrap();
    let fixed_22 = evaluate_fixed_hands(
        &[10.0, 10.0, 10.0],
        &[0.0; 3],
        &[10.0, 10.0, 10.0],
        0b111,
        &[
            (
                0,
                (card_from_str("2c").unwrap(), card_from_str("2d").unwrap()),
            ),
            (
                1,
                (card_from_str("Ad").unwrap(), card_from_str("Kh").unwrap()),
            ),
            (2, hc),
        ],
        &icm3,
    )
    .unwrap();
    let want_mix_call = 0.25 * fixed_ref.seat_ev[2] + 0.75 * fixed_22.seat_ev[2];
    assert!(
        (got_mix.call_ev - want_mix_call).abs() < 1e-5,
        "weighted mix: {} vs {want_mix_call}",
        got_mix.call_ev
    );

    // 8-player PreflopSolver::action_values(&path) matches joint 8-way EV (~+444, not +525.24).
    let cfg8: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions": ["UTG", "UTG1", "LJ", "HJ", "CO", "BTN", "SB", "BB"],
        "stack": 47.8,
        "stacks": STACKS_2_8,
        "posts": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0],
        "ante": 0.15,
        "limp": false,
        "open_raises": [],
        "raise_mults": [],
        "max_raises": 4,
        "add_allin": true,
        "allin_threshold": 1.0,
        "rake_pct": 0.0,
        "card_removal": true,
        "realization": "raw",
        "icm": {
            "payouts": PAYOUTS_FT,
            "bounties": { "seats": BOUNTIES_2_8, "paid": 0.5 }
        }
    }))
    .unwrap();
    let mut s8 = PreflopSolver::new(cfg8, exact_eq()).unwrap();
    let mut p8 = Vec::new();
    let mask_a = class_mask(RANGE_A);
    let mask_b = class_mask(RANGE_B);
    for seat in 0..7 {
        let v = s8.node_view(&p8).unwrap();
        let act_idx = v
            .actions
            .iter()
            .position(|a| a.kind == "jam")
            .or_else(|| v.actions.iter().position(|a| a.kind == "call"))
            .unwrap();
        let range = if seat == 6 {
            mask_b.clone()
        } else {
            mask_a.clone()
        };
        let pol = if v.actions[act_idx].kind == "jam" {
            jam_policy(range)
        } else {
            BucketPolicy {
                raise_multiples: vec![],
                raise_sizes: vec![],
                call: range,
                raise: vec![0.0; NUM_CLASSES],
                jam: vec![0.0; NUM_CLASSES],
                raise_size: "max".into(),
            }
        };
        s8.lock_point(&p8, Some(pol)).unwrap();
        p8.push(act_idx);
    }
    assert!(s8.is_closing_allin(&p8).unwrap());
    let av8 = s8.action_values(&p8).unwrap();
    let v8 = s8.node_view(&p8).unwrap();
    let fi8 = v8.actions.iter().position(|a| a.kind == "fold").unwrap();
    let ci8 = v8.actions.iter().position(|a| a.kind == "call").unwrap();
    let sc8 = s8.icm_summary().unwrap().bb_per_prize;
    let cls_kqs = class_index(11, 10, true);
    let diff8 = (av8[ci8 * NUM_CLASSES + cls_kqs].unwrap()
        - av8[fi8 * NUM_CLASSES + cls_kqs].unwrap()) as f64
        / sc8;
    assert!(
        (diff8 - 444.19).abs() < 35.0,
        "8-way action_values KQs: got {diff8:.2} vs ~444.19 (old was +525.24)"
    );
}
