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

    // Verify absolute Fold and Call action_values (not just Call - Fold) against exact joint_closing_call.
    let exact_kqs_100 = s_100
        .joint_closing_call(&path_100, kqs, exact_opts)
        .unwrap();
    let av_fold_kqs = av_100[fi * NUM_CLASSES + cls_kqs].unwrap() as f64;
    let av_call_kqs = av_100[ci * NUM_CLASSES + cls_kqs].unwrap() as f64;
    assert!(
        (av_fold_kqs - exact_kqs_100.fold_ev_bb).abs() < 0.05 * scale,
        "abs fold EV: {av_fold_kqs:.4} vs {:.4}",
        exact_kqs_100.fold_ev_bb
    );
    assert!(
        (av_call_kqs - exact_kqs_100.call_ev_bb).abs() < 0.05 * scale,
        "abs call EV: {av_call_kqs:.4} vs {:.4}",
        exact_kqs_100.call_ev_bb
    );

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
        clockwise_bust_order: false,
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
        clockwise_bust_order: false,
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
        clockwise_bust_order: false,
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
        clockwise_bust_order: false,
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

#[test]
fn iterate_and_node_view_learn_joint_closing_frequencies_fast() {
    let (mut s_100, path_100) = wiki_3way_solver(100.0, 1250.0);
    let (mut s_1250, path_1250) = wiki_3way_solver(1250.0, 100.0);
    let t0 = std::time::Instant::now();
    for _ in 0..24 {
        s_100.iterate();
        s_1250.iterate();
    }
    let elapsed_24 = t0.elapsed().as_secs_f64();
    assert!(
        elapsed_24 < 30.0,
        "24-iter closing solve too slow: {elapsed_24:.2}s"
    );

    let call_freq = |s: &PreflopSolver, path: &[usize], cls: usize| -> f32 {
        let nv = s.node_view(path).unwrap();
        let ci = nv.actions.iter().position(|a| a.kind == "call").unwrap();
        nv.strategy.unwrap()[ci * NUM_CLASSES + cls]
    };
    let delta_prize = |s: &PreflopSolver, path: &[usize], cls: usize| -> f64 {
        let av = s.action_values(path).unwrap();
        let nv = s.node_view(path).unwrap();
        let fi = nv.actions.iter().position(|a| a.kind == "fold").unwrap();
        let ci = nv.actions.iter().position(|a| a.kind == "call").unwrap();
        let sc = s.icm_summary().unwrap().bb_per_prize;
        (av[ci * NUM_CLASSES + cls].unwrap() - av[fi * NUM_CLASSES + cls].unwrap()) as f64 / sc
    };
    let cls_kqs = class_index(11, 10, true);
    let cls_ajs = class_index(12, 9, true);
    let cls_77 = class_index(5, 5, false);
    let cls_66 = class_index(4, 4, false);

    let f24_ajs_1250 = call_freq(&s_1250, &path_1250, cls_ajs);
    let f24_ajs_100 = call_freq(&s_100, &path_100, cls_ajs);
    let f24_kqs_100 = call_freq(&s_100, &path_100, cls_kqs);
    let f24_kqs_1250 = call_freq(&s_1250, &path_1250, cls_kqs);
    let f24_77_1250 = call_freq(&s_1250, &path_1250, cls_77);
    let f24_66_1250 = call_freq(&s_1250, &path_1250, cls_66);

    for _ in 24..96 {
        s_100.iterate();
        s_1250.iterate();
    }
    let elapsed_96 = t0.elapsed().as_secs_f64();

    let f96_ajs_1250 = call_freq(&s_1250, &path_1250, cls_ajs);
    let f96_ajs_100 = call_freq(&s_100, &path_100, cls_ajs);
    let f96_kqs_100 = call_freq(&s_100, &path_100, cls_kqs);
    let f96_kqs_1250 = call_freq(&s_1250, &path_1250, cls_kqs);
    let f96_77_1250 = call_freq(&s_1250, &path_1250, cls_77);
    let f96_66_1250 = call_freq(&s_1250, &path_1250, cls_66);

    eprintln!(
        "DCFR closing-node freqs (24i={elapsed_24:.3}s, 96i={elapsed_96:.3}s):\n\
         AJs 1250/100: dEV={:+.4} f24={:.6} f96={:.6}\n\
         AJs 100/1250: dEV={:+.4} f24={:.6} f96={:.6}\n\
         KQs 100/1250: dEV={:+.4} f24={:.6} f96={:.6}\n\
         KQs 1250/100: dEV={:+.4} f24={:.6} f96={:.6}\n\
         77  1250/100: dEV={:+.4} f24={:.6} f96={:.6}\n\
         66  1250/100: dEV={:+.4} f24={:.6} f96={:.6}",
        delta_prize(&s_1250, &path_1250, cls_ajs),
        f24_ajs_1250,
        f96_ajs_1250,
        delta_prize(&s_100, &path_100, cls_ajs),
        f24_ajs_100,
        f96_ajs_100,
        delta_prize(&s_100, &path_100, cls_kqs),
        f24_kqs_100,
        f96_kqs_100,
        delta_prize(&s_1250, &path_1250, cls_kqs),
        f24_kqs_1250,
        f96_kqs_1250,
        delta_prize(&s_1250, &path_1250, cls_77),
        f24_77_1250,
        f96_77_1250,
        delta_prize(&s_1250, &path_1250, cls_66),
        f24_66_1250,
        f96_66_1250,
    );

    assert!(f24_ajs_1250 > 0.99 && f96_ajs_1250 > 0.999);
    assert!(f24_ajs_100 > 0.99 && f96_ajs_100 > 0.999);
    assert!(f24_kqs_100 > 0.99 && f96_kqs_100 > 0.999);
    assert!(f24_kqs_1250 < 0.01 && f96_kqs_1250 < 0.001);
    assert!(f24_77_1250 > 0.99 && f96_77_1250 > 0.999);
    assert!(f24_66_1250 < 0.01 && f96_66_1250 < 0.001);
}

#[test]
fn clockwise_bust_order_and_round1_review_regressions() {
    use std::sync::atomic::{AtomicBool, Ordering};

    // 1. GG clockwise bust tie-break vs default equal-split (does NOT change default outside GG profile).
    let payouts = [50.0, 30.0, 20.0];
    // 3-seat order: [BTN (0), SB (1), BB (2)] — SB is pos 1 (left of BTN), BB is pos 2, BTN is pos 3.
    let eq_split =
        icm_after_hand_ordered(&[15.0, 15.0, 15.0], &[45.0, 0.0, 0.0], &[], &payouts, false).0;
    assert_eq!(eq_split, vec![50.0, 25.0, 25.0]);
    let gg_sb_bb =
        icm_after_hand_ordered(&[15.0, 15.0, 15.0], &[45.0, 0.0, 0.0], &[], &payouts, true).0;
    assert_eq!(gg_sb_bb, vec![50.0, 30.0, 20.0]); // SB (pos 1) finishes 2nd, BB (pos 2) finishes 3rd.
    let gg_bb_btn =
        icm_after_hand_ordered(&[15.0, 15.0, 15.0], &[0.0, 45.0, 0.0], &[], &payouts, true).0;
    assert_eq!(gg_bb_btn, vec![20.0, 50.0, 30.0]); // BB (pos 2) finishes 2nd, BTN (pos 3) finishes 3rd.

    // Serde default keeps clockwise_bust_order == false when omitted.
    let icm_default: IcmConfig =
        serde_json::from_value(serde_json::json!({ "payouts": [50.0, 30.0, 20.0] })).unwrap();
    assert!(!icm_default.clockwise_bust_order);

    // Equal-stack 3-way closing call: BB busting alongside SB gets 20 (GG) vs 25 (default), lowering Call EV.
    let base_icm = IcmConfig {
        payouts: vec![50.0, 30.0, 20.0],
        field: vec![],
        field_groups: vec![],
        stack_off: 0.4,
        bounties: None,
        clockwise_bust_order: false,
    };
    let gg_icm = IcmConfig {
        clockwise_bust_order: true,
        ..base_icm.clone()
    };
    let mk_spot = |icm: IcmConfig| ClosingCallSpot {
        start_stacks: vec![15.0, 15.0, 15.0],
        antes: vec![0.0; 3],
        call_invested: vec![15.0, 15.0, 15.0],
        call_live: 0b111,
        fold_invested: vec![15.0, 15.0, 1.0],
        fold_live: 0b011,
        hero: 2,
        icm,
        opponent_ranges: vec![
            (0, Range::parse("AsAh").unwrap()),
            (1, Range::parse("KcKd").unwrap()),
        ],
    };
    let hc = (card_from_str("2c").unwrap(), card_from_str("3d").unwrap());
    let r_def = evaluate_closing_call(
        &mk_spot(base_icm),
        hc,
        Some(&exact_eq()),
        JointAllInOptions::default(),
    )
    .unwrap();
    let r_gg = evaluate_closing_call(
        &mk_spot(gg_icm),
        hc,
        Some(&exact_eq()),
        JointAllInOptions::default(),
    )
    .unwrap();
    // When AA (BTN) wins (~80% of boards), SB and BB both bust: GG gives BB 20 instead of 25,
    // while when KK (SB) wins (~20%), BB beats BTN (30 instead of 25) -> net Call EV strictly lower under GG.
    assert!(
        r_gg.call_ev < r_def.call_ev - 2.0,
        "gg={} vs def={}",
        r_gg.call_ev,
        r_def.call_ev
    );

    // 2. Suit-symmetry exact equality (bugs+impl-4): tiny single-combo weight must match weight 1.0!
    let mk_hu = |r: Range| ClosingCallSpot {
        start_stacks: vec![10.0, 10.0],
        antes: vec![0.0, 0.0],
        call_invested: vec![10.0, 10.0],
        call_live: 0b11,
        fold_invested: vec![10.0, 1.0],
        fold_live: 0b01,
        hero: 1,
        icm: IcmConfig {
            payouts: vec![100.0],
            field: vec![],
            field_groups: vec![],
            stack_off: 0.4,
            bounties: None,
            clockwise_bust_order: false,
        },
        opponent_ranges: vec![(0, r)],
    };
    let asks = (card_from_str("As").unwrap(), card_from_str("Ks").unwrap());
    let mut r_tiny = Range::default();
    r_tiny.weights[combo_index(card_from_str("Qs").unwrap(), card_from_str("Js").unwrap())] = 1e-7;
    let r_one = Range::parse("QsJs").unwrap();
    let ev_tiny = evaluate_closing_call(
        &mk_hu(r_tiny),
        asks,
        Some(&exact_eq()),
        JointAllInOptions::default(),
    )
    .unwrap();
    let ev_one = evaluate_closing_call(
        &mk_hu(r_one),
        asks,
        Some(&exact_eq()),
        JointAllInOptions::default(),
    )
    .unwrap();
    assert!(
        (ev_tiny.call_ev - ev_one.call_ev).abs() < 1e-9,
        "tiny weight suit-symmetry bug: {} vs {}",
        ev_tiny.call_ev,
        ev_one.call_ev
    );

    // 3. Weighted 2-way exact samples (bugs+impl-12): 0.25 weight -> 428_076 deals.
    let mut r_q = Range::default();
    r_q.weights[combo_index(card_from_str("Qs").unwrap(), card_from_str("Js").unwrap())] = 0.25;
    let ev_q = evaluate_closing_call(
        &mk_hu(r_q),
        asks,
        Some(&exact_eq()),
        JointAllInOptions::default(),
    )
    .unwrap();
    assert_eq!(ev_q.samples, 428_076);

    // 4. Linear payout check ignores excess places past player count (bugs+impl-6).
    let icm_lin1 = IcmConfig {
        payouts: vec![100.0],
        field: vec![],
        field_groups: vec![],
        stack_off: 0.4,
        bounties: None,
        clockwise_bust_order: false,
    };
    let icm_lin2 = IcmConfig {
        payouts: vec![100.0, 0.0, 0.0, 1.0],
        ..icm_lin1.clone()
    };
    assert!(!is_nonlinear_icm(&icm_lin1, 3));
    assert!(!is_nonlinear_icm(&icm_lin2, 3));
    let icm_zero_paid = IcmConfig {
        bounties: Some(Bounties {
            start: 0.0,
            seats: vec![10.0, 10.0, 10.0],
            elsewhere: 0.0,
            paid: 0.0,
        }),
        ..icm_lin1.clone()
    };
    assert!(!is_nonlinear_icm(&icm_zero_paid, 3));

    // 5. Boundary validation: 10 seats, short Range, invested > start before refund, folded bet > live max, samples = 1.
    let h0 = (card_from_str("As").unwrap(), card_from_str("Ah").unwrap());
    let h1 = (card_from_str("Kc").unwrap(), card_from_str("Kd").unwrap());
    assert!(evaluate_fixed_hands(
        &[10.0; 10],
        &[0.0; 10],
        &[10.0; 10],
        0x201,
        &[(0, h0), (9, h1)],
        &icm_lin1,
    )
    .is_err());
    assert!(settle_showdown_pots(&[0.0, 0.0, 0.0], &[10.0, 6.0, 6.0], 0b110).is_err());
    let mut bad_inv = mk_hu(Range::parse("QsJs").unwrap());
    bad_inv.call_invested = vec![100.0, 10.0];
    assert!(evaluate_closing_call(
        &bad_inv,
        asks,
        Some(&exact_eq()),
        JointAllInOptions::default()
    )
    .is_err());
    let bad_range = Range {
        weights: vec![1.0; 10],
    };
    assert!(evaluate_closing_call(
        &mk_hu(bad_range),
        asks,
        Some(&exact_eq()),
        JointAllInOptions::default()
    )
    .is_err());
    let mc_spot = mk_spot(icm_lin1);
    assert!(evaluate_closing_call(
        &mc_spot,
        hc,
        Some(&exact_eq()),
        JointAllInOptions {
            samples: 1,
            seed: 1,
            exact_three_way: false,
        }
    )
    .is_err());

    // 6. Stop flag cancels action_values cleanly (bugs+impl-10).
    let (mut s_stop, p_stop) = wiki_3way_solver(100.0, 1250.0);
    let flag = Arc::new(AtomicBool::new(true));
    s_stop.set_stop_flag(Some(flag.clone()));
    assert!(s_stop.action_values(&p_stop).is_err());
    s_stop.set_stop_flag(None);
    assert!(flag.load(Ordering::Relaxed));

    // 7. Rare compatible combo (arch+quality-5) + exact support-change cache invalidation:
    // Start with AA vs AA (AA incompatible -> None), then change SB lock by 1e-5 (< old 1e-4
    // fuzzy tolerance) to (AA:1.0, KK:1e-5): AA must flip from None to Some.
    let cfg_rare: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions": ["BTN", "SB", "BB"],
        "stack": 10.0,
        "posts": [0.0, 0.5, 1.0],
        "ante": 0.0,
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
            "payouts": [50.0, 30.0, 20.0],
            "bounties": { "seats": [10.0, 10.0, 10.0], "paid": 0.5 }
        }
    }))
    .unwrap();
    let mut s_rare = PreflopSolver::new(cfg_rare.clone(), exact_eq()).unwrap();
    let cls_aa = class_index(12, 12, false);
    let cls_kk = class_index(11, 11, false);
    let mut m_aa = vec![0.0f32; NUM_CLASSES];
    m_aa[cls_aa] = 1.0;
    let mut m_rare = vec![0.0f32; NUM_CLASSES];
    m_rare[cls_aa] = 1.0;
    m_rare[cls_kk] = 1e-5;
    let j0 = s_rare
        .node_view(&[])
        .unwrap()
        .actions
        .iter()
        .position(|a| a.kind == "jam")
        .unwrap();
    let j1 = s_rare
        .node_view(&[j0])
        .unwrap()
        .actions
        .iter()
        .position(|a| a.kind == "call")
        .unwrap();
    let v_rare = s_rare.node_view(&[j0, j1]).unwrap();
    let fi_r = v_rare
        .actions
        .iter()
        .position(|a| a.kind == "fold")
        .unwrap();
    let ci_r = v_rare
        .actions
        .iter()
        .position(|a| a.kind == "call")
        .unwrap();

    // First lock both opponents to pure AA: AA is card-blocked for BB -> None.
    s_rare
        .lock_point(&[], Some(jam_policy(m_aa.clone())))
        .unwrap();
    s_rare
        .lock_point(
            &[j0],
            Some(BucketPolicy {
                raise_multiples: vec![],
                raise_sizes: vec![],
                call: m_aa,
                raise: vec![0.0; NUM_CLASSES],
                jam: vec![0.0; NUM_CLASSES],
                raise_size: "max".into(),
            }),
        )
        .unwrap();
    let av_blocked = s_rare.action_values(&[j0, j1]).unwrap();
    assert!(
        av_blocked[fi_r * NUM_CLASSES + cls_aa].is_none()
            && av_blocked[ci_r * NUM_CLASSES + cls_aa].is_none(),
        "AA vs AA+AA must be impossible (None)"
    );

    // Mutate SB by 1e-5 on KK (support change < 1e-4): cache must NOT reuse stale None,
    // even when focus_class targets KK instead of AA (bugs+impl-5).
    s_rare
        .set_closing_focus(Some((&[j0, j1], Some(cls_kk))))
        .unwrap();
    s_rare
        .lock_point(
            &[j0],
            Some(BucketPolicy {
                raise_multiples: vec![],
                raise_sizes: vec![],
                call: m_rare,
                raise: vec![0.0; NUM_CLASSES],
                jam: vec![0.0; NUM_CLASSES],
                raise_size: "max".into(),
            }),
        )
        .unwrap();
    let av_rare = s_rare.action_values(&[j0, j1]).unwrap();
    assert!(
        av_rare[fi_r * NUM_CLASSES + cls_aa].is_some()
            && av_rare[ci_r * NUM_CLASSES + cls_aa].is_some(),
        "rare compatible AA class must not return false None after 1e-5 support change or off-focus class"
    );

    // 8. set_closing_focus contract + open-tree speed gate:
    // Unlocked 3-seat tree with closing_focus == None does NOT populate closing_cache;
    // focusing non-closing root also keeps cache empty; focusing closing node populates
    // ONLY that node; invalid class is rejected.
    let mut s_open = PreflopSolver::new(cfg_rare, exact_eq()).unwrap();
    let t0 = std::time::Instant::now();
    for _ in 0..8 {
        s_open.iterate();
    }
    let open_ms = t0.elapsed().as_millis();
    assert_eq!(
        s_open.closing_cache.lock().unwrap().len(),
        0,
        "unlocked open tree without closing_focus must not run closing_allin_cfv"
    );
    eprintln!("open 3-seat 8 iters without closing_focus: {open_ms} ms");

    s_open.set_closing_focus(Some((&[], None))).unwrap();
    s_open.iterate();
    assert_eq!(
        s_open.closing_cache.lock().unwrap().len(),
        0,
        "non-closing focus path must skip all closing leaves"
    );
    assert!(s_open
        .set_closing_focus(Some((&[j0, j1], Some(NUM_CLASSES))))
        .is_err());

    s_open
        .set_closing_focus(Some((&[j0, j1], Some(cls_aa))))
        .unwrap();
    s_open.iterate();
    assert_eq!(
        s_open.closing_cache.lock().unwrap().len(),
        1,
        "focused closing node must populate exactly 1 cache entry"
    );
    s_open.set_closing_focus(None).unwrap();
    assert_eq!(s_open.closing_cache.lock().unwrap().len(), 0);

    // 9. Exact paired-moment pooling (combine_paired_mc): must preserve both batches
    // (no discarding batch 1) and match exact single-pass variance over concatenated samples.
    let samples_a = [1.5_f64, -3.0, 4.2, 0.8, -1.1, 2.7];
    let samples_b = [-0.5_f64, 2.1, -4.4, 3.3, 1.0, -2.2, 0.4, 5.1, -1.8, 0.9];
    let make_res = |xs: &[f64]| -> JointClosingCall {
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        let var = xs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        JointClosingCall {
            fold_ev: 100.0,
            call_ev: 100.0 + mean,
            diff_ev: mean,
            fold_ev_bb: 0.0,
            call_ev_bb: 0.0,
            diff_ev_bb: 0.0,
            bb_per_prize: 1.0,
            diff_ci95: 1.96 * (var / n).sqrt(),
            chip_diff_bb: 0.0,
            main_pot_share: 0.0,
            any_bounty_prob: 0.0,
            bounty_without_main_prob: 0.0,
            mean_call_cash_bounty: 0.0,
            samples: xs.len() as u64,
            exact: false,
            call_pots: vec![],
            fold_pots: vec![],
            call_refund: None,
            fold_refund: None,
        }
    };
    let res_a = make_res(&samples_a);
    let res_b = make_res(&samples_b);
    let (pf, pc, pci) = combine_paired_mc(&res_a, &res_b);
    let all: Vec<f64> = samples_a.iter().chain(&samples_b).copied().collect();
    let ref_all = make_res(&all);
    assert!((pf - ref_all.fold_ev).abs() < 1e-12);
    assert!((pc - ref_all.call_ev).abs() < 1e-12);
    assert!(((pc - pf) - ref_all.diff_ev).abs() < 1e-12);
    assert!((pci - ref_all.diff_ci95).abs() < 1e-12);
}

#[test]
fn fixed_45_multiway_boundary_set_and_full_tree_speed() {
    // Reproduces the fixed 45 (N, class) boundary table from wiki/pko-multiway-check.md
    // on the FULL 8-seat tree with ONLY the 7 path lock_points (previously hung >220s on iter 1).
    // Runs 24 and 96 DCFR iterations WITHOUT calling action_values beforehand, then checks
    // cache isolation (len == 1), timing, frequencies, and sign agreement against 10M/40M refs.
    let eq = Arc::new(EquityTable::standard());
    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions": ["UTG", "UTG1", "LJ", "HJ", "CO", "BTN", "SB", "BB"],
        "stack": 47.8,
        "stacks": [6.0, 6.0, 12.0, 12.0, 18.0, 18.0, 24.0, 47.8],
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
            "payouts": [3288.23, 3280.08, 2496.92, 1902.47, 1453.45, 1114.26, 858.02, 664.45],
            "bounties": {
                "seats": [1250.0, 100.0, 950.0, 1200.0, 850.0, 900.0, 1650.0, 850.0],
                "paid": 0.5
            }
        }
    }))
    .unwrap();

    let m_zero = vec![0.0f32; NUM_CLASSES];
    let m_early = class_mask("22+,A2s+,A8o+,K8s+,KTo+,Q9s+,QJo,J9s+,T9s,98s");
    let m_sb = class_mask("66+,ATs+,AJo+,KQs");

    // Fixed 45 (N, class, ref_ev, ref_ci_bonf) from wiki/pko-multiway-check.md
    // (204.8M Metal reference with simultaneous 45-hand Bonferroni interval 3.2608*SE for the
    // 11 deep-checked hands, and 10M CPU reference for the remaining 34 clearly resolved hands).
    type BoundaryCase = (usize, &'static [usize], &'static [(usize, f64, f64)]);
    let cases: &[BoundaryCase] = &[
        (
            4,
            &[0, 0, 0, 0, 1, 1, 2],
            &[
                (42, 0.308, 0.530),
                (111, -6.0065, 1.4404),
                (125, 8.8247, 1.4456),
                (138, 7.8305, 1.4455),
            ],
        ),
        (
            5,
            &[0, 0, 0, 1, 2, 1, 2],
            &[
                (0, 17.0643, 1.4510),
                (27, -17.3292, 1.4946),
                (40, 14.9140, 1.5106),
                (67, -8.8001, 1.4898),
                (81, 1.007, 0.545),
                (95, 9.8108, 1.4769),
                (123, -3.9903, 1.4452),
                (136, -12.2685, 1.4395),
                (148, -11.3793, 1.4489),
            ],
        ),
        (
            6,
            &[0, 0, 1, 1, 2, 1, 2],
            &[
                (13, -6.6266, 1.4753),
                (29, 31.2460, 1.4925),
                (30, 1.8296, 1.4773),
                (52, 3.8571, 1.4785),
                (85, -0.491, 0.514),
                (99, 1.976, 0.510),
                (113, -12.2613, 1.3803),
                (121, -22.8703, 1.4189),
                (127, -20.5544, 1.3708),
                (128, -0.236, 0.512),
                (132, -4.3100, 1.4272),
                (144, -16.5396, 1.4190),
                (145, 15.6062, 1.4359),
                (157, -5.8791, 1.4283),
                (161, 0.788, 0.520),
            ],
        ),
        (
            7,
            &[0, 1, 2, 1, 2, 1, 2],
            &[
                (16, 0.846, 0.537),
                (31, -23.7115, 1.4303),
                (65, -26.5254, 1.4290),
                (92, -15.3488, 1.4057),
                (106, 9.2261, 1.4137),
                (113, 4.9142, 1.3633),
                (115, -17.8249, 1.3386),
                (119, -21.1118, 1.3980),
                (131, -1.8976, 1.4080),
                (143, -25.227, 0.513),
                (156, -17.5217, 1.4125),
                (160, -21.1405, 1.4123),
            ],
        ),
        (
            8,
            &[1, 1, 2, 1, 2, 1, 2],
            &[
                (2, -17.9727, 1.3857),
                (18, -6.040, 0.504),
                (100, 29.7155, 1.3017),
                (101, 9.287, 0.471),
                (129, 17.898, 0.467),
            ],
        ),
    ];

    let start_stacks: Vec<f64> = (0..8).map(|i| cfg.stack_of(i) + cfg.ante_of(i)).collect();
    let (scale, _) = icm_scale_and_start_equity(&start_stacks, cfg.icm.as_ref().unwrap());

    let mut matched = 0usize;
    let mut flipped_clear = Vec::new();
    let mut flipped_close = Vec::new();
    let mut straddling = 0usize;

    // Helper: lock all off-path deviation subtrees to fold/check (matching wiki/pko-multiway-check.md)
    // so 96-iter DCFR isolates BB's closing node without paying 2^7 non-closing multiway leaves per iter.
    fn lock_offpath_fold_check(
        s: &mut PreflopSolver,
        path: &mut Vec<usize>,
        target_path: &[usize],
        m_zero: &[f32],
    ) {
        let Ok(v) = s.node_view(path) else {
            return;
        };
        if v.actions.is_empty() {
            return;
        }
        let on_target =
            path.len() <= target_path.len() && path.as_slice() == &target_path[..path.len()];
        if !on_target {
            let pol = BucketPolicy {
                raise_multiples: vec![],
                raise_sizes: vec![],
                call: m_zero.to_vec(),
                raise: m_zero.to_vec(),
                jam: m_zero.to_vec(),
                raise_size: "max".into(),
            };
            let _ = s.lock_point(path, Some(pol));
            // Only recurse into the fold/check action (index 0) since all other actions have 0 mass.
            path.push(0);
            lock_offpath_fold_check(s, path, target_path, m_zero);
            path.pop();
            return;
        }
        if path.len() == target_path.len() {
            return;
        }
        for a in 0..v.actions.len() {
            path.push(a);
            lock_offpath_fold_check(s, path, target_path, m_zero);
            path.pop();
        }
    }

    for &(n_live, path, hands) in cases {
        let mut s = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        s.set_multiway_equity_model("coupled_deck_v1").unwrap();
        let active_start = 8 - n_live;
        for step in 0..7 {
            let prefix = &path[..step];
            let v = s.node_view(prefix).unwrap();
            let act_kind = v.actions[path[step]].kind.as_str();
            let pol = if step < active_start {
                BucketPolicy {
                    raise_multiples: vec![],
                    raise_sizes: vec![],
                    call: m_zero.clone(),
                    raise: m_zero.clone(),
                    jam: m_zero.clone(),
                    raise_size: "max".into(),
                }
            } else {
                let m = if step == 6 {
                    m_sb.clone()
                } else {
                    m_early.clone()
                };
                match act_kind {
                    "jam" => jam_policy(m),
                    "call" => BucketPolicy {
                        raise_multiples: vec![],
                        raise_sizes: vec![],
                        call: m,
                        raise: m_zero.clone(),
                        jam: m_zero.clone(),
                        raise_size: "max".into(),
                    },
                    other => panic!("unexpected action {other} at N={n_live} step={step}"),
                }
            };
            s.lock_point(prefix, Some(pol)).unwrap();
        }
        let mut scratch_path = Vec::new();
        lock_offpath_fold_check(&mut s, &mut scratch_path, path, &m_zero);

        // Run 24 and 96 iterations WITHOUT calling action_values beforehand!
        let t_start = std::time::Instant::now();
        s.iterate();
        let t_iter1 = t_start.elapsed().as_secs_f64();
        let cache_len = s.closing_cache.lock().unwrap().len();
        assert!(
            cache_len >= 1,
            "isolated locked path must populate closing_cache for target node"
        );

        let t_rest24 = std::time::Instant::now();
        for _ in 1..24 {
            s.iterate();
        }
        let dt_2_24 = t_rest24.elapsed().as_secs_f64();
        let v24 = s.node_view(path).unwrap();
        let fi = v24.actions.iter().position(|a| a.kind == "fold").unwrap();
        let ci = v24.actions.iter().position(|a| a.kind == "call").unwrap();

        let t_rest96 = std::time::Instant::now();
        for _ in 24..96 {
            s.iterate();
        }
        let dt_25_96 = t_rest96.elapsed().as_secs_f64();
        let v96 = s.node_view(path).unwrap();
        let av = s.action_values(path).unwrap();
        let (target_node, _) = s.walk(path).unwrap();
        let solver_cis = s.closing_cache.lock().unwrap()[&target_node].diff_ci95;

        eprintln!(
            "FIXED45 N={n_live} model={} focus=None locks=path7+offpath: iter1={t_iter1:.3}s iter2..24={dt_2_24:.3}s iter25..96={dt_25_96:.3}s cache_len={cache_len}",
            s.multiway_equity_model()
        );
        let strat24 = v24.strategy.as_ref().unwrap();
        let strat96 = v96.strategy.as_ref().unwrap();
        for &(cls, ref_ev, ref_ci) in hands {
            let f_bb = av[fi * NUM_CLASSES + cls].unwrap() as f64;
            let c_bb = av[ci * NUM_CLASSES + cls].unwrap() as f64;
            let diff = (c_bb - f_bb) / scale;
            let s_ci = solver_cis[cls].unwrap_or(f32::NAN) as f64;
            let p24 = strat24[ci * NUM_CLASSES + cls];
            let p96 = strat96[ci * NUM_CLASSES + cls];
            let straddles = ref_ev.abs() <= ref_ci;
            let solver_unresolved = diff.abs() < s_ci;
            let sign_ok = (diff > 0.0) == (ref_ev > 0.0);
            let freq_ok = if ref_ev > 0.0 {
                p24 > 0.99 && p96 > 0.999
            } else {
                p24 < 0.01 && p96 < 0.001
            };
            let status = if straddles {
                "REF_STRADDLE"
            } else if sign_ok && freq_ok {
                if solver_unresolved {
                    "OK(SOLVER_UNRESOLVED)"
                } else {
                    "OK"
                }
            } else if solver_unresolved {
                "SOLVER_UNRESOLVED"
            } else {
                "MISMATCH"
            };
            eprintln!(
                "  N={n_live} cls={cls:3} diff={diff:+8.3}+/-{s_ci:5.2} ref={ref_ev:+8.3}+/-{ref_ci:.3} p24={p24:.6} p96={p96:.6} {status}"
            );
            if straddles {
                straddling += 1;
            } else if sign_ok && freq_ok {
                matched += 1;
            } else if !solver_unresolved || ref_ev.abs() >= 5.0 {
                flipped_clear.push((n_live, cls, diff, s_ci, ref_ev, p24, p96));
            } else {
                flipped_close.push((n_live, cls, diff, s_ci, ref_ev, p24, p96));
            }
        }
    }
    eprintln!(
        "FIXED45 SUMMARY: matched={matched} ref_straddling={straddling} solver_unresolved_flip={} clear_mismatch={}",
        flipped_close.len(),
        flipped_clear.len()
    );
    assert!(
        flipped_clear.is_empty(),
        "clear non-zero boundary hands flipped sign/freq: {flipped_clear:?}"
    );
    #[cfg(target_os = "macos")]
    if metal::is_available() {
        assert_eq!(
            matched, 42,
            "all 42 determined hands of 204.8M ref must match"
        );
        assert_eq!(
            straddling, 3,
            "exactly 3 near-zero hands straddle 204.8M ref"
        );
        assert!(
            flipped_close.is_empty(),
            "no determined 204.8M ref hand should flip on Metal: {flipped_close:?}"
        );
    }

    // Bounded full-tree speed regression (previously hung >220s on iter 1 with 7 lock_points on N=8):
    // 1) Full unpruned 8-seat tree with ONLY 7 path lock_points (no off-path locks, no focus):
    let path8: &[usize] = &[1, 1, 2, 1, 2, 1, 2];
    let mut s_full = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
    s_full.set_multiway_equity_model("coupled_deck_v1").unwrap();
    for step in 0..7 {
        let prefix = &path8[..step];
        let v = s_full.node_view(prefix).unwrap();
        let m = if step == 6 {
            m_sb.clone()
        } else {
            m_early.clone()
        };
        let pol = match v.actions[path8[step]].kind.as_str() {
            "jam" => jam_policy(m),
            "call" => BucketPolicy {
                raise_multiples: vec![],
                raise_sizes: vec![],
                call: m,
                raise: m_zero.clone(),
                jam: m_zero.clone(),
                raise_size: "max".into(),
            },
            other => panic!("unexpected action {other}"),
        };
        s_full.lock_point(prefix, Some(pol)).unwrap();
    }
    let t_full1 = std::time::Instant::now();
    s_full.iterate();
    let full1_s = t_full1.elapsed().as_secs_f64();
    let full_cache = s_full.closing_cache.lock().unwrap().len();
    eprintln!(
        "FULL-TREE N=8 (7 lock_points, no focus): iter1={full1_s:.3}s cache_len={full_cache}"
    );
    assert!(
        full_cache <= 2,
        "full 8-seat tree must only evaluate locked-ancestor closing nodes, got {full_cache}"
    );
    assert!(
        full1_s < 45.0,
        "full 8-seat tree iter 1 regressed: {full1_s:.2}s"
    );

    // 2) Interactive focused single-class N=8 (set_closing_focus with class AJo=#129):
    s_full.set_closing_focus(Some((path8, Some(129)))).unwrap();
    let t_foc1 = std::time::Instant::now();
    s_full.iterate();
    let foc1_s = t_foc1.elapsed().as_secs_f64();
    let foc_cache = s_full.closing_cache.lock().unwrap().len();
    eprintln!("FOCUSED N=8 (path8, cls=129): iter1={foc1_s:.3}s cache_len={foc_cache}");
    assert_eq!(foc_cache, 1);
    assert!(
        foc1_s < 15.0,
        "focused single-class iter 1 too slow: {foc1_s:.2}s"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn metal_parity_fractional_positions_sidepots_and_exhaustion() {
    if let Some(rc) = metal::init_error_code() {
        assert_eq!(
            rc, 2,
            "Metal init failed with error code {rc} (expected 2 = no Metal device, not shader/pipeline failure)"
        );
        // Headless macOS without Metal device: verify transparent CPU fallback still works.
        let spot = ClosingCallSpot {
            start_stacks: vec![10.0, 12.0, 18.0],
            antes: vec![0.0; 3],
            call_invested: vec![10.0, 12.0, 12.0],
            call_live: 0b111,
            fold_invested: vec![10.0, 12.0, 1.0],
            fold_live: 0b011,
            hero: 2,
            icm: IcmConfig {
                payouts: vec![50.0, 30.0, 20.0],
                field: vec![],
                field_groups: vec![],
                stack_off: 0.4,
                bounties: None,
                clockwise_bust_order: false,
            },
            opponent_ranges: vec![
                (0, Range::parse("AA,KK").unwrap()),
                (1, Range::parse("QQ,JJ").unwrap()),
            ],
        };
        let r = evaluate_closing_call(
            &spot,
            (card_from_str("As").unwrap(), card_from_str("Ks").unwrap()),
            None,
            JointAllInOptions {
                samples: 4_096,
                seed: 1,
                exact_three_way: false,
            },
        )
        .unwrap();
        assert!(r.diff_ev.is_finite() && r.samples == 4_096);
        return;
    }

    // 1. Bit-for-bit Metal vs CPU winner masks & <1e-9 f64 EV parity across N=3..=8,
    //    arbitrary hero positions (including 9-seat table & hero=0,2,5,8), fractional
    //    continuous weights, arbitrary side-pot ladders, BB ante, and uncalled returns.
    let icm_base = |n: usize| IcmConfig {
        payouts: PAYOUTS_FT[..n.min(PAYOUTS_FT.len())].to_vec(),
        field: vec![],
        field_groups: vec![],
        stack_off: 0.4,
        bounties: Some(Bounties {
            start: 0.0,
            seats: (0..n).map(|i| 500.0 + 175.0 * i as f64).collect(),
            elsewhere: 0.0,
            paid: 0.5,
        }),
        clockwise_bust_order: true,
    };

    let frac_r1 = Range::parse(
        "AsKd:0.13,QhQc:0.37,7s6s:0.50,2c2d:0.05,AcKh:0.29,JdJs:0.41,Td9d:0.63,5c5h:0.22,KcQc:0.87",
    )
    .unwrap();
    let frac_r2 = Range::parse("66+,ATs+,AJo+,KQs").unwrap();
    let mut frac_r3 = Range::parse("22+,A2s+,K8s+,Q9s+,J9s+,T9s,98s").unwrap();
    for (i, w) in frac_r3.weights.iter_mut().enumerate() {
        if *w > 0.0 {
            *w = 0.05 + 0.95 * ((i * 37) % 101) as f32 / 100.0;
        }
    }

    // Test matrix: (label, table_seats, call_live, hero, stacks, antes, call_inv, fold_inv, hero_str)
    let configs = vec![
        (
            "N=3 hero=0 short vs two deep + uncalled return",
            6,
            0b001101,
            0,
            vec![8.0, 20.0, 14.0, 25.0, 18.0, 30.0],
            vec![0.15; 6],
            vec![8.0, 0.15, 14.0, 25.0, 0.15, 1.15],
            vec![1.15, 0.15, 14.0, 25.0, 0.15, 1.15],
            "KsQs",
        ),
        (
            "N=4 hero=2 mid-stack BB-ante side pots",
            5,
            0b11110,
            2,
            vec![20.0, 7.0, 13.0, 19.0, 26.0],
            vec![0.0, 0.0, 0.0, 0.0, 1.0],
            vec![0.0, 7.0, 13.0, 19.0, 20.0],
            vec![0.0, 7.0, 1.0, 19.0, 20.0],
            "AsJh",
        ),
        (
            "N=6 hero=5 unequal 5 side pots",
            8,
            0b11111100,
            5,
            vec![10.0, 10.0, 5.0, 9.0, 13.0, 17.0, 22.0, 30.0],
            vec![0.15; 8],
            vec![0.15, 0.15, 5.0, 9.0, 13.0, 17.0, 22.0, 22.15],
            vec![0.15, 0.15, 5.0, 9.0, 13.0, 0.15, 22.0, 22.15],
            "9s8h",
        ),
        (
            "N=8 on 9-seat table hero=8 covers all 7 distinct stacks",
            9,
            0b111111110,
            8,
            vec![30.0, 5.0, 8.0, 11.0, 14.0, 17.0, 20.0, 24.0, 50.0],
            vec![0.15; 9],
            vec![0.15, 5.0, 8.0, 11.0, 14.0, 17.0, 20.0, 24.0, 24.15],
            vec![0.15, 5.0, 8.0, 11.0, 14.0, 17.0, 20.0, 24.0, 1.15],
            "As7s",
        ),
    ];

    let never_stop = || false;
    for (idx, (label, n, call_live, hero, stacks, antes, call_inv, fold_inv, hstr)) in
        configs.into_iter().enumerate()
    {
        let hcards_v = parse_cards(hstr).unwrap();
        let hero_cards = (hcards_v[0], hcards_v[1]);
        let fold_live = call_live & !(1u32 << hero);
        let opp_seats: Vec<usize> = (0..n)
            .filter(|&s| s != hero && (call_live & (1 << s)) != 0)
            .collect();
        let opponent_ranges: Vec<(usize, Range)> = opp_seats
            .iter()
            .enumerate()
            .map(|(j, &s)| {
                let r = match j % 3 {
                    0 => frac_r1.clone(),
                    1 => frac_r2.clone(),
                    _ => frac_r3.clone(),
                };
                (s, r)
            })
            .collect();
        let spot = ClosingCallSpot {
            start_stacks: stacks,
            antes,
            call_invested: call_inv,
            call_live,
            fold_invested: fold_inv,
            fold_live,
            hero,
            icm: icm_base(n),
            opponent_ranges,
        };
        let settled_call =
            settle_showdown_pots(&spot.antes, &spot.call_invested, spot.call_live).unwrap();
        let settled_fold =
            settle_showdown_pots(&spot.antes, &spot.fold_invested, spot.fold_live).unwrap();
        let mut prep =
            metal::PreparedMetalSpot::new(&spot, hero_cards, &settled_call, &settled_fold)
                .unwrap()
                .expect("non-tiny weights must pack into Metal Vose table");
        let mut pc = BranchPricer::new(&spot.start_stacks, &settled_call, &spot.icm, hero).unwrap();
        let mut pf = BranchPricer::new(&spot.start_stacks, &settled_fold, &spot.icm, hero).unwrap();

        // Bit-for-bit winner mask verification AND < 1e-9 f64 Call/Fold EV parity on identical 16,384 deals.
        let seed = 0x2026_1226_u64 + (idx as u64) * 997;
        let (cpu_same_call, cpu_same_fold) = prep
            .verify_raw_chunk_parity(16_384, seed, &mut pc, &mut pf)
            .unwrap_or_else(|e| panic!("{label}: {e}"));

        let metal::MetalRunOutcome::Done(st) =
            prep.run(16_384, seed, &mut pc, &mut pf, &never_stop)
        else {
            panic!("{label}: Metal run failed");
        };
        assert!(
            (st.call_ev - cpu_same_call).abs() < 1e-9 && (st.fold_ev - cpu_same_fold).abs() < 1e-9,
            "{label}: same-deal f64 mismatch call={:.12} vs {:.12}, fold={:.12} vs {:.12}",
            st.call_ev,
            cpu_same_call,
            st.fold_ev,
            cpu_same_fold
        );
        let (scale, start_eq) = icm_scale_and_start_equity(&spot.start_stacks, &spot.icm);
        // Compare against CPU MC statistical parity on 200k draws (within 4*SE).
        let cpu_res = evaluate_closing_call_cpu_mc(
            &spot,
            hero_cards,
            &settled_call,
            &settled_fold,
            &pc,
            &pf,
            scale,
            start_eq[hero],
            100_000,
            seed ^ 0xBEEF,
            &never_stop,
        )
        .unwrap();
        let metal_res = evaluate_closing_call(
            &spot,
            hero_cards,
            None,
            JointAllInOptions {
                samples: 100_000,
                seed: seed ^ 0xCAFE,
                exact_three_way: false,
            },
        )
        .unwrap();
        let comb_se =
            ((cpu_res.diff_ci95 / 1.96).powi(2) + (metal_res.diff_ci95 / 1.96).powi(2)).sqrt();
        assert!(
            (cpu_res.diff_ev - metal_res.diff_ev).abs() <= 4.5 * comb_se + 1e-6,
            "{label}: CPU {:.3} vs Metal {:.3} (SE={comb_se:.3})",
            cpu_res.diff_ev,
            metal_res.diff_ev
        );
        assert!(st.call_ev.is_finite() && st.fold_ev.is_finite());
    }

    // 2. Edge-case 7-card evaluator check on Metal vs `evaluate7` (wheel SF, quads+kicker,
    //    2-trips FH, 3-pair two-pair, wheel straight, board-plays tie): test via single-combo
    //    opponents so every deal exercises concrete edge hands on GPU.
    let edge_hands = [
        ("As2s", "AcAd", "KcKd", "QcQd"),
        ("KhKd", "3c3d", "4h4s", "2c2d"),
        ("As5d", "6c4h", "7s8s", "JsJh"),
    ];
    for (i, (h0, o1, o2, o3)) in edge_hands.into_iter().enumerate() {
        let hc = parse_cards(h0).unwrap();
        let spot = ClosingCallSpot {
            start_stacks: vec![10.0, 12.0, 15.0, 20.0],
            antes: vec![0.0; 4],
            call_invested: vec![10.0, 12.0, 15.0, 15.0],
            call_live: 0b1111,
            fold_invested: vec![10.0, 12.0, 15.0, 1.0],
            fold_live: 0b0111,
            hero: 3,
            icm: icm_base(4),
            opponent_ranges: vec![
                (0, Range::parse(o1).unwrap()),
                (1, Range::parse(o2).unwrap()),
                (2, Range::parse(o3).unwrap()),
            ],
        };
        let sc = settle_showdown_pots(&spot.antes, &spot.call_invested, spot.call_live).unwrap();
        let sf = settle_showdown_pots(&spot.antes, &spot.fold_invested, spot.fold_live).unwrap();
        let mut prep = metal::PreparedMetalSpot::new(&spot, (hc[0], hc[1]), &sc, &sf)
            .unwrap()
            .expect("single-combo weights must pack into Metal Vose table");
        let mut pc = BranchPricer::new(&spot.start_stacks, &sc, &spot.icm, 3).unwrap();
        let mut pf = BranchPricer::new(&spot.start_stacks, &sf, &spot.icm, 3).unwrap();
        let (cc, cf) = prep
            .verify_raw_chunk_parity(8_192, 0xE000 + i as u64, &mut pc, &mut pf)
            .unwrap();
        let metal::MetalRunOutcome::Done(st) =
            prep.run(8_192, 0xE000 + i as u64, &mut pc, &mut pf, &never_stop)
        else {
            panic!("edge hand {i}: Metal run failed");
        };
        assert!((st.call_ev - cc).abs() < 1e-9 && (st.fold_ev - cf).abs() < 1e-9);
    }

    // 3. Fractional-weight unbiasedness check against exact 3-way enumeration.
    let hc_3 = (card_from_str("Ah").unwrap(), card_from_str("Ks").unwrap());
    let spot_frac_exact = ClosingCallSpot {
        start_stacks: vec![10.0, 12.0, 18.0],
        antes: vec![0.0; 3],
        call_invested: vec![10.0, 12.0, 12.0],
        call_live: 0b111,
        fold_invested: vec![10.0, 12.0, 1.0],
        fold_live: 0b011,
        hero: 2,
        icm: icm_base(3),
        opponent_ranges: vec![
            (0, Range::parse("AsKd:0.17,2c2d:0.83").unwrap()),
            (1, Range::parse("AdKh:0.31,QcQd:0.69").unwrap()),
        ],
    };
    let exact_ref = evaluate_closing_call(
        &spot_frac_exact,
        hc_3,
        Some(&exact_eq()),
        JointAllInOptions {
            exact_three_way: true,
            ..Default::default()
        },
    )
    .unwrap();
    let metal_frac = evaluate_closing_call(
        &spot_frac_exact,
        hc_3,
        Some(&exact_eq()),
        JointAllInOptions {
            samples: 1_024_000,
            seed: 424_242,
            exact_three_way: false,
        },
    )
    .unwrap();
    assert!(
        (metal_frac.diff_ev - exact_ref.diff_ev).abs() <= 2.5 * metal_frac.diff_ci95,
        "fractional alias bias: metal={:.4} ± {:.4} vs exact={:.4}",
        metal_frac.diff_ev,
        metal_frac.diff_ci95,
        exact_ref.diff_ev
    );

    // 4. Exhaustion handling:
    // 4a. Impossible card overlap above METAL_MIN_SAMPLES must error cleanly (no silent corruption).
    let aa_r = Range::parse("AA").unwrap();
    let impossible = ClosingCallSpot {
        start_stacks: vec![10.0, 10.0, 10.0],
        antes: vec![0.0; 3],
        call_invested: vec![10.0, 10.0, 10.0],
        call_live: 0b111,
        fold_invested: vec![10.0, 10.0, 1.0],
        fold_live: 0b011,
        hero: 2,
        icm: icm_base(3),
        opponent_ranges: vec![(0, aa_r.clone()), (1, aa_r)],
    };
    assert!(evaluate_closing_call(
        &impossible,
        (card_from_str("As").unwrap(), card_from_str("Ah").unwrap()),
        None,
        JointAllInOptions {
            samples: 8_192,
            seed: 1,
            exact_three_way: false,
        },
    )
    .is_err());

    // 4b. Rare compatible deal triggering GPU retry limit cleanly falls back to CPU with exact CPU parity.
    let rare_r = Range::parse("AcKh:0.44,QhQc:0.56,2c2d:0.001").unwrap();
    let rare_spot = ClosingCallSpot {
        start_stacks: vec![10.0, 12.0, 15.0, 20.0],
        antes: vec![0.0; 4],
        call_invested: vec![10.0, 12.0, 15.0, 15.0],
        call_live: 0b1111,
        fold_invested: vec![10.0, 12.0, 15.0, 1.0],
        fold_live: 0b0111,
        hero: 3,
        icm: icm_base(4),
        opponent_ranges: vec![(0, rare_r.clone()), (1, rare_r.clone()), (2, rare_r)],
    };
    let rare_hc = (card_from_str("As").unwrap(), card_from_str("7s").unwrap());
    let rsc = settle_showdown_pots(
        &rare_spot.antes,
        &rare_spot.call_invested,
        rare_spot.call_live,
    )
    .unwrap();
    let rsf = settle_showdown_pots(
        &rare_spot.antes,
        &rare_spot.fold_invested,
        rare_spot.fold_live,
    )
    .unwrap();
    let mut rpc = BranchPricer::new(&rare_spot.start_stacks, &rsc, &rare_spot.icm, 3).unwrap();
    let mut rpf = BranchPricer::new(&rare_spot.start_stacks, &rsf, &rare_spot.icm, 3).unwrap();
    let mut rprep = metal::PreparedMetalSpot::new(&rare_spot, rare_hc, &rsc, &rsf)
        .unwrap()
        .expect("0.001 weight fits in 32-bit Vose");
    assert!(matches!(
        rprep.run(4_096, 17, &mut rpc, &mut rpf, &never_stop),
        metal::MetalRunOutcome::Exhausted
    ));
    let rare_res = evaluate_closing_call(
        &rare_spot,
        rare_hc,
        None,
        JointAllInOptions {
            samples: 4_096,
            seed: 17,
            exact_three_way: false,
        },
    )
    .unwrap();
    let (rscale, req) = icm_scale_and_start_equity(&rare_spot.start_stacks, &rare_spot.icm);
    let rare_cpu = evaluate_closing_call_cpu_mc(
        &rare_spot,
        rare_hc,
        &rsc,
        &rsf,
        &rpc,
        &rpf,
        rscale,
        req[3],
        4_096,
        17,
        &never_stop,
    )
    .unwrap();
    assert_eq!(rare_res.diff_ev.to_bits(), rare_cpu.diff_ev.to_bits());
    assert_eq!(rare_res.samples, 4_096);

    // 4c. Ultra-tiny positive weight (< 2^-32) underflows 32-bit Vose -> returns None -> CPU fallback.
    let mut tiny_r = Range::default();
    tiny_r.weights[combo_index(card_from_str("Ac").unwrap(), card_from_str("Kh").unwrap())] = 1.0;
    tiny_r.weights[combo_index(card_from_str("2c").unwrap(), card_from_str("2d").unwrap())] = 1e-11;
    let tiny_spot = ClosingCallSpot {
        opponent_ranges: vec![
            (0, tiny_r),
            (1, Range::parse("QhQc").unwrap()),
            (2, Range::parse("JsJh").unwrap()),
        ],
        ..rare_spot
    };
    assert!(
        metal::PreparedMetalSpot::new(&tiny_spot, rare_hc, &rsc, &rsf)
            .unwrap()
            .is_none()
    );
    let tiny_res = evaluate_closing_call(
        &tiny_spot,
        rare_hc,
        None,
        JointAllInOptions {
            samples: 4_096,
            seed: 23,
            exact_three_way: false,
        },
    )
    .unwrap();
    assert!(tiny_res.diff_ev.is_finite() && tiny_res.samples == 4_096);

    // 5. Thread-safety + Metal vs CPU speed benchmark on 8-way PKO spot.
    let start8: Vec<f64> = STACKS_2_8.iter().map(|s| s + 0.15).collect();
    let antes8 = vec![0.15; 8];
    let mut call_inv8 = antes8.clone();
    let mut fold_inv8 = antes8.clone();
    for i in 0..7 {
        call_inv8[i] += STACKS_2_8[i];
        fold_inv8[i] += STACKS_2_8[i];
    }
    call_inv8[7] += 24.0;
    fold_inv8[7] += 1.0;
    let ra = Range::parse(RANGE_A).unwrap();
    let rb = Range::parse(RANGE_B).unwrap();
    let spot8 = ClosingCallSpot {
        start_stacks: start8,
        antes: antes8,
        call_invested: call_inv8,
        call_live: 0xFF,
        fold_invested: fold_inv8,
        fold_live: 0x7F,
        hero: 7,
        icm: IcmConfig {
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
            clockwise_bust_order: false,
        },
        opponent_ranges: (0..7)
            .map(|s| (s, if s == 6 { rb.clone() } else { ra.clone() }))
            .collect(),
    };
    let asjh = (card_from_str("As").unwrap(), card_from_str("Jh").unwrap());

    // Concurrent dispatches from 4 threads synchronized with a Barrier must match
    // sequential single-thread references bit-for-bit (proving zero cross-thread buffer aliasing).
    let seq_refs: Vec<JointClosingCall> = (0..4)
        .map(|tid| {
            evaluate_closing_call(
                &spot8,
                asjh,
                None,
                JointAllInOptions {
                    samples: 16_384,
                    seed: 700 + tid as u64,
                    exact_three_way: false,
                },
            )
            .unwrap()
        })
        .collect();
    let barrier = Arc::new(std::sync::Barrier::new(4));
    let handles: Vec<_> = (0..4)
        .map(|tid| {
            let sp = spot8.clone();
            let b = barrier.clone();
            std::thread::spawn(move || {
                b.wait();
                evaluate_closing_call(
                    &sp,
                    asjh,
                    None,
                    JointAllInOptions {
                        samples: 16_384,
                        seed: 700 + tid as u64,
                        exact_three_way: false,
                    },
                )
                .unwrap()
            })
        })
        .collect();
    for (tid, h) in handles.into_iter().enumerate() {
        let r = h.join().unwrap();
        assert_eq!(r.samples, 16_384);
        assert_eq!(
            r.diff_ev.to_bits(),
            seq_refs[tid].diff_ev.to_bits(),
            "thread {tid} Metal output drifted from sequential ref"
        );
    }

    // Benchmark Metal vs CPU on 8-way spot (requiring Done + exact sample count)
    let sc8 = settle_showdown_pots(&spot8.antes, &spot8.call_invested, spot8.call_live).unwrap();
    let sf8 = settle_showdown_pots(&spot8.antes, &spot8.fold_invested, spot8.fold_live).unwrap();
    let mut pc8 = BranchPricer::new(&spot8.start_stacks, &sc8, &spot8.icm, 7).unwrap();
    let mut pf8 = BranchPricer::new(&spot8.start_stacks, &sf8, &spot8.icm, 7).unwrap();
    let (scale8, eq8) = icm_scale_and_start_equity(&spot8.start_stacks, &spot8.icm);
    let mut prep8 = metal::PreparedMetalSpot::new(&spot8, asjh, &sc8, &sf8)
        .unwrap()
        .expect("8-way ranges fit in Vose");
    // Warm up Metal + BranchPricer cache
    assert!(matches!(
        prep8.run(4_096, 1, &mut pc8, &mut pf8, &never_stop),
        metal::MetalRunOutcome::Done(st) if st.samples == 4_096
    ));
    for &n_draws in &[256u64, 4_096, 16_000, 64_000, 256_000, 1_024_000] {
        let t_cpu = std::time::Instant::now();
        let cpu_b = evaluate_closing_call_cpu_mc(
            &spot8,
            asjh,
            &sc8,
            &sf8,
            &pc8,
            &pf8,
            scale8,
            eq8[7],
            n_draws,
            999,
            &never_stop,
        )
        .unwrap();
        let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;
        assert_eq!(cpu_b.samples, n_draws);

        let t_gpu = std::time::Instant::now();
        let metal::MetalRunOutcome::Done(gpu_b) =
            prep8.run(n_draws, 999, &mut pc8, &mut pf8, &never_stop)
        else {
            panic!("Metal benchmark failed at n_draws={n_draws}");
        };
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;
        assert_eq!(gpu_b.samples, n_draws);
        eprintln!(
            "METAL_BENCH N=8 samples={n_draws:9}: cpu={cpu_ms:8.2}ms metal={gpu_ms:7.2}ms speedup={:.2}x",
            cpu_ms / gpu_ms.max(1e-6)
        );
    }
}

#[test]
fn focused_a7s_53o_nearzero_and_stop_cancellation() {
    use std::sync::atomic::AtomicBool;

    let eq = Arc::new(EquityTable::standard());
    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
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
    let m_zero = vec![0.0f32; NUM_CLASSES];
    let m_early = class_mask(RANGE_A);
    let m_sb = class_mask(RANGE_B);
    let start_stacks: Vec<f64> = (0..8).map(|i| cfg.stack_of(i) + cfg.ante_of(i)).collect();
    let (scale, _) = icm_scale_and_start_equity(&start_stacks, cfg.icm.as_ref().unwrap());

    let build_path_locked = |n_live: usize, path: &[usize]| -> PreflopSolver {
        let mut s = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        s.set_multiway_equity_model("coupled_deck_v1").unwrap();
        let active_start = 8 - n_live;
        for step in 0..7 {
            let prefix = &path[..step];
            let v = s.node_view(prefix).unwrap();
            let pol = if step < active_start {
                fold_policy()
            } else {
                let m = if step == 6 {
                    m_sb.clone()
                } else {
                    m_early.clone()
                };
                match v.actions[path[step]].kind.as_str() {
                    "jam" => jam_policy(m),
                    "call" => BucketPolicy {
                        raise_multiples: vec![],
                        raise_sizes: vec![],
                        call: m,
                        raise: m_zero.clone(),
                        jam: m_zero.clone(),
                        raise_size: "max".into(),
                    },
                    other => panic!("unexpected action {other}"),
                }
            };
            s.lock_point(prefix, Some(pol)).unwrap();
        }
        s
    };

    // Focused single-class checks on FULL 8,003-node tree (no off-path locks, no action_values before iterate).
    type FocusCase = (&'static str, usize, &'static [usize], usize, Option<f64>);
    let focus_cases: &[FocusCase] = &[
        ("N=6 A7s #161", 6, &[0, 0, 1, 1, 2, 1, 2], 161, Some(0.788)),
        ("N=7 53o #16", 7, &[0, 1, 2, 1, 2, 1, 2], 16, Some(0.846)),
        ("N=8 AJo #129", 8, &[1, 1, 2, 1, 2, 1, 2], 129, Some(17.898)),
        ("N=4 55 #42", 4, &[0, 0, 0, 0, 1, 1, 2], 42, None),
        ("N=6 98o #85", 6, &[0, 0, 1, 1, 2, 1, 2], 85, None),
        ("N=6 KJo #128", 6, &[0, 0, 1, 1, 2, 1, 2], 128, None),
    ];

    for &(label, n_live, path, cls, _want_pos) in focus_cases {
        let mut s = build_path_locked(n_live, path);
        s.set_closing_focus(Some((path, Some(cls)))).unwrap();
        assert!(s.focus_ancestors_all_fixed());

        let t0 = std::time::Instant::now();
        for _ in 0..24 {
            assert!(s.try_iterate(), "{label}: iter failed");
        }
        let t24 = t0.elapsed().as_secs_f64();
        let v24 = s.node_view(path).unwrap();
        let fi = v24.actions.iter().position(|a| a.kind == "fold").unwrap();
        let ci = v24.actions.iter().position(|a| a.kind == "call").unwrap();
        let p24 = v24.strategy.as_ref().unwrap()[ci * NUM_CLASSES + cls];

        for _ in 24..96 {
            assert!(s.try_iterate(), "{label}: iter failed");
        }
        let t96 = t0.elapsed().as_secs_f64();
        let v96 = s.node_view(path).unwrap();
        let p96 = v96.strategy.as_ref().unwrap()[ci * NUM_CLASSES + cls];
        // Read solver-trained cache values BEFORE calling `action_values()`.
        let (target_node, _) = s.walk(path).unwrap();
        let (dcfr_diff, s_ci) = {
            let guard = s.closing_cache.lock().unwrap();
            let entry = &guard[&target_node];
            let d = (entry.call_bb[cls].unwrap() - entry.fold_bb[cls].unwrap()) as f64 / scale;
            let ci_val = entry.diff_ci95[cls].unwrap() as f64;
            (d, ci_val)
        };
        let av = s.action_values(path).unwrap();
        let diff = (av[ci * NUM_CLASSES + cls].unwrap() - av[fi * NUM_CLASSES + cls].unwrap())
            as f64
            / scale;
        assert!((diff - dcfr_diff).abs() < 1e-4);
        eprintln!(
            "FOCUSED_CHECK {label}: diff={diff:+.3}+/-{s_ci:.2} p24={p24:.6} p96={p96:.6} t24={t24:.3}s t96={t96:.3}s"
        );
        assert!(diff.is_finite() && s_ci.is_finite() && s_ci > 0.0);
        assert!(t96 < 15.0, "{label} hung or too slow: {t96:.2}s");
        #[cfg(target_os = "macos")]
        if metal::is_available() {
            if let Some(ref_ev) = _want_pos {
                assert_eq!(
                    diff > 0.0,
                    ref_ev > 0.0,
                    "{label}: expected positive sign, got {diff:+.3} ± {s_ci:.2}"
                );
                assert!(p24 > 0.99 && p96 > 0.999, "{label}: p24={p24} p96={p96}");
                if ref_ev.abs() < 2.0 {
                    // Confirm stepped refinement actually escalated to deep 64M budget (not stopped early at ±4.0).
                    assert!(
                        s_ci < 0.70,
                        "{label}: expected tight 64M CI < 0.70, got {s_ci:.3}"
                    );
                }
            }
        }
    }

    // Stop flag cancellation: both pre-set flag AND mid-refinement cancellation inside stepped loop!
    let path6: &[usize] = &[0, 0, 1, 1, 2, 1, 2];
    let mut s_stop = build_path_locked(6, path6);
    s_stop.set_closing_focus(Some((path6, Some(161)))).unwrap();
    let flag = Arc::new(AtomicBool::new(true));
    s_stop.set_stop_flag(Some(flag));
    assert!(!s_stop.try_iterate());
    assert!(s_stop.action_values(path6).is_err());
    assert_eq!(s_stop.closing_cache.lock().unwrap().len(), 0);

    // Mid-refinement stop check: fire stop after stage 0 starts (poll #5 inside stepped refinement).
    s_stop.set_stop_flag(None);
    let (node6, reaches6) = s_stop.walk(path6).unwrap();
    let info6 = inspect_closing_allin(&s_stop, node6).unwrap();
    let spot6 = build_spot_from_solver(&s_stop, node6, &info6, &reaches6).unwrap();
    let sc6 = settle_showdown_pots(&spot6.antes, &spot6.call_invested, spot6.call_live).unwrap();
    let sf6 = settle_showdown_pots(&spot6.antes, &spot6.fold_invested, spot6.fold_live).unwrap();
    let mut pc6 = BranchPricer::new(&spot6.start_stacks, &sc6, &spot6.icm, spot6.hero).unwrap();
    let mut pf6 = BranchPricer::new(&spot6.start_stacks, &sf6, &spot6.icm, spot6.hero).unwrap();
    let (sc_val, eq_val) = icm_scale_and_start_equity(&spot6.start_stacks, &spot6.icm);
    let polls = std::sync::atomic::AtomicUsize::new(0);
    let mid_stop = || polls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 4;
    let res_mid = refine_boundary_class_stepped(
        &spot6,
        canonical_combo(161),
        &sc6,
        &sf6,
        &mut pc6,
        &mut pf6,
        sc_val,
        eq_val[spot6.hero],
        0x7a11_4801,
        &mid_stop,
    );
    assert!(
        res_mid.is_err(),
        "mid-refinement stop must abort and return Err"
    );
    assert!(
        polls.load(std::sync::atomic::Ordering::Relaxed) >= 5,
        "stop_check must actually be polled inside the refinement loop"
    );
}

#[test]
fn closing_focus_pruning_bit_exact_and_free_ancestor_safety() {
    let eq = Arc::new(EquityTable::standard());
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
    let m_zero = vec![0.0f32; NUM_CLASSES];
    let m_early = class_mask(RANGE_A);
    let m_sb = class_mask(RANGE_B);
    let path8: &[usize] = &[1, 1, 2, 1, 2, 1, 2];

    let build_8way_7locks = || -> PreflopSolver {
        let mut s = PreflopSolver::new(cfg8.clone(), eq.clone()).unwrap();
        s.set_multiway_equity_model("coupled_deck_v1").unwrap();
        for step in 0..7 {
            let prefix = &path8[..step];
            let v = s.node_view(prefix).unwrap();
            let m = if step == 6 {
                m_sb.clone()
            } else {
                m_early.clone()
            };
            let pol = match v.actions[path8[step]].kind.as_str() {
                "jam" => jam_policy(m),
                "call" => BucketPolicy {
                    raise_multiples: vec![],
                    raise_sizes: vec![],
                    call: m,
                    raise: m_zero.clone(),
                    jam: m_zero.clone(),
                    raise_size: "max".into(),
                },
                other => panic!("unexpected action {other}"),
            };
            s.lock_point(prefix, Some(pol)).unwrap();
        }
        s
    };

    // --- 1. N=8 AJo #129 (8,003 nodes, 7 path locks, no off-path locks) ---
    // Bit-for-bit equality of all 169 ΔEV and all 676 call frequencies at iters 1, 12, 24, 96
    // against isolated reference, PLUS bit-for-bit equality on iter 1..=2 vs unpruned full tree!
    let mut s_pruned = build_8way_7locks();
    assert_eq!(s_pruned.nodes.len(), 8_003);
    s_pruned
        .set_closing_focus(Some((path8, Some(129))))
        .unwrap();
    assert!(s_pruned.focus_ancestors_all_fixed());

    let mut s_iso = build_8way_7locks();
    // Lock all off-path branches to fold/check (the old isolated reference setup)
    fn lock_offpath(s: &mut PreflopSolver, path: &mut Vec<usize>, target_path: &[usize]) {
        let Ok(v) = s.node_view(path) else { return };
        if v.actions.is_empty() {
            return;
        }
        let on_target =
            path.len() <= target_path.len() && path.as_slice() == &target_path[..path.len()];
        if !on_target {
            let _ = s.lock_point(path, Some(fold_policy()));
            path.push(0);
            lock_offpath(s, path, target_path);
            path.pop();
            return;
        }
        if path.len() == target_path.len() {
            return;
        }
        for a in 0..v.actions.len() {
            path.push(a);
            lock_offpath(s, path, target_path);
            path.pop();
        }
    }
    lock_offpath(&mut s_iso, &mut Vec::new(), path8);
    s_iso.set_closing_focus(Some((path8, Some(129)))).unwrap();
    // Disable focus off-path pruning on `s_iso` so it genuinely walks its isolated tree.
    s_iso.closing_focus_path.clear();

    let v0 = s_pruned.node_view(path8).unwrap();
    let fi8 = v0.actions.iter().position(|a| a.kind == "fold").unwrap();
    let ci8 = v0.actions.iter().position(|a| a.kind == "call").unwrap();

    let mut pruned_times = [0.0f64; 4];
    let mut iso_times = [0.0f64; 4];
    let mut t_p_acc = 0.0f64;
    let mut t_i_acc = 0.0f64;
    let checkpoints = [1u32, 12, 24, 96];
    let mut cur_iter = 0u32;
    for (ci_idx, &cp) in checkpoints.iter().enumerate() {
        let t_p = std::time::Instant::now();
        while cur_iter < cp {
            assert!(s_pruned.try_iterate(), "pruned iter failed at cp={cp}");
            cur_iter += 1;
        }
        t_p_acc += t_p.elapsed().as_secs_f64();
        pruned_times[ci_idx] = t_p_acc;

        let t_i = std::time::Instant::now();
        while s_iso.iteration < cp {
            assert!(s_iso.try_iterate(), "iso iter failed at cp={cp}");
        }
        t_i_acc += t_i.elapsed().as_secs_f64();
        iso_times[ci_idx] = t_i_acc;

        let sp = s_pruned.node_view(path8).unwrap().strategy.unwrap();
        let si = s_iso.node_view(path8).unwrap().strategy.unwrap();
        for h in 0..NUM_CLASSES {
            assert_eq!(
                sp[ci8 * NUM_CLASSES + h].to_bits(),
                si[ci8 * NUM_CLASSES + h].to_bits(),
                "iter {cp} cls {h} call freq bit mismatch"
            );
            assert_eq!(
                sp[fi8 * NUM_CLASSES + h].to_bits(),
                si[fi8 * NUM_CLASSES + h].to_bits(),
                "iter {cp} cls {h} fold freq bit mismatch"
            );
        }
    }
    let av_p = s_pruned.action_values(path8).unwrap();
    let av_i = s_iso.action_values(path8).unwrap();
    for h in 0..NUM_CLASSES {
        let dp = av_p[ci8 * NUM_CLASSES + h].unwrap() - av_p[fi8 * NUM_CLASSES + h].unwrap();
        let di = av_i[ci8 * NUM_CLASSES + h].unwrap() - av_i[fi8 * NUM_CLASSES + h].unwrap();
        assert_eq!(
            dp.to_bits(),
            di.to_bits(),
            "96-iter cls {h} dEV bit mismatch: {dp} vs {di}"
        );
    }
    eprintln!(
        "AJO_8WAY_PRUNE (8003 nodes): pruned(1/12/24/96)={:.3}/{:.3}/{:.3}/{:.3}s vs iso={:.3}/{:.3}/{:.3}/{:.3}s",
        pruned_times[0], pruned_times[1], pruned_times[2], pruned_times[3],
        iso_times[0], iso_times[1], iso_times[2], iso_times[3],
    );
    assert!(
        pruned_times[3] - pruned_times[0] < 1.0,
        "pruned iters 2..96 on N=8 AJo too slow: {:.3}s",
        pruned_times[3] - pruned_times[0]
    );
    assert!(
        pruned_times[3] < 15.0,
        "pruned 96-iter N=8 AJo too slow under load: {:.3}s",
        pruned_times[3]
    );

    // Also verify bit-for-bit parity vs ACTUAL unpruned 8,003-node full tree on 2 iterations!
    let mut s_full_unpruned = build_8way_7locks();
    s_full_unpruned
        .set_closing_focus(Some((path8, Some(129))))
        .unwrap();
    s_full_unpruned.closing_focus_path.clear();
    let mut s_full_pruned = build_8way_7locks();
    s_full_pruned
        .set_closing_focus(Some((path8, Some(129))))
        .unwrap();
    let t_u = std::time::Instant::now();
    for _ in 0..2 {
        s_full_unpruned.iterate();
    }
    let unpruned_2i = t_u.elapsed().as_secs_f64();
    let t_pr = std::time::Instant::now();
    for _ in 0..2 {
        s_full_pruned.iterate();
    }
    let pruned_2i = t_pr.elapsed().as_secs_f64();
    eprintln!("AJO_8WAY_UNPRUNED_2I: full_unpruned={unpruned_2i:.3}s vs pruned={pruned_2i:.3}s");
    let sp2 = s_full_pruned.node_view(path8).unwrap().strategy.unwrap();
    let su2 = s_full_unpruned.node_view(path8).unwrap().strategy.unwrap();
    assert_eq!(sp2.len(), su2.len());
    for (x, y) in sp2.iter().zip(&su2) {
        assert_eq!(x.to_bits(), y.to_bits(), "2-iter full vs pruned mismatch");
    }

    // --- 2. Free-ancestor safety (plain DCFR, forced_sigma zero-mass with prune=false, and RNR) ---
    let cfg3: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions": ["BTN", "SB", "BB"],
        "stack": 15.0,
        "posts": [0.0, 0.5, 1.0],
        "ante": 0.15,
        "limp": false,
        "open_raises": [2.5],
        "raise_mults": [],
        "max_raises": 2,
        "add_allin": true,
        "allin_threshold": 0.85,
        "rake_pct": 0.0,
        "card_removal": true,
        "realization": "raw",
        "icm": {
            "payouts": [50.0, 30.0, 20.0],
            "bounties": { "seats": [12.0, 5.0, 8.0], "paid": 0.5 }
        }
    }))
    .unwrap();
    let s3_probe = PreflopSolver::new(cfg3.clone(), eq.clone()).unwrap();
    let j0 = s3_probe
        .node_view(&[])
        .unwrap()
        .actions
        .iter()
        .position(|a| a.kind == "jam")
        .unwrap();
    let c1 = s3_probe
        .node_view(&[j0])
        .unwrap()
        .actions
        .iter()
        .position(|a| a.kind == "call")
        .unwrap();
    let path3: &[usize] = &[j0, c1];
    assert!(s3_probe.is_closing_allin(path3).unwrap());
    let cls_kqs = class_index(11, 10, true);

    // 2a. Strict ancestor 0 (BTN) is FREE, ancestor 1 (SB) is locked -> off-path pruning MUST stay OFF!
    let mut s_free = PreflopSolver::new(cfg3.clone(), eq.clone()).unwrap();
    s_free
        .lock_point(
            &[j0],
            Some(BucketPolicy {
                raise_multiples: vec![],
                raise_sizes: vec![],
                call: m_sb.clone(),
                raise: m_zero.clone(),
                jam: m_zero.clone(),
                raise_size: "max".into(),
            }),
        )
        .unwrap();
    s_free
        .set_closing_focus(Some((path3, Some(cls_kqs))))
        .unwrap();
    assert!(
        !s_free.focus_ancestors_all_fixed(),
        "free strict ancestor must keep focus off-path pruning disabled"
    );

    let mut s_free_ref = PreflopSolver::new(cfg3.clone(), eq.clone()).unwrap();
    s_free_ref
        .lock_point(
            &[j0],
            Some(BucketPolicy {
                raise_multiples: vec![],
                raise_sizes: vec![],
                call: m_sb.clone(),
                raise: m_zero.clone(),
                jam: m_zero.clone(),
                raise_size: "max".into(),
            }),
        )
        .unwrap();
    s_free_ref
        .set_closing_focus(Some((path3, Some(cls_kqs))))
        .unwrap();
    s_free_ref.closing_focus_path.clear();

    for _ in 0..12 {
        s_free.iterate();
        s_free_ref.iterate();
    }
    for node_idx in 0..s_free.nodes.len() {
        if s_free.nodes[node_idx].kind == KIND_ACTION {
            let a = s_free.average_strategy(node_idx);
            let b = s_free_ref.average_strategy(node_idx);
            for (x, y) in a.iter().zip(&b) {
                assert_eq!(x.to_bits(), y.to_bits(), "free-ancestor node {node_idx}");
            }
        }
    }
    // Verify off-path root node actually trained away from uniform (was NOT pruned!)
    let root_strat = s_free.average_strategy(0);
    let na0 = s_free.nodes[0].actions.len();
    assert!(
        root_strat
            .iter()
            .any(|&x| (x - 1.0 / na0 as f32).abs() > 1e-3),
        "free ancestor at root must still train"
    );
    assert_eq!(s_free.gaps_and_evs(), s_free_ref.gaps_and_evs());
    assert_eq!(
        s_free.action_values(path3).unwrap(),
        s_free_ref.action_values(path3).unwrap()
    );

    // 2b. `forced_sigma` zero-mass action skipping with `prune = false` and FREE opponents:
    //     Root (BTN) is locked with `raise` mass = 0.0 (only fold/jam), while SB and BB are FREE.
    //     Verify `gaps_and_evs()` (including mode 2 BR deviating into raise) and reachable
    //     average strategies match identically.
    let mut s_zskip = PreflopSolver::new(cfg3.clone(), eq.clone()).unwrap();
    s_zskip.prune = false;
    s_zskip
        .lock_point(&[], Some(jam_policy(m_early.clone())))
        .unwrap();
    for _ in 0..10 {
        s_zskip.iterate();
    }
    let (g_z, e_z) = s_zskip.gaps_and_evs();
    assert!(g_z.iter().all(|x| x.is_finite()) && e_z.iter().all(|x| x.is_finite()));
    // Reference check via traverse mode 2 (BR) and mode 1 (avg) matches gaps_and_evs bit-for-bit.
    for p in 0..3 {
        let br = s_zskip.traverse(0, p, &mut s_zskip.root_reaches(), 2, 0);
        let avg = s_zskip.traverse(0, p, &mut s_zskip.root_reaches(), 1, 0);
        let gap: f64 = (0..NUM_CLASSES)
            .map(|h| class_prob(h) as f64 * (br[h] - avg[h]) as f64)
            .sum();
        let ev: f64 = (0..NUM_CLASSES)
            .map(|h| class_prob(h) as f64 * avg[h] as f64)
            .sum();
        assert_eq!(
            gap.to_bits(),
            g_z[p].to_bits(),
            "forced zero-mass gap p={p}"
        );
        assert_eq!(ev.to_bits(), e_z[p].to_bits(), "forced zero-mass ev p={p}");
    }

    // 2c. RNR free-ancestor safety: ruled profile on SB has a free type under trust=0.5,
    //     so `rnr_focus_ancestors_all_fixed` MUST be false when SB is only profile-ruled,
    //     and true when all strict ancestors are `point_lock`ed.
    let mut s_rnr = PreflopSolver::new(cfg3.clone(), eq.clone()).unwrap();
    for _ in 0..10 {
        assert!(s_rnr.try_iterate());
    }
    let stats_tag = super::super::archetypes()
        .into_iter()
        .find(|(name, _)| *name == "TAG")
        .unwrap()
        .1;
    let prof_sb = s_rnr.generate_profile(1, &stats_tag, "TAG").unwrap().0;
    s_rnr
        .set_table_keep(vec![true, false, false], vec![None, Some(prof_sb), None])
        .unwrap();
    s_rnr.set_hero(Some(2)).unwrap();
    s_rnr.set_trust(Some(0.5)).unwrap();
    s_rnr
        .set_closing_focus(Some((path3, Some(cls_kqs))))
        .unwrap();
    let mut s_rnr_ref = PreflopSolver::new(cfg3.clone(), eq.clone()).unwrap();
    for _ in 0..10 {
        assert!(s_rnr_ref.try_iterate());
    }
    let prof_sb_ref = s_rnr_ref.generate_profile(1, &stats_tag, "TAG").unwrap().0;
    s_rnr_ref
        .set_table_keep(
            vec![true, false, false],
            vec![None, Some(prof_sb_ref), None],
        )
        .unwrap();
    s_rnr_ref.set_hero(Some(2)).unwrap();
    s_rnr_ref.set_trust(Some(0.5)).unwrap();
    s_rnr_ref
        .set_closing_focus(Some((path3, Some(cls_kqs))))
        .unwrap();
    s_rnr_ref.closing_focus_path.clear();

    for _ in 0..6 {
        assert!(s_rnr.try_iterate());
        assert!(s_rnr_ref.try_iterate());
    }
    assert_eq!(s_rnr.gaps_and_evs(), s_rnr_ref.gaps_and_evs());
    let (n_target3, _) = s_rnr.walk(path3).unwrap();
    assert_eq!(
        s_rnr.average_strategy(n_target3),
        s_rnr_ref.average_strategy(n_target3)
    );

    // 2d. RNR with ALL strict ancestors `point_lock`ed activates focus pruning,
    //     matches unpruned RNR bit-for-bit at the target node, and does NOT decay off-path nodes!
    let sb_lock_pol = BucketPolicy {
        raise_multiples: vec![],
        raise_sizes: vec![],
        call: m_sb.clone(),
        raise: m_zero.clone(),
        jam: m_zero.clone(),
        raise_size: "max".into(),
    };
    s_rnr
        .lock_point(&[], Some(jam_policy(m_early.clone())))
        .unwrap();
    s_rnr.lock_point(&[j0], Some(sb_lock_pol.clone())).unwrap();
    s_rnr_ref
        .lock_point(&[], Some(jam_policy(m_early.clone())))
        .unwrap();
    s_rnr_ref.lock_point(&[j0], Some(sb_lock_pol)).unwrap();
    s_rnr
        .set_closing_focus(Some((path3, Some(cls_kqs))))
        .unwrap();
    s_rnr_ref
        .set_closing_focus(Some((path3, Some(cls_kqs))))
        .unwrap();
    s_rnr_ref.closing_focus_path.clear();
    let f0 = s_rnr
        .node_view(&[])
        .unwrap()
        .actions
        .iter()
        .position(|a| a.kind == "fold")
        .unwrap();
    let (off_node, _) = s_rnr.walk(&[f0]).unwrap();
    let off_before = s_rnr.average_strategy(off_node);
    for _ in 0..6 {
        assert!(s_rnr.try_iterate());
        assert!(s_rnr_ref.try_iterate());
    }
    assert_eq!(
        s_rnr.average_strategy(n_target3),
        s_rnr_ref.average_strategy(n_target3),
        "RNR pruned vs unpruned target node mismatch"
    );
    assert_eq!(
        s_rnr.average_strategy(off_node),
        off_before,
        "RNR focus pruning must not decay skipped off-path strategies"
    );

    // 2e. Focusing a non-closing / terminal node must NOT activate off-path pruning or halt training!
    let mut s_nonclosing = PreflopSolver::new(cfg3.clone(), eq.clone()).unwrap();
    s_nonclosing
        .lock_point(&[], Some(jam_policy(m_early.clone())))
        .unwrap();
    s_nonclosing.set_closing_focus(Some((&[f0], None))).unwrap();
    assert!(
        !s_nonclosing.focus_ancestors_all_fixed(),
        "non-closing focus must never enable off-path pruning"
    );
    let (sb_after_jam, _) = s_nonclosing.walk(&[j0]).unwrap();
    let sb_before = s_nonclosing.average_strategy(sb_after_jam);
    for _ in 0..6 {
        assert!(s_nonclosing.try_iterate());
    }
    assert_ne!(
        s_nonclosing.average_strategy(sb_after_jam),
        sb_before,
        "non-closing focus must keep training the rest of the tree"
    );

    // --- 3. `gaps_and_evs()`, `action_values` on non-target nodes, and no off-path decay ---
    let mut s_chk = PreflopSolver::new(cfg3, eq).unwrap();
    // Pre-train 10 iterations so off-path nodes have non-uniform learned strategies.
    for _ in 0..10 {
        assert!(s_chk.try_iterate());
    }
    let off_trained = s_chk.average_strategy(off_node);
    s_chk.lock_point(&[], Some(jam_policy(m_early))).unwrap();
    s_chk
        .lock_point(
            &[j0],
            Some(BucketPolicy {
                raise_multiples: vec![],
                raise_sizes: vec![],
                call: m_sb,
                raise: m_zero.clone(),
                jam: m_zero,
                raise_size: "max".into(),
            }),
        )
        .unwrap();
    s_chk
        .set_closing_focus(Some((path3, Some(cls_kqs))))
        .unwrap();
    assert!(s_chk.focus_ancestors_all_fixed());
    for _ in 0..40 {
        assert!(s_chk.try_iterate());
    }
    assert_eq!(
        s_chk.average_strategy(off_node),
        off_trained,
        "focused DCFR iterations must not discount/decay skipped off-path strategies"
    );
    let (g_foc, e_foc) = s_chk.gaps_and_evs();
    let av_root_foc = s_chk.action_values(&[]).unwrap();
    let av_sb_foc = s_chk.action_values(&[j0]).unwrap();
    assert!(g_foc.iter().all(|x| x.is_finite()) && e_foc.iter().all(|x| x.is_finite()));
    assert!(av_root_foc.iter().any(|x| x.is_some()));
    assert!(av_sb_foc.iter().any(|x| x.is_some()));
    // Clearing `closing_focus_path` must give bit-identical `gaps_and_evs` and non-target `action_values`
    // (proving checkpoint evaluation never skips off-path branches!).
    s_chk.closing_focus_path.clear();
    assert_eq!(s_chk.gaps_and_evs(), (g_foc, e_foc));
    assert_eq!(s_chk.action_values(&[]).unwrap(), av_root_foc);
    assert_eq!(s_chk.action_values(&[j0]).unwrap(), av_sb_foc);
}

/// Regression for RNR + ICM + non-zero PKO bounties + unequal stacks (side pots)
/// on CoupledDeck (`multiway_shares`) with confirmed Metal vs CPU `f64` control
/// in a 2-thread Rayon pool. Keeps the existing `bounties: None` test in
/// `tests/preflop_rnr.rs` untouched.
#[test]
fn rnr_icm_bounty_side_pot_metal_vs_cpu_f64_control() {
    use super::super::{archetypes, rnr::PfTrustReadout};

    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions": ["UTG", "BTN", "SB", "BB"],
        "stack": 20.0,
        "stacks": [20.0, 6.0, 14.0, 18.0],
        "posts": [0.0, 0.0, 0.5, 1.0],
        "ante": 0.0,
        "limp": false,
        "open_raises": [],
        "raise_mults": [],
        "max_raises": 1,
        "add_allin": true,
        "allin_threshold": 0.85,
        "rake_pct": 0.0,
        "rake_cap": 0.0,
        "no_flop_no_drop": true,
        "realization": "raw",
        "icm": {
            "payouts": [50.0, 30.0, 20.0],
            "stack_off": 1.0,
            "clockwise_bust_order": true,
            "bounties": {
                "start": 0.0,
                "seats": [100.0, 200.0, 150.0, 300.0],
                "elsewhere": 0.0,
                "paid": 0.5
            }
        }
    }))
    .unwrap();
    let eq = exact_eq();
    let find_action = |s: &PreflopSolver, path: &[usize], kind: &str| -> usize {
        s.node_view(path)
            .unwrap()
            .actions
            .iter()
            .position(|a| a.kind == kind)
            .unwrap_or_else(|| panic!("missing action {kind} at {path:?}"))
    };

    let setup_rnr_solver = || -> (PreflopSolver, Vec<usize>) {
        assert!(
            rayon::current_thread_index().is_some(),
            "setup_rnr_solver must run inside the dedicated Rayon pool"
        );
        assert_eq!(
            rayon::current_num_threads(),
            2,
            "setup_rnr_solver must be bounded to 2 Rayon threads"
        );
        let mut s = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        s.prune = false;
        assert_eq!(s.multiway_equity_model(), super::super::multiway::MODEL);
        assert!(s.cfg.has_bounties());
        assert!(
            s.nodes.iter().any(|n| n.kind == KIND_POT_SHARE
                && !n.side_pots.is_empty()
                && n.live.count_ones() >= 3),
            "tree must contain 3+ way side-pot showdown terminals"
        );
        let j0 = find_action(&s, &[], "jam");
        let c1 = find_action(&s, &[j0], "call");
        let c2 = find_action(&s, &[j0, c1], "call");
        let closing_path = vec![j0, c1, c2];
        assert!(s.is_closing_allin(&closing_path).unwrap());
        let (target_node, _) = s.walk(&closing_path).unwrap();
        let info = inspect_closing_allin(&s, target_node).unwrap();
        assert_eq!(info.live_call, 4);
        assert!(
            !s.nodes[info.call_node].side_pots.is_empty(),
            "closing 4-way call must produce side pots"
        );
        for _ in 0..40 {
            assert!(s.try_iterate());
        }
        let mut profiles = vec![None; 4];
        for (seat, name) in [(1usize, "Maniac"), (2usize, "Calling station")] {
            let stats = archetypes()
                .into_iter()
                .find(|(n, _)| *n == name)
                .unwrap()
                .1;
            profiles[seat] = Some(s.generate_profile(seat, &stats, name).unwrap().0);
        }
        s.set_table(vec![false; 4], profiles).unwrap();
        for _ in 0..40 {
            assert!(s.try_iterate());
        }
        s.set_hero(Some(3)).unwrap();
        s.set_trust(Some(0.5)).unwrap();
        s.set_closing_focus(Some((&closing_path, None))).unwrap();
        (s, closing_path)
    };

    struct RunSnapshot {
        closing_strat: Vec<f32>,
        fi: usize,
        ci: usize,
        av_fold: Vec<Option<f32>>,
        av_call: Vec<Option<f32>>,
        diff_ci95: Vec<Option<f32>>,
        gaps: Vec<f64>,
        evs: Vec<f64>,
        readout: PfTrustReadout,
        mw_hits: u64,
        metal_hits: u64,
    }

    let check_strategy_norm = |s: &PreflopSolver, label: &str| {
        for (idx, nd) in s.nodes.iter().enumerate() {
            if nd.kind != KIND_ACTION {
                continue;
            }
            let na = nd.actions.len();
            let strat = s.average_strategy(idx);
            assert_eq!(strat.len(), na * NUM_CLASSES);
            for h in 0..NUM_CLASSES {
                let mut sum = 0.0f64;
                for a in 0..na {
                    let p = strat[a * NUM_CLASSES + h];
                    assert!(
                        p.is_finite() && (-1e-6..=1.0 + 1e-6).contains(&p),
                        "{label}: node {idx} class {h} action {a} invalid prob {p}"
                    );
                    sum += p as f64;
                }
                assert!(
                    (sum - 1.0).abs() < 1e-4,
                    "{label}: node {idx} class {h} probs sum to {sum}"
                );
            }
        }
    };

    let run_on_pool = |force_cpu: bool, label: &str| -> RunSnapshot {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pool.broadcast(|_| {
            PreflopSolver::reset_multiway_rnr_bounty_hits();
            #[cfg(target_os = "macos")]
            {
                metal::set_force_unavailable(force_cpu);
                metal::reset_run_done_hits();
            }
        });
        let snap = pool.install(|| {
            #[cfg(target_os = "macos")]
            if force_cpu {
                assert!(
                    !metal::is_available(),
                    "{label}: Metal disable flag must be active during setup"
                );
            }
            let (mut s, closing_path) = setup_rnr_solver();
            assert_eq!(
                rayon::current_num_threads(),
                2,
                "{label}: RNR solve must stay in the 2-thread Rayon pool"
            );
            for _ in 0..40 {
                assert!(s.try_iterate(), "{label}: try_iterate failed");
            }
            let (gaps, evs) = s.gaps_and_evs();
            let readout = s.trust_readout().unwrap();
            let av = s.action_values(&closing_path).unwrap();
            let v = s.node_view(&closing_path).unwrap();
            let fi = v.actions.iter().position(|a| a.kind == "fold").unwrap();
            let ci = v.actions.iter().position(|a| a.kind == "call").unwrap();
            let (target_node, _) = s.walk(&closing_path).unwrap();
            let diff_ci95 = s.closing_cache.lock().unwrap()[&target_node]
                .diff_ci95
                .to_vec();
            check_strategy_norm(&s, label);
            RunSnapshot {
                closing_strat: v.strategy.unwrap(),
                fi,
                ci,
                av_fold: (0..NUM_CLASSES).map(|h| av[fi * NUM_CLASSES + h]).collect(),
                av_call: (0..NUM_CLASSES).map(|h| av[ci * NUM_CLASSES + h]).collect(),
                diff_ci95,
                gaps,
                evs,
                readout,
                mw_hits: 0,
                metal_hits: 0,
            }
        });
        let mw_hits: u64 = pool
            .broadcast(|_| PreflopSolver::take_multiway_rnr_bounty_hits())
            .into_iter()
            .sum();
        #[cfg(target_os = "macos")]
        let metal_hits: u64 = pool
            .broadcast(|_| {
                let h = metal::take_run_done_hits();
                metal::set_force_unavailable(false);
                h
            })
            .into_iter()
            .sum();
        #[cfg(not(target_os = "macos"))]
        let metal_hits: u64 = {
            let _ = force_cpu;
            0
        };
        RunSnapshot {
            mw_hits,
            metal_hits,
            ..snap
        }
    };

    let check_snapshot_health = |snap: &RunSnapshot, label: &str| {
        assert!(
            snap.mw_hits > 0,
            "{label}: multiway_shares was never called with active RNR and bounties"
        );
        assert!(
            snap.gaps.iter().all(|g| g.is_finite()) && snap.evs.iter().all(|e| e.is_finite()),
            "{label}: non-finite gaps/evs: {:?} {:?}",
            snap.gaps,
            snap.evs
        );
        assert!(
            snap.readout.hero_ev_vs_read.is_finite()
                && snap.readout.hero_ev_vs_mixture.is_finite()
                && snap.readout.hero_ev_vs_adapting.is_finite(),
            "{label}: non-finite readout: {:?}",
            snap.readout
        );
        let lo = snap
            .readout
            .hero_ev_vs_read
            .min(snap.readout.hero_ev_vs_adapting);
        let hi = snap
            .readout
            .hero_ev_vs_read
            .max(snap.readout.hero_ev_vs_adapting);
        assert!(
            snap.readout.hero_ev_vs_mixture > lo - 1e-3
                && snap.readout.hero_ev_vs_mixture < hi + 1e-3,
            "{label}: mixture outside [read, adapting]: {:?}",
            snap.readout
        );
        for h in 0..NUM_CLASSES {
            if let (Some(f), Some(c)) = (snap.av_fold[h], snap.av_call[h]) {
                assert!(
                    f.is_finite() && c.is_finite(),
                    "{label}: class {h} non-finite EVs fold={f} call={c}"
                );
            }
            let pf = snap.closing_strat[snap.fi * NUM_CLASSES + h];
            let pc = snap.closing_strat[snap.ci * NUM_CLASSES + h];
            assert!(
                pf.is_finite()
                    && pc.is_finite()
                    && (-1e-6..=1.0 + 1e-6).contains(&pf)
                    && (-1e-6..=1.0 + 1e-6).contains(&pc)
                    && (pf + pc) <= 1.0 + 1e-4,
                "{label}: class {h} invalid closing_strat fold={pf} call={pc}"
            );
            if let Some(ci) = snap.diff_ci95[h] {
                assert!(
                    ci.is_finite() && ci >= 0.0,
                    "{label}: class {h} invalid diff_ci95={ci}"
                );
            }
        }
    };

    // Always run the CPU f64 control path on a 2-thread Rayon pool.
    let cpu = run_on_pool(true, "CPU_f64_control");
    check_snapshot_health(&cpu, "CPU_f64_control");
    assert_eq!(
        cpu.metal_hits, 0,
        "CPU f64 control must not invoke Metal kernels"
    );
    let cls_aa = class_index(12, 12, false);
    let cls_72o = class_index(5, 0, false);
    let aa_cpu_diff = cpu.av_call[cls_aa].unwrap() - cpu.av_fold[cls_aa].unwrap();
    let o72_cpu_diff = cpu.av_call[cls_72o].unwrap() - cpu.av_fold[cls_72o].unwrap();
    eprintln!(
        "RNR_PKO CPU_f64: mw_hits={} metal_hits={} gaps={:?} evs={:?} readout={:?} AA_diff={aa_cpu_diff:+.4} 72o_diff={o72_cpu_diff:+.4}",
        cpu.mw_hits, cpu.metal_hits, cpu.gaps, cpu.evs, cpu.readout
    );

    #[cfg(target_os = "macos")]
    {
        if let Some(rc) = metal::init_error_code() {
            assert_eq!(
                rc, 2,
                "Metal init failed with error code {rc} (expected 2 = no Metal device)"
            );
            eprintln!(
                "RNR_PKO METAL_UNAVAILABLE (rc={rc}): only CPU fallback verified; GPU NOT tested"
            );
            return;
        }
        let gpu = run_on_pool(false, "Metal_GPU");
        check_snapshot_health(&gpu, "Metal_GPU");
        assert!(
            gpu.metal_hits > 0,
            "Metal GPU path was available but never executed during RNR PKO solve (mw_hits={})",
            gpu.mw_hits
        );
        let aa_gpu_diff = gpu.av_call[cls_aa].unwrap() - gpu.av_fold[cls_aa].unwrap();
        let o72_gpu_diff = gpu.av_call[cls_72o].unwrap() - gpu.av_fold[cls_72o].unwrap();
        eprintln!(
            "RNR_PKO METAL: mw_hits={} metal_hits={} gaps={:?} evs={:?} readout={:?} AA_diff={aa_gpu_diff:+.4} 72o_diff={o72_gpu_diff:+.4}",
            gpu.mw_hits, gpu.metal_hits, gpu.gaps, gpu.evs, gpu.readout
        );

        // Compare per-class closing EVs, refined CI95, and leader action on every
        // non-tie class (where CPU difference exceeds combined MC noise and margin > 0.05).
        let (scale, _) =
            icm_scale_and_start_equity(&[20.0, 6.0, 14.0, 18.0], cfg.icm.as_ref().unwrap());
        let mut non_tie_checked = 0usize;
        let mut max_ev_diff_bb = 0.0f64;
        let mut max_z = 0.0f64;
        for h in 0..NUM_CLASSES {
            let (Some(cf), Some(cc), Some(gf), Some(gc)) = (
                cpu.av_fold[h],
                cpu.av_call[h],
                gpu.av_fold[h],
                gpu.av_call[h],
            ) else {
                continue;
            };
            let cpu_diff_bb = (cc - cf) as f64;
            let gpu_diff_bb = (gc - gf) as f64;
            let d_bb = (gpu_diff_bb - cpu_diff_bb).abs();
            max_ev_diff_bb = max_ev_diff_bb.max(d_bb);
            let cpu_ci_bb = cpu.diff_ci95[h].unwrap_or(0.0) as f64 * scale;
            let gpu_ci_bb = gpu.diff_ci95[h].unwrap_or(0.0) as f64 * scale;
            let comb_se_bb = ((cpu_ci_bb / 1.96).powi(2) + (gpu_ci_bb / 1.96).powi(2)).sqrt();
            if comb_se_bb > 0.0 {
                let z = d_bb / comb_se_bb;
                max_z = max_z.max(z);
                assert!(
                    d_bb <= 4.5 * comb_se_bb + 1e-4,
                    "class {h}: Metal vs CPU diff_ev {gpu_diff_bb:+.5} vs {cpu_diff_bb:+.5} bb (comb_se={comb_se_bb:.5}, z={z:.2})"
                );
            } else {
                assert!(
                    d_bb <= 1e-4,
                    "class {h}: exact-batch Metal vs CPU diff_ev mismatch {gpu_diff_bb:+.6} vs {cpu_diff_bb:+.6} bb"
                );
            }
            let p_cpu_call = cpu.closing_strat[cpu.ci * NUM_CLASSES + h];
            let p_cpu_fold = cpu.closing_strat[cpu.fi * NUM_CLASSES + h];
            let p_gpu_call = gpu.closing_strat[gpu.ci * NUM_CLASSES + h];
            let p_gpu_fold = gpu.closing_strat[gpu.fi * NUM_CLASSES + h];
            let cpu_margin = (p_cpu_call - p_cpu_fold).abs();
            if cpu_margin > 0.05 && cpu_diff_bb.abs() > 4.5 * comb_se_bb + 1e-3 {
                assert_eq!(
                    p_cpu_call > p_cpu_fold,
                    p_gpu_call > p_gpu_fold,
                    "class {h}: leader action flipped (CPU call={p_cpu_call:.4} fold={p_cpu_fold:.4} diff={cpu_diff_bb:+.4}, Metal call={p_gpu_call:.4} fold={p_gpu_fold:.4} diff={gpu_diff_bb:+.4})"
                );
                non_tie_checked += 1;
            }
        }
        assert!(
            non_tie_checked > 0,
            "must check at least one non-tie class leader at closing node"
        );
        // Justify global EV/readout tolerance (0.005 bb): only boundary classes on the
        // focused 4-way closing node use different refinement budgets (64M Metal vs 1.28M CPU),
        // and the closing branch has small root reach probability. Observed diffs:
        // gaps ~1e-7 bb, evs ~6e-6 bb, readout ~2.3e-5 bb; 0.005 bb catches real drift
        // without flapping on MC tail draws.
        for seat in 0..4 {
            assert!(
                (gpu.gaps[seat] - cpu.gaps[seat]).abs() < 0.005,
                "seat {seat} gap mismatch: metal={} cpu={}",
                gpu.gaps[seat],
                cpu.gaps[seat]
            );
            assert!(
                (gpu.evs[seat] - cpu.evs[seat]).abs() < 0.005,
                "seat {seat} ev mismatch: metal={} cpu={}",
                gpu.evs[seat],
                cpu.evs[seat]
            );
        }
        assert!(
            (gpu.readout.hero_ev_vs_read - cpu.readout.hero_ev_vs_read).abs() < 0.005
                && (gpu.readout.hero_ev_vs_mixture - cpu.readout.hero_ev_vs_mixture).abs() < 0.005
                && (gpu.readout.hero_ev_vs_adapting - cpu.readout.hero_ev_vs_adapting).abs()
                    < 0.005,
            "readout mismatch: metal={:?} cpu={:?}",
            gpu.readout,
            cpu.readout
        );
        eprintln!(
            "RNR_PKO PARITY: non_tie_checked={non_tie_checked} max_ev_diff_bb={max_ev_diff_bb:.5} max_z={max_z:.2}"
        );
    }
}
