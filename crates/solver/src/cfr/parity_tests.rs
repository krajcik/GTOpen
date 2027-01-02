//! Accuracy and mathematical-equivalence unit tests for HU postflop CPU optimizations:
//! terminal CFVs (fold, showdown, fused fold+showdown, sweep_buckets),
//! stride-1 regret matching / strategy normalization, fused BR+AVG exploitability,
//! zero-opponent-reach pruning, suit-isomorphism rank buffering, and HuIcmPayoffs.

use std::sync::Arc;

use super::*;
use crate::{
    evaluator::evaluate7,
    game::{
        fold_and_showdown_cfv_spot, fold_cfv, fold_cfv_add_pair_spot, fold_cfv_add_spot,
        fold_cfv_spot, showdown_cfv, showdown_cfv_add, showdown_cfv_add_pair, sweep_buckets, Dealt,
        Spot, SpotConfig,
    },
    icm::{
        bounty::Bounties,
        postflop::{HuIcmPayoffs, IcmPricer, PostflopIcm},
    },
    preflop::FieldGroup,
    store::Storage,
    tree::{parse_sizes, StreetSizing, TreeConfig, KIND_TERM_FOLD, KIND_TERM_SHOWDOWN},
};

fn sizing(bet: &str, raise: &str) -> StreetSizing {
    StreetSizing {
        bet: parse_sizes(bet).unwrap(),
        raise: parse_sizes(raise).unwrap(),
        donk: vec![],
    }
}

fn pko_icm() -> PostflopIcm {
    PostflopIcm {
        payouts: vec![40.0, 26.0, 18.0, 12.0, 8.0],
        behind: Some(vec![25.0, 38.0]),
        others: vec![16.0, 24.0, 30.0],
        field_groups: vec![FieldGroup {
            stack: 20.0,
            count: 2,
        }],
        bounties: Some(Bounties {
            start: 5.0,
            seats: vec![7.5, 10.0],
            elsewhere: 25.0,
            paid: 0.5,
        }),
    }
}

struct NaiveTerminals {
    fold: Vec<f32>,
    show: Vec<f32>,
    win: Vec<f64>,
    tie: Vec<f64>,
    valid: Vec<f64>,
}

fn naive_terminals(
    spot: &Spot,
    p: usize,
    reach_o: &[f32],
    fold_amt: f32,
    win: f32,
    lose: f32,
    tie: f32,
) -> NaiveTerminals {
    assert_eq!(spot.board.len(), 5);
    let own = &spot.hands[p];
    let opp = &spot.hands[1 - p];
    let eval_h = |c1: u8, c2: u8| -> u32 {
        let mut c7 = [0u8; 7];
        c7[..5].copy_from_slice(&spot.board);
        c7[5] = c1;
        c7[6] = c2;
        evaluate7(&c7)
    };
    let r_own: Vec<u32> = own.iter().map(|h| eval_h(h.c1, h.c2)).collect();
    let r_opp: Vec<u32> = opp.iter().map(|h| eval_h(h.c1, h.c2)).collect();

    let mut fold_out = vec![0f32; own.len()];
    let mut show_out = vec![0f32; own.len()];
    let mut acc_win = vec![0f64; own.len()];
    let mut acc_tie = vec![0f64; own.len()];
    let mut acc_valid = vec![0f64; own.len()];

    for (i, hi) in own.iter().enumerate() {
        let mut w_mass = 0f64;
        let mut l_mass = 0f64;
        let mut t_mass = 0f64;
        for (j, hj) in opp.iter().enumerate() {
            if hi.mask & hj.mask != 0 {
                continue;
            }
            let r = reach_o[j] as f64;
            if r_own[i] > r_opp[j] {
                w_mass += r;
            } else if r_own[i] < r_opp[j] {
                l_mass += r;
            } else {
                t_mass += r;
            }
        }
        let valid = w_mass + l_mass + t_mass;
        fold_out[i] = (fold_amt as f64 * valid) as f32;
        show_out[i] = (win as f64 * w_mass + lose as f64 * l_mass + tie as f64 * t_mass) as f32;
        acc_win[i] = w_mass;
        acc_tie[i] = t_mass;
        acc_valid[i] = valid;
    }
    NaiveTerminals {
        fold: fold_out,
        show: show_out,
        win: acc_win,
        tie: acc_tie,
        valid: acc_valid,
    }
}

#[test]
fn terminal_helpers_match_direct_disjoint_enumeration() {
    // Includes both an ordinary board (mix of 0..4 ties) and a board-plays
    // broadway straight (huge tie group > 4 combos).
    for board in ["Ks9d4c7h2s", "AsKsQsJsTs"] {
        let spot = Spot::new(SpotConfig {
            board: board.into(),
            range_oop: "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,KQs,QJs,JTs,T9s,98s,87s,AKo,AQo,KQo"
                .into(),
            range_ip:
                "AA,KK,QQ,JJ,TT,99,88,66,55,AKs,AQs,AJs,ATs,KQs,KJs,QJs,JTs,T9s,98s,76s,AKo,AQo,AJo"
                    .into(),
            tree: TreeConfig {
                starting_pot: 14.0,
                effective_stack: 25.0,
                oop: [sizing("50", ""), sizing("50", ""), sizing("50", "100")],
                ip: [sizing("50", ""), sizing("50", ""), sizing("50", "100")],
                ..TreeConfig::default()
            },
        })
        .unwrap();

        let eval = spot.river.get(&Dealt::default());
        for p in 0..2 {
            let nh = spot.hands[p].len();
            let nh_o = spot.hands[1 - p].len();
            // Sparse deterministic opponent reach with ~40% exact zeros.
            let reach_o: Vec<f32> = (0..nh_o)
                .map(|j| {
                    if j % 5 == 0 || j % 7 == 0 {
                        0.0
                    } else {
                        ((j * 37 + 11) % 100) as f32 / 100.0
                    }
                })
                .collect();

            // Test unraked cash (tie=0), PKO asymmetric (win+lose != 0, tie=0), and raked cash (tie != 0).
            for (fold_amt, win, lose, tie) in [
                (-7.0f32, 12.0f32, -12.0f32, 0.0f32),
                (-6.31f32, 14.87f32, -11.42f32, 0.0f32),
                (-7.0f32, 10.8f32, -12.0f32, -0.6f32),
            ] {
                let NaiveTerminals {
                    fold: ref_fold,
                    show: ref_show,
                    win: ref_w,
                    tie: ref_t,
                    valid: ref_v,
                } = naive_terminals(&spot, p, &reach_o, fold_amt, win, lose, tie);

                // Public fold_cfv & showdown_cfv
                let mut f1 = vec![0f32; nh];
                let mut s1 = vec![0f32; nh];
                fold_cfv(
                    &spot.hands[p],
                    &spot.hands[1 - p],
                    &reach_o,
                    &spot.same_combo[p],
                    fold_amt,
                    &mut f1,
                );
                showdown_cfv(
                    eval,
                    p,
                    &spot.hands[p],
                    &spot.hands[1 - p],
                    &reach_o,
                    &spot.same_combo[p],
                    win,
                    lose,
                    tie,
                    &mut s1,
                );

                // Fast spot fold & fused fold+showdown
                let mut f2 = vec![0f32; nh];
                fold_cfv_spot(&spot, p, &reach_o, fold_amt, &mut f2);

                let mut f3 = vec![0f32; nh];
                let mut s3 = vec![0f32; nh];
                fold_and_showdown_cfv_spot(
                    &spot, eval, p, &reach_o, fold_amt, win, lose, tie, &mut f3, &mut s3,
                );

                // Accumulating helpers
                let mut f_add = vec![1.25f32; nh];
                fold_cfv_add_spot(&spot, p, &reach_o, fold_amt, &mut f_add);
                let mut fa_p = vec![0.5f32; nh];
                let mut fb_p = vec![-0.5f32; nh];
                fold_cfv_add_pair_spot(&spot, p, &reach_o, fold_amt, &mut fa_p, &mut fb_p);

                let mut s_add = vec![2.5f32; nh];
                showdown_cfv_add(
                    eval,
                    p,
                    &reach_o,
                    &spot.same_combo[p],
                    win,
                    lose,
                    tie,
                    &mut s_add,
                );
                let mut sa_p = vec![0.25f32; nh];
                let mut sb_p = vec![-0.25f32; nh];
                showdown_cfv_add_pair(
                    eval,
                    p,
                    &reach_o,
                    &spot.same_combo[p],
                    win,
                    lose,
                    tie,
                    &mut sa_p,
                    &mut sb_p,
                );

                // sweep_buckets
                let mut aw = vec![0f64; nh];
                let mut at = vec![0f64; nh];
                let mut av = vec![0f64; nh];
                sweep_buckets(
                    eval,
                    p,
                    &spot.hands[p],
                    &spot.hands[1 - p],
                    &reach_o,
                    &spot.same_combo[p],
                    &mut aw,
                    &mut at,
                    &mut av,
                );

                for i in 0..nh {
                    let denom = ref_v[i].max(1.0);
                    assert!(
                        ((f1[i] - ref_fold[i]) as f64).abs() / denom < 1e-6,
                        "fold_cfv mismatch board={board} p={p} i={i}"
                    );
                    assert!(
                        ((f2[i] - ref_fold[i]) as f64).abs() / denom < 1e-6,
                        "fold_cfv_spot mismatch"
                    );
                    assert!(
                        ((f3[i] - ref_fold[i]) as f64).abs() / denom < 1e-6,
                        "fused fold mismatch"
                    );
                    assert!(
                        ((f_add[i] - (1.25 + ref_fold[i])) as f64).abs() / denom < 1e-6,
                        "fold_cfv_add_spot mismatch"
                    );
                    assert!(((fa_p[i] - (0.5 + ref_fold[i])) as f64).abs() / denom < 1e-6);
                    assert!(((fb_p[i] - (-0.5 + ref_fold[i])) as f64).abs() / denom < 1e-6);

                    assert!(
                        ((s1[i] - ref_show[i]) as f64).abs() / denom < 1e-6,
                        "showdown_cfv mismatch board={board} p={p} i={i}: {} vs {}",
                        s1[i],
                        ref_show[i]
                    );
                    assert!(
                        ((s3[i] - ref_show[i]) as f64).abs() / denom < 1e-6,
                        "fused showdown mismatch"
                    );
                    assert!(((s_add[i] - (2.5 + ref_show[i])) as f64).abs() / denom < 1e-6);
                    assert!(((sa_p[i] - (0.25 + ref_show[i])) as f64).abs() / denom < 1e-6);
                    assert!(((sb_p[i] - (-0.25 + ref_show[i])) as f64).abs() / denom < 1e-6);

                    assert!((aw[i] - ref_w[i]).abs() < 1e-9);
                    assert!((at[i] - ref_t[i]).abs() < 1e-9);
                    assert!((av[i] - ref_v[i]).abs() < 1e-9);
                }
            }
        }
    }
}

#[test]
fn regret_matching_and_strategy_norm_match_scalar_reference() {
    let nh = 73usize;
    for na in 1..=7 {
        let mut reg = vec![0f32; na * nh];
        let mut rq = vec![0i16; na * nh];
        let mut su = vec![0u16; na * nh];
        for a in 0..na {
            for i in 0..nh {
                let idx = a * nh + i;
                // Cover all-negative, all-zero, and positive rows.
                let v = if i % 9 == 0 {
                    -((a + 1) as f32)
                } else if i % 9 == 1 {
                    0.0
                } else {
                    (((idx * 41 + 7) % 97) as f32) - 35.0
                };
                reg[idx] = v;
                rq[idx] = (v * 100.0) as i16;
                su[idx] = if i % 9 == 0 {
                    0
                } else {
                    ((idx * 53 + 13) % 1000) as u16
                };
            }
        }

        let mut sig = vec![0f32; na * nh];
        regret_match(&reg, na, nh, &mut sig);
        let mut sig_in = reg.clone();
        regret_match_inplace(&mut sig_in, na, nh);
        let mut sig_q = vec![0f32; na * nh];
        regret_match_q(&rq, na, nh, &mut sig_q);
        let mut sig_f64 = vec![0f32; na * nh];
        normalize_f32_f64(&reg, na, nh, &mut sig_f64);
        let mut sig_u16 = vec![0f32; na * nh];
        normalize_u16(&su, na, nh, &mut sig_u16);

        for i in 0..nh {
            let sum_f: f32 = (0..na).map(|a| reg[a * nh + i].max(0.0)).sum();
            let sum_d: f64 = (0..na).map(|a| reg[a * nh + i].max(0.0) as f64).sum();
            let sum_q: i32 = (0..na).map(|a| rq[a * nh + i].max(0) as i32).sum();
            let sum_u: u32 = (0..na).map(|a| su[a * nh + i] as u32).sum();
            let u = 1.0 / na as f32;
            for a in 0..na {
                let idx = a * nh + i;
                let exp_f = if sum_f > 1e-12 {
                    reg[idx].max(0.0) / sum_f
                } else {
                    u
                };
                let exp_d = if sum_d > 1e-12 {
                    (reg[idx].max(0.0) as f64 / sum_d) as f32
                } else {
                    u
                };
                let exp_q = if sum_q > 0 {
                    rq[idx].max(0) as f32 / sum_q as f32
                } else {
                    u
                };
                let exp_u = if sum_u > 0 {
                    su[idx] as f32 / sum_u as f32
                } else {
                    u
                };
                assert!((sig[idx] - exp_f).abs() < 1e-6, "rm na={na}");
                assert!((sig_in[idx] - exp_f).abs() < 1e-6, "rm_inplace na={na}");
                assert!((sig_q[idx] - exp_q).abs() < 1e-6, "rm_q na={na}");
                assert!((sig_f64[idx] - exp_d).abs() < 1e-6, "norm_f64 na={na}");
                assert!((sig_u16[idx] - exp_u).abs() < 1e-6, "norm_u16 na={na}");
            }
        }
    }
}

#[test]
fn fused_exploitability_and_isomorphism_parity_on_pko_streets() {
    for (board, iters) in [("AhKh7c", 5), ("Ks9d4c7h", 10), ("Ks9d4c7h2s", 20)] {
        let f = sizing("50", "100");
        let t = sizing("50", "100");
        let r = sizing("50,100", "100");
        let cfg = SpotConfig {
            board: board.into(),
            range_oop: "AA,KK,QQ,JJ,TT,AKs,AQs,KQs,JTs,87s,AKo".into(),
            range_ip: "AA,KK,QQ,JJ,99,77,AKs,AQs,QJs,98s,76s,AQo".into(),
            tree: TreeConfig {
                starting_pot: 10.0,
                effective_stack: 25.0,
                oop: [f.clone(), t.clone(), r.clone()],
                ip: [f, t, r],
                add_allin: true,
                max_raises: 2,
                icm: Some(pko_icm()),
                ..TreeConfig::default()
            },
        };
        let spot = Arc::new(Spot::new(cfg).unwrap());

        // 1. Verify fused exploitability() matches independent traverse_br + traverse_avg
        let mut s_iso = Solver::with_storage(spot.clone(), Storage::F32);
        s_iso.use_isomorphism = true;
        for _ in 0..iters {
            s_iso.iterate();
        }
        let expl_fused = s_iso.exploitability();
        let denom = s_iso.pair_weight_sum();
        let mut expl_indep = 0.0;
        for p in 0..2 {
            let br = s_iso.traverse_br(0, p, &spot.weights[1 - p], Dealt::default());
            let av = s_iso.traverse_avg(0, p, &spot.weights[1 - p], Dealt::default());
            let b: f64 = spot.weights[p]
                .iter()
                .zip(&br)
                .map(|(&w, &v)| w as f64 * v as f64)
                .sum::<f64>()
                / denom;
            let a: f64 = spot.weights[p]
                .iter()
                .zip(&av)
                .map(|(&w, &v)| w as f64 * v as f64)
                .sum::<f64>()
                / denom;
            expl_indep += (b - a) / 2.0;
        }
        assert!(
            (expl_fused - expl_indep).abs() < 1e-6,
            "board={board}: fused {expl_fused} vs indep {expl_indep}"
        );

        // 2. Verify suit isomorphism rank-buffered path matches use_isomorphism = false
        let mut s_noiso = Solver::with_storage(spot.clone(), Storage::F32);
        s_noiso.use_isomorphism = false;
        for _ in 0..iters {
            s_noiso.iterate();
        }
        assert!(
            (s_iso.exploitability() - s_noiso.exploitability()).abs() < 1e-5,
            "board={board}: iso vs noiso expl diff"
        );
        for p in 0..2 {
            let av_iso = s_iso.traverse_avg(0, p, &spot.weights[1 - p], Dealt::default());
            let av_no = s_noiso.traverse_avg(0, p, &spot.weights[1 - p], Dealt::default());
            let max_ev_diff = av_iso
                .iter()
                .zip(&av_no)
                .map(|(&a, &b)| ((a - b) as f64).abs() / denom)
                .fold(0.0f64, f64::max);
            assert!(
                max_ev_diff < 1e-5,
                "board={board} p={p}: iso vs noiso max EV diff = {max_ev_diff:.3e}"
            );
        }
    }
}

#[test]
fn hu_icm_payoffs_build_matches_direct_pricer() {
    let icm = pko_icm();
    let spot = Spot::new(SpotConfig {
        board: "Ks9d4c7h".into(),
        range_oop: "AA,KK,AKs".into(),
        range_ip: "QQ,JJ,AQs".into(),
        tree: TreeConfig {
            starting_pot: 12.0,
            effective_stack: 25.0,
            oop: [
                sizing("50", "100"),
                sizing("50", "100"),
                sizing("50", "100"),
            ],
            ip: [
                sizing("50", "100"),
                sizing("50", "100"),
                sizing("50", "100"),
            ],
            add_allin: true,
            max_raises: 2,
            icm: Some(icm.clone()),
            ..TreeConfig::default()
        },
    })
    .unwrap();
    let built = HuIcmPayoffs::build(&spot.tree, &icm);
    let half = spot.tree.config.starting_pot / 2.0;
    let reference: Vec<f64> = icm
        .behind_for(2, spot.tree.config.effective_stack)
        .iter()
        .map(|b| b + half)
        .collect();
    let pricer = IcmPricer::new(&icm, reference.clone());
    for (ni, node) in spot.tree.nodes.iter().enumerate() {
        let won_by = |w: usize| -> [f64; 2] {
            let mut s = [reference[0] - node.put[0], reference[1] - node.put[1]];
            s[w] += node.put[0] + node.put[1];
            s
        };
        match node.kind {
            KIND_TERM_FOLD => {
                let f = node.player as usize;
                let v = pricer.value_heads_up(won_by(1 - f)).map(|x| x as f32);
                assert_eq!(built.lose[f][ni], v[f]);
                assert_eq!(built.win[1 - f][ni], v[1 - f]);
            }
            KIND_TERM_SHOWDOWN => {
                let v0 = pricer.value_heads_up(won_by(0)).map(|x| x as f32);
                let v1 = pricer.value_heads_up(won_by(1)).map(|x| x as f32);
                assert_eq!(built.win[0][ni], v0[0]);
                assert_eq!(built.lose[1][ni], v0[1]);
                assert_eq!(built.win[1][ni], v1[1]);
                assert_eq!(built.lose[0][ni], v1[0]);
                assert_eq!(built.tie[0][ni], 0.0);
                assert_eq!(built.tie[1][ni], 0.0);
            }
            _ => {}
        }
    }
}
