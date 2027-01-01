//! ICM payoffs: chip-EV equivalence under winner-take-all payouts, the
//! ladder value of a folded seat, a heads-up ICM jam/fold oracle, saves and
//! validation.

use std::sync::{Arc, OnceLock};

use super::super::{
    equity::{class_prob, EquityTable, NUM_CLASSES},
    *,
};
use crate::icm::{icm_after_hand, malmuth_harville_groups};

fn table() -> Arc<EquityTable> {
    static T: OnceLock<Arc<EquityTable>> = OnceLock::new();
    T.get_or_init(|| Arc::new(EquityTable::build(200))).clone()
}

fn cfg(json: serde_json::Value) -> PreflopConfig {
    serde_json::from_value(json).unwrap()
}

fn with_icm(mut c: PreflopConfig, payouts: &[f64], field: &[f64]) -> PreflopConfig {
    c.icm = Some(IcmConfig {
        payouts: payouts.to_vec(),
        field: field.to_vec(),
        field_groups: vec![],
        stack_off: 1.0,
        bounties: None,
        clockwise_bust_order: false,
    });
    c
}

fn weights(n: usize) -> Vec<Vec<f32>> {
    (0..n)
        .map(|p| {
            (0..NUM_CLASSES)
                .map(|h| class_prob(h) * ((h * 7 + p * 17) % 23 + 1) as f32 / 25.0)
                .collect()
        })
        .collect()
}

/// Winner-take-all prizes are linear in chips, so every terminal of an ICM
/// game must pay exactly its chip-EV value: fold-wins, single pots under
/// each continuation model, multiway pots and side pots alike.
#[test]
fn winner_take_all_reproduces_chip_ev() {
    let games = [
        cfg(serde_json::json!({
            "positions": ["BTN", "SB", "BB"], "posts": [0.0, 0.5, 1.0],
            "stack": 30.0, "stacks": [30.0, 10.0, 30.0],
            "open_raises": [2.5], "raise_mults": [3.0], "max_raises": 3,
            "add_allin": true, "realization": "raw"
        })),
        cfg(serde_json::json!({
            "positions": ["CO", "BTN", "SB", "BB"], "posts": [0.0, 0.0, 0.5, 1.0],
            "stack": 30.0, "stacks": [12.0, 30.0, 6.0, 20.0], "ante": 0.1,
            "limp": true, "open_raises": [2.5], "raise_mults": [3.0], "max_raises": 3,
            "add_allin": true, "realization": "static"
        })),
        cfg(serde_json::json!({
            "positions": ["HJ", "CO", "BTN", "SB", "BB"], "posts": [0, 0, 0, 0.5, 1],
            "stack": 20.0, "ante": 0.125, "open_raises": [2.0], "raise_mults": [2.5],
            "max_raises": 2, "add_allin": true, "realization": "balanced"
        })),
    ];
    let blockers = games.clone().map(|mut c| {
        c.card_removal = true;
        c
    });
    for c in games.into_iter().chain(blockers) {
        let n = c.positions.len();
        let chip = PreflopSolver::new(c.clone(), table()).unwrap();
        let icm = PreflopSolver::new(with_icm(c, &[100.0], &[25.0]), table()).unwrap();
        assert_eq!(chip.nodes.len(), icm.nodes.len());
        let w = weights(n);
        let (mut a, mut b) = ([0f32; NUM_CLASSES], [0f32; NUM_CLASSES]);
        let mut side = 0;
        for node in 0..chip.nodes.len() {
            if chip.nodes[node].kind == KIND_ACTION {
                continue;
            }
            side += usize::from(!chip.nodes[node].side_pots.is_empty());
            for p in 0..n {
                chip.terminal_value(node, p, &w, &mut a);
                icm.terminal_value(node, p, &w, &mut b);
                for h in 0..NUM_CLASSES {
                    assert!(
                        (a[h] - b[h]).abs() <= 2e-4 * a[h].abs().max(1.0),
                        "node {node} seat {p} class {h}: chip {} vs icm {}",
                        a[h],
                        b[h]
                    );
                }
            }
        }
        if n <= 4 {
            assert!(side > 0, "expected side-pot terminals");
        }
        let tables = icm.icm.as_ref().unwrap();
        // A terminal without a continuation pays for three Vec headers
        // and at most one pointer, even in a mixed tree.
        assert!(size_of_val(&tables.terms[0]) <= 10 * size_of::<usize>());
        assert!(tables.terms.iter().any(|t| t.stack_off == u32::MAX));
        assert!(
            tables.terms.iter().any(|t| t.stack_off != u32::MAX),
            "expected flop pots with a stack-off"
        );
    }
}

/// With blockers, a heads-up terminal must pay a hand what a count over real
/// cards gives: every opponent combo that shares no card with it, times the
/// prize money of winning or losing the pot against that combo. A third
/// player at another table keeps the prizes away from chips.
#[test]
fn heads_up_prizes_with_blockers_match_a_count_over_real_cards() {
    let mut c = with_icm(
        cfg(serde_json::json!({
            "positions": ["SB", "BB"], "posts": [0.5, 1.0], "stack": 15.0, "ante": 0.125,
            "open_raises": [2.0], "raise_mults": [2.5], "max_raises": 3, "add_allin": true,
            "limp": true, "realization": "raw", "card_removal": true
        })),
        &[50.0, 30.0, 20.0],
        &[20.0],
    );
    // the plain pot lottery: a pot is won or lost, whatever is behind
    c.icm.as_mut().unwrap().stack_off = 0.0;
    let s = PreflopSolver::new(c, table()).unwrap();
    let tables = s.icm.as_ref().unwrap();
    let combos: Vec<(usize, u8, u8)> = (0..52u8)
        .flat_map(|a| (a + 1..52).map(move |b| (a, b)))
        .map(|(a, b)| {
            let (ra, rb, suited) = (a / 4, b / 4, a % 4 == b % 4);
            (equity::class_index(ra.max(rb), ra.min(rb), suited), a, b)
        })
        .collect();
    let w = weights(2);
    let mut out = [0f32; NUM_CLASSES];
    let (mut checked, mut moved) = (0, 0f64);
    for node in 0..s.nodes.len() {
        let nd = &s.nodes[node];
        if nd.kind == KIND_ACTION {
            continue;
        }
        let term = &tables.terms[tables.index[node] as usize];
        for p in 0..2 {
            let q = 1 - p;
            let outcomes = tables.term_outcomes(term);
            let prize = |winner: usize| -> f64 {
                let won = outcomes.iter().find(|(w, _)| w[0] as usize == winner);
                won.unwrap().1[p] as f64
            };
            s.terminal_value(node, p, &w, &mut out);
            for h in (0..NUM_CLASSES).step_by(5) {
                let hero = combos.iter().find(|c| c.0 == h).unwrap();
                let (mut want, mut chance) = (0f64, 0f64);
                for o in combos
                    .iter()
                    .filter(|o| ![o.1, o.2].iter().any(|c| *c == hero.1 || *c == hero.2))
                {
                    let reach = w[q][o.0] as f64 / class_prob(o.0) as f64 / 1225.0;
                    let value = if nd.kind == KIND_FOLD_WIN {
                        outcomes[0].1[p] as f64
                    } else {
                        let e = s.eq.eq(h, o.0) as f64;
                        e * prize(p) + (1.0 - e) * prize(q)
                    };
                    want += reach * value;
                    chance += reach;
                }
                assert!(
                    (out[h] as f64 - want).abs() < 1e-4 * want.abs().max(1.0),
                    "node {node} seat {p} class {h}: {} vs {want}",
                    out[h]
                );
                moved = moved.max((chance / w[q].iter().sum::<f32>() as f64 - 1.0).abs());
                checked += 1;
            }
        }
    }
    assert!(checked > 300 && moved > 0.01, "{checked} {moved}");
}

/// Flop pots with chips behind carry the risk of the stacks behind: the
/// share of the pot a heads-up flat needs to break even rises with the
/// stack-off rate.
#[test]
fn stack_off_raises_the_price_of_flop_calls() {
    let break_even = |stack: f64, stack_off: f64| -> (f64, f64) {
        let mut c = with_icm(
            cfg(serde_json::json!({
                "positions": ["CO", "BTN", "SB", "BB"], "posts": [0.0, 0.0, 0.5, 1.0], "stack": stack,
                "ante": 0.125, "open_raises": [2.0], "raise_mults": [], "max_raises": 1,
                "add_allin": false, "realization": "raw"
            })),
            &[50.0, 30.0, 20.0],
            &[],
        );
        c.icm.as_mut().unwrap().stack_off = stack_off;
        let s = PreflopSolver::new(c, table()).unwrap();
        // CO folds, BTN opens, SB folds, BB calls: a heads-up flop pot.
        let pick = |node: usize, kind: &str| {
            let a = s.nodes[node]
                .actions
                .iter()
                .position(|a| a.kind == kind)
                .unwrap();
            s.child(node, a)
        };
        let t = pick(pick(pick(pick(0, "fold"), "raise"), "fold"), "call");
        assert_eq!(s.nodes[t].live.count_ones(), 2);
        let (bb, nd) = (3, &s.nodes[t]);
        let w = weights(4);
        let (mut chip, mut value) = ([0f32; NUM_CLASSES], [0f32; NUM_CLASSES]);
        s.chip_terminal_value(t, bb, &w, &mut chip);
        s.terminal_value(t, bb, &w, &mut value);
        // Value is linear in the chip share b: fit it across classes.
        let prob: f64 = (0..4)
            .filter(|&q| q != bb)
            .map(|q| w[q].iter().sum::<f32>() as f64)
            .product();
        let b: Vec<f64> = chip
            .iter()
            .map(|&v| (v as f64 / prob + nd.invested[bb]) / nd.pot)
            .collect();
        let (lo, hi) = (0..NUM_CLASSES).fold((0, 0), |(lo, hi), h| {
            (
                if b[h] < b[lo] { h } else { lo },
                if b[h] > b[hi] { h } else { hi },
            )
        });
        let slope = (value[hi] - value[lo]) as f64 / (b[hi] - b[lo]);
        let at_zero = value[lo] as f64 / prob - slope / prob * b[lo];
        (-at_zero / (slope / prob), nd.invested[bb] / nd.pot)
    };
    let ((plain, chip), (half, _), (full, _)) = (
        break_even(15.0, 0.0),
        break_even(15.0, 0.5),
        break_even(15.0, 1.0),
    );
    // ICM already charges a premium on the pot itself.
    assert!(
        plain > chip + 0.005 && plain < chip + 0.1,
        "pot lottery break-even {plain} vs chip {chip}"
    );
    assert!(
        half > plain + 0.005 && full > half + 0.005,
        "{plain} {half} {full}"
    );
    let short = break_even(8.0, 1.0).0;
    eprintln!("8bb stacks, stack-off 1: {short:.3}");
    eprintln!("BB flat break-even: chip {chip:.3}, pot lottery {plain:.3}, stack-off 0.5 {half:.3}, 1 {full:.3}");
}

/// With equal stacks at a three-handed final table, a folded seat gains a
/// guaranteed pay jump when the other two get all in.
#[test]
fn folded_seat_collects_the_ladder() {
    let c = with_icm(
        cfg(serde_json::json!({
            "positions": ["BTN", "SB", "BB"], "posts": [0.0, 0.5, 1.0], "stack": 10.0,
            "open_raises": [], "raise_mults": [], "max_raises": 1, "add_allin": true,
            "realization": "raw"
        })),
        &[50.0, 30.0, 20.0],
        &[],
    );
    let s = PreflopSolver::new(c, table()).unwrap();
    let fold = s.nodes[0]
        .actions
        .iter()
        .position(|a| a.kind == "fold")
        .unwrap();
    let sb = s.child(0, fold);
    let jam = s.nodes[sb]
        .actions
        .iter()
        .position(|a| a.kind == "jam")
        .unwrap();
    let bb = s.child(sb, jam);
    let call = s.nodes[bb]
        .actions
        .iter()
        .position(|a| a.kind == "call")
        .unwrap();
    let t = s.child(bb, call);
    let w = weights(3);
    let mut out = [0f32; NUM_CLASSES];
    s.terminal_value(t, 0, &w, &mut out);
    let prob: f64 = w[1].iter().sum::<f32>() as f64 * w[2].iter().sum::<f32>() as f64;
    // After the hand: BTN 10 vs the winner's 20, the loser takes 3rd (20).
    // BTN's equity 50/3 + 2/3*30 = 36.67 vs 33.33 before: +3.33 prize units,
    // times 30 chips / 100 prize = +1.0 bb equivalent.
    for v in out {
        assert!((v as f64 / prob - 1.0).abs() < 1e-4, "{}", v as f64 / prob);
    }
    let summary = s.icm_summary().unwrap();
    assert!((summary.bb_per_prize - 0.3).abs() < 1e-12);
    assert!(summary
        .seat_equity
        .iter()
        .all(|e| (e - 100.0 / 3.0).abs() < 1e-9));
    assert!(summary.field.is_empty());
}

fn brute_icm(stacks: &[f64], payouts: &[f64]) -> Vec<f64> {
    fn rec(
        st: &[f64],
        pay: &[f64],
        left: &mut Vec<usize>,
        prob: f64,
        place: usize,
        out: &mut [f64],
    ) {
        let rest: f64 = left.iter().map(|&i| st[i]).sum();
        for k in 0..left.len() {
            let i = left[k];
            let p = prob * st[i] / rest;
            out[i] += p * pay.get(place).copied().unwrap_or(0.0);
            left.remove(k);
            rec(st, pay, left, p, place + 1, out);
            left.insert(k, i);
        }
    }
    let mut out = vec![0.0; stacks.len()];
    let alive: Vec<usize> = (0..stacks.len()).filter(|&i| stacks[i] > 0.0).collect();
    let mut sub = vec![0.0; alive.len()];
    let st: Vec<f64> = alive.iter().map(|&i| stacks[i]).collect();
    rec(
        &st,
        payouts,
        &mut (0..alive.len()).collect(),
        1.0,
        0,
        &mut sub,
    );
    for (k, &i) in alive.iter().enumerate() {
        out[i] = sub[k];
    }
    // One bust per hand in this game: it takes the next place down.
    for i in 0..stacks.len() {
        if stacks[i] <= 0.0 {
            out[i] = payouts.get(alive.len()).copied().unwrap_or(0.0);
        }
    }
    out
}

/// Heads-up jam/fold at 10bb with a 20bb player at another table and
/// 50/30/20 payouts: CFR must match an independent fictitious-play oracle
/// on the same equity table and ICM prizes, and call tighter than chip EV.
#[test]
fn icm_push_fold_matches_oracle() {
    let eq = table();
    let payouts = [50.0, 30.0, 20.0];
    let base = cfg(serde_json::json!({
        "positions": ["SB", "BB"], "posts": [0.5, 1.0], "stack": 10.0,
        "open_raises": [], "raise_mults": [], "max_raises": 1, "add_allin": true,
        "allin_threshold": 0.85, "realization": "raw"
    }));
    let mut s = PreflopSolver::new(with_icm(base.clone(), &payouts, &[20.0]), eq.clone()).unwrap();
    let mut chip = PreflopSolver::new(base, eq.clone()).unwrap();
    for _ in 0..3000 {
        s.iterate();
        chip.iterate();
    }

    let scale = 40.0 / 100.0;
    let start = brute_icm(&[10.0, 10.0, 20.0], &payouts);
    let u = |st: [f64; 3]| -> [f64; 2] {
        let v = brute_icm(&st, &payouts);
        [(v[0] - start[0]) * scale, (v[1] - start[1]) * scale]
    };
    let sb_fold = u([9.5, 10.5, 20.0]);
    let bb_fold = u([11.0, 9.0, 20.0]);
    let sb_wins = u([20.0, 0.0, 20.0]);
    let bb_wins = u([0.0, 20.0, 20.0]);

    let prob: Vec<f64> = (0..NUM_CLASSES).map(|h| class_prob(h) as f64).collect();
    let total: f64 = prob.iter().sum();
    let mut jam_mix = vec![1f64; NUM_CLASSES];
    let mut call_mix = vec![0f64; NUM_CLASSES];
    let (mut jam_margin, mut call_margin) = (vec![0f64; NUM_CLASSES], vec![0f64; NUM_CLASSES]);
    let normalized = |mix: &[f64]| -> Vec<f32> {
        let mut d: Vec<f32> = (0..NUM_CLASSES)
            .map(|j| (prob[j] * mix[j]) as f32)
            .collect();
        let t: f32 = d.iter().sum();
        if t > 0.0 {
            d.iter_mut().for_each(|x| *x /= t);
        }
        d
    };
    for t in 1..=4000u32 {
        let dist = normalized(&jam_mix);
        let mut call_br = vec![0f64; NUM_CLASSES];
        for h in 0..NUM_CLASSES {
            let e = eq.eq_vs_dist(h, &dist) as f64;
            call_margin[h] = e * bb_wins[1] + (1.0 - e) * sb_wins[1] - bb_fold[1];
            call_br[h] = f64::from(call_margin[h] > 0.0);
        }
        let p_call = (0..NUM_CLASSES).map(|j| prob[j] * call_mix[j]).sum::<f64>() / total;
        let cdist = normalized(&call_mix);
        let mut jam_br = vec![0f64; NUM_CLASSES];
        for h in 0..NUM_CLASSES {
            let e = eq.eq_vs_dist(h, &cdist) as f64;
            let ev =
                (1.0 - p_call) * bb_fold[0] + p_call * (e * sb_wins[0] + (1.0 - e) * bb_wins[0]);
            jam_margin[h] = ev - sb_fold[0];
            jam_br[h] = f64::from(jam_margin[h] > 0.0);
        }
        let w = 1.0 / t as f64;
        for h in 0..NUM_CLASSES {
            call_mix[h] += w * (call_br[h] - call_mix[h]);
            jam_mix[h] += w * (jam_br[h] - jam_mix[h]);
        }
    }

    let jam_a = s.nodes[0]
        .actions
        .iter()
        .position(|a| a.kind == "jam")
        .unwrap();
    let bb = s.child(0, jam_a);
    let call_a = s.nodes[bb]
        .actions
        .iter()
        .position(|a| a.kind == "call")
        .unwrap();
    let (sb_avg, bb_avg) = (s.average_strategy(0), s.average_strategy(bb));
    let mut checked = 0;
    for h in 0..NUM_CLASSES {
        if jam_margin[h].abs() > 0.10 {
            let f = sb_avg[jam_a * NUM_CLASSES + h];
            let want = jam_mix[h] > 0.5;
            assert!(
                if want { f > 0.85 } else { f < 0.15 },
                "SB {}: oracle jam={want} margin={:.3}, CFR {f:.3}",
                equity::class_label(h),
                jam_margin[h]
            );
            checked += 1;
        }
        if call_margin[h].abs() > 0.10 {
            let f = bb_avg[call_a * NUM_CLASSES + h];
            let want = call_mix[h] > 0.5;
            assert!(
                if want { f > 0.85 } else { f < 0.15 },
                "BB {}: oracle call={want} margin={:.3}, CFR {f:.3}",
                equity::class_label(h),
                call_margin[h]
            );
            checked += 1;
        }
    }
    assert!(checked > 200, "only {checked} clear decisions");

    let combos = |s: &PreflopSolver, node: usize, a: usize| -> f64 {
        let avg = s.average_strategy(node);
        (0..NUM_CLASSES)
            .map(|h| avg[a * NUM_CLASSES + h] as f64 * prob[h])
            .sum::<f64>()
            / total
    };
    let chip_bb = chip.child(0, jam_a);
    let (icm_call, chip_call) = (combos(&s, bb, call_a), combos(&chip, chip_bb, call_a));
    assert!(
        icm_call < chip_call - 0.05,
        "ICM calls {icm_call:.3} vs chip EV {chip_call:.3}"
    );
}

#[test]
fn final_table_game_solves() {
    let mut c = with_icm(
        cfg(serde_json::json!({
            "positions": ["HJ", "CO", "BTN", "SB", "BB"], "posts": [0, 0, 0, 0.5, 1],
            "stack": 25.0, "stacks": [25.0, 12.0, 40.0, 8.0, 18.0], "ante": 0.125,
            "open_raises": [2.0], "raise_mults": [2.5], "max_raises": 2, "add_allin": true,
            "realization": "balanced"
        })),
        &[40.0, 25.0, 16.0, 11.0, 8.0],
        &[],
    );
    for blockers in [false, true] {
        c.card_removal = blockers;
        let mut s = PreflopSolver::new(c.clone(), table()).unwrap();
        let mut first = None;
        for i in 0..60 {
            s.iterate();
            if i == 5 {
                first = Some(s.br_gaps().iter().sum::<f64>());
            }
        }
        let gaps = s.br_gaps();
        assert!(
            gaps.iter().all(|g| g.is_finite() && *g >= -1e-6),
            "{gaps:?}"
        );
        assert!(
            gaps.iter().sum::<f64>() < first.unwrap(),
            "{gaps:?} vs {first:?}"
        );
        assert!(s.evs().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn icm_saves_use_v6_and_round_trip() {
    let c = with_icm(
        cfg(serde_json::json!({
            "positions": ["BTN", "SB", "BB"], "posts": [0.0, 0.5, 1.0], "stack": 15.0,
            "open_raises": [2.0], "raise_mults": [], "max_raises": 2, "add_allin": true,
            "realization": "raw", "card_removal": true
        })),
        &[50.0, 30.0, 20.0],
        &[12.0],
    );
    let mut s = PreflopSolver::new(c.clone(), table()).unwrap();
    for _ in 0..3 {
        s.iterate();
    }
    let path = std::env::temp_dir().join(format!("gtopen-icm-save-{}.gtop", std::process::id()));
    let path = path.to_str().unwrap();
    s.save_game(path).unwrap();
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[..12], super::super::save::MAGIC_ICM);
    let loaded = PreflopSolver::load_game(path, table()).unwrap();
    assert_eq!(loaded.cfg.icm, c.icm);
    assert!(loaded.icm.is_some());
    assert_eq!(loaded.arena_snapshot(), s.arena_snapshot());
    // A v6 file whose header lost its payouts must not load as chip EV.
    let end = 12 + bytes[12..].iter().position(|&b| b == b'\n').unwrap();
    let mut header: serde_json::Value = serde_json::from_slice(&bytes[12..end]).unwrap();
    header["config"].as_object_mut().unwrap().remove("icm");
    let mut out = bytes[..12].to_vec();
    out.extend(serde_json::to_vec(&header).unwrap());
    out.extend_from_slice(&bytes[end..]);
    std::fs::write(path, out).unwrap();
    assert!(PreflopSolver::load_game(path, table())
        .err()
        .unwrap()
        .contains("v6"));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn icm_config_is_validated() {
    let base = cfg(serde_json::json!({
        "positions": ["SB", "BB"], "posts": [0.5, 1.0], "stack": 10.0,
        "open_raises": [], "raise_mults": [], "max_raises": 1, "add_allin": true
    }));
    let err = |c: PreflopConfig| PreflopSolver::new(c, table()).err().unwrap();
    let mut raked = with_icm(base.clone(), &[1.0], &[]);
    raked.rake_pct = 5.0;
    assert!(err(raked).contains("rake"));
    assert!(err(with_icm(base.clone(), &[], &[])).contains("payout"));
    let distinct: Vec<f64> = (1..=20).map(|k| k as f64).collect();
    assert!(err(with_icm(base.clone(), &[1.0; 20], &distinct)).contains("too large"));
    assert!(err(with_icm(base.clone(), &[1.0], &[0.0])).contains("field"));
    assert!(err(with_icm(base, &[-1.0], &[])).contains("negative"));
    let bad: Result<PreflopConfig, _> = serde_json::from_value(serde_json::json!({
        "positions": ["SB", "BB"], "posts": [0.5, 1.0], "stack": 10.0,
        "open_raises": [], "raise_mults": [], "icm": {"payouts": [1.0], "feild": [3.0]}
    }));
    assert!(bad.is_err());
}

/// `c` with a bounty on every seat, `elsewhere` on the other tables' players.
fn with_bounties(mut c: PreflopConfig, seats: &[f64], elsewhere: f64, paid: f64) -> PreflopConfig {
    c.icm.as_mut().unwrap().bounties = Some(Bounties {
        start: 0.0,
        seats: seats.to_vec(),
        elsewhere,
        paid,
    });
    c
}

/// The exact two-player table, which the shipped split-pot table belongs to.
fn exact_table() -> Arc<EquityTable> {
    static T: std::sync::OnceLock<Arc<EquityTable>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
        let path = format!("{root}{}", equity::EXACT_PATH);
        Arc::new(EquityTable::load_or_build_exact(&path))
    })
    .clone()
}

/// Heads-up all-ins with bounties, against prizes worked out by hand: a win
/// pays the other player's bounty (half of it now, half on the winner's own
/// head), a loss leaves nothing, and a split pot pays nobody. With and
/// without blockers.
#[test]
fn a_bounty_is_won_with_the_pot_and_never_in_a_split() {
    let (payouts, bounties, field) = ([50.0, 30.0, 20.0], [12.0, 7.0], 20.0);
    let (stack, elsewhere) = (10.0, 9.0);
    for blockers in [false, true] {
        let mut c = with_bounties(
            with_icm(
                cfg(serde_json::json!({
                    "positions": ["SB", "BB"], "posts": [0.5, 1.0], "stack": stack,
                    "open_raises": [], "raise_mults": [], "max_raises": 1, "add_allin": true,
                    "realization": "raw"
                })),
                &payouts,
                &[field],
            ),
            &bounties,
            elsewhere,
            0.5,
        );
        c.card_removal = blockers;
        let s = PreflopSolver::new(c, exact_table()).unwrap();
        // bb per unit of money: 40 bb of chips, 100 of prizes and 28 of bounties
        let (chips, pool) = (2.0 * stack + field, 28.0);
        let scale = chips / (100.0 + pool);
        assert!((s.icm_summary().unwrap().bb_per_prize - scale).abs() < 1e-12);
        let start = brute_icm(&[stack, stack, field], &payouts);
        let worth = |stacks: [f64; 2], left: f64, cash: [f64; 2], p: usize| -> f64 {
            let prize = brute_icm(&[stacks[0], stacks[1], field], &payouts)[p] - start[p];
            (prize + cash[p] + left * stacks[p] / chips - pool * stack / chips) * scale
        };
        let jam = s.nodes[0]
            .actions
            .iter()
            .position(|a| a.kind == "jam")
            .unwrap();
        let bb = s.child(0, jam);
        let call = s.nodes[bb]
            .actions
            .iter()
            .position(|a| a.kind == "call")
            .unwrap();
        let t = s.child(bb, call);
        let w = weights(2);
        let ties = &equity::TieTable::standard().t;
        let deal = super::super::removal::weights();
        let mut out = [0f32; NUM_CLASSES];
        for p in 0..2 {
            let q = 1 - p;
            let mut won = [0.0; 2];
            won[p] = 2.0 * stack;
            let mut lost = [0.0; 2];
            lost[q] = 2.0 * stack;
            let (mut cash, mut paid) = ([0.0; 2], [0.0; 2]);
            cash[p] = bounties[q] / 2.0;
            paid[q] = bounties[p] / 2.0;
            let win = worth(won, pool - bounties[q] / 2.0, cash, p);
            let lose = worth(lost, pool - bounties[p] / 2.0, paid, p);
            let split = worth([stack, stack], pool, [0.0; 2], p);
            assert!(split.abs() < 1e-9 && win > 0.0 && lose < 0.0);
            s.terminal_value(t, p, &w, &mut out);
            for (h, &got) in out.iter().enumerate() {
                let mut want = 0f64;
                for (j, &reach) in w[q].iter().enumerate() {
                    let k = h * NUM_CLASSES + j;
                    let tied = ties[k] as f64;
                    let wins = s.eq.eq(h, j) as f64 - tied / 2.0;
                    let value = wins * win + tied * split + (1.0 - wins - tied) * lose;
                    let deals = if blockers { deal[k] as f64 } else { 1.0 };
                    want += reach as f64 * deals * value;
                }
                assert!(
                    (got as f64 - want).abs() < 2e-5 * want.abs().max(1.0),
                    "blockers {blockers} seat {p} {}: {got} vs {want}",
                    equity::class_label(h)
                );
            }
        }
    }
}

/// Three all-in for different amounts: the short stack's bounty goes with the
/// main pot and the middle one's with the side pot, whoever wins them, and
/// at a final table no money appears or disappears in any hand.
#[test]
fn bounties_follow_the_pot_with_the_last_chips() {
    let bounties = [40.0, 20.0, 8.0, 4.0];
    let stacks = [30.0, 12.0, 6.0, 20.0];
    let payouts = [40.0, 25.0, 15.0, 10.0];
    let c = with_bounties(
        with_icm(
            cfg(serde_json::json!({
                "positions": ["CO", "BTN", "SB", "BB"], "posts": [0.0, 0.0, 0.5, 1.0],
                "stack": 30.0, "stacks": stacks, "open_raises": [], "raise_mults": [],
                "max_raises": 1, "add_allin": true, "realization": "raw"
            })),
            &payouts,
            &[],
        ),
        &bounties,
        0.0,
        0.5,
    );
    let s = PreflopSolver::new(c, exact_table()).unwrap();
    let tables = s.icm.as_ref().unwrap();
    let (chips, pool) = (68.0, 72.0);
    let start_prize = malmuth_harville_groups(&stacks, &[], &payouts).0;
    let (mut three_way, mut splits) = (0, 0);
    let w = weights(4);
    let mut out = [0f32; NUM_CLASSES];
    for (node, nd) in s.nodes.iter().enumerate() {
        if nd.kind == KIND_ACTION {
            continue;
        }
        let term = &tables.terms[tables.index[node] as usize];
        let t_pots = tables.term_pots(term);
        let t_outcomes = tables.term_outcomes(term);
        // CO, BTN and SB all in, BB folded
        if nd.live == 0b0111 {
            three_way += 1;
            assert_eq!(t_pots.len(), 2);
            for &(won, value) in &t_outcomes {
                let (main, side) = (won[0] as usize, won[1] as usize);
                let mut fin: Vec<f64> = (0..4).map(|i| stacks[i] - nd.invested[i]).collect();
                fin[main] += t_pots[0].0;
                fin[side] += t_pots[1].0;
                let mut cash = [0.0; 4];
                let mut left = pool;
                if main != 2 {
                    cash[main] += bounties[2] / 2.0;
                    left -= bounties[2] / 2.0;
                }
                if main != 1 && side != 1 {
                    cash[side] += bounties[1] / 2.0;
                    left -= bounties[1] / 2.0;
                }
                let prize = icm_after_hand(&stacks, &fin, &[], &payouts).0;
                for i in 0..4 {
                    let money = prize[i] - start_prize[i] + cash[i] + left * fin[i] / chips
                        - pool * stacks[i] / chips;
                    let want = money * chips / (90.0 + pool);
                    assert!((value[i] as f64 - want).abs() < 1e-5, "{won:?} seat {i}");
                }
            }
        }
        for &(won, value) in &t_outcomes {
            let sum: f32 = value.iter().sum();
            assert!(sum.abs() < 1e-4, "{won:?}: {sum}");
        }
        // range against range: what every seat gets adds up to nothing
        if nd.live.count_ones() <= 2 {
            splits += usize::from(term.split != u32::MAX);
            let mut sum = 0f64;
            for p in 0..4 {
                s.terminal_value(node, p, &w, &mut out);
                sum += (0..NUM_CLASSES)
                    .map(|h| (w[p][h] * out[h]) as f64)
                    .sum::<f64>();
            }
            assert!(sum.abs() < 1e-4, "node {node}: {sum}");
        }
    }
    assert!(three_way > 0 && splits >= 6, "{three_way} {splits}");
}

/// What a bounty does to the price of a call: a player who covers the all-in
/// needs clearly less equity, because a win busts the other one. One who is
/// covered wins no bounty and only gains what chips are worth in the others'
/// bounties. Both games still solve.
#[test]
fn a_bounty_lowers_the_price_of_a_call_that_can_win_it() {
    let price = |stacks: [f64; 2], bounty: f64| {
        let c = with_bounties(
            with_icm(
                cfg(serde_json::json!({
                    "positions": ["SB", "BB"], "posts": [0.5, 1.0], "stack": 20.0, "stacks": stacks,
                    "open_raises": [], "raise_mults": [], "max_raises": 1, "add_allin": true,
                    "realization": "raw", "card_removal": true
                })),
                &[50.0, 30.0, 20.0],
                &[20.0],
            ),
            &[bounty; 2],
            bounty,
            0.5,
        );
        let mut s = PreflopSolver::new(c, exact_table()).unwrap();
        let act = |s: &PreflopSolver, node: usize, kind: &str| {
            let a = s.nodes[node].actions.iter().position(|a| a.kind == kind);
            s.child(node, a.unwrap())
        };
        let jam = act(&s, 0, "jam");
        let (fold, call) = (act(&s, jam, "fold"), act(&s, jam, "call"));
        let tables = s.icm.as_ref().unwrap();
        let term = |node: usize| &tables.terms[tables.index[node] as usize];
        let end = |winner: usize| {
            tables
                .term_outcomes(term(call))
                .into_iter()
                .find(|(w, _)| w[0] as usize == winner)
                .unwrap()
                .1[1]
        };
        let (fold, win, lose) = (tables.term_outcomes(term(fold))[0].1[1], end(1), end(0));
        for _ in 0..400 {
            s.iterate();
        }
        let gaps = s.br_gaps();
        assert!(gaps.iter().sum::<f64>() < 0.05, "{gaps:?}");
        (fold - lose) / (win - lose)
    };
    let covering = [0.0, 30.0].map(|b| price([10.0, 20.0], b));
    let covered = [0.0, 30.0].map(|b| price([20.0, 10.0], b));
    eprintln!(
        "equity needed without and with bounties: covering {covering:.3?}, covered {covered:.3?}"
    );
    let (drop, less) = (covering[0] - covering[1], covered[0] - covered[1]);
    assert!(drop > 0.05 && less > 0.0 && less < drop - 0.02);
}

#[test]
fn bounty_settings_are_checked_and_saved() {
    let base = with_icm(
        cfg(serde_json::json!({
            "positions": ["BTN", "SB", "BB"], "posts": [0.0, 0.5, 1.0], "stack": 10.0,
            "open_raises": [], "raise_mults": [], "max_raises": 1, "add_allin": true,
            "realization": "raw"
        })),
        &[50.0, 30.0, 20.0],
        &[],
    );
    let err = |c: PreflopConfig| PreflopSolver::new(c, table()).err().unwrap();
    assert!(err(with_bounties(base.clone(), &[1.0; 2], 0.0, 0.5)).contains("3 players"));
    assert!(err(with_bounties(base.clone(), &[-1.0; 3], 0.0, 0.5)).contains("negative"));
    assert!(err(with_bounties(base.clone(), &[1.0; 3], 0.0, 1.5)).contains("between 0 and 1"));
    let c = with_bounties(base, &[10.0, 5.0, 5.0], 0.0, 1.0);
    let mut s = PreflopSolver::new(c.clone(), table()).unwrap();
    s.iterate();
    // 30 bb of chips over 120 of prizes and bounties
    assert_eq!(s.icm_summary().unwrap().knockout_bb, vec![2.5, 1.25, 1.25]);
    let path = std::env::temp_dir().join(format!("gtopen-bounty-save-{}.gtop", std::process::id()));
    let path = path.to_str().unwrap();
    s.save_game(path).unwrap();
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[..12], super::super::save::MAGIC_BOUNTIES);
    let loaded = PreflopSolver::load_game(path, table()).unwrap();
    assert_eq!(loaded.cfg.icm, c.icm);
    assert_eq!(loaded.arena_snapshot(), s.arena_snapshot());
    std::fs::remove_file(path).unwrap();
}

/// Unaccelerated `PostflopIcm::flop_prices` matching `fc474f496`, pricing every
/// outcome directly through `reference_mh_groups` / `reference_icm_after_hand_ordered`
/// without grouped DP or caching.
fn unaccelerated_flop_prices(
    icm: &crate::icm::postflop::PostflopIcm,
    pot: f64,
    stack: f64,
) -> [[f64; 5]; 2] {
    use crate::icm::{reference_icm_after_hand_ordered, reference_mh_groups};

    let half = pot / 2.0;
    let reference: Vec<f64> = icm.behind_for(2, stack).iter().map(|b| b + half).collect();
    let groups = icm.groups();
    let players = reference.len() + groups.iter().map(|g| g.count).sum::<usize>();
    let prizes: f64 = icm.payouts.iter().take(players).sum();
    let chips = reference.iter().sum::<f64>()
        + groups.iter().map(|g| g.stack * g.count as f64).sum::<f64>();
    let (mut start_equity, _) = reference_mh_groups(&reference, &groups, &icm.payouts);
    let pool = icm.bounties.as_ref().map_or(0.0, Bounties::pool);
    for (e, stack) in start_equity.iter_mut().zip(&reference) {
        *e += pool * stack / chips;
    }
    let scale = chips / (prizes + pool);
    let gone = 1e-12 * reference.iter().copied().fold(1.0f64, f64::max);

    let after = |winner: usize, stake: f64| -> [f64; 2] {
        let mut s = [0, 1].map(|p| reference[p] - half - stake);
        s[winner] += pot + 2.0 * stake;
        let fin: Vec<f64> = s.iter().map(|&x| if x < gone { 0.0 } else { x }).collect();
        let (mut eq, _) =
            reference_icm_after_hand_ordered(&reference, &fin, &groups, &icm.payouts, false);
        if let Some(b) = &icm.bounties {
            for (e, money) in eq
                .iter_mut()
                .zip(b.after_hand(&fin, chips, |q| 1u32 << (1 - q)))
            {
                *e += money;
            }
        }
        [
            (eq[0] - start_equity[0]) * scale,
            (eq[1] - start_equity[1]) * scale,
        ]
    };
    let win0 = after(0, 0.0);
    let win1 = after(1, 0.0);
    let all0 = after(0, stack);
    let all1 = after(1, stack);
    let bef0 = after(0, stack * 0.999);
    let bef1 = after(1, stack * 0.999);
    [
        [win0[0], win1[0], all0[0], all1[0], bef0[0]],
        [win1[1], win0[1], all1[1], all0[1], bef1[1]],
    ]
}

/// Unaccelerated `IcmTables::build` matching `fc474f496` line-for-line:
/// prices every distinct `fin` stack vector independently with
/// `reference_icm_after_hand_ordered` and `Bounties::after_hand`, with no
/// alive-stack multiset deduplication, no `MhCache`, and no grouped MH DP.
fn build_unaccelerated_icm_tables(s: &PreflopSolver, icm: &IcmConfig) -> super::IcmTables {
    use std::collections::HashMap;

    use rayon::prelude::*;

    use crate::icm::{reference_icm_after_hand_ordered, reference_mh_groups};

    #[derive(Clone)]
    struct RefEnding {
        stacks: usize,
        bounty: Vec<f64>,
    }
    struct RefEndings<'a> {
        start: &'a [f64],
        chips: f64,
        bounties: Option<&'a Bounties>,
        keys: HashMap<Vec<u64>, usize>,
        stacks: Vec<Vec<f64>>,
    }
    impl RefEndings<'_> {
        fn end(&mut self, pots: &[(f64, u32)], paid: &[f64], won: &[u32]) -> RefEnding {
            let mut fin: Vec<f64> = self.start.iter().zip(paid).map(|(a, b)| a - b).collect();
            for (&(amount, _), &who) in pots.iter().zip(won) {
                for (q, x) in fin.iter_mut().enumerate() {
                    if who & (1 << q) != 0 {
                        *x += amount / who.count_ones() as f64;
                    }
                }
            }
            for x in fin.iter_mut() {
                if *x < 1e-9 {
                    *x = 0.0;
                }
            }
            let bounty = self.bounties.map_or_else(Vec::new, |b| {
                b.after_hand(&fin, self.chips, |q| {
                    let last = pots.iter().rposition(|(_, mask)| mask & (1 << q) != 0);
                    last.map_or(0, |k| won[k])
                })
            });
            let key: Vec<u64> = fin.iter().map(|x| x.to_bits()).collect();
            let stacks = *self.keys.entry(key).or_insert_with(|| {
                self.stacks.push(fin);
                self.stacks.len() - 1
            });
            RefEnding { stacks, bounty }
        }

        fn outcomes(
            &mut self,
            pots: &[(f64, u32)],
            paid: &[f64],
        ) -> (Vec<Vec<u8>>, Vec<RefEnding>) {
            let mut winners = Vec::new();
            super::enumerate(pots, 0, &mut Vec::new(), &mut winners);
            let ends = winners
                .iter()
                .map(|w| {
                    let won: Vec<u32> = w.iter().map(|&q| 1 << q).collect();
                    self.end(pots, paid, &won)
                })
                .collect();
            (winners, ends)
        }
    }

    let n = s.n;
    let start: Vec<f64> = (0..n)
        .map(|i| s.cfg.stack_of(i) + s.cfg.ante_of(i))
        .collect();
    let groups = icm.groups();
    let players = icm.players(n);
    let prizes: f64 = icm.payouts.iter().take(players).sum();
    let chips =
        start.iter().sum::<f64>() + groups.iter().map(|g| g.stack * g.count as f64).sum::<f64>();
    let pool = icm.bounties.as_ref().map_or(0.0, Bounties::pool);
    let scale = chips / (prizes + pool);
    let (mut start_equity, mut group_equity) = reference_mh_groups(&start, &groups, &icm.payouts);
    if pool > 0.0 {
        for (e, stack) in start_equity.iter_mut().zip(&start) {
            *e += pool * stack / chips;
        }
        for (e, g) in group_equity.iter_mut().zip(&groups) {
            *e += pool * g.stack / chips;
        }
    }

    let mut index = vec![u32::MAX; s.nodes.len()];
    let mut terms = Vec::new();
    let mut endings = RefEndings {
        start: &start,
        chips,
        bounties: icm.bounties.as_ref(),
        keys: HashMap::new(),
        stacks: Vec::new(),
    };
    let mut pots_pool: Vec<(f64, u32)> = Vec::new();
    let mut outcome_winners: Vec<u8> = Vec::new();
    let mut outcome_refs: Vec<RefEnding> = Vec::new();
    let mut stack_offs: Vec<super::StackOff> = Vec::new();
    let mut commit_wins: Vec<f64> = Vec::new();
    let mut split_entries: Vec<(u32, RefEnding, RefEnding, RefEnding)> = Vec::new();
    for (node, nd) in s.nodes.iter().enumerate() {
        if nd.kind != KIND_FOLD_WIN && nd.kind != KIND_POT_SHARE {
            continue;
        }
        let pots = super::pots_of(nd);
        let (winners, term_refs) = endings.outcomes(&pots, &nd.invested);
        let mut stack_off_idx = u32::MAX;
        let mut behind: Vec<f64> = (0..n)
            .filter(|&q| nd.live & (1 << q) != 0)
            .map(|q| s.cfg.left(q, nd.invested[q]).max(0.0))
            .collect();
        behind.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let cover = behind.get(1).copied().unwrap_or(0.0);
        let all_in = nd.kind == KIND_POT_SHARE && behind.len() == 2 && cover <= 1e-9;
        let split = (icm.bounties.is_some() && all_in).then(|| {
            let shared: Vec<u32> = pots.iter().map(|&(_, mask)| mask).collect();
            endings.end(&pots, &nd.invested, &shared)
        });
        if nd.kind == KIND_POT_SHARE
            && nd.side_pots.is_empty()
            && icm.stack_off > 0.0
            && cover > 1e-9
            && nd.pot > 0.0
        {
            let commit: Vec<f64> = (0..n)
                .map(|q| {
                    if nd.live & (1 << q) != 0 {
                        s.cfg.left(q, nd.invested[q]).max(0.0).min(cover)
                    } else {
                        0.0
                    }
                })
                .collect();
            let paid: Vec<f64> = (0..n).map(|q| nd.invested[q] + commit[q]).collect();
            let a_pots = super::super::settle_pots(&s.cfg, &paid, nd.live)
                .map(|(_, p)| p)
                .filter(|p| !p.is_empty())
                .unwrap_or_else(|| vec![(paid.iter().sum(), nd.live)]);
            let wins: Vec<f64> = (0..n)
                .map(|q| {
                    a_pots
                        .iter()
                        .filter(|(_, m)| m & (1 << q) != 0)
                        .map(|(a, _)| a)
                        .sum()
                })
                .collect();
            let (a_winners, a_ids) = endings.outcomes(&a_pots, &paid);
            let a_pot_start = pots_pool.len() as u32;
            let a_pot_len = a_pots.len() as u16;
            let a_out_start = outcome_refs.len() as u32;
            let a_out_len = a_winners.len() as u16;
            let a_win_start = outcome_winners.len() as u32;
            for w in &a_winners {
                outcome_winners.extend_from_slice(w);
            }
            outcome_refs.extend(a_ids);
            let cw_off = commit_wins.len() as u32;
            commit_wins.extend_from_slice(&commit);
            commit_wins.extend_from_slice(&wins);
            pots_pool.extend_from_slice(&a_pots);
            stack_off_idx = stack_offs.len() as u32;
            stack_offs.push(super::StackOff {
                weight: icm.stack_off / (icm.stack_off + cover / nd.pot),
                pot: nd.pot,
                pot_start: a_pot_start,
                out_start: a_out_start,
                win_start: a_win_start,
                commit_wins_off: cw_off,
                pot_len: a_pot_len,
                out_len: a_out_len,
            });
        }
        let pot_start = pots_pool.len() as u32;
        let pot_len = pots.len() as u16;
        pots_pool.extend_from_slice(&pots);
        let out_start = outcome_refs.len() as u32;
        let out_len = winners.len() as u16;
        let win_start = outcome_winners.len() as u32;
        for w in &winners {
            outcome_winners.extend_from_slice(w);
        }
        let term_idx = terms.len() as u32;
        if let (Some(sp), [a, b]) = (split, &term_refs[..]) {
            split_entries.push((term_idx, sp, a.clone(), b.clone()));
        }
        outcome_refs.extend(term_refs);
        index[node] = term_idx;
        terms.push(super::Term {
            pot_start,
            out_start,
            win_start,
            pot_len,
            out_len,
            stack_off: stack_off_idx,
            split: u32::MAX,
        });
    }

    let equities: Vec<Vec<f64>> = endings
        .stacks
        .par_iter()
        .map(|fin| {
            reference_icm_after_hand_ordered(
                &start,
                fin,
                &groups,
                &icm.payouts,
                icm.clockwise_bust_order,
            )
            .0
        })
        .collect();
    let change = |end: &RefEnding, i: usize| -> f64 {
        let bounty = end.bounty.get(i).copied().unwrap_or(0.0);
        (equities[end.stacks][i] + bounty - start_equity[i]) * scale
    };
    let mut outcome_values = Vec::with_capacity(outcome_refs.len() * n);
    for end in &outcome_refs {
        for i in 0..n {
            outcome_values.push(change(end, i) as f32);
        }
    }
    let mut splits = Vec::with_capacity(split_entries.len() * n);
    for (term_idx, sp, a, b) in split_entries {
        terms[term_idx as usize].split = splits.len() as u32;
        for i in 0..n {
            let extra = change(&sp, i) - 0.5 * (change(&a, i) + change(&b, i));
            splits.push(extra as f32);
        }
    }
    let mut bal = vec![0f32; NUM_CLASSES * NUM_CLASSES];
    for j in 0..NUM_CLASSES {
        for h in 0..NUM_CLASSES {
            bal[j * NUM_CLASSES + h] = s.balanced_raw_equity(h, j);
        }
    }
    super::IcmTables {
        seats: n,
        index,
        terms,
        pots: pots_pool,
        outcome_winners,
        outcome_values,
        stack_offs,
        commit_wins,
        splits,
        scale,
        start_equity,
        groups,
        group_equity,
        bal,
    }
}

/// Unaccelerated `install_payout_net` matching `fc474f496`: computes every
/// learned HU leaf's `PayoutFlop` directly via `export_icm` and
/// `unaccelerated_flop_prices` with no flop deduplication or MH cache.
fn install_unaccelerated_payout_net(
    s: &mut PreflopSolver,
    net: Arc<crate::preflop::leaf_icm::PayoutNet>,
) {
    use rayon::prelude::*;

    use crate::preflop::leaf_model::LeafPayouts;
    use crate::preflop::leafnet::pot_type_for_raises;

    let Some(st) = s.leaf.as_ref() else {
        return;
    };
    let stack_off = match &s.cfg.icm {
        Some(icm) if icm.stack_off == super::default_stack_off() => icm.stack_off,
        _ => return,
    };
    let flops = st
        .nodes
        .par_iter()
        .zip(&st.seats)
        .map(|(&node, seats)| {
            let nd = &s.nodes[node as usize];
            let seats = seats.map(usize::from);
            let post_icm = s.export_icm(nd, &seats, true).expect("a tournament game");
            let stack = seats
                .iter()
                .map(|&q| s.cfg.left(q, nd.invested[q]))
                .fold(f64::MAX, f64::min);
            let prices = unaccelerated_flop_prices(&post_icm, nd.pot, stack);
            net.flop_from_prices(
                prices,
                nd.pot,
                stack,
                pot_type_for_raises(nd.raises),
                stack_off,
            )
        })
        .collect();
    if let Some(st) = s.leaf.as_mut() {
        st.payout = Some(LeafPayouts { net, flops });
    }
}

/// Build a `PreflopSolver` with the exact same tree, equity table, and leaf
/// nets as `PreflopSolver::new`, but with both `IcmTables` and `LeafPayouts`
/// replaced by the unaccelerated `fc474f496` payout calculations.
fn build_unaccelerated_solver(
    c: PreflopConfig,
    eq: Arc<EquityTable>,
    custom_pnet: Option<Arc<crate::preflop::leaf_icm::PayoutNet>>,
) -> PreflopSolver {
    let icm = c.icm.clone().expect("ICM config");
    let shipped_pnet_name = c.leaf_net_icm.clone();
    let mut c_no_icm = c.clone();
    c_no_icm.icm = None;
    c_no_icm.leaf_net_icm = None;
    let mut s = PreflopSolver::new(c_no_icm, eq).unwrap();
    s.cfg.icm = Some(icm.clone());
    s.cfg.leaf_net_icm = shipped_pnet_name.clone();
    let ref_icm = build_unaccelerated_icm_tables(&s, &icm);
    s.icm = Some(Arc::new(ref_icm));
    let pnet = custom_pnet.or_else(|| {
        shipped_pnet_name
            .as_deref()
            .map(|name| crate::preflop::leaf_icm::PayoutNet::load_shipped(name).unwrap())
    });
    if let Some(net) = pnet {
        install_unaccelerated_payout_net(&mut s, net);
    }
    s
}

/// Walk a sequence of action kinds (e.g. `["raise", "fold", ...]`) from the
/// root and return the action-index path.
fn path_by_kinds(s: &PreflopSolver, kinds: &[&str]) -> Vec<usize> {
    let mut node = 0usize;
    let mut path = Vec::with_capacity(kinds.len());
    for &want in kinds {
        let nd = &s.nodes[node];
        assert_eq!(
            nd.kind, KIND_ACTION,
            "expected action node at path {path:?}"
        );
        let idx = nd
            .actions
            .iter()
            .position(|a| a.kind == want)
            .unwrap_or_else(|| {
                panic!(
                    "action kind {want:?} not found at node {node} (pos {}): {:?}",
                    s.cfg.positions[nd.actor as usize],
                    nd.actions.iter().map(|a| &a.kind).collect::<Vec<_>>()
                )
            });
        path.push(idx);
        node = s.child(node, idx);
    }
    path
}

/// Tolerance for comparing CFR action frequencies (and EVs in bb) against the
/// unaccelerated `fc474f496` reference run.
///
/// Justification: the grouped/vectorized Malmuth–Harville DP matches the
/// ungrouped `fc474f496` DP within `<= 1e-11 * scale` in `f64` (summation-order
/// rounding only), which quantizes to identical `f32` terminal payoffs in
/// `IcmTables` and `PayoutFlop` (observed diff `0.0` on x86_64) or at most
/// 1 ULP (`~1.2e-7` relative) if a value straddles an `f32` midpoint under
/// different CPU/FMA flags. Over 4–8 DCFR iterations, a 1-ULP payoff
/// perturbation stays well within `1e-5`, whereas any algorithmic or cache-key
/// defect shifts frequencies by `>= 1e-3`.
const REFERENCE_CFR_FREQ_TOL: f64 = 1e-5;

/// Compare action frequencies between an accelerated solver and an
/// unaccelerated reference solver after identical CFR iterations across both
/// named positions (aggregate + per-class) and every action node in the tree.
fn assert_strategies_match_reference(
    accel: &PreflopSolver,
    reference: &PreflopSolver,
    named_paths: &[(&str, Vec<usize>)],
    freq_tol: f64,
    label: &str,
) {
    assert_eq!(
        accel.nodes.len(),
        reference.nodes.len(),
        "{label}: node count mismatch"
    );
    let mut max_tree_class_diff = 0.0f64;
    let mut worst_tree_loc = String::new();
    let mut checked_action_nodes = 0usize;
    for (node, nd) in accel.nodes.iter().enumerate() {
        if nd.kind != KIND_ACTION {
            continue;
        }
        checked_action_nodes += 1;
        let sa = accel.average_strategy(node);
        let sr = reference.average_strategy(node);
        assert_eq!(sa.len(), sr.len(), "{label}: node {node} strategy len");
        for (idx, (&a, &b)) in sa.iter().zip(&sr).enumerate() {
            let d = (a as f64 - b as f64).abs();
            if d > max_tree_class_diff {
                max_tree_class_diff = d;
                let act = &nd.actions[idx / NUM_CLASSES].label();
                let cls = idx % NUM_CLASSES;
                worst_tree_loc = format!(
                    "node={node} pos={} action={act} class={cls} ({a:.7} vs {b:.7})",
                    accel.cfg.positions[nd.actor as usize]
                );
            }
        }
    }
    assert!(checked_action_nodes > 0, "{label}: no action nodes checked");
    assert!(
        max_tree_class_diff <= freq_tol,
        "{label}: max full-tree per-class freq diff {max_tree_class_diff:.3e} > {freq_tol:.3e} at {worst_tree_loc}"
    );

    for (pos_label, path) in named_paths {
        let va = accel.node_view(path).unwrap();
        let vr = reference.node_view(path).unwrap();
        assert_eq!(va.actor_pos, vr.actor_pos, "{label}/{pos_label}: actor_pos");
        assert_eq!(
            va.actions.len(),
            vr.actions.len(),
            "{label}/{pos_label}: action count"
        );
        let mut max_agg_diff = 0.0f64;
        for (a, b) in va.actions.iter().zip(&vr.actions) {
            assert_eq!(a.label, b.label, "{label}/{pos_label}: action label");
            let d = (a.freq as f64 - b.freq as f64).abs();
            if d > max_agg_diff {
                max_agg_diff = d;
            }
        }
        let sa = va.strategy.as_ref().expect("action node strategy");
        let sr = vr.strategy.as_ref().expect("action node strategy");
        let max_pos_class_diff = sa
            .iter()
            .zip(sr)
            .map(|(&a, &b)| (a as f64 - b as f64).abs())
            .fold(0.0f64, f64::max);
        let summary: Vec<String> = va
            .actions
            .iter()
            .zip(&vr.actions)
            .map(|(a, b)| format!("{}={:.6}/{:.6}", a.label, a.freq, b.freq))
            .collect();
        eprintln!(
            "[{label} | {pos_label} ({})] actions=[{}] max_agg_diff={max_agg_diff:.3e} max_pos_class_diff={max_pos_class_diff:.3e}",
            va.actor_pos.as_deref().unwrap_or("?"),
            summary.join(", ")
        );
        assert!(
            max_agg_diff <= freq_tol,
            "{label}/{pos_label}: max aggregate freq diff {max_agg_diff:.3e} > {freq_tol:.3e}"
        );
        assert!(
            max_pos_class_diff <= freq_tol,
            "{label}/{pos_label}: max per-class freq diff {max_pos_class_diff:.3e} > {freq_tol:.3e}"
        );
    }
    eprintln!(
        "[{label}] full_tree action_nodes={checked_action_nodes} max_tree_class_diff={max_tree_class_diff:.3e} ({worst_tree_loc})"
    );
}

/// Independent unaccelerated reference for `IcmTables` and `LeafPayouts`,
/// computing every terminal's payoffs via `reference_icm_after_hand_ordered`
/// (exact `fc474f496` Malmuth–Harville DP) and every learned HU leaf's
/// `PayoutFlop` via `unaccelerated_flop_prices`.
fn assert_matches_unaccelerated_reference(s: &PreflopSolver, label: &str) {
    use crate::icm::{reference_icm_after_hand_ordered, reference_mh_groups};
    use crate::preflop::leafnet::pot_type_for_raises;

    let icm = s.cfg.icm.as_ref().expect("ICM config");
    let tables = s.icm.as_ref().expect("IcmTables");
    let n = s.n;
    let start: Vec<f64> = (0..n)
        .map(|i| s.cfg.stack_of(i) + s.cfg.ante_of(i))
        .collect();
    let groups = icm.groups();
    let players = icm.players(n);
    let prizes: f64 = icm.payouts.iter().take(players).sum();
    let chips =
        start.iter().sum::<f64>() + groups.iter().map(|g| g.stack * g.count as f64).sum::<f64>();
    let pool = icm.bounties.as_ref().map_or(0.0, Bounties::pool);
    let scale = chips / (prizes + pool);
    let (mut start_eq, _) = reference_mh_groups(&start, &groups, &icm.payouts);
    if pool > 0.0 {
        for (e, stack) in start_eq.iter_mut().zip(&start) {
            *e += pool * stack / chips;
        }
    }
    let price_outcome = |pots: &[(f64, u32)], paid: &[f64], won: &[u32]| -> Vec<f64> {
        let mut fin: Vec<f64> = start.iter().zip(paid).map(|(a, b)| a - b).collect();
        for (&(amt, _), &who) in pots.iter().zip(won) {
            for (q, x) in fin.iter_mut().enumerate() {
                if who & (1 << q) != 0 {
                    *x += amt / who.count_ones() as f64;
                }
            }
        }
        for x in &mut fin {
            if *x < 1e-9 {
                *x = 0.0;
            }
        }
        let eq = reference_icm_after_hand_ordered(
            &start,
            &fin,
            &groups,
            &icm.payouts,
            icm.clockwise_bust_order,
        )
        .0;
        let b_money = icm.bounties.as_ref().map_or_else(
            || vec![0.0; n],
            |b| {
                b.after_hand(&fin, chips, |q| {
                    let last = pots.iter().rposition(|(_, mask)| mask & (1 << q) != 0);
                    last.map_or(0, |k| won[k])
                })
            },
        );
        (0..n)
            .map(|i| (eq[i] + b_money[i] - start_eq[i]) * scale)
            .collect()
    };

    // Sample terminals (all terminals if <= 500, else deterministic stride covering all kinds)
    let term_nodes: Vec<usize> = s
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, nd)| nd.kind == KIND_FOLD_WIN || nd.kind == KIND_POT_SHARE)
        .map(|(i, _)| i)
        .collect();
    let step = (term_nodes.len() / 200).max(1);
    let mut checked_terms = 0usize;
    let mut checked_side_pots = 0usize;
    for &node in term_nodes.iter().step_by(step) {
        let nd = &s.nodes[node];
        let term = &tables.terms[tables.index[node] as usize];
        if !nd.side_pots.is_empty() {
            checked_side_pots += 1;
        }
        let t_pots = tables.term_pots(term);
        let t_outcomes = tables.term_outcomes(term);
        for &(winners, got) in &t_outcomes {
            let won: Vec<u32> = winners.iter().map(|&w| 1u32 << w).collect();
            let want = price_outcome(t_pots, &nd.invested, &won);
            for i in 0..n {
                let tol = 1e-5 * want[i].abs().max(1.0);
                assert!(
                    (got[i] as f64 - want[i]).abs() <= tol,
                    "{label}: node {node} outcome {winners:?} seat {i}: got {} vs want {}",
                    got[i],
                    want[i]
                );
            }
        }
        if let Some((a_pots, a_outcomes, a_commit)) = tables.term_stack_off(term) {
            let paid: Vec<f64> = (0..n).map(|q| nd.invested[q] + a_commit[q]).collect();
            for &(winners, got) in &a_outcomes {
                let won: Vec<u32> = winners.iter().map(|&w| 1u32 << w).collect();
                let want = price_outcome(a_pots, &paid, &won);
                for i in 0..n {
                    let tol = 1e-5 * want[i].abs().max(1.0);
                    assert!(
                        (got[i] as f64 - want[i]).abs() <= tol,
                        "{label}: node {node} stack_off {winners:?} seat {i}: got {} vs want {}",
                        got[i],
                        want[i]
                    );
                }
            }
        }
        if let Some(split_got) = tables.term_split(term) {
            let shared: Vec<u32> = t_pots.iter().map(|&(_, mask)| mask).collect();
            let split_v = price_outcome(t_pots, &nd.invested, &shared);
            let w0: Vec<u32> = t_outcomes[0].0.iter().map(|&w| 1u32 << w).collect();
            let w1: Vec<u32> = t_outcomes[1].0.iter().map(|&w| 1u32 << w).collect();
            let v0 = price_outcome(t_pots, &nd.invested, &w0);
            let v1 = price_outcome(t_pots, &nd.invested, &w1);
            for i in 0..n {
                let want = split_v[i] - 0.5 * (v0[i] + v1[i]);
                let tol = 1e-5 * want.abs().max(1.0);
                assert!(
                    (split_got[i] as f64 - want).abs() <= tol,
                    "{label}: node {node} split seat {i}: got {} vs want {want}",
                    split_got[i]
                );
            }
        }
        checked_terms += 1;
    }
    assert!(checked_terms > 0, "{label}: no terminals checked");
    let _ = checked_side_pots;

    // Verify LeafPayouts::flops against unaccelerated PayoutNet::flop(&export_icm)
    if let Some(st) = &s.leaf {
        if let Some(payout) = &st.payout {
            assert_eq!(payout.flops.len(), st.nodes.len());
            let lstep = (st.nodes.len() / 100).max(1);
            for k in (0..st.nodes.len()).step_by(lstep) {
                let node = st.nodes[k] as usize;
                let nd = &s.nodes[node];
                let seats = st.seats[k].map(usize::from);
                let post_icm = s.export_icm(nd, &seats, true).unwrap();
                let stack = seats
                    .iter()
                    .map(|&q| s.cfg.left(q, nd.invested[q]))
                    .fold(f64::MAX, f64::min);
                let want = payout.net.flop_from_prices(
                    unaccelerated_flop_prices(&post_icm, nd.pot, stack),
                    nd.pot,
                    stack,
                    pot_type_for_raises(nd.raises),
                    icm.stack_off,
                );
                let got = payout.flops[k];
                // Compare via correction on deterministic non-trivial ranges and shares
                let r0: Vec<f32> = (0..NUM_CLASSES)
                    .map(|h| ((h * 13 + 7) % 100) as f32 / 100.0)
                    .collect();
                let r1: Vec<f32> = (0..NUM_CLASSES)
                    .map(|h| ((h * 29 + 3) % 100) as f32 / 100.0)
                    .collect();
                let sh: Vec<f32> = (0..2 * NUM_CLASSES)
                    .map(|i| 0.2 + 0.6 * ((i * 17) % 100) as f32 / 100.0)
                    .collect();
                let c_got = payout.net.correction(&got, [&r0, &r1], &sh);
                let c_want = payout.net.correction(&want, [&r0, &r1], &sh);
                for (h, (a, b)) in c_got.iter().zip(&c_want).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-5,
                        "{label}: leaf {k} (node {node}) class {h}: corr got {a} vs want {b}"
                    );
                }
            }
        }
    }
}

/// Accelerated `IcmTables::build` and `install_payout_net` match the unaccelerated
/// reference across equal stacks, side pots, one-chip variations, bounties,
/// bust-order settings, payout/field changes, and repeated runs, without changing
/// solved strategies or EVs.
#[test]
fn accelerated_preflop_icm_and_payout_net_match_reference_and_isolate_all_keys() {
    use crate::preflop::leaf_icm::random_net;
    let pnet_a = Arc::new(random_net(2, 11));
    let pnet_b = Arc::new(random_net(2, 29));

    // 1. Equal stacks with bounties + clockwise_bust_order=true vs false
    let base_equal =
        |clockwise: bool, stacks: [f64; 4], bounties: [f64; 4], field_stack: f64, p0: f64| {
            cfg(serde_json::json!({
                "positions": ["CO", "BTN", "SB", "BB"],
                "posts": [0.0, 0.0, 0.5, 1.0],
                "stack": stacks.iter().copied().fold(0.0f64, f64::max),
                "stacks": stacks,
                "ante": 0.15,
                "limp": true,
                "open_raises": [2.0],
                "raise_mults": [3.0],
                "max_raises": 2,
                "add_allin": true,
                "allin_threshold": 1.0,
                "rake_pct": 0.0,
                "rake_cap": 0.0,
                "card_removal": true,
                "realization": "leafnet",
                "leaf_net": "v4",
                "icm": {
                    "payouts": [p0, 30.0, 20.0, 10.0],
                    "field_groups": [{"stack": field_stack, "count": 8}],
                    "stack_off": 0.4,
                    "clockwise_bust_order": clockwise,
                    "bounties": {
                        "seats": bounties,
                        "elsewhere": 40.0,
                        "paid": 0.5
                    }
                }
            }))
        };

    // Equal stacks, clockwise_bust_order = true vs false
    let c_cw = base_equal(
        true,
        [20.0, 20.0, 20.0, 20.0],
        [5.0, 5.0, 5.0, 5.0],
        20.0,
        50.0,
    );
    let c_eq = base_equal(
        false,
        [20.0, 20.0, 20.0, 20.0],
        [5.0, 5.0, 5.0, 5.0],
        20.0,
        50.0,
    );
    let mut s_cw = PreflopSolver::new(c_cw.clone(), exact_table()).unwrap();
    s_cw.install_payout_net(Arc::clone(&pnet_a)).unwrap();
    assert_matches_unaccelerated_reference(&s_cw, "equal_cw_true");

    let mut s_eq = PreflopSolver::new(c_eq, exact_table()).unwrap();
    s_eq.install_payout_net(Arc::clone(&pnet_a)).unwrap();
    assert_matches_unaccelerated_reference(&s_eq, "equal_cw_false");

    // Repeated run must match cold run identically after CFR iterations, AND
    // both must match an independent unaccelerated reference CFR run (fc474f496
    // payout calculation: ungrouped MH DP, no alive-multiset/flop dedup, no MhCache).
    let mut s_cw_repeat = PreflopSolver::new(c_cw.clone(), exact_table()).unwrap();
    s_cw_repeat.install_payout_net(Arc::clone(&pnet_a)).unwrap();
    let mut s_cw_ref = build_unaccelerated_solver(c_cw, exact_table(), Some(Arc::clone(&pnet_a)));
    let t = s_cw.icm.as_ref().unwrap();
    let reference = s_cw_ref.icm.as_ref().unwrap();
    assert!(t.terms.len() < t.terminal_count());
    assert_eq!(t.terminal_count(), reference.terms.len());
    assert_eq!(t.outcomes(), reference.outcomes());
    assert_eq!(t.flat(&s_cw).unwrap().nodes.len(), t.terminal_count());
    for step in 1..=8 {
        s_cw.iterate();
        s_cw_repeat.iterate();
        s_cw_ref.iterate();
        if matches!(step, 1 | 4) {
            let label = format!("4max_cw_{step}iter");
            assert_strategies_match_reference(
                &s_cw,
                &s_cw_ref,
                &[],
                REFERENCE_CFR_FREQ_TOL,
                &label,
            );
            for (v, expected) in s_cw.evs().iter().zip(s_cw_ref.evs()) {
                assert!(
                    (v - expected).abs() <= REFERENCE_CFR_FREQ_TOL,
                    "{label}: {v} vs {expected}"
                );
            }
        }
    }
    assert_eq!(s_cw.arena_snapshot(), s_cw_repeat.arena_snapshot());
    let (_, evs1) = s_cw.gaps_and_evs();
    let (_, evs2) = s_cw_repeat.gaps_and_evs();
    assert_eq!(evs1, evs2);
    let (_, evs_ref) = s_cw_ref.gaps_and_evs();
    let max_ev_diff = evs1
        .iter()
        .zip(&evs_ref)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    eprintln!(
        "[4max_cw_8iter] evs_accel={evs1:.6?} evs_ref={evs_ref:.6?} max_ev_diff={max_ev_diff:.3e}"
    );
    assert!(
        max_ev_diff <= REFERENCE_CFR_FREQ_TOL,
        "4max_cw_8iter: max EV diff {max_ev_diff:.3e} > {REFERENCE_CFR_FREQ_TOL:.3e} ({evs1:?} vs {evs_ref:?})"
    );
    let facing_3bet_4max = path_by_kinds(&s_cw, &["raise", "raise", "fold", "fold"]);
    assert_strategies_match_reference(
        &s_cw,
        &s_cw_ref,
        &[("first_in", vec![]), ("facing_3bet", facing_3bet_4max)],
        REFERENCE_CFR_FREQ_TOL,
        "4max_cw_8iter",
    );

    // 2. One-chip variation (10000 vs 9999 chips at BB=100 => 99.85 vs 99.84 bb)
    let c_chip0 = base_equal(
        true,
        [99.85, 99.85, 99.85, 99.85],
        [50.0, 50.0, 50.0, 50.0],
        100.0,
        50.0,
    );
    let c_chip1 = base_equal(
        true,
        [99.85, 99.84, 99.85, 99.85],
        [50.0, 50.0, 50.0, 50.0],
        100.0,
        50.0,
    );
    let mut s_chip0 = PreflopSolver::new(c_chip0, exact_table()).unwrap();
    s_chip0.install_payout_net(Arc::clone(&pnet_a)).unwrap();
    let mut s_chip1 = PreflopSolver::new(c_chip1, exact_table()).unwrap();
    s_chip1.install_payout_net(Arc::clone(&pnet_a)).unwrap();
    assert_matches_unaccelerated_reference(&s_chip0, "one_chip_base");
    assert_matches_unaccelerated_reference(&s_chip1, "one_chip_minus1");
    assert_ne!(
        s_chip0.icm_summary().unwrap().seat_equity,
        s_chip1.icm_summary().unwrap().seat_equity,
        "one-chip variation must change starting equity"
    );

    // 3. Side pots + varied stacks + distinct per-seat bounties + alternate payout net
    let c_side = base_equal(
        true,
        [30.0, 14.0, 8.0, 22.0],
        [12.0, 4.0, 2.0, 9.0],
        20.0,
        50.0,
    );
    let mut s_side = PreflopSolver::new(c_side.clone(), exact_table()).unwrap();
    s_side.install_payout_net(Arc::clone(&pnet_a)).unwrap();
    assert_matches_unaccelerated_reference(&s_side, "side_pots_net_a");
    let flops_a = s_side
        .leaf
        .as_ref()
        .unwrap()
        .payout
        .as_ref()
        .unwrap()
        .flops
        .clone();
    s_side.install_payout_net(Arc::clone(&pnet_b)).unwrap();
    assert_matches_unaccelerated_reference(&s_side, "side_pots_net_b");
    let flops_b = s_side
        .leaf
        .as_ref()
        .unwrap()
        .payout
        .as_ref()
        .unwrap()
        .flops
        .clone();
    // Same net limits -> flops match, while different payout/field/bounty changes values
    assert_eq!(flops_a.len(), flops_b.len());

    // 4. Different bounties, field stack, and payout structure must not mix
    let c_bounty2 = base_equal(
        true,
        [30.0, 14.0, 8.0, 22.0],
        [2.0, 12.0, 9.0, 4.0],
        20.0,
        50.0,
    );
    let mut s_bounty2 = PreflopSolver::new(c_bounty2, exact_table()).unwrap();
    s_bounty2.install_payout_net(Arc::clone(&pnet_a)).unwrap();
    assert_matches_unaccelerated_reference(&s_bounty2, "swapped_bounties");

    let c_field2 = base_equal(
        true,
        [30.0, 14.0, 8.0, 22.0],
        [12.0, 4.0, 2.0, 9.0],
        25.0,
        50.0,
    );
    let mut s_field2 = PreflopSolver::new(c_field2, exact_table()).unwrap();
    s_field2.install_payout_net(Arc::clone(&pnet_a)).unwrap();
    assert_matches_unaccelerated_reference(&s_field2, "changed_field");

    let c_pay2 = base_equal(
        true,
        [30.0, 14.0, 8.0, 22.0],
        [12.0, 4.0, 2.0, 9.0],
        20.0,
        65.0,
    );
    let mut s_pay2 = PreflopSolver::new(c_pay2, exact_table()).unwrap();
    s_pay2.install_payout_net(Arc::clone(&pnet_a)).unwrap();
    assert_matches_unaccelerated_reference(&s_pay2, "changed_payouts");
}

/// 8-max PKO 50/100 ante 15 stack 10000 facing-3bet control: matches the
/// unaccelerated reference on terminals and payout flops, and preserves exact
/// strategy/EVs between cold and repeated builds.
#[test]
fn eight_max_pko_facing_3bet_control_matches_reference() {
    let payouts: Vec<f64> = (0..70)
        .map(|i| if i == 0 { 35734.0 } else { 35714.0 })
        .collect();
    let stacks = [99.85; 8];
    let seats_bounty = [5000.0; 8];
    let c = cfg(serde_json::json!({
        "positions": ["UTG","UTG1","LJ","HJ","CO","BTN","SB","BB"],
        "stack": 99.85,
        "stacks": stacks,
        "posts": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0],
        "ante": 0.15,
        "limp": false,
        "open_raises": [2.0],
        "open_raises_by_seat": [[2.0],[2.0],[2.0],[2.0],[2.0],[2.0],[2.0],[2.0]],
        "raise_mults": [3.0],
        "raise_mults_by_seat": [[],[],[],[],[],[3.0],[],[]],
        "fourbet_mults": [3.0],
        "fourbet_mults_by_seat": [[],[],[],[],[],[],[],[]],
        "max_raises": 3,
        "call_only_seats": [1, 2, 3, 4, 6, 7],
        "add_allin": true,
        "allin_threshold": 1.0,
        "rake_pct": 0.0,
        "rake_cap": 0.0,
        "card_removal": true,
        "realization": "leafnet",
        "leaf_net": "v4",
        "leaf_net_icm": "v1",
        "icm": {
            "payouts": payouts,
            "field_groups": [{"count": 492, "stack": 100.0}],
            "stack_off": 0.4,
            "clockwise_bust_order": true,
            "bounties": {
                "seats": seats_bounty,
                "elsewhere": 492.0 * 5000.0,
                "paid": 0.5
            }
        }
    }));
    let mut s1 = PreflopSolver::new(c.clone(), exact_table()).unwrap();
    assert_matches_unaccelerated_reference(&s1, "8max_facing_3bet_cold");
    let mut s2 = PreflopSolver::new(c.clone(), exact_table()).unwrap();
    let mut s_ref = build_unaccelerated_solver(c, exact_table(), None);
    for _ in 0..4 {
        s1.iterate();
        s2.iterate();
        s_ref.iterate();
    }
    assert_eq!(s1.arena_snapshot(), s2.arena_snapshot());
    let facing_3bet_8max = path_by_kinds(
        &s1,
        &[
            "raise", "fold", "fold", "fold", "fold", "raise", "fold", "fold",
        ],
    );
    assert_strategies_match_reference(
        &s1,
        &s_ref,
        &[
            ("UTG_open", vec![]),
            ("UTG_facing_BTN_3bet", facing_3bet_8max.clone()),
        ],
        REFERENCE_CFR_FREQ_TOL,
        "8max_facing_3bet_4iter",
    );
    // Continue the same 8-max PKO tree to 8 iterations to also verify UTG
    // frequencies against the unaccelerated fc474f496 reference after 8 iters.
    for _ in 0..4 {
        s1.iterate();
        s2.iterate();
        s_ref.iterate();
    }
    assert_eq!(s1.arena_snapshot(), s2.arena_snapshot());
    assert_strategies_match_reference(
        &s1,
        &s_ref,
        &[
            ("UTG_open", vec![]),
            ("UTG_facing_BTN_3bet", facing_3bet_8max),
        ],
        REFERENCE_CFR_FREQ_TOL,
        "8max_utg_8iter",
    );
}

fn read_proc_status_kb(field: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(field))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse().ok())
        })
        .unwrap_or(0)
}

fn read_vm_hwm_kb() -> u64 {
    read_proc_status_kb("VmHWM:")
}

fn read_vm_rss_kb() -> u64 {
    read_proc_status_kb("VmRSS:")
}

/// Force mimalloc to return freed pages across the main thread and rayon
/// worker threads back to the OS before resetting `VmHWM`, without altering
/// allocator settings during the timed builds themselves.
fn purge_allocator() {
    extern "C" {
        fn mi_collect(force: bool);
    }
    rayon::broadcast(|_| unsafe { mi_collect(true) });
    unsafe { mi_collect(true) };
}

/// Reset Linux per-process peak RSS (`VmHWM`) to the current `VmRSS` so a
/// subsequent build reports its own peak instead of an earlier stage's peak.
fn reset_vm_hwm() -> Result<(), String> {
    #[cfg(target_os = "linux")]
    {
        std::fs::write("/proc/self/clear_refs", b"5\n")
            .map_err(|e| format!("failed to reset VmHWM via /proc/self/clear_refs: {e}"))
    }
    #[cfg(not(target_os = "linux"))]
    {
        Ok(())
    }
}

#[cfg(target_os = "linux")]
#[test]
fn vm_hwm_reset_isolates_subsequent_peak_memory() {
    const CHILD_ENV: &str = "GTOPEN_TEST_VM_HWM_RESET_CHILD";
    if std::env::var_os(CHILD_ENV).is_some() {
        purge_allocator();
        reset_vm_hwm().unwrap();
        let rss_base = read_vm_rss_kb();
        let big = vec![1u8; 40 * 1024 * 1024];
        std::hint::black_box(&big);
        let hwm_big = read_vm_hwm_kb();
        assert!(
            hwm_big >= rss_base + 30 * 1024,
            "expected VmHWM to reflect 40 MiB allocation: base={rss_base}KB hwm_big={hwm_big}KB"
        );
        drop(big);

        purge_allocator();
        reset_vm_hwm().unwrap();
        let small = vec![2u8; 4 * 1024 * 1024];
        std::hint::black_box(&small);
        let hwm_small = read_vm_hwm_kb();
        drop(small);
        assert!(
            hwm_small + 16 * 1024 < hwm_big,
            "expected reset VmHWM for 4 MiB allocation ({hwm_small}KB) to stay well below prior 40 MiB peak ({hwm_big}KB)"
        );
        return;
    }

    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "preflop::icm::tests::vm_hwm_reset_isolates_subsequent_peak_memory",
            "--nocapture",
        ])
        .env(CHILD_ENV, "1")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "child VmHWM test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn pko_8max_utg_cfg(stacks_chips: [u64; 8]) -> PreflopConfig {
    let bb = 100.0;
    let ante = 15.0;
    let stacks: Vec<f64> = stacks_chips
        .iter()
        .map(|&s| (s as f64 - ante) / bb)
        .collect();
    let payouts: Vec<f64> = (0..70)
        .map(|i| if i == 0 { 35734.0 } else { 35714.0 })
        .collect();
    let seats_bounty = [5000.0; 8];
    cfg(serde_json::json!({
        "positions": ["UTG","UTG1","LJ","HJ","CO","BTN","SB","BB"],
        "stack": stacks.iter().copied().fold(0.0f64, f64::max),
        "stacks": stacks,
        "posts": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0],
        "ante": ante / bb,
        "limp": true,
        "open_raises": [2.0],
        "open_raises_by_seat": [[2.0, 2.5],[2.0],[2.0],[2.0],[2.0],[2.0],[2.0],[2.0]],
        "raise_mults": [3.0],
        "raise_mults_by_seat": [[],[],[],[],[],[],[],[]],
        "max_raises": 2,
        "call_only_seats": [],
        "add_allin": true,
        "allin_threshold": 1.0,
        "rake_pct": 0.0,
        "rake_cap": 0.0,
        "card_removal": true,
        "realization": "leafnet",
        "leaf_net": "v4",
        "leaf_net_icm": "v1",
        "icm": {
            "payouts": payouts,
            "field_groups": [{"count": 492, "stack": 100.0}],
            "stack_off": 0.4,
            "clockwise_bust_order": true,
            "bounties": {
                "seats": seats_bounty,
                "elsewhere": 492.0 * 5000.0,
                "paid": 0.5
            }
        }
    }))
}

fn pko_8max_facing_3bet_cfg(stacks_chips: [u64; 8]) -> PreflopConfig {
    let mut c = pko_8max_utg_cfg(stacks_chips);
    c.open_raises_by_seat = Some(vec![vec![2.0]; 8]);
    c.raise_mults_by_seat = Some(vec![
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![3.0],
        vec![],
        vec![],
    ]);
    c.fourbet_mults = Some(vec![3.0]);
    c.fourbet_mults_by_seat = Some(vec![vec![]; 8]);
    c.max_raises = 3;
    c.limp = false;
    c.call_only_seats = vec![1, 2, 3, 4, 6, 7];
    c
}

#[test]
fn facing_3bet_alternating_sweep_matches_full_passes() {
    let c = pko_8max_facing_3bet_cfg([10000; 8]);
    let mut fast = PreflopSolver::new(c.clone(), exact_table()).unwrap();
    let mut reference = PreflopSolver::new(c, exact_table()).unwrap();
    assert_eq!(fast.subtree_actors[0], 0xff);
    assert!(fast.try_iterate_inner());
    reference.iterate_uncached_f64_reference();
    let (regrets, sums) = fast.arena_snapshot();
    let (expected_regrets, expected_sums) = reference.arena_snapshot();
    for (name, actual, expected) in [
        ("regrets", regrets, expected_regrets),
        ("strategy sums", sums, expected_sums),
    ] {
        assert_eq!(actual.len(), expected.len());
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(*a, b, "{name} at {i}");
        }
    }
}

const PKO_BENCH_PHASE_ENV: &str = "GTOPEN_PKO_BENCH_PHASE";
const PKO_BENCH_PREFIX: &str = "PKO_BENCH_RESULT|";

fn emit_pko_bench_result(payload: &str) {
    // Prefix with a newline so single-threaded libtest (`RUST_TEST_THREADS=1`
    // or a 1-CPU host), which prints `test <name> ... ` without a trailing
    // newline before executing the test body, puts the marker on its own line.
    println!("\n{PKO_BENCH_PREFIX}{payload}");
}

fn parse_pko_bench_result(stdout: &str, phase: &str) -> Result<Vec<String>, String> {
    let payload = stdout
        .lines()
        .find_map(|line| {
            line.find(PKO_BENCH_PREFIX)
                .map(|idx| &line[idx + PKO_BENCH_PREFIX.len()..])
        })
        .ok_or_else(|| format!("missing {PKO_BENCH_PREFIX} line for phase {phase}:\n{stdout}"))?;
    Ok(payload.split('|').map(str::to_string).collect())
}

fn spawn_pko_bench_phase_with(
    test_path: &str,
    phase: &str,
    extra_args: &[&str],
    extra_env: &[(&str, &str)],
) -> Vec<String> {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", test_path, "--nocapture"])
        .args(extra_args)
        .env(PKO_BENCH_PHASE_ENV, phase);
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    let out = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "benchmark phase {phase} failed for {test_path}:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    parse_pko_bench_result(&stdout, phase).unwrap_or_else(|err| panic!("{err}"))
}

fn spawn_pko_bench_phase(test_path: &str, phase: &str) -> Vec<String> {
    spawn_pko_bench_phase_with(test_path, phase, &["--ignored"], &[])
}

#[test]
fn pko_bench_result_parses_with_single_threaded_libtest_output() {
    if let Ok(phase) = std::env::var(PKO_BENCH_PHASE_ENV) {
        match phase.as_str() {
            "inline_marker" => {
                // Deliberately omit leading newline to exercise inline parsing
                // when single-threaded libtest writes `test <name> ... ` first.
                println!("{PKO_BENCH_PREFIX}inline_marker|123|4.56");
            }
            "emitted_marker" => {
                emit_pko_bench_result("emitted_marker|789|0.12");
            }
            other => panic!("unexpected {PKO_BENCH_PHASE_ENV} value in helper test: {other}"),
        }
        return;
    }

    let single_thread_stdout = "\nrunning 1 test\ntest preflop::icm::tests::bench_8max_pko_facing_3bet_setup ... PKO_BENCH_RESULT|full_cold|8796|345\nok\n";
    assert_eq!(
        parse_pko_bench_result(single_thread_stdout, "full_cold").unwrap(),
        vec!["full_cold", "8796", "345"]
    );
    let standalone_stdout = "\nrunning 1 test\nPKO_BENCH_RESULT|stages|1.0|2.0\ntest x ... ok\n";
    assert_eq!(
        parse_pko_bench_result(standalone_stdout, "stages").unwrap(),
        vec!["stages", "1.0", "2.0"]
    );
    let missing = parse_pko_bench_result("running 1 test\ntest x ... ok\n", "full_cold");
    assert!(
        missing
            .as_ref()
            .is_err_and(|e| e.contains("missing PKO_BENCH_RESULT|")),
        "expected missing marker error, got {missing:?}"
    );

    let test_path =
        "preflop::icm::tests::pko_bench_result_parses_with_single_threaded_libtest_output";
    let inline = spawn_pko_bench_phase_with(
        test_path,
        "inline_marker",
        &[],
        &[("RUST_TEST_THREADS", "1")],
    );
    assert_eq!(inline, vec!["inline_marker", "123", "4.56"]);

    let emitted = spawn_pko_bench_phase_with(
        test_path,
        "emitted_marker",
        &[],
        &[("RUST_TEST_THREADS", "1")],
    );
    assert_eq!(emitted, vec!["emitted_marker", "789", "0.12"]);
}

fn run_pko_8max_benchmark(test_path: &str, label: &str, c: PreflopConfig) {
    use std::time::Instant;

    if let Ok(phase) = std::env::var(PKO_BENCH_PHASE_ENV) {
        let eq = exact_table();
        match phase.as_str() {
            "full_cold" => {
                // Fresh process: RealizationFit, LeafNet, PayoutNet, CoupledDeck,
                // TieTable and MH caches are all cold, and no prior stages ran.
                reset_vm_hwm().unwrap();
                let rss_pre = read_vm_rss_kb();
                let t0 = Instant::now();
                let s_cold = PreflopSolver::new(c, Arc::clone(&eq)).unwrap();
                let t_full_cold = t0.elapsed().as_secs_f64();
                let hwm_cold = read_vm_hwm_kb();
                let rss_post = read_vm_rss_kb();
                let nodes = s_cold.nodes.len();
                let leaves = s_cold
                    .leaf_terminals()
                    .map(|(n, _, _)| n.len())
                    .unwrap_or(0);
                let outcomes = s_cold.icm.as_ref().map(|t| t.outcomes()).unwrap_or(0);
                drop(s_cold);
                emit_pko_bench_result(&format!(
                    "full_cold|{nodes}|{leaves}|{outcomes}|{t_full_cold:.6}|{rss_pre}|{rss_post}|{hwm_cold}"
                ));
            }
            "full_warm" => {
                // Fresh process: warm all static caches with one build, drop it,
                // purge deferred allocator pages and reset VmHWM to post-drop
                // VmRSS, then measure the repeated build.
                let s_warmup = PreflopSolver::new(c.clone(), Arc::clone(&eq)).unwrap();
                drop(s_warmup);
                purge_allocator();
                reset_vm_hwm().unwrap();
                let rss_pre = read_vm_rss_kb();
                let t0 = Instant::now();
                let s_warm = PreflopSolver::new(c, Arc::clone(&eq)).unwrap();
                let t_full_warm = t0.elapsed().as_secs_f64();
                let hwm_warm = read_vm_hwm_kb();
                let rss_post = read_vm_rss_kb();
                drop(s_warm);
                emit_pko_bench_result(&format!(
                    "full_warm|{t_full_warm:.6}|{rss_pre}|{rss_post}|{hwm_warm}"
                ));
            }
            "stages" => {
                // Isolated process for stage-by-stage timing (never holding two
                // IcmTables simultaneously, and timing PayoutNet::load_shipped
                // together with install_payout_net).
                let icm = c.icm.clone().unwrap();
                let mut c_tree = c.clone();
                c_tree.icm = None;
                c_tree.leaf_net_icm = None;
                let t0 = Instant::now();
                let mut s_stage = PreflopSolver::new(c_tree, Arc::clone(&eq)).unwrap();
                let t_tree_only = t0.elapsed().as_secs_f64();
                s_stage.cfg.icm = Some(icm.clone());

                let t0 = Instant::now();
                let icm_cold_tbl = super::IcmTables::build(&s_stage, &icm);
                let t_icm_cold = t0.elapsed().as_secs_f64();
                s_stage.icm = Some(Arc::new(icm_cold_tbl));

                let t0 = Instant::now();
                let pnet_cold = crate::preflop::leaf_icm::PayoutNet::load_shipped("v1").unwrap();
                s_stage.install_payout_net(pnet_cold).unwrap();
                let t_pnet_cold = t0.elapsed().as_secs_f64();

                // Drop cold ICM and payout tables before measuring warm stages so
                // duplicate tables never coexist in memory.
                s_stage.icm = None;
                if let Some(leaf) = s_stage.leaf.as_mut() {
                    leaf.payout = None;
                }

                let t0 = Instant::now();
                let icm_warm_tbl = super::IcmTables::build(&s_stage, &icm);
                let t_icm_warm = t0.elapsed().as_secs_f64();
                s_stage.icm = Some(Arc::new(icm_warm_tbl));

                let t0 = Instant::now();
                let pnet_warm = crate::preflop::leaf_icm::PayoutNet::load_shipped("v1").unwrap();
                s_stage.install_payout_net(pnet_warm).unwrap();
                let t_pnet_warm = t0.elapsed().as_secs_f64();
                drop(s_stage);

                emit_pko_bench_result(&format!(
                    "stages|{t_tree_only:.6}|{t_icm_cold:.6}|{t_icm_warm:.6}|{t_pnet_cold:.6}|{t_pnet_warm:.6}"
                ));
            }
            other => panic!("unknown {PKO_BENCH_PHASE_ENV} value: {other}"),
        }
        return;
    }

    let cold = spawn_pko_bench_phase(test_path, "full_cold");
    assert_eq!(cold[0], "full_cold");
    let nodes: usize = cold[1].parse().unwrap();
    let leaves: usize = cold[2].parse().unwrap();
    let outcomes: usize = cold[3].parse().unwrap();
    let t_full_cold: f64 = cold[4].parse().unwrap();
    let rss_pre_cold_kb: u64 = cold[5].parse().unwrap();
    let rss_post_cold_kb: u64 = cold[6].parse().unwrap();
    let hwm_cold_kb: u64 = cold[7].parse().unwrap();

    let warm = spawn_pko_bench_phase(test_path, "full_warm");
    assert_eq!(warm[0], "full_warm");
    let t_full_warm: f64 = warm[1].parse().unwrap();
    let rss_pre_warm_kb: u64 = warm[2].parse().unwrap();
    let rss_post_warm_kb: u64 = warm[3].parse().unwrap();
    let hwm_warm_kb: u64 = warm[4].parse().unwrap();

    let stages = spawn_pko_bench_phase(test_path, "stages");
    assert_eq!(stages[0], "stages");
    let t_tree_only: f64 = stages[1].parse().unwrap();
    let t_icm_cold: f64 = stages[2].parse().unwrap();
    let t_icm_warm: f64 = stages[3].parse().unwrap();
    let t_pnet_cold: f64 = stages[4].parse().unwrap();
    let t_pnet_warm: f64 = stages[5].parse().unwrap();

    let to_mb = |kb: u64| kb as f64 / 1024.0;
    println!(
        "[{label}] nodes={nodes} leaves={leaves} outcomes={outcomes} | tree_only={t_tree_only:.3}s | icm_cold={t_icm_cold:.3}s icm_warm={t_icm_warm:.3}s | payout_net_cold={t_pnet_cold:.3}s payout_net_warm={t_pnet_warm:.3}s | full_cold={t_full_cold:.3}s full_warm={t_full_warm:.3}s | VmHWM_cold={:.1}MB (rss {:.1}->{:.1}MB) VmHWM_warm={:.1}MB (rss {:.1}->{:.1}MB)",
        to_mb(hwm_cold_kb),
        to_mb(rss_pre_cold_kb),
        to_mb(rss_post_cold_kb),
        to_mb(hwm_warm_kb),
        to_mb(rss_pre_warm_kb),
        to_mb(rss_post_warm_kb),
    );
}

#[test]
#[ignore = "explicit release benchmark for 8-max PKO UTG setup"]
fn bench_8max_pko_utg_setup() {
    run_pko_8max_benchmark(
        "preflop::icm::tests::bench_8max_pko_utg_setup",
        "UTG 8-max 50/100 ante 15 stack 10000",
        pko_8max_utg_cfg([10000; 8]),
    );
}

#[test]
#[ignore = "explicit release benchmark for 8-max PKO facing-3bet setup"]
fn bench_8max_pko_facing_3bet_setup() {
    run_pko_8max_benchmark(
        "preflop::icm::tests::bench_8max_pko_facing_3bet_setup",
        "Facing-3bet 8-max 50/100 ante 15 stack 10000",
        pko_8max_facing_3bet_cfg([10000; 8]),
    );
}

/// Verify that the accelerated multiway/ICM traversal (`PackedDeck`,
/// 2-slot per-seat `SeatCdf`, `PrefixPool` linear reduction, cached
/// `icm_pair_odds` / `conditioned_mass`, uniform-action `norm_key` reuse,
/// and `subtree_actors` zero-reach skipping) matches the uncached `f64`
/// reference traversal across all action nodes, with side pots, bounties,
/// blockers, cash/ICM modes, and strict repeatability.
#[test]
fn accelerated_multiway_traversal_matches_uncached_f64_reference() {
    // 1) 4-max PKO with unequal stacks (side pots), bounties, blockers, leafnet+ICM
    let c_pko = cfg(serde_json::json!({
        "positions": ["CO", "BTN", "SB", "BB"],
        "stack": 18.0,
        "stacks": [18.0, 12.0, 7.0, 15.0],
        "posts": [0.0, 0.0, 0.5, 1.0],
        "ante": 0.15,
        "limp": true,
        "open_raises": [2.0],
        "raise_mults": [3.0],
        "max_raises": 2,
        "add_allin": true,
        "allin_threshold": 0.85,
        "rake_pct": 0.0,
        "rake_cap": 0.0,
        "card_removal": true,
        "realization": "leafnet",
        "leaf_net": "v4",
        "leaf_net_icm": "v1",
        "icm": {
            "payouts": [50.0, 30.0, 20.0],
            "field_groups": [{"count": 4, "stack": 12.0}],
            "stack_off": 0.4,
            "clockwise_bust_order": true,
            "bounties": {
                "seats": [20.0, 15.0, 10.0, 25.0],
                "elsewhere": 60.0,
                "paid": 0.5
            }
        }
    }));
    let mut s_fast = PreflopSolver::new(c_pko.clone(), exact_table()).unwrap();
    let mut s_fast2 = PreflopSolver::new(c_pko.clone(), exact_table()).unwrap();
    let mut s_ref = PreflopSolver::new(c_pko, exact_table()).unwrap();
    for _ in 0..4 {
        s_fast.iterate();
        s_fast2.iterate();
        s_ref.iterate_uncached_f64_reference();
    }
    assert_eq!(
        s_fast.arena_snapshot(),
        s_fast2.arena_snapshot(),
        "4max PKO accelerated traversal must be bit-deterministic across runs"
    );
    let evs_fast = s_fast.evs();
    let evs_ref = s_ref.evs();
    let max_ev_diff = evs_fast
        .iter()
        .zip(&evs_ref)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_ev_diff <= REFERENCE_CFR_FREQ_TOL,
        "4max PKO max EV diff {max_ev_diff:.3e} > {REFERENCE_CFR_FREQ_TOL:.3e}"
    );
    assert_strategies_match_reference(
        &s_fast,
        &s_ref,
        &[("CO_open", vec![])],
        REFERENCE_CFR_FREQ_TOL,
        "4max_pko_sidepot_vs_uncached_f64",
    );

    // 2) 5-max cash game (exercises non-ICM multiway_shares_cached path with card_removal=true)
    let c_cash = cfg(serde_json::json!({
        "positions": ["HJ", "CO", "BTN", "SB", "BB"],
        "stack": 10.0,
        "posts": [0.0, 0.0, 0.0, 0.5, 1.0],
        "ante": 0.0,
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
    }));
    let mut sc_fast = PreflopSolver::new(c_cash.clone(), exact_table()).unwrap();
    let mut sc_ref = PreflopSolver::new(c_cash, exact_table()).unwrap();
    for _ in 0..4 {
        sc_fast.iterate();
        sc_ref.iterate_uncached_f64_reference();
    }
    assert_strategies_match_reference(
        &sc_fast,
        &sc_ref,
        &[("HJ_open", vec![])],
        REFERENCE_CFR_FREQ_TOL,
        "5max_cash_vs_uncached_f64",
    );
}

#[test]
#[ignore = "explicit release benchmark for 8-max PKO DCFR iteration speed"]
fn bench_8max_pko_iterations() {
    use std::time::Instant;

    // 1) Facing-3bet 8-max PKO: speed + full-tree exactness vs uncached f64 reference
    let c3 = pko_8max_facing_3bet_cfg([10000; 8]);
    let mut s3 = PreflopSolver::new(c3.clone(), exact_table()).unwrap();
    let mut s3_ref = PreflopSolver::new(c3, exact_table()).unwrap();
    for it in 1..=4 {
        let t0 = Instant::now();
        s3.iterate();
        let fast_s = t0.elapsed().as_secs_f64();
        if it <= 2 {
            let t1 = Instant::now();
            s3_ref.iterate_uncached_f64_reference();
            let ref_s = t1.elapsed().as_secs_f64();
            println!(
                "[facing_3bet] iter {it}: fast={fast_s:.3}s ref_uncached_f64={ref_s:.3}s ({:.1}x)",
                ref_s / fast_s
            );
        } else {
            println!("[facing_3bet] iter {it}: fast={fast_s:.3}s");
        }
        if it == 2 {
            assert_strategies_match_reference(
                &s3,
                &s3_ref,
                &[("UTG_open", vec![])],
                REFERENCE_CFR_FREQ_TOL,
                "8max_facing_3bet_2iter_vs_uncached_f64",
            );
        }
    }

    // 2) Full 8-max UTG PKO tree (450,823 nodes): build + 4 iterations
    let t0 = Instant::now();
    let mut s_utg = PreflopSolver::new(pko_8max_utg_cfg([10000; 8]), exact_table()).unwrap();
    println!(
        "[utg_open] build={:.3}s nodes={}",
        t0.elapsed().as_secs_f64(),
        s_utg.nodes.len()
    );
    for it in 1..=4 {
        let t1 = Instant::now();
        s_utg.iterate();
        println!("[utg_open] iter {it}: {:.3}s", t1.elapsed().as_secs_f64());
    }
}

#[test]
fn eight_max_unequal_two_group_pko_matches_reference() {
    let payouts: Vec<f64> = (0..12)
        .map(|i| {
            if i == 0 {
                50000.0
            } else {
                35714.0 - i as f64 * 1500.0
            }
        })
        .collect();
    let c = cfg(serde_json::json!({
        "positions": ["UTG","UTG1","LJ","HJ","CO","BTN","SB","BB"],
        "stack": 127.85,
        "stacks": [94.85, 112.35, 83.85, 127.85, 76.35, 103.85, 91.35, 108.35],
        "posts": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0],
        "ante": 0.15,
        "limp": false,
        "open_raises": [2.0],
        "open_raises_by_seat": [[2.0],[],[],[],[],[],[],[]],
        "raise_mults": [3.0],
        "raise_mults_by_seat": [[],[],[],[],[],[3.0],[],[]],
        "max_raises": 2,
        "call_only_seats": [1, 2, 3, 4, 6, 7],
        "add_allin": true,
        "allin_threshold": 1.0,
        "rake_pct": 0.0,
        "rake_cap": 0.0,
        "card_removal": true,
        "realization": "leafnet",
        "leaf_net": "v4",
        "leaf_net_icm": "v1",
        "icm": {
            "payouts": payouts,
            "field_groups": [
                {"count": 14, "stack": 82.5},
                {"count": 12, "stack": 118.5}
            ],
            "stack_off": 0.4,
            "clockwise_bust_order": true,
            "bounties": {
                "seats": [5000.0, 5000.0, 7500.0, 5000.0, 6250.0, 5000.0, 5000.0, 8750.0],
                "elsewhere": 26.0 * 5000.0,
                "paid": 0.5
            }
        }
    }));
    let mut s1 = PreflopSolver::new(c.clone(), exact_table()).unwrap();
    assert_matches_unaccelerated_reference(&s1, "8max_unequal_2g_pko");
    let mut s2 = PreflopSolver::new(c, exact_table()).unwrap();
    for _ in 0..2 {
        s1.iterate();
        s2.iterate();
    }
    assert_eq!(s1.arena_snapshot(), s2.arena_snapshot());
}
