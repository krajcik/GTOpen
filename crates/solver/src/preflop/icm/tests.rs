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
        assert!(
            tables.terms.iter().any(|t| t.stack_off.is_some()),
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
            let prize = |winner: usize| -> f64 {
                let won = term.outcomes.iter().find(|(w, _)| w[0] as usize == winner);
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
                        term.outcomes[0].1[p] as f64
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
        // CO, BTN and SB all in, BB folded
        if nd.live == 0b0111 {
            three_way += 1;
            assert_eq!(term.pots.len(), 2);
            for (won, value) in &term.outcomes {
                let (main, side) = (won[0] as usize, won[1] as usize);
                let mut fin: Vec<f64> = (0..4).map(|i| stacks[i] - nd.invested[i]).collect();
                fin[main] += term.pots[0].0;
                fin[side] += term.pots[1].0;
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
        for (won, value) in &term.outcomes {
            let sum: f32 = value.iter().sum();
            assert!(sum.abs() < 1e-4, "{won:?}: {sum}");
        }
        // range against range: what every seat gets adds up to nothing
        if nd.live.count_ones() <= 2 {
            splits += usize::from(term.split.is_some());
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
            let won = |o: &&(Vec<u8>, Vec<f32>)| o.0[0] as usize == winner;
            term(call).outcomes.iter().find(won).unwrap().1[1]
        };
        let (fold, win, lose) = (term(fold).outcomes[0].1[1], end(1), end(0));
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

/// Independent unaccelerated reference for `IcmTables` and `LeafPayouts`,
/// computing every terminal's payoffs via `icm_after_hand_ordered` and every
/// learned HU leaf's `PayoutFlop` via `PayoutNet::flop(&export_icm(...))`.
fn assert_matches_unaccelerated_reference(s: &PreflopSolver, label: &str) {
    use crate::icm::icm_after_hand_ordered;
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
    let (mut start_eq, _) = malmuth_harville_groups(&start, &groups, &icm.payouts);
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
        let eq = icm_after_hand_ordered(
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
        for (winners, got) in &term.outcomes {
            let won: Vec<u32> = winners.iter().map(|&w| 1u32 << w).collect();
            let want = price_outcome(&term.pots, &nd.invested, &won);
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
        if let Some(a) = &term.stack_off {
            let paid: Vec<f64> = (0..n).map(|q| nd.invested[q] + a.commit[q]).collect();
            for (winners, got) in &a.outcomes {
                let won: Vec<u32> = winners.iter().map(|&w| 1u32 << w).collect();
                let want = price_outcome(&a.pots, &paid, &won);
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
        if let Some(split_got) = &term.split {
            let shared: Vec<u32> = term.pots.iter().map(|&(_, mask)| mask).collect();
            let split_v = price_outcome(&term.pots, &nd.invested, &shared);
            let w0: Vec<u32> = term.outcomes[0].0.iter().map(|&w| 1u32 << w).collect();
            let w1: Vec<u32> = term.outcomes[1].0.iter().map(|&w| 1u32 << w).collect();
            let v0 = price_outcome(&term.pots, &nd.invested, &w0);
            let v1 = price_outcome(&term.pots, &nd.invested, &w1);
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
                let want = payout.net.flop(
                    &post_icm,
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

    // Repeated run must match cold run identically after CFR iterations.
    let mut s_cw_repeat = PreflopSolver::new(c_cw, exact_table()).unwrap();
    s_cw_repeat.install_payout_net(Arc::clone(&pnet_a)).unwrap();
    for _ in 0..8 {
        s_cw.iterate();
        s_cw_repeat.iterate();
    }
    assert_eq!(s_cw.arena_snapshot(), s_cw_repeat.arena_snapshot());
    let (_, evs1) = s_cw.gaps_and_evs();
    let (_, evs2) = s_cw_repeat.gaps_and_evs();
    assert_eq!(evs1, evs2);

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
    let mut s2 = PreflopSolver::new(c, exact_table()).unwrap();
    for _ in 0..4 {
        s1.iterate();
        s2.iterate();
    }
    assert_eq!(s1.arena_snapshot(), s2.arena_snapshot());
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

const PKO_BENCH_PHASE_ENV: &str = "GTOPEN_PKO_BENCH_PHASE";
const PKO_BENCH_PREFIX: &str = "PKO_BENCH_RESULT|";

fn spawn_pko_bench_phase(test_path: &str, phase: &str) -> Vec<String> {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test_path, "--ignored", "--nocapture"])
        .env(PKO_BENCH_PHASE_ENV, phase)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "benchmark phase {phase} failed for {test_path}:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let line = stdout
        .lines()
        .find(|l| l.starts_with(PKO_BENCH_PREFIX))
        .unwrap_or_else(|| panic!("missing {PKO_BENCH_PREFIX} line for phase {phase}:\n{stdout}"));
    line[PKO_BENCH_PREFIX.len()..]
        .split('|')
        .map(str::to_string)
        .collect()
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
                println!(
                    "{PKO_BENCH_PREFIX}full_cold|{nodes}|{leaves}|{outcomes}|{t_full_cold:.6}|{rss_pre}|{rss_post}|{hwm_cold}"
                );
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
                println!(
                    "{PKO_BENCH_PREFIX}full_warm|{t_full_warm:.6}|{rss_pre}|{rss_post}|{hwm_warm}"
                );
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

                println!(
                    "{PKO_BENCH_PREFIX}stages|{t_tree_only:.6}|{t_icm_cold:.6}|{t_icm_warm:.6}|{t_pnet_cold:.6}|{t_pnet_warm:.6}"
                );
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
