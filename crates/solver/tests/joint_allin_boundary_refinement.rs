use std::sync::Arc;

use solver::{
    cards::combo_index,
    preflop::{
        equity::{class_index, EquityTable, NUM_CLASSES},
        BucketPolicy, PreflopConfig, PreflopSolver,
    },
    Range,
};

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

#[test]
fn six_way_boundary_cls30_does_not_stop_prematurely_on_wrong_sign_tail() {
    // Regression for stepped boundary refinement stopping prematurely at 256k draws
    // on N=6 cls=30 (64o), whose 10M reference is +1.830 +/- 1.477 prize units.
    // With single-class CPU_STOP_Z = 2.241, stage 0 (256k) hit a -2.87*SE tail
    // (-13.430 +/- 9.18), skipped stage 1 (+1.024M), and froze a clear wrong-sign EV.
    let eq = Arc::new(EquityTable::load_or_build_exact(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../cache/preflop_eq169_exact.bin"
    )));
    let payouts = [
        3288.23, 3280.08, 2496.92, 1902.47, 1453.45, 1114.26, 858.02, 664.45,
    ];
    let bounties = [1250.0, 100.0, 950.0, 1200.0, 850.0, 900.0, 1650.0, 850.0];
    let stacks = [6.0, 6.0, 12.0, 12.0, 18.0, 18.0, 24.0, 47.8];
    let ante = 0.15;

    let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
        "positions": ["UTG", "UTG1", "LJ", "HJ", "CO", "BTN", "SB", "BB"],
        "stack": 47.8,
        "stacks": stacks,
        "posts": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0],
        "ante": ante,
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
            "payouts": payouts,
            "bounties": {
                "seats": bounties,
                "paid": 0.5
            }
        }
    }))
    .unwrap();

    let m_zero = vec![0.0f32; NUM_CLASSES];
    let m_early = class_mask("22+,A2s+,A8o+,K8s+,KTo+,Q9s+,QJo,J9s+,T9s,98s");
    let m_sb = class_mask("66+,ATs+,AJo+,KQs");
    let path6: &[usize] = &[0, 0, 1, 1, 2, 1, 2];
    let cls = 30usize;

    let mut s = PreflopSolver::new(cfg, eq).unwrap();
    s.set_multiway_equity_model("coupled_deck_v1").unwrap();
    for step in 0..7 {
        let prefix = &path6[..step];
        let v = s.node_view(prefix).unwrap();
        let pol = if step < 2 {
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
            match v.actions[path6[step]].kind.as_str() {
                "jam" => BucketPolicy {
                    raise_multiples: vec![],
                    raise_sizes: vec![],
                    call: m_zero.clone(),
                    raise: m_zero.clone(),
                    jam: m,
                    raise_size: "max".into(),
                },
                "call" => BucketPolicy {
                    raise_multiples: vec![],
                    raise_sizes: vec![],
                    call: m,
                    raise: m_zero.clone(),
                    jam: m_zero.clone(),
                    raise_size: "max".into(),
                },
                other => panic!("unexpected action {other} at step {step}"),
            }
        };
        s.lock_point(prefix, Some(pol)).unwrap();
    }

    s.set_closing_focus(Some((path6, Some(cls)))).unwrap();
    s.iterate();

    let view = s.node_view(path6).unwrap();
    let fi = view.actions.iter().position(|a| a.kind == "fold").unwrap();
    let ci = view.actions.iter().position(|a| a.kind == "call").unwrap();
    let av = s.action_values(path6).unwrap();
    let f_bb = av[fi * NUM_CLASSES + cls].unwrap() as f64;
    let c_bb = av[ci * NUM_CLASSES + cls].unwrap() as f64;

    let total_chips: f64 = stacks.iter().map(|&st| st + ante).sum();
    let total_pool: f64 = payouts.iter().sum::<f64>() + bounties.iter().sum::<f64>();
    let scale = total_chips / total_pool;
    let diff = (c_bb - f_bb) / scale;

    // 10M reference for N=6 cls=30 is +1.8296 +/- 1.4773 prize units.
    // After escalating past stage 0 (to 1.28M on CPU or up to 64M on Metal),
    // diff must stay within the 1.28M sampling envelope (ci95 ~= 4.13) of the reference
    // rather than locking onto the -13.430 premature-stop tail.
    let ref_ev = 1.8296;
    assert!(
        (diff - ref_ev).abs() < 6.0,
        "N=6 cls=30 diff_ev={diff:+.3} deviated too far from reference {ref_ev:+.3} (premature 256k stop?)"
    );
}
