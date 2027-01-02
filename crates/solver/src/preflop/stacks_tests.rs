//! Per-seat stacks: tree rules (all-in for less, raise caps, incomplete
//! all-ins), uncalled returns, side-pot layering and side-pot payoffs.

use std::sync::{Arc, OnceLock};

use super::{
    equity::{class_index, class_prob, EquityTable, NUM_CLASSES},
    *,
};

fn table() -> Arc<EquityTable> {
    static T: OnceLock<Arc<EquityTable>> = OnceLock::new();
    T.get_or_init(|| Arc::new(EquityTable::build(200))).clone()
}

fn cfg(json: serde_json::Value) -> PreflopConfig {
    serde_json::from_value(json).unwrap()
}

fn three(stacks: [f64; 3], opens: &[f64]) -> PreflopConfig {
    cfg(serde_json::json!({
        "positions": ["BTN", "SB", "BB"], "posts": [0.0, 0.5, 1.0],
        "stack": stacks.iter().cloned().fold(0.0, f64::max), "stacks": stacks,
        "open_raises": opens, "raise_mults": [3.0], "max_raises": 3,
        "add_allin": true, "realization": "raw"
    }))
}

/// The child reached by the action whose label starts with `label`.
fn step(s: &PreflopSolver, node: usize, label: &str) -> usize {
    let nd = &s.nodes[node];
    let a = nd
        .actions
        .iter()
        .position(|a| a.label().starts_with(label))
        .unwrap_or_else(|| {
            panic!(
                "no {label:?} among {:?}",
                nd.actions.iter().map(|a| a.label()).collect::<Vec<_>>()
            )
        });
    s.child(node, a)
}

fn labels(s: &PreflopSolver, node: usize) -> Vec<String> {
    s.nodes[node].actions.iter().map(|a| a.label()).collect()
}

fn walk(s: &PreflopSolver, path: &[&str]) -> usize {
    path.iter().fold(0, |node, label| step(s, node, label))
}

#[test]
fn equal_stack_vector_is_the_single_stack_game() {
    let single = cfg(serde_json::json!({
        "positions": ["CO", "BTN", "SB", "BB"], "posts": [0.0, 0.0, 0.5, 1.0], "stack": 15.0,
        "ante": 0.1, "limp": true, "open_raises": [2.0, 2.5], "raise_mults": [2.5], "max_raises": 3,
        "add_allin": true, "realization": "static", "rake_pct": 5.0, "rake_cap": 2.0, "no_flop_no_drop": false
    }));
    let mut vector = single.clone();
    vector.stacks = Some(vec![15.0; 4]);
    let mut a = PreflopSolver::new(single, table()).unwrap();
    let mut b = PreflopSolver::new(vector, table()).unwrap();
    assert_eq!(a.nodes.len(), b.nodes.len());
    assert!(b.nodes.iter().all(|nd| nd.side_pots.is_empty()));
    a.prune = false;
    b.prune = false;
    for _ in 0..4 {
        a.iterate();
        b.iterate();
    }
    let (ra, sa) = a.arena_snapshot();
    let (rb, sb) = b.arena_snapshot();
    assert!(ra.iter().zip(&rb).all(|(x, y)| x.to_bits() == y.to_bits()));
    assert!(sa.iter().zip(&sb).all(|(x, y)| x.to_bits() == y.to_bits()));
}

#[test]
fn validation_checks_each_seat() {
    let mut c = three([20.0, 10.0, 30.0], &[2.5]);
    c.stacks = Some(vec![20.0, 10.0]);
    assert!(validate(&c).unwrap_err().contains("one entry per seat"));
    c.stacks = Some(vec![20.0, 0.5, 30.0]);
    assert!(validate(&c)
        .unwrap_err()
        .contains("must exceed its 0.5 bb post"));
    c.stacks = Some(vec![20.0, f64::NAN, 30.0]);
    assert!(validate(&c).unwrap_err().contains("finite"));
    // An open bigger than a short seat's stack is that seat's jam, not an error.
    c.stacks = Some(vec![2.0, 10.0, 30.0]);
    assert!(validate(&c).is_ok());
    let s = PreflopSolver::new(c, table()).unwrap();
    assert_eq!(labels(&s, 0), ["Fold", "All-in 2"]);
}

#[test]
fn jams_are_capped_by_own_stack_and_by_the_deepest_caller() {
    // BTN covers everyone: its jam only needs to cover the deepest other seat.
    let s = PreflopSolver::new(three([100.0, 10.0, 20.0], &[2.5]), table()).unwrap();
    assert_eq!(labels(&s, 0), ["Fold", "Raise 2.5", "All-in 20"]);
    // SB is short: it can only jam its own 10, and BB may call but not raise
    // behind it once BTN folded (nobody left who could call a raise).
    let sb_jam = walk(&s, &["Fold", "All-in 10"]);
    assert_eq!(labels(&s, sb_jam), ["Fold", "Call 10"]);
    // Facing BTN's 20 bb jam, SB calls all-in for less.
    let facing = walk(&s, &["All-in 20"]);
    assert_eq!(labels(&s, facing), ["Fold", "Call all-in 10"]);
    // BB can still put BTN all-in... BTN is not all-in (it has 80 behind),
    // but BB's call of 20 is its whole stack, so no raise is possible.
    let bb = walk(&s, &["All-in 20", "Call all-in 10"]);
    assert_eq!(labels(&s, bb), ["Fold", "Call 20"]);
}

#[test]
fn incomplete_all_in_does_not_reopen_raising() {
    // BTN opens 2.5 (a 1.5 bb raise), SB calls, BB shoves 3.5: a 1 bb raise,
    // less than a full one. BTN and SB already acted, so they may only call.
    let s = PreflopSolver::new(three([100.0, 100.0, 3.5], &[2.5]), table()).unwrap();
    let btn = walk(&s, &["Raise 2.5", "Call 2.5", "All-in 3.5"]);
    assert_eq!(labels(&s, btn), ["Fold", "Call 3.5"]);
    let sb = step(&s, btn, "Call 3.5");
    assert_eq!(labels(&s, sb), ["Fold", "Call 3.5"]);
    // A full-raise shove (2.5 more) reopens it.
    let s = PreflopSolver::new(three([100.0, 100.0, 5.0], &[2.5]), table()).unwrap();
    let btn = walk(&s, &["Raise 2.5", "Call 2.5", "All-in 5"]);
    assert!(labels(&s, btn)
        .iter()
        .any(|l| l.starts_with("4-bet") || l.starts_with("All-in")));
    // A seat that has not acted yet keeps its raise after an incomplete shove:
    // SB shoves 3 over BTN's 2.5 open; BB never acted and may raise.
    let s = PreflopSolver::new(three([100.0, 3.0, 100.0], &[2.5]), table()).unwrap();
    let bb = walk(&s, &["Raise 2.5", "All-in 3"]);
    assert!(labels(&s, bb)
        .iter()
        .any(|l| l.starts_with("All-in") || l.starts_with("3-bet")));
}

#[test]
fn uncalled_chips_return_and_side_pots_layer_by_all_in_level() {
    let s = PreflopSolver::new(three([30.0, 10.0, 30.0], &[2.5]), table()).unwrap();
    // Everyone all-in: main pot 30 for all three, side pot 40 for BTN and BB.
    let t = walk(&s, &["All-in 30", "Call all-in 10", "Call 30"]);
    let nd = &s.nodes[t];
    assert_eq!(nd.kind, KIND_POT_SHARE);
    assert_eq!(nd.pot, 70.0);
    assert_eq!(nd.side_pots.as_ref(), &[(30.0, 0b111), (40.0, 0b101)]);
    // BB folds: BTN's 20 bb nobody can call comes back; one pot of 21.
    let t = walk(&s, &["All-in 30", "Call all-in 10", "Fold"]);
    let nd = &s.nodes[t];
    assert_eq!(
        (nd.invested.to_vec(), nd.pot),
        (vec![10.0, 10.0, 1.0], 21.0)
    );
    assert!(nd.side_pots.is_empty());

    // Dead money above the short stack: BTN opens 20, SB calls all-in 10,
    // BB shoves 50 and BTN folds. BB gets back what BTN's 20 did not match;
    // BTN's chips above 10 form a side pot only BB can win.
    let s = PreflopSolver::new(three([50.0, 10.0, 50.0], &[20.0]), table()).unwrap();
    let t = walk(&s, &["Raise 20", "Call all-in 10", "All-in 50", "Fold"]);
    let nd = &s.nodes[t];
    assert_eq!(nd.invested.as_ref(), &[20.0, 10.0, 20.0]);
    assert_eq!(nd.side_pots.as_ref(), &[(30.0, 0b110), (20.0, 0b100)]);
}

#[test]
fn antes_and_heads_up_exports_use_effective_stacks() {
    let mut c = cfg(serde_json::json!({
        "positions": ["SB", "BB"], "posts": [0.5, 1.0], "stack": 40.0, "stacks": [40.0, 25.0],
        "ante": 0.2, "limp": false, "open_raises": [2.5], "raise_mults": [3.0], "max_raises": 2,
        "add_allin": true, "realization": "raw"
    }));
    let mut s = PreflopSolver::new(c.clone(), table()).unwrap();
    // SB's jam only needs to cover BB's 25.
    assert_eq!(labels(&s, 0), ["Fold", "Raise 2.5", "All-in 25"]);
    for _ in 0..3 {
        s.iterate();
    }
    let raise = s.nodes[0]
        .actions
        .iter()
        .position(|a| a.label() == "Raise 2.5")
        .unwrap();
    let call = s.nodes[s.child(0, raise)]
        .actions
        .iter()
        .position(|a| a.label() == "Call 2.5")
        .unwrap();
    let ex = s.export_spot(&[raise, call]).unwrap();
    assert_eq!(ex.eff_stack_bb, 22.5);
    assert_eq!(ex.pot_bb, 5.4);
    // A table with only one deep seat never offers raises past the cover.
    c.stacks = Some(vec![40.0, 2.0]);
    let s = PreflopSolver::new(c, table()).unwrap();
    assert_eq!(labels(&s, 0), ["Fold", "All-in 2"]);
}

/// Point-mass range on one class.
fn only(class: usize) -> Vec<f32> {
    let mut v = vec![0.0; NUM_CLASSES];
    v[class] = class_prob(class);
    v
}

#[test]
fn side_pot_payoffs_pay_each_pot_by_its_own_showdown() {
    let s = PreflopSolver::new(three([30.0, 10.0, 30.0], &[2.5]), table()).unwrap();
    let t = walk(&s, &["All-in 30", "Call all-in 10", "Call 30"]);
    let (aa, kk, qq) = (
        class_index(12, 12, false),
        class_index(11, 11, false),
        class_index(10, 10, false),
    );
    // BTN QQ, SB (short) AA, BB KK.
    let reaches = vec![only(qq), only(aa), only(kk)];
    let prob = |p: usize| -> f64 {
        (0..3)
            .filter(|&q| q != p)
            .map(|q| reaches[q].iter().sum::<f32>() as f64)
            .product()
    };
    let norm = |c: usize| {
        let mut v = vec![0.0f32; NUM_CLASSES];
        v[c] = 1.0;
        v
    };
    let model = s.multiway.clone().unwrap();
    let mut out = [0.0f32; NUM_CLASSES];
    // BB: main pot vs AA and QQ, side pot vs QQ alone.
    s.terminal_value(t, 2, &reaches, &mut out);
    let main = model.equities(&[norm(qq), norm(aa)])[kk];
    let side = s.balanced_raw_equity(kk, qq) as f64;
    let want = prob(2) * (30.0 * main + 40.0 * side - 30.0);
    assert!(
        (out[kk] as f64 - want).abs() < 1e-4 * want.abs().max(1.0),
        "{} vs {want}",
        out[kk]
    );
    // SB can only win the main pot.
    s.terminal_value(t, 1, &reaches, &mut out);
    let want = prob(1) * (30.0 * model.equities(&[norm(qq), norm(kk)])[aa] - 10.0);
    assert!((out[aa] as f64 - want).abs() < 1e-4 * want.abs().max(1.0));
}

#[test]
fn side_pot_payoffs_conserve_chips_net_of_rake() {
    let c = cfg(serde_json::json!({
        "positions": ["CO", "BTN", "SB", "BB"], "posts": [0.0, 0.0, 0.5, 1.0],
        "stack": 30.0, "stacks": [12.0, 30.0, 6.0, 20.0], "ante": 0.1,
        "limp": true, "open_raises": [2.5], "raise_mults": [3.0], "max_raises": 3,
        "add_allin": true, "realization": "static",
        "rake_pct": 5.0, "rake_cap": 3.0, "no_flop_no_drop": false
    }));
    let mut s = PreflopSolver::new(c, table()).unwrap();
    let weights: Vec<Vec<f32>> = (0..4)
        .map(|p| {
            (0..NUM_CLASSES)
                .map(|h| class_prob(h) * ((h + p * 17) % 23 + 1) as f32 / 25.0)
                .collect()
        })
        .collect();
    let mut layered = 0;
    for (node, nd) in s.nodes.iter().enumerate() {
        if nd.kind == KIND_ACTION {
            continue;
        }
        let in_pots: f64 = nd.side_pots.iter().map(|p| p.0).sum();
        if !nd.side_pots.is_empty() {
            layered += 1;
            assert!(
                (in_pots - nd.pot).abs() < 1e-9,
                "pots {in_pots} vs {}",
                nd.pot
            );
        }
        if nd.kind != KIND_POT_SHARE {
            continue;
        }
        let mut total = 0.0;
        for p in 0..4 {
            let mut values = [0.0f32; NUM_CLASSES];
            s.terminal_value(node, p, &weights, &mut values);
            total += values
                .iter()
                .zip(&weights[p])
                .map(|(v, w)| *v as f64 * *w as f64)
                .sum::<f64>();
        }
        let probability: f64 = weights
            .iter()
            .map(|w| w.iter().sum::<f32>() as f64)
            .product();
        let expected = -probability * s.rake_of(nd.pot);
        // Two-way pots are exact; the static realization skew on non-all-in
        // multiway pots is the model's own (unchanged) approximation.
        if !nd.side_pots.is_empty() {
            assert!(
                (total - expected).abs() < 1e-5,
                "node {node}: {total} vs {expected}"
            );
        }
    }
    assert!(layered > 10, "only {layered} side-pot terminals");
    for _ in 0..10 {
        s.iterate();
    }
    assert!(s.evs().iter().all(|v| v.is_finite()));
    assert!(s.br_gaps().iter().all(|g| g.is_finite() && *g >= -1e-6));
}

#[test]
fn estimate_matches_the_built_tree() {
    let c = cfg(serde_json::json!({
        "positions": ["UTG", "HJ", "CO", "BTN", "SB", "BB"], "posts": [0, 0, 0, 0, 0.5, 1],
        "stack": 40.0, "stacks": [8.0, 40.0, 15.5, 22.0, 40.0, 11.0],
        "limp": true, "open_raises": [2.0], "raise_mults": [2.5], "max_raises": 3,
        "add_allin": true, "realization": "raw"
    }));
    let est = estimate_tree(&c).unwrap();
    let s = PreflopSolver::new(c, table()).unwrap();
    assert_eq!(est.nodes as usize, s.nodes.len());
    assert_eq!(est.arena_len as usize, s.arena_len);
    assert_eq!(s.nodes.capacity(), s.nodes.len());
    assert_eq!(s.children.capacity(), s.nodes.len() - 1);
}

fn seed_9001_estimate_and_profile() -> (TreeEstimate, MemoryProfile) {
    // Recorded complete count for seed 9001 (holdout_bounty_aggro / extended / base, hand 1):
    // 34,118,032 nodes (16,216,726 action nodes, 14,741,191 na==2, 17,901,306 terminals),
    // 639,317 HU leafnet terminals, 5,582,514 unique invested arcs, 4,982,917 unique ICM terms,
    // 46,127,577,912 B f32 tables -> 9,670,796,177 B (9.01 GiB) compact tables.
    let mut est = estimate_tree(&three([30.0, 10.0, 30.0], &[2.5])).unwrap();
    assert_eq!(est.temporary_table_bytes(), Some(0));
    est.nodes = 34_118_032;
    est.action_nodes = 16_216_726;
    est.arena_len = (est.nodes - 1) * NUM_CLASSES as u64;
    est.truncated = false;
    est.gpu.leaf_terminals = 639_317;
    est.gpu.leaf3_terminals = 0;
    est.gpu.action_nodes_na2 = 14_741_191;
    est.gpu.unique_invested = 5_582_514;
    est.gpu.unique_icm_terms = 4_982_917;
    let profile = MemoryProfile {
        seats: 8,
        has_icm: true,
        has_bounties: true,
        has_leafnet: true,
        has_leaf_icm: true,
        has_leaf3: false,
        threads: 2,
    };
    (est, profile)
}

#[test]
fn seed_9001_storage_and_admission_budgets() {
    let (mut est, profile) = seed_9001_estimate_and_profile();
    assert_eq!(est.temporary_table_bytes(), Some(46_127_577_912));
    assert!(est.file_tables());
    let compact_bytes = est.compact_table_bytes().unwrap();
    assert!(
        compact_bytes <= 10 * GIB,
        "compact tables ({compact_bytes} B) must fit <= 10 GiB"
    );

    // 1. High-resource host (32 GiB RAM, 64 GiB temp disk): bit-exact f32 File storage is reachable.
    let sufficient = AdmissionPolicy::for_test(34_254_135_296, Some(64 * GIB));
    assert!(
        sufficient.walk_cap(profile) > est.nodes,
        "walk_cap {} must reach seed 9001 ({}) without truncating",
        sufficient.walk_cap(profile),
        est.nodes
    );
    assert_eq!(est.select_storage(profile, &sufficient), TableStorage::File);
    let plan = est.admit(TableStorage::File, profile, &sufficient).unwrap();
    assert_eq!(plan.storage, TableStorage::File);
    assert!(plan.heap_arena_limit_mb.is_none());
    assert!(plan.node_limit >= est.nodes);
    assert_eq!(plan.requirements.table_disk_bytes, 46_127_577_912);
    assert!(plan.requirements.table_resident_bytes > 0);
    assert!(plan.requirements.table_resident_bytes < plan.requirements.table_disk_bytes);
    // Compact PNode + deduplicated ThinSeats<f64> cuts tree RAM from 11.73 GiB down to ~4.41 GiB.
    assert!(
        plan.requirements.tree_bytes < 5 * GIB && plan.requirements.tree_bytes > 3 * GIB,
        "unexpected compact tree_bytes: {}",
        plan.requirements.tree_bytes
    );
    assert!(plan.requirements.icm_bytes > 0);
    // Leafnet accounts for fixed weights + per-node slot + persistent corr/latest + bounded chunk peak.
    let min_leafnet = 64 * MIB
        + est.nodes * size_of::<u32>() as u64
        + est.gpu.leaf_terminals * (2 * 2 * NUM_CLASSES as u64 * size_of::<f32>() as u64);
    assert!(
        plan.requirements.leafnet_bytes > min_leafnet,
        "leafnet_bytes {} must exceed fixed + slot + corr/latest ({min_leafnet})",
        plan.requirements.leafnet_bytes
    );
    assert!(plan.requirements.other_bytes > 0);
    let total_res = plan.requirements.total_resident_bytes().unwrap();
    assert!(total_res <= sufficient.resident_budget_bytes(TableStorage::File));
    let preflight = est.evaluate_admission(profile, &sufficient);
    assert!(preflight.ok);
    assert!(preflight.file_backed);
    assert_eq!(preflight.limit_nodes, plan.node_limit);
    assert_eq!(preflight.resident_bytes, Some(total_res));

    // 2. poker-rtx profile (17.5 GiB free RAM, 18.3 GiB free C:): f32 file (43 GiB) cannot fit disk,
    //    so select_storage automatically picks CompactFile (~9.01 GiB disk, ~8.83 GiB resident RAM).
    let poker_rtx = AdmissionPolicy::for_test((17.5 * GIB as f64) as u64, Some(19_686_940_672));
    assert_eq!(
        est.select_storage(profile, &poker_rtx),
        TableStorage::CompactFile
    );
    let rtx_plan = est
        .admit(TableStorage::CompactFile, profile, &poker_rtx)
        .unwrap();
    assert_eq!(rtx_plan.requirements.table_disk_bytes, compact_bytes);
    let rtx_res = rtx_plan.requirements.total_resident_bytes().unwrap();
    assert!(rtx_res <= poker_rtx.resident_budget_bytes(TableStorage::CompactFile));
    let preflight_rtx = est.evaluate_admission(profile, &poker_rtx);
    assert!(preflight_rtx.ok);
    assert!(preflight_rtx.file_backed);
    assert_eq!(preflight_rtx.resident_bytes, Some(rtx_res));
    assert_eq!(
        preflight_rtx.disk_bytes,
        rtx_plan.requirements.required_disk_bytes()
    );
    assert!(preflight_rtx.disk_bytes.unwrap() <= 10 * GIB);

    // 3. Insufficient resident RAM (8 GiB free -> 4.8 GiB budget): rejected before build.
    let low_ram = AdmissionPolicy::for_test(8 * GIB, Some(64 * GIB));
    let err_ram = est
        .admit(TableStorage::CompactFile, profile, &low_ram)
        .unwrap_err();
    assert!(
        err_ram.contains("resident RAM") || err_ram.contains("node limit"),
        "{err_ram}"
    );
    let preflight_low_ram = est.evaluate_admission(profile, &low_ram);
    assert!(!preflight_low_ram.ok);
    assert!(preflight_low_ram.file_backed);
    assert_eq!(preflight_low_ram.reason.as_deref(), Some(err_ram.as_str()));

    // 4. Sufficient resident RAM (17.5 GiB free) but insufficient temp disk (6 GiB < 9.46 GiB):
    //    rejected specifically for disk space, not RAM.
    let low_disk = AdmissionPolicy::for_test((17.5 * GIB as f64) as u64, Some(6 * GIB));
    let err_disk = est
        .admit(TableStorage::CompactFile, profile, &low_disk)
        .unwrap_err();
    assert!(err_disk.contains("temporary volume"), "{err_disk}");
    let preflight_low_disk = est.evaluate_admission(profile, &low_disk);
    assert!(!preflight_low_disk.ok);
    assert!(preflight_low_disk.file_backed);
    assert!(preflight_low_disk.resident_bytes.unwrap() <= preflight_low_disk.resident_limit_bytes);
    assert!(preflight_low_disk.disk_bytes.unwrap() > preflight_low_disk.disk_avail_bytes.unwrap());
    assert_eq!(preflight_low_disk.disk_avail_bytes, Some(6 * GIB));
    assert_eq!(
        preflight_low_disk.reason.as_deref(),
        Some(err_disk.as_str())
    );

    // 5. Truncated count is never admitted and reports unknown temporary bytes.
    est.truncated = true;
    assert_eq!(est.temporary_table_bytes(), None);
    assert_eq!(est.compact_table_bytes(), None);
    let err_trunc = est
        .admit(TableStorage::CompactFile, profile, &sufficient)
        .unwrap_err();
    assert!(err_trunc.contains("node limit"), "{err_trunc}");
}

#[test]
fn leafnet_memory_accounting_covers_slot_terminals_and_refresh_peak() {
    let mut c = three([30.0, 10.0, 30.0], &[2.5]);
    c.realization = "leafnet".into();
    c.leaf_net = Some("v4".into());
    c.leaf_net_3p = Some("v1".into());
    let profile = MemoryProfile::for_config(&c, 3);
    assert!(profile.has_leafnet);
    assert!(profile.has_leaf3);
    assert!(!profile.has_leaf_icm);

    // CPU preflight walk (`gpu_counts = false`) matches `estimate_tree` and installed leaf counts.
    let est_full = estimate_tree(&c).unwrap();
    let est_cpu = count_tree(&c, 3, false, u64::MAX);
    assert_eq!(est_cpu.nodes, est_full.nodes);
    assert_eq!(est_cpu.gpu.leaf_terminals, est_full.gpu.leaf_terminals);
    assert_eq!(est_cpu.gpu.leaf3_terminals, est_full.gpu.leaf3_terminals);
    assert!(est_cpu.gpu.leaf_terminals > 0);
    assert!(est_cpu.gpu.leaf3_terminals > 0);

    let req = est_cpu
        .memory_requirements(TableStorage::Heap, profile)
        .unwrap();
    let raw_profile = MemoryProfile {
        has_leafnet: false,
        has_leaf_icm: false,
        has_leaf3: false,
        ..profile
    };
    let req_raw = est_cpu
        .memory_requirements(TableStorage::Heap, raw_profile)
        .unwrap();
    assert_eq!(req_raw.leafnet_bytes, 0);
    assert!(req.leafnet_bytes > 64 * MIB + est_cpu.nodes * 8);

    // Borderline resident budget below the real leafnet requirement is rejected by the constructor.
    let total_res = req.total_resident_bytes().unwrap();
    let tight_avail = (((total_res - 1) as f64) / RESIDENT_RAM_FRACTION) as u64;
    let tight = AdmissionPolicy::for_test(tight_avail, Some(64 * GIB));
    let err = match PreflopSolver::with_storage_policy(c.clone(), table(), |_| false, &tight) {
        Ok(_) => panic!("borderline leafnet budget must be rejected before build"),
        Err(e) => e,
    };
    assert!(
        err.contains("resident RAM") && err.contains("leafnet"),
        "{err}"
    );
    assert!(!est_full.evaluate_admission(profile, &tight).ok);

    // Sufficient resident budget admits and installs the exact counted terminal lists.
    let ok_avail = (((total_res + 16 * MIB) as f64) / RESIDENT_RAM_FRACTION) as u64;
    let ok_policy = AdmissionPolicy::for_test(ok_avail, Some(64 * GIB));
    let s = PreflopSolver::with_storage_policy(c, table(), |_| false, &ok_policy).unwrap();
    assert_eq!(
        s.leaf.as_ref().unwrap().nodes.len(),
        est_cpu.gpu.leaf_terminals as usize
    );
    assert_eq!(
        s.leaf3.as_ref().unwrap().nodes.len(),
        est_cpu.gpu.leaf3_terminals as usize
    );
}

#[test]
fn file_tables_match_heap_after_each_update() {
    let c = three([30.0, 10.0, 30.0], &[2.5]);
    let mut heap = PreflopSolver::new(c.clone(), table()).unwrap();
    let mut disk = PreflopSolver::with_storage(c, table(), |_| true).unwrap();
    assert!(matches!(disk.regrets, Arena::File(_)));
    assert!(matches!(disk.strat_sum, Arena::File(_)));
    for _ in 0..24 {
        heap.iterate();
        disk.iterate();
        let (r, s) = heap.arena_snapshot();
        let (dr, ds) = disk.arena_snapshot();
        assert_eq!((r.len(), s.len()), (dr.len(), ds.len()));
        assert!(r
            .iter()
            .chain(&s)
            .zip(dr.iter().chain(&ds))
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[test]
fn constructor_selects_file_storage_before_admission_and_build() {
    let c = three([30.0, 10.0, 30.0], &[2.5]);
    // Set heap arena limit to 0 MB while resident RAM (2 GiB) and temp disk (1 GiB) suffice:
    // - Heap storage must be rejected before build.
    // - File storage must be selected BEFORE admission, pass both admission and build,
    //   allocate Arena::File, and run an iteration cleanly.
    let policy = AdmissionPolicy {
        avail_ram_bytes: 2 * GIB,
        heap_arena_limit_mb: 0.0,
        heap_arena_override: true,
        explicit_node_limit: None,
        temp_disk_avail_bytes: Some(GIB),
    };
    let heap_err = PreflopSolver::with_storage_policy(c.clone(), table(), |_| false, &policy)
        .err()
        .expect("heap storage must be rejected when arena exceeds heap limit");
    assert!(
        heap_err.contains("node limit") || heap_err.contains("solver tables"),
        "{heap_err}"
    );

    let mut disk = PreflopSolver::with_storage_policy(c.clone(), table(), |_| true, &policy)
        .expect("file-backed storage must not charge full table bytes to heap limit");
    assert!(matches!(disk.regrets, Arena::File(_)));
    assert!(matches!(disk.strat_sum, Arena::File(_)));
    disk.iterate();
    assert!(disk.evs().iter().all(|v| v.is_finite()));

    // Insufficient temporary disk space must fail before building or touching the disk.
    let no_disk = AdmissionPolicy {
        temp_disk_avail_bytes: Some(1024),
        ..policy
    };
    let disk_err = PreflopSolver::with_storage_policy(c, table(), |_| true, &no_disk)
        .err()
        .expect("insufficient temp disk must reject file-backed storage");
    assert!(disk_err.contains("temporary volume"), "{disk_err}");

    #[cfg(any(target_os = "linux", windows, target_os = "macos"))]
    assert!(
        crate::sysmem::avail_temp_disk_bytes().is_some_and(|b| b > 0),
        "expected positive free bytes on temp volume"
    );
}

#[test]
fn preflight_refuses_before_reserving_the_tree() {
    let c = three([30.0, 10.0, 30.0], &[2.5]);
    let profile = MemoryProfile::for_config(&c, 3);
    let mut est = estimate_tree(&c).unwrap();
    let heap_err = |e: &TreeEstimate, nodes, mb| {
        let policy = AdmissionPolicy {
            avail_ram_bytes: 8 * GIB,
            heap_arena_limit_mb: mb,
            heap_arena_override: true,
            explicit_node_limit: Some(nodes),
            temp_disk_avail_bytes: Some(64 * GIB),
        };
        e.reserve_tree_with(TableStorage::Heap, profile, &policy)
            .err()
            .unwrap()
    };
    assert!(heap_err(&est, est.nodes - 1, 2000.0).contains("node limit"));
    assert!(heap_err(&est, est.nodes, 0.0).contains("solver tables"));
    est.truncated = true;
    assert!(heap_err(&est, u64::MAX, 2000.0).contains("node limit"));
    est.truncated = false;
    est.arena_len = u64::MAX;
    assert!(heap_err(&est, u64::MAX, f64::MAX).contains("too large"));
}

#[test]
fn unequal_stack_saves_use_v5_and_round_trip() {
    let mut s = PreflopSolver::new(three([30.0, 10.0, 30.0], &[2.5]), table()).unwrap();
    for _ in 0..3 {
        s.iterate();
    }
    let path = std::env::temp_dir().join(format!("gtopen-stacks-save-{}.gtop", std::process::id()));
    let path = path.to_str().unwrap();
    s.save_game(path).unwrap();
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[..12], super::save::MAGIC_STACKS);
    let loaded = PreflopSolver::load_game(path, table()).unwrap();
    assert_eq!(loaded.cfg.stacks, Some(vec![30.0, 10.0, 30.0]));
    assert_eq!(loaded.arena_snapshot(), s.arena_snapshot());
    // A v5 file whose header lost its stacks must not rebuild an equal game.
    let end = 12 + bytes[12..].iter().position(|&b| b == b'\n').unwrap();
    let mut header: serde_json::Value = serde_json::from_slice(&bytes[12..end]).unwrap();
    header["config"].as_object_mut().unwrap().remove("stacks");
    let mut out = bytes[..12].to_vec();
    out.extend(serde_json::to_vec(&header).unwrap());
    out.extend_from_slice(&bytes[end..]);
    std::fs::write(path, out).unwrap();
    assert!(PreflopSolver::load_game(path, table())
        .err()
        .unwrap()
        .contains("v5"));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn compact_tables_accuracy_vs_f32_and_file_parity() {
    use super::equity::NUM_CLASSES;
    use serde_json::json;

    // 1. 3-max unequal stacks (40 iterations)
    let c3 = three([30.0, 10.0, 30.0], &[2.5]);
    let mut f32_s = PreflopSolver::new(c3.clone(), table()).unwrap();
    let mut cmp_heap = PreflopSolver::new_compact_for_test(c3.clone(), table(), false).unwrap();
    let mut cmp_file = PreflopSolver::new_compact_for_test(c3, table(), true).unwrap();
    assert!(cmp_heap.compact.is_some());
    assert!(cmp_file.compact.as_ref().unwrap().on_disk());
    for _ in 0..40 {
        f32_s.iterate();
        cmp_heap.iterate();
        cmp_file.iterate();
    }
    let (g_f32, ev_f32) = f32_s.gaps_and_evs();
    let (g_ch, ev_ch) = cmp_heap.gaps_and_evs();
    let (g_cf, ev_cf) = cmp_file.gaps_and_evs();
    // CompactHeap and CompactFile must match bit-for-bit.
    assert_eq!(g_ch, g_cf);
    assert_eq!(ev_ch, ev_cf);

    let max_ev_diff_3 = ev_f32
        .iter()
        .zip(&ev_ch)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    let max_gap_diff_3 = g_f32
        .iter()
        .zip(&g_ch)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);

    // Weighted action-frequency L1 distance at root and across all action nodes
    let root_f32 = f32_s.average_strategy(0);
    let root_cmp = cmp_heap.average_strategy(0);
    let root_l1: f64 = root_f32
        .iter()
        .zip(&root_cmp)
        .map(|(a, b)| (*a - *b).abs() as f64)
        .sum::<f64>()
        / (2.0 * NUM_CLASSES as f64);

    eprintln!(
        "3-max (40 it): gaps_f32={g_f32:.5?} gaps_cmp={g_ch:.5?} max_ev_diff={max_ev_diff_3:.6} max_gap_diff={max_gap_diff_3:.6} root_tv={root_l1:.5}"
    );

    // 2. 4-max PKO (ICM + bounties + limp + add_allin, 24 iterations — mirrors seed 9001 mechanics)
    let c_pko: PreflopConfig = serde_json::from_value(json!({
        "positions": ["CO", "BTN", "SB", "BB"],
        "stack": 40.0,
        "stacks": [40.0, 40.0, 40.0, 40.0],
        "posts": [0.0, 0.0, 0.5, 1.0],
        "ante": 0.15,
        "limp": true,
        "open_raises": [2.0],
        "raise_mults": [3.0],
        "max_raises": 3,
        "add_allin": true,
        "allin_threshold": 1.0,
        "rake_pct": 0.0,
        "rake_cap": 0.0,
        "card_removal": true,
        "realization": "raw",
        "icm": {
            "payouts": [100.0, 60.0, 40.0],
            "field_groups": [{"count": 40, "stack": 40.0}],
            "stack_off": 0.4,
            "clockwise_bust_order": true,
            "bounties": {"seats": [5000.0, 5000.0, 5000.0, 5000.0], "elsewhere": 200000.0, "paid": 0.5}
        }
    }))
    .unwrap();

    let mut f32_p = PreflopSolver::new(c_pko.clone(), table()).unwrap();
    let mut cmp_p = PreflopSolver::new_compact_for_test(c_pko, table(), false).unwrap();
    for _ in 0..24 {
        f32_p.iterate();
        cmp_p.iterate();
    }
    let (gp_f32, evp_f32) = f32_p.gaps_and_evs();
    let (gp_cmp, evp_cmp) = cmp_p.gaps_and_evs();
    let max_ev_diff_pko = evp_f32
        .iter()
        .zip(&evp_cmp)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    let max_gap_diff_pko = gp_f32
        .iter()
        .zip(&gp_cmp)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);

    let root_f32_p = f32_p.average_strategy(0);
    let root_cmp_p = cmp_p.average_strategy(0);
    let root_tv_p: f64 = root_f32_p
        .iter()
        .zip(&root_cmp_p)
        .map(|(a, b)| (*a - *b).abs() as f64)
        .sum::<f64>()
        / (2.0 * NUM_CLASSES as f64);

    // Also measure action-frequency agreement across top-level and 3-bet nodes
    let mut freq_diff_max = 0.0f64;
    let na0 = f32_p.nodes[0].actions.len();
    for a in 0..na0 {
        let f1: f64 = (0..NUM_CLASSES)
            .map(|h| root_f32_p[a * NUM_CLASSES + h] as f64)
            .sum::<f64>()
            / NUM_CLASSES as f64;
        let f2: f64 = (0..NUM_CLASSES)
            .map(|h| root_cmp_p[a * NUM_CLASSES + h] as f64)
            .sum::<f64>()
            / NUM_CLASSES as f64;
        freq_diff_max = freq_diff_max.max((f1 - f2).abs());
    }

    eprintln!(
        "4-max PKO (24 it, {} nodes): gaps_f32={gp_f32:.5?} gaps_cmp={gp_cmp:.5?} max_ev_diff={max_ev_diff_pko:.6} max_gap_diff={max_gap_diff_pko:.6} root_tv={root_tv_p:.5} root_freq_diff={freq_diff_max:.5}",
        f32_p.nodes.len()
    );

    assert!(
        max_ev_diff_3 < 0.02,
        "3-max EV diff too large: {max_ev_diff_3}"
    );
    assert!(
        max_ev_diff_pko < 0.02,
        "4-max PKO EV diff too large: {max_ev_diff_pko}"
    );
    assert!(root_tv_p < 0.03, "4-max PKO root TV too large: {root_tv_p}");
}

#[test]
fn seed_9001_exact_count_and_poker_rtx_budget() {
    use serde_json::json;

    let n = 8usize;
    let stacks = vec![99.85; n];
    let posts = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0];
    let mut opens = vec![vec![]; n];
    opens[1].push(2.7);
    let mut mults = vec![vec![]; n];
    mults[3].push(945.0 / 270.0);
    let mut later = vec![vec![]; n];
    later[4].push(2268.0 / 945.0);
    later[5].push(9985.0 / 2268.0);
    let bounties_seats = vec![5000.0; n];

    let cfg: PreflopConfig = serde_json::from_value(json!({
        "positions": ["UTG","UTG1","LJ","HJ","CO","BTN","SB","BB"],
        "stack": 99.85,
        "stacks": stacks,
        "posts": posts,
        "ante": 0.15,
        "limp": true,
        "open_raises": [2.0],
        "open_raises_by_seat": opens,
        "raise_mults": [3.0],
        "raise_mults_by_seat": mults,
        "fourbet_mults": [3.0],
        "fourbet_mults_by_seat": later,
        "max_raises": 5,
        "call_only_seats": [0, 2, 6],
        "add_allin": true,
        "allin_threshold": 1.0,
        "rake_pct": 0.0,
        "rake_cap": 0.0,
        "card_removal": true,
        "realization": "leafnet",
        "leaf_net": "v4",
        "leaf_net_icm": "v1",
        "icm": {
            "payouts": [100.0, 60.0, 40.0],
            "field_groups": [{"count": 492, "stack": 100.0}],
            "stack_off": 0.4,
            "clockwise_bust_order": true,
            "bounties": {"seats": bounties_seats, "elsewhere": 2460000.0, "paid": 0.5}
        }
    }))
    .unwrap();

    // poker-rtx resources: 31.9 GiB RAM (~17.5 GiB free), ~18.3 GiB free on disk C:
    let poker_rtx =
        AdmissionPolicy::for_test((17.5 * GIB as f64) as u64, Some((18.3 * GIB as f64) as u64));
    let profile = MemoryProfile {
        seats: 8,
        has_icm: true,
        has_bounties: true,
        has_leafnet: true,
        has_leaf_icm: true,
        has_leaf3: false,
        threads: 2,
    };
    let cap = poker_rtx.walk_cap(profile);
    let est = count_tree(&cfg, 8, false, cap);
    eprintln!(
        "seed 9001 exact count: walk_cap={} nodes={} action={} na2={} arena_len={} truncated={} leaf_hu={} unique_inv={} unique_icm={}",
        cap,
        est.nodes,
        est.action_nodes,
        est.gpu.action_nodes_na2,
        est.arena_len,
        est.truncated,
        est.gpu.leaf_terminals,
        est.gpu.unique_invested,
        est.gpu.unique_icm_terms,
    );
    assert!(
        !est.truncated,
        "walk_cap {cap} must reach full seed 9001 without truncating"
    );
    assert_eq!(est.nodes, 34_118_032);
    assert_eq!(est.action_nodes, 16_216_726);
    assert_eq!(est.arena_len, 5_765_947_239);

    let storage = est.select_storage(profile, &poker_rtx);
    let req = est.memory_requirements(storage, profile).unwrap();
    let total_res = req.total_resident_bytes().unwrap();
    let req_disk = req.required_disk_bytes().unwrap();
    let adm = est.evaluate_admission(profile, &poker_rtx);
    eprintln!(
        "poker-rtx (2T): storage={storage:?} ok={} resident={:.2} GiB (limit {:.2} GiB) [tree={:.2} icm={:.2} leaf={:.2} tbl_res={:.2} other={:.2}] disk={:.2} GiB (req_disk={:.2} GiB / avail {:.2} GiB) reason={:?}",
        adm.ok,
        total_res as f64 / GIB as f64,
        adm.resident_limit_bytes as f64 / GIB as f64,
        req.tree_bytes as f64 / GIB as f64,
        req.icm_bytes as f64 / GIB as f64,
        req.leafnet_bytes as f64 / GIB as f64,
        req.table_resident_bytes as f64 / GIB as f64,
        req.other_bytes as f64 / GIB as f64,
        req.table_disk_bytes as f64 / GIB as f64,
        req_disk as f64 / GIB as f64,
        18.3,
        adm.reason,
    );
    assert_eq!(storage, TableStorage::CompactFile);
    assert!(adm.ok, "seed 9001 must fit poker-rtx: {:?}", adm.reason);
    assert!(total_res <= 14 * GIB, "resident RAM must be <= 14 GiB");
    assert!(
        req.table_disk_bytes <= 10 * GIB,
        "table disk must be <= 10 GiB"
    );
    assert!(
        req_disk <= 10 * GIB,
        "required disk (with headroom) must be <= 10 GiB"
    );

    // Also verify with 16 threads (full i7-10700K utilization on poker-rtx)
    let profile_16t = MemoryProfile {
        threads: 16,
        ..profile
    };
    let adm_16t = est.evaluate_admission(profile_16t, &poker_rtx);
    eprintln!(
        "poker-rtx (16T): ok={} resident={:.2} GiB / limit {:.2} GiB disk={:.2} GiB reason={:?}",
        adm_16t.ok,
        adm_16t.resident_bytes.unwrap() as f64 / GIB as f64,
        adm_16t.resident_limit_bytes as f64 / GIB as f64,
        adm_16t.disk_bytes.unwrap() as f64 / GIB as f64,
        adm_16t.reason,
    );
    assert!(
        adm_16t.ok,
        "seed 9001 (16T) must fit poker-rtx: {:?}",
        adm_16t.reason
    );
}

#[test]
fn compact_tables_pko_leafnet_accuracy_and_solver_api_paths() {
    use super::equity::NUM_CLASSES;
    use serde_json::json;

    // 5-max PKO with ICM + bounties + limp + all-in + leafnet v4 + leaf_net_icm v1
    // (mirrors seed 9001 continuation & bounty stack-off mechanics on a medium tree).
    let cfg: PreflopConfig = serde_json::from_value(json!({
        "positions": ["LJ", "HJ", "CO", "SB", "BB"],
        "stack": 50.0,
        "stacks": [50.0, 50.0, 50.0, 50.0, 50.0],
        "posts": [0.0, 0.0, 0.0, 0.5, 1.0],
        "ante": 0.15,
        "limp": true,
        "open_raises": [2.0],
        "raise_mults": [3.0],
        "max_raises": 2,
        "call_only_seats": [0, 3],
        "add_allin": true,
        "allin_threshold": 1.0,
        "rake_pct": 0.0,
        "rake_cap": 0.0,
        "card_removal": true,
        "realization": "leafnet",
        "leaf_net": "v4",
        "leaf_net_icm": "v1",
        "icm": {
            "payouts": [100.0, 60.0, 40.0],
            "field_groups": [{"count": 45, "stack": 50.0}],
            "stack_off": 0.4,
            "clockwise_bust_order": true,
            "bounties": {"seats": [5000.0, 5000.0, 5000.0, 5000.0, 5000.0], "elsewhere": 225000.0, "paid": 0.5}
        }
    }))
    .unwrap();

    let mut f32_s = PreflopSolver::new(cfg.clone(), table()).unwrap();
    let mut cmp_s = PreflopSolver::new_compact_for_test(cfg, table(), true).unwrap();
    assert!(cmp_s.compact.as_ref().unwrap().on_disk());
    assert!(cmp_s.leaf.is_some());
    assert!(cmp_s.icm.is_some());

    for _ in 0..24 {
        assert!(f32_s.try_iterate());
        assert!(cmp_s.try_iterate());
    }

    let (g_f32, ev_f32) = f32_s.gaps_and_evs();
    let (g_cmp, ev_cmp) = cmp_s.gaps_and_evs();
    let max_ev_diff = ev_f32
        .iter()
        .zip(&ev_cmp)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);

    // Compare root + deep line node_view / walk API paths (used by poker-bot)
    let v_f32_root = f32_s.node_view(&[]).unwrap();
    let v_cmp_root = cmp_s.node_view(&[]).unwrap();
    assert_eq!(v_f32_root.actions.len(), v_cmp_root.actions.len());
    let root_freq_diff = v_f32_root
        .actions
        .iter()
        .zip(&v_cmp_root.actions)
        .map(|(a, b)| (a.freq - b.freq).abs() as f64)
        .fold(0.0f64, f64::max);

    // Walk a deep line: LJ Limp -> HJ Raise 2 -> CO Fold -> SB Call -> BB acting
    let mut path = Vec::new();
    let mut cur = 0usize;
    for want in ["call", "raise", "fold", "call"] {
        let a = cmp_s.nodes[cur]
            .actions
            .iter()
            .position(|x| x.kind == want)
            .unwrap();
        path.push(a);
        cur = cmp_s.child(cur, a);
    }
    let (idx_f, r_f) = f32_s.walk(&path).unwrap();
    let (idx_c, r_c) = cmp_s.walk(&path).unwrap();
    assert_eq!(idx_f, idx_c);
    assert_eq!(r_f.len(), r_c.len());

    let v_f32_deep = f32_s.node_view(&path).unwrap();
    let v_cmp_deep = cmp_s.node_view(&path).unwrap();
    assert_eq!(v_f32_deep.invested, v_cmp_deep.invested);
    assert!(v_cmp_deep.strategy.is_some());
    let deep_freq_diff = v_f32_deep
        .actions
        .iter()
        .zip(&v_cmp_deep.actions)
        .map(|(a, b)| (a.freq - b.freq).abs() as f64)
        .fold(0.0f64, f64::max);

    // Check average_strategy sums to 1 for every class on both root and deep node
    for &u in &[0usize, idx_c] {
        let na = cmp_s.nodes[u].actions.len();
        let avg = cmp_s.average_strategy(u);
        for h in 0..NUM_CLASSES {
            let s: f32 = (0..na).map(|a| avg[a * NUM_CLASSES + h]).sum();
            assert!((s - 1.0).abs() < 1e-4, "node {u} class {h} strat sum={s}");
        }
    }

    eprintln!(
        "5-max PKO+LeafNet (24 it, {} nodes, {} HU leaf): gaps_f32={g_f32:.5?} gaps_cmp={g_cmp:.5?} max_ev_diff={max_ev_diff:.6} root_freq_diff={root_freq_diff:.5} deep_freq_diff={deep_freq_diff:.5}",
        f32_s.nodes.len(),
        f32_s.leaf.as_ref().unwrap().nodes.len(),
    );

    let max_gap_f32 = g_f32.iter().copied().fold(0.0f64, f64::max);
    let sum_gap_f32: f64 = g_f32.iter().sum();
    let sum_gap_cmp: f64 = g_cmp.iter().sum();
    assert!(
        max_ev_diff < 0.10 && max_ev_diff < max_gap_f32 * 0.5,
        "5-max PKO+LeafNet EV diff too large: {max_ev_diff} (f32 max_gap={max_gap_f32})"
    );
    assert!(
        (sum_gap_cmp - sum_gap_f32).abs() < 0.10,
        "5-max PKO+LeafNet total gap diverged: cmp={sum_gap_cmp} vs f32={sum_gap_f32}"
    );
    assert!(
        root_freq_diff < 0.02,
        "root freq diff too large: {root_freq_diff}"
    );
    assert!(
        deep_freq_diff < 0.05,
        "deep freq diff too large: {deep_freq_diff}"
    );

    // Verify reset_learning cleanly zeroes compact tables and resets iteration
    cmp_s.reset_learning();
    assert_eq!(cmp_s.iteration, 0);
    assert!(cmp_s.node_view(&[]).unwrap().strategy.is_none());
}

#[test]
fn convert_heap_to_compact_heap_parity_and_arena_release() {
    let eq = table();
    let c = cfg(serde_json::json!({
        "positions": ["CO", "BTN", "SB", "BB"],
        "stack": 40.0,
        "posts": [0.0, 0.0, 0.5, 1.0],
        "limp": true,
        "open_raises": [2.5],
        "raise_mults": [3.0],
        "max_raises": 3,
        "add_allin": true,
        "realization": "raw"
    }));

    let mut converted = PreflopSolver::new(c.clone(), eq.clone()).unwrap();
    assert!(!converted.is_compact_tables());
    assert!(!converted.regrets.is_empty());
    assert!(!converted.strat_sum.is_empty());

    // Convert Heap -> CompactHeap at iteration 0; must release f32 arenas.
    assert!(converted.try_convert_to_compact_heap().unwrap());
    assert!(converted.is_compact_tables());
    assert!(!converted.compact.as_ref().unwrap().on_disk());
    assert!(converted.regrets.is_empty());
    assert!(converted.strat_sum.is_empty());

    // Second call is a clean no-op.
    assert!(!converted.try_convert_to_compact_heap().unwrap());

    // Direct CompactHeap reference solver.
    let mut direct = PreflopSolver::new_compact_for_test(c, eq, false).unwrap();
    assert!(direct.is_compact_tables());
    assert!(!direct.try_convert_to_compact_heap().unwrap());

    for _ in 0..16 {
        converted.iterate();
        direct.iterate();
    }

    let (gaps_conv, evs_conv) = converted.gaps_and_evs();
    let (gaps_dir, evs_dir) = direct.gaps_and_evs();
    for p in 0..4 {
        assert!(
            (evs_conv[p] - evs_dir[p]).abs() < 1e-6,
            "seat {p} EV mismatch: converted={} direct={}",
            evs_conv[p],
            evs_dir[p]
        );
        assert!(
            (gaps_conv[p] - gaps_dir[p]).abs() < 1e-6,
            "seat {p} gap mismatch: converted={} direct={}",
            gaps_conv[p],
            gaps_dir[p]
        );
    }

    for (u, nd) in converted.nodes.iter().enumerate() {
        if nd.kind != KIND_ACTION {
            continue;
        }
        let s_conv = converted.average_strategy(u);
        let s_dir = direct.average_strategy(u);
        assert_eq!(s_conv.len(), s_dir.len());
        let max_diff = s_conv
            .iter()
            .zip(&s_dir)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "node {u} strategy mismatch vs direct CompactHeap: {max_diff}"
        );
    }
}

#[test]
fn convert_to_compact_heap_rejects_after_iterations_and_unsafe_states() {
    let eq = table();
    let c = cfg(serde_json::json!({
        "positions": ["BTN", "SB", "BB"],
        "stack": 30.0,
        "posts": [0.0, 0.5, 1.0],
        "limp": true,
        "open_raises": [2.5],
        "raise_mults": [3.0],
        "max_raises": 2,
        "add_allin": false,
        "realization": "raw"
    }));

    // 1. After iteration > 0, conversion must fail without mutating state.
    let mut trained = PreflopSolver::new(c.clone(), eq.clone()).unwrap();
    trained.iterate();
    let before_evs = trained.evs();
    let err = trained.try_convert_to_compact_heap().unwrap_err();
    assert!(
        err.contains("iteration 0"),
        "expected iteration-0 error, got: {err}"
    );
    assert!(!trained.is_compact_tables());
    assert!(!trained.regrets.is_empty());
    assert!(!trained.strat_sum.is_empty());
    assert_eq!(trained.evs(), before_evs);

    // 2. CompactFile is already compact -> Ok(false) no-op, stays on_disk.
    let mut compact_file =
        PreflopSolver::new_compact_for_test(c.clone(), eq.clone(), true).unwrap();
    assert!(compact_file.is_compact_tables());
    assert!(!compact_file.try_convert_to_compact_heap().unwrap());
    assert!(compact_file.compact.as_ref().unwrap().on_disk());

    // 3. File-backed f32 tables after iteration > 0 are rejected cleanly without mutating.
    let mut trained_file = PreflopSolver::with_storage(c.clone(), eq.clone(), |_| true).unwrap();
    trained_file.iterate();
    let before_file_evs = trained_file.evs();
    let err = trained_file.try_convert_to_compact_heap().unwrap_err();
    assert!(
        err.contains("iteration 0"),
        "expected iteration-0 error for Arena::File, got: {err}"
    );
    assert!(!trained_file.is_compact_tables());
    assert!(matches!(trained_file.regrets, Arena::File(_)));
    assert!(matches!(trained_file.strat_sum, Arena::File(_)));
    assert_eq!(trained_file.evs(), before_file_evs);

    // 4. Frozen seat at iteration 0 is rejected cleanly without mutating.
    let mut frozen = PreflopSolver::new(c.clone(), eq.clone()).unwrap();
    frozen.seat_frozen[0] = true;
    let err = frozen.try_convert_to_compact_heap().unwrap_err();
    assert!(err.contains("frozen"), "expected frozen error, got: {err}");
    assert!(!frozen.is_compact_tables());
    assert!(!frozen.regrets.is_empty());

    // 5. AdmissionPolicy RAM budget enforcement for Arena::File -> CompactHeap / CompactFile.
    let mut tight_file = PreflopSolver::with_storage(c.clone(), eq.clone(), |_| true).unwrap();
    let sz = compact_arena::CompactTables::validate_layout_sizes(&tight_file.nodes).unwrap();
    let data_bytes = sz.total_data_bytes().unwrap();
    let compact_heap_ram = data_bytes + sz.meta_ram_bytes;
    // Choose a RAM budget strictly between meta_ram_bytes and compact_heap_ram.
    assert!(
        sz.meta_ram_bytes < compact_heap_ram,
        "expected compact data bytes > 0"
    );
    let tight_avail_ram = ((sz.meta_ram_bytes + compact_heap_ram) / 2) * 100 / 60;
    let tight_policy = AdmissionPolicy::for_test(tight_avail_ram, Some(0));
    assert!(
        tight_policy.resident_budget_bytes(TableStorage::CompactHeap) < compact_heap_ram,
        "tight policy must reject CompactHeap"
    );
    assert!(
        tight_policy.resident_budget_bytes(TableStorage::CompactFile) >= sz.meta_ram_bytes,
        "tight policy must admit CompactFile metadata"
    );

    // CompactHeap-only conversion must reject without freeing Arena::File.
    let orig_reg_bytes = tight_file.regrets.file_bytes();
    let orig_strat_bytes = tight_file.strat_sum.file_bytes();
    assert!(orig_reg_bytes > 0 && orig_strat_bytes > 0);
    let err = tight_file
        .try_convert_to_compact_with_policy(&tight_policy, false)
        .unwrap_err();
    assert!(
        err.contains("budget"),
        "expected RAM budget error, got: {err}"
    );
    assert!(!tight_file.is_compact_tables());
    assert!(matches!(tight_file.regrets, Arena::File(_)));
    assert!(matches!(tight_file.strat_sum, Arena::File(_)));
    assert_eq!(tight_file.regrets.file_bytes(), orig_reg_bytes);
    assert_eq!(tight_file.strat_sum.file_bytes(), orig_strat_bytes);

    // With file fallback enabled (used by GPU fallback), the same tight RAM
    // policy converts Arena::File -> CompactFile even with 0 extra free disk
    // because dropping Arena::File frees ~4.7x more disk than CompactFile needs.
    assert!(tight_file
        .try_convert_to_compact_with_policy(&tight_policy, true)
        .unwrap());
    assert!(tight_file.is_compact_tables());
    assert!(tight_file.compact.as_ref().unwrap().on_disk());
    assert!(matches!(tight_file.regrets, Arena::Heap(_)));
    assert!(matches!(tight_file.strat_sum, Arena::Heap(_)));
    assert!(tight_file.regrets.is_empty());
    assert!(tight_file.strat_sum.is_empty());
    assert_eq!(tight_file.regrets.file_bytes(), 0);
    assert_eq!(tight_file.strat_sum.file_bytes(), 0);

    let mut direct_file = PreflopSolver::new_compact_for_test(c.clone(), eq.clone(), true).unwrap();
    for _ in 0..8 {
        tight_file.iterate();
        direct_file.iterate();
    }
    let (g_conv, e_conv) = tight_file.gaps_and_evs();
    let (g_dir, e_dir) = direct_file.gaps_and_evs();
    for p in 0..3 {
        assert!((e_conv[p] - e_dir[p]).abs() < 1e-6);
        assert!((g_conv[p] - g_dir[p]).abs() < 1e-6);
    }

    // Impossibly tiny RAM budget (< meta_ram_bytes) rejects even CompactFile without mutating.
    let mut impossible_file = PreflopSolver::with_storage(c, eq, |_| true).unwrap();
    let tiny_policy = AdmissionPolicy::for_test(0, Some(0));
    let err = impossible_file
        .try_convert_to_compact_with_policy(&tiny_policy, true)
        .unwrap_err();
    assert!(err.contains("budget"), "expected budget error, got: {err}");
    assert!(!impossible_file.is_compact_tables());
    assert!(matches!(impossible_file.regrets, Arena::File(_)));
    assert!(matches!(impossible_file.strat_sum, Arena::File(_)));
}

#[test]
fn convert_file_to_compact_heap_parity_and_file_release() {
    let eq = table();
    let c = cfg(serde_json::json!({
        "positions": ["CO", "BTN", "SB", "BB"],
        "stack": 40.0,
        "posts": [0.0, 0.0, 0.5, 1.0],
        "limp": true,
        "open_raises": [2.5],
        "raise_mults": [3.0],
        "max_raises": 3,
        "add_allin": true,
        "realization": "raw"
    }));

    let mut converted = PreflopSolver::with_storage(c.clone(), eq.clone(), |_| true).unwrap();
    assert!(!converted.is_compact_tables());
    assert!(matches!(converted.regrets, Arena::File(_)));
    assert!(matches!(converted.strat_sum, Arena::File(_)));
    assert!(!converted.regrets.is_empty());
    assert!(!converted.strat_sum.is_empty());
    assert!(converted.regrets.file_bytes() > 0);
    assert!(converted.strat_sum.file_bytes() > 0);

    // Convert Arena::File -> CompactHeap at iteration 0; must release both old
    // Arena::File mmaps / anonymous temporary files before allocating CompactHeap.
    assert!(converted.try_convert_to_compact_heap().unwrap());
    assert!(converted.is_compact_tables());
    assert!(!converted.compact.as_ref().unwrap().on_disk());
    assert!(matches!(converted.regrets, Arena::Heap(_)));
    assert!(matches!(converted.strat_sum, Arena::Heap(_)));
    assert!(converted.regrets.is_empty());
    assert!(converted.strat_sum.is_empty());
    assert_eq!(converted.regrets.file_bytes(), 0);
    assert_eq!(converted.strat_sum.file_bytes(), 0);

    // Second call is a clean no-op.
    assert!(!converted.try_convert_to_compact_heap().unwrap());

    // Direct CompactHeap reference solver.
    let mut direct = PreflopSolver::new_compact_for_test(c, eq, false).unwrap();
    assert!(direct.is_compact_tables());

    for _ in 0..16 {
        converted.iterate();
        direct.iterate();
    }

    let (gaps_conv, evs_conv) = converted.gaps_and_evs();
    let (gaps_dir, evs_dir) = direct.gaps_and_evs();
    for p in 0..4 {
        assert!(
            (evs_conv[p] - evs_dir[p]).abs() < 1e-6,
            "seat {p} EV mismatch: converted={} direct={}",
            evs_conv[p],
            evs_dir[p]
        );
        assert!(
            (gaps_conv[p] - gaps_dir[p]).abs() < 1e-6,
            "seat {p} gap mismatch: converted={} direct={}",
            gaps_conv[p],
            gaps_dir[p]
        );
    }

    for (u, nd) in converted.nodes.iter().enumerate() {
        if nd.kind != KIND_ACTION {
            continue;
        }
        let s_conv = converted.average_strategy(u);
        let s_dir = direct.average_strategy(u);
        assert_eq!(s_conv.len(), s_dir.len());
        let max_diff = s_conv
            .iter()
            .zip(&s_dir)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "node {u} strategy mismatch vs direct CompactHeap: {max_diff}"
        );
    }
}
