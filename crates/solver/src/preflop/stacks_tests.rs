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
        .position(|a| a.label.starts_with(label))
        .unwrap_or_else(|| {
            panic!(
                "no {label:?} among {:?}",
                nd.actions.iter().map(|a| &a.label).collect::<Vec<_>>()
            )
        });
    s.child(node, a)
}

fn labels(s: &PreflopSolver, node: usize) -> Vec<String> {
    s.nodes[node]
        .actions
        .iter()
        .map(|a| a.label.clone())
        .collect()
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
    assert_eq!(nd.side_pots, vec![(30.0, 0b111), (40.0, 0b101)]);
    // BB folds: BTN's 20 bb nobody can call comes back; one pot of 21.
    let t = walk(&s, &["All-in 30", "Call all-in 10", "Fold"]);
    let nd = &s.nodes[t];
    assert_eq!((nd.invested.clone(), nd.pot), (vec![10.0, 10.0, 1.0], 21.0));
    assert!(nd.side_pots.is_empty());

    // Dead money above the short stack: BTN opens 20, SB calls all-in 10,
    // BB shoves 50 and BTN folds. BB gets back what BTN's 20 did not match;
    // BTN's chips above 10 form a side pot only BB can win.
    let s = PreflopSolver::new(three([50.0, 10.0, 50.0], &[20.0]), table()).unwrap();
    let t = walk(&s, &["Raise 20", "Call all-in 10", "All-in 50", "Fold"]);
    let nd = &s.nodes[t];
    assert_eq!(nd.invested, vec![20.0, 10.0, 20.0]);
    assert_eq!(nd.side_pots, vec![(30.0, 0b110), (20.0, 0b100)]);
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
        .position(|a| a.label == "Raise 2.5")
        .unwrap();
    let call = s.nodes[s.child(0, raise)]
        .actions
        .iter()
        .position(|a| a.label == "Call 2.5")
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
    // 34,118,032 nodes (16,216,726 action nodes, 17,901,306 terminals), 46,127,577,912 B tables.
    let mut est = estimate_tree(&three([30.0, 10.0, 30.0], &[2.5])).unwrap();
    assert_eq!(est.temporary_table_bytes(), Some(0));
    est.nodes = 34_118_032;
    est.action_nodes = 16_216_726;
    est.arena_len = (est.nodes - 1) * NUM_CLASSES as u64;
    est.truncated = false;
    est.gpu.leaf_terminals = 50_000;
    est.gpu.leaf3_terminals = 0;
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

    // 1. Sufficient resident RAM and temporary disk: file-backed storage is reachable
    //    with standard settings (no PREFLOP_MAX_* overrides).
    let sufficient = AdmissionPolicy::for_test(34_254_135_296, Some(64 * GIB));
    assert!(
        sufficient.walk_cap(profile) > est.nodes,
        "walk_cap {} must reach seed 9001 ({}) without truncating",
        sufficient.walk_cap(profile),
        est.nodes
    );
    let storage = if est.file_tables() {
        TableStorage::File
    } else {
        TableStorage::Heap
    };
    assert_eq!(storage, TableStorage::File);
    let plan = est.admit(storage, profile, &sufficient).unwrap();
    assert_eq!(plan.storage, TableStorage::File);
    assert!(plan.heap_arena_limit_mb.is_none());
    assert!(plan.node_limit >= est.nodes);
    assert_eq!(plan.requirements.table_disk_bytes, 46_127_577_912);
    assert!(plan.requirements.table_resident_bytes > 0);
    assert!(plan.requirements.table_resident_bytes < plan.requirements.table_disk_bytes);
    // Tree estimate covers the measured 11,670,543,580 B from #16 plus allocator margin.
    assert!(plan.requirements.tree_bytes >= 11_670_543_580);
    assert!(plan.requirements.icm_bytes > 0);
    // Leafnet accounts for per-node slot (130.15 MiB for 34.1M nodes), terminal lists,
    // corr + latest, payout flops, and refresh peak — far beyond the old fixed 64 MiB.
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
    // Preflight evaluate_admission agrees with constructor admit().
    let preflight = est.evaluate_admission(profile, &sufficient);
    assert!(preflight.ok);
    assert!(preflight.file_backed);
    assert_eq!(preflight.limit_nodes, plan.node_limit);
    assert_eq!(preflight.resident_bytes, Some(total_res));
    // Borderline RAM that only covered tree+ICM+pages+runtime+64 MiB (old model) is rejected.
    let old_total = total_res - plan.requirements.leafnet_bytes + 64 * MIB;
    let borderline_avail = (((old_total + 32 * MIB) as f64) / RESIDENT_RAM_FRACTION) as u64;
    let borderline = AdmissionPolicy::for_test(borderline_avail, Some(64 * GIB));
    let err_leaf = est
        .admit(TableStorage::File, profile, &borderline)
        .unwrap_err();
    assert!(
        err_leaf.contains("resident RAM") && err_leaf.contains("leafnet"),
        "{err_leaf}"
    );
    assert!(!est.evaluate_admission(profile, &borderline).ok);
    // Heap storage on the same 32 GiB host is still rejected (existing heap limits kept).
    assert!(est.admit(TableStorage::Heap, profile, &sufficient).is_err());

    // 2. Insufficient resident RAM (e.g. 18 GiB available RAM, ample disk):
    //    rejected by the derived safe file node budget before allocation.
    let low_ram = AdmissionPolicy::for_test(18 * GIB, Some(100 * GIB));
    let err_low = est
        .admit(TableStorage::File, profile, &low_ram)
        .unwrap_err();
    assert!(err_low.contains("node limit"), "{err_low}");

    // 3. Borderline resident RAM (28 GiB available, ample disk):
    //    node budget alone passes, but full tree + ICM + resident file pages + runtime
    //    exceeds the safe resident budget and is rejected before allocation.
    let tight_ram = AdmissionPolicy::for_test(28 * GIB, Some(100 * GIB));
    assert!(tight_ram.file_node_limit(profile) >= est.nodes);
    let err_tight = est
        .admit(TableStorage::File, profile, &tight_ram)
        .unwrap_err();
    assert!(err_tight.contains("resident RAM"), "{err_tight}");
    let preflight_tight_ram = est.evaluate_admission(profile, &tight_ram);
    assert!(!preflight_tight_ram.ok);
    assert!(preflight_tight_ram.file_backed);
    assert!(preflight_tight_ram.resident_bytes.unwrap() > preflight_tight_ram.resident_limit_bytes);
    assert!(
        preflight_tight_ram.disk_bytes.unwrap() <= preflight_tight_ram.disk_avail_bytes.unwrap()
    );
    assert_eq!(preflight_tight_ram.disk_avail_bytes, Some(100 * GIB));
    assert_eq!(
        preflight_tight_ram.reason.as_deref(),
        Some(err_tight.as_str())
    );

    // 4. Sufficient RAM (48 GiB) but insufficient temporary disk (e.g. 18.33 GiB free):
    //    rejected before reserving the tree or touching the disk.
    let low_disk = AdmissionPolicy::for_test(48 * GIB, Some(19_686_940_672));
    let err_disk = est
        .admit(TableStorage::File, profile, &low_disk)
        .unwrap_err();
    assert!(err_disk.contains("temporary volume"), "{err_disk}");
    let preflight_low_disk = est.evaluate_admission(profile, &low_disk);
    assert!(!preflight_low_disk.ok);
    assert!(preflight_low_disk.file_backed);
    assert!(preflight_low_disk.resident_bytes.unwrap() <= preflight_low_disk.resident_limit_bytes);
    assert!(preflight_low_disk.disk_bytes.unwrap() > preflight_low_disk.disk_avail_bytes.unwrap());
    assert_eq!(preflight_low_disk.disk_avail_bytes, Some(19_686_940_672));
    assert_eq!(
        preflight_low_disk.reason.as_deref(),
        Some(err_disk.as_str())
    );

    // 5. Truncated count is never admitted and reports unknown temporary bytes.
    est.truncated = true;
    assert_eq!(est.temporary_table_bytes(), None);
    let err_trunc = est
        .admit(TableStorage::File, profile, &sufficient)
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
