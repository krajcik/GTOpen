//! Manual benchmark of the quick first pass (`first_pass.rs`) and three-player
//! menu comparison: every spot is solved to the same measured accuracy on the
//! real tree via `CheckPlan`, from nothing and after a first pass.
//!
//! Non-CUDA menu & result-filtering checks:
//!   cargo test --release --locked -p solver --test first_pass_bench comparison_eligibility
//!
//! CUDA benchmark (requires one free NVIDIA CUDA device):
//!   cargo test --release --features gpu --locked -p solver --test first_pass_bench -- --ignored --nocapture
//!
//! Env: FP_BENCH=hu,mw  FP_BOARDS  FP_TREE=small,mid,rich,3bet  FP_TARGET (% pot)
//! FP_BOARDS3 (default Ks9d4c,Td9d6h)  FP_POT3=pot:stacks in bb (default 9:97)
//! FP_MENUS3 (default lean3-v1,lean3-v1+p0f75)
//! FP_PLANS=rounds:turns:rivers, comma separated (0 = no first pass). A fourth
//! number is the round the real game's clock starts at, in place of
//! `WARM_CLOCK`. Totals and pairwise comparisons include only confirmed CUDA
//! runs that executed any requested first pass and reached `FP_TARGET` within
//! `MAX_ROUNDS`.

use std::fmt;

use solver::{datagen3, multiway::MwTreeConfig, tree::BetSize};

const MAX_ROUNDS: u32 = 3000;
const RAKE_PCT3: f64 = 0.05;
const RAKE_CAP_BB3: f64 = 3.0;

#[cfg(any(test, feature = "gpu"))]
const R0: &str = "22+,A2s+,K9s+,Q9s+,J9s+,T8s+,97s+,87s,76s,65s,ATo+,KTo+,QJo";
#[cfg(any(test, feature = "gpu"))]
const R1: &str = "22-JJ,A2s-AJs,KTs+,QTs+,JTs,T9s,98s,87s,76s,ATo-AQo,KJo+";
#[cfg(any(test, feature = "gpu"))]
const R2: &str = "22-TT,A2s-ATs,K8s+,Q8s+,J8s+,T8s+,97s+,86s+,75s+,64s+,54s,A8o-AJo,KTo+,QTo+,JTo";

/// Three-player betting menus compared by the benchmark.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MwMenu {
    /// Production `datagen3::menu_tree3` (`lean3-v1`).
    Lean3V1,
    /// `lean3-v1` with an additional 75% pot opening bet beside 33% ONLY for
    /// player 0 on the flop. All other streets, players and tree settings stay
    /// identical to `lean3-v1`.
    Lean3V1P0Flop75,
}

impl MwMenu {
    fn parse(name: &str) -> Result<Self, String> {
        match name.trim() {
            "lean3-v1" => Ok(Self::Lean3V1),
            "lean3-v1+p0f75" => Ok(Self::Lean3V1P0Flop75),
            other => Err(format!(
                "unknown three-player menu {other:?} (expected lean3-v1 or lean3-v1+p0f75)"
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Lean3V1 => datagen3::MENU3,
            Self::Lean3V1P0Flop75 => "lean3-v1+p0f75",
        }
    }

    fn tree(self, pot_bb: f64, stack_bb: f64) -> MwTreeConfig {
        let mut tree = datagen3::menu_tree3(pot_bb, stack_bb, RAKE_PCT3, RAKE_CAP_BB3);
        if self == Self::Lean3V1P0Flop75 {
            tree.sizing[0][0].bet = vec![BetSize::PotPct(33.0), BetSize::PotPct(75.0)];
        }
        tree
    }
}

impl fmt::Display for MwMenu {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Execution backend that actually ran the solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Executor {
    Cuda,
    Cpu,
    Metal,
    Unknown,
}

impl fmt::Display for Executor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Cuda => "CUDA",
            Self::Cpu => "CPU",
            Self::Metal => "Metal",
            Self::Unknown => "unknown",
        };
        f.write_str(label)
    }
}

/// Why a benchmark run is excluded from totals and pairwise comparisons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExclusionReason {
    CpuTraversal,
    NonCudaExecutor,
    MissingGpuConfirmation,
    FirstPassNotExecuted,
    TargetNotReached,
}

impl fmt::Display for ExclusionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::CpuTraversal => "CPU traversal",
            Self::NonCudaExecutor => "non-CUDA executor",
            Self::MissingGpuConfirmation => "missing GPU confirmation",
            Self::FirstPassNotExecuted => "requested FirstPass not executed",
            Self::TargetNotReached => "target not reached by MAX_ROUNDS",
        };
        f.write_str(label)
    }
}

/// Structured outcome of a single benchmark run.
#[derive(Clone, Debug)]
struct RunRecord {
    board: String,
    menu: String,
    start: String,
    target_pct_pot: f64,
    max_rounds: u32,
    secs: f64,
    rounds: u32,
    final_exploit_pct_pot: f64,
    executor: Executor,
    gpu_confirmed: bool,
    gpu_detail: Option<String>,
    first_pass_requested: bool,
    first_pass_executed: bool,
    /// Standard regret transfer via CPU memory (`hand_over`) is part of the
    /// normal CUDA FirstPass path and does not disqualify a confirmed CUDA run.
    #[allow(dead_code)]
    regret_transfer_via_cpu: bool,
}

/// Confirm that a solver instance actually allocated and initialized on CUDA.
fn confirm_cuda_solver(
    vram_mb: Option<(u64, u64)>,
    describe: &str,
    device_bytes: u64,
    require_cuda_label: bool,
) -> Option<String> {
    let (free_mb, total_mb) = vram_mb?;
    let trimmed = describe.trim();
    if total_mb == 0 || device_bytes == 0 || trimmed.is_empty() {
        return None;
    }
    if require_cuda_label && !trimmed.starts_with("CUDA") {
        return None;
    }
    Some(format!(
        "CUDA ({trimmed}; VRAM {free_mb}/{total_mb} MB free)"
    ))
}

/// Decide whether `record` is eligible for totals and pairwise comparisons.
fn check_eligibility(record: &RunRecord) -> Result<(), ExclusionReason> {
    match record.executor {
        Executor::Cpu => return Err(ExclusionReason::CpuTraversal),
        Executor::Metal | Executor::Unknown => return Err(ExclusionReason::NonCudaExecutor),
        Executor::Cuda => {}
    }
    let has_detail = record
        .gpu_detail
        .as_deref()
        .is_some_and(|d| !d.trim().is_empty());
    if !record.gpu_confirmed || !has_detail {
        return Err(ExclusionReason::MissingGpuConfirmation);
    }
    if record.first_pass_requested && !record.first_pass_executed {
        return Err(ExclusionReason::FirstPassNotExecuted);
    }
    if !record.secs.is_finite()
        || record.secs < 0.0
        || !record.final_exploit_pct_pot.is_finite()
        || record.final_exploit_pct_pot > record.target_pct_pot
        || record.rounds > record.max_rounds
    {
        return Err(ExclusionReason::TargetNotReached);
    }
    Ok(())
}

/// Warm-up must complete a confirmed CUDA solve — executing its requested
/// FirstPass and at least one real-tree round to its warm-up target — so
/// kernel compilation never leaks into the first measured run.
fn verify_warmup(record: &RunRecord) -> Result<(), String> {
    check_eligibility(record).map_err(|reason| format!("warm-up excluded: {reason}"))?;
    if record.rounds == 0 {
        return Err("warm-up ran zero real-tree rounds".into());
    }
    Ok(())
}

/// Totals over eligible runs only; excluded runs never contribute time or rounds.
#[derive(Clone, Debug, PartialEq)]
struct StartSummary {
    start: String,
    included: usize,
    excluded: usize,
    eligible_secs: f64,
    eligible_rounds: u32,
}

fn summarize_by_start(records: &[RunRecord], start_names: &[String]) -> Vec<StartSummary> {
    start_names
        .iter()
        .map(|start| {
            let mut summary = StartSummary {
                start: start.clone(),
                included: 0,
                excluded: 0,
                eligible_secs: 0.0,
                eligible_rounds: 0,
            };
            for r in records.iter().filter(|r| &r.start == start) {
                if check_eligibility(r).is_ok() {
                    summary.included += 1;
                    summary.eligible_secs += r.secs;
                    summary.eligible_rounds += r.rounds;
                } else {
                    summary.excluded += 1;
                }
            }
            summary
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PairIssue {
    Missing,
    Excluded(ExclusionReason),
}

impl fmt::Display for PairIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing => f.write_str("missing"),
            Self::Excluded(reason) => write!(f, "excluded: {reason}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum PairStatus {
    Complete {
        baseline_secs: f64,
        candidate_secs: f64,
        delta_secs: f64,
        ratio: f64,
        pct_change: f64,
    },
    Incomplete {
        baseline_issue: Option<PairIssue>,
        candidate_issue: Option<PairIssue>,
    },
}

#[derive(Clone, Debug, PartialEq)]
struct PairComparison {
    fixed: String,
    baseline_label: String,
    candidate_label: String,
    status: PairStatus,
}

fn side_issue(record: Option<&RunRecord>) -> Option<PairIssue> {
    match record {
        None => Some(PairIssue::Missing),
        Some(r) => match check_eligibility(r) {
            Ok(()) if r.secs > 0.0 => None,
            Ok(()) => Some(PairIssue::Excluded(ExclusionReason::TargetNotReached)),
            Err(reason) => Some(PairIssue::Excluded(reason)),
        },
    }
}

fn compare_pair(
    fixed: String,
    baseline_label: String,
    candidate_label: String,
    baseline: Option<&RunRecord>,
    candidate: Option<&RunRecord>,
) -> PairComparison {
    let baseline_issue = side_issue(baseline);
    let candidate_issue = side_issue(candidate);
    let status = match (baseline_issue, candidate_issue, baseline, candidate) {
        (None, None, Some(b), Some(c)) => {
            let delta_secs = c.secs - b.secs;
            let ratio = c.secs / b.secs;
            let pct_change = (delta_secs / b.secs) * 100.0;
            PairStatus::Complete {
                baseline_secs: b.secs,
                candidate_secs: c.secs,
                delta_secs,
                ratio,
                pct_change,
            }
        }
        _ => PairStatus::Incomplete {
            baseline_issue,
            candidate_issue,
        },
    };
    PairComparison {
        fixed,
        baseline_label,
        candidate_label,
        status,
    }
}

/// Compare two menus pairwise while holding `(board, start)` fixed.
fn compare_menu_pairs(
    records: &[RunRecord],
    boards: &[String],
    starts: &[String],
    baseline_menu: &str,
    candidate_menu: &str,
) -> Vec<PairComparison> {
    let mut out = Vec::new();
    for board in boards {
        for start in starts {
            let base = records
                .iter()
                .find(|r| r.board == *board && r.menu == baseline_menu && r.start == *start);
            let cand = records
                .iter()
                .find(|r| r.board == *board && r.menu == candidate_menu && r.start == *start);
            out.push(compare_pair(
                format!("{board} | start={start}"),
                baseline_menu.to_string(),
                candidate_menu.to_string(),
                base,
                cand,
            ));
        }
    }
    out
}

/// Compare two starts pairwise while holding `(board, menu)` fixed.
fn compare_start_pairs(
    records: &[RunRecord],
    boards: &[String],
    menus: &[String],
    baseline_start: &str,
    candidate_start: &str,
) -> Vec<PairComparison> {
    let mut out = Vec::new();
    for board in boards {
        for menu in menus {
            let base = records
                .iter()
                .find(|r| r.board == *board && r.menu == *menu && r.start == baseline_start);
            let cand = records
                .iter()
                .find(|r| r.board == *board && r.menu == *menu && r.start == candidate_start);
            out.push(compare_pair(
                format!("{board} | menu={menu}"),
                baseline_start.to_string(),
                candidate_start.to_string(),
                base,
                cand,
            ));
        }
    }
    out
}

#[cfg(feature = "gpu")]
mod gpu_bench {
    use std::{fmt, process::Command, sync::Arc, time::Instant};

    use solver::{
        check_plan::CheckPlan,
        clusters::Clusters,
        first_pass::{FirstPass, MwFirstPass, Plan},
        gpu::GpuSolver,
        multiway::{gpu::MwGpuSolver, MwSolver, MwSpot, MwSpotConfig},
        tree::{parse_sizes, StreetSizing},
        warm::WARM_CLOCK,
        Solver, Spot, SpotConfig, Storage,
    };

    use super::{
        check_eligibility, compare_menu_pairs, compare_start_pairs, confirm_cuda_solver,
        summarize_by_start, verify_warmup, Executor, MwMenu, PairComparison, PairStatus, RunRecord,
        MAX_ROUNDS, R0, R1, R2,
    };

    const DEFAULT_BOARDS3: &str = "Ks9d4c,Td9d6h";
    const DEFAULT_POT3: &str = "9:97";
    const DEFAULT_MENUS3: &str = "lean3-v1,lean3-v1+p0f75";
    const DEFAULT_PLANS3: &str = "0,100:16:16";

    fn env(name: &str, default: &str) -> String {
        std::env::var(name).unwrap_or_else(|_| default.to_string())
    }

    fn words(name: &str, default: &str) -> Vec<String> {
        env(name, default)
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// A first pass and the clock after it, or none.
    #[derive(Clone, Copy)]
    struct Start(Option<(Plan, u32)>);

    fn starts(default: &str) -> Vec<Start> {
        let start = |text: &String| {
            let n: Vec<u32> = text.split(':').map(|x| x.parse().unwrap()).collect();
            Start((n[0] > 0).then(|| {
                let clusters = Clusters {
                    turns: n[1] as usize,
                    rivers: n[2] as usize,
                };
                let rounds = n[0];
                let clock = n.get(3).copied().unwrap_or(WARM_CLOCK);
                (Plan { rounds, clusters }, clock)
            }))
        };
        words("FP_PLANS", default).iter().map(start).collect()
    }

    impl fmt::Display for Start {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            let text = self.0.map_or("today".into(), |(p, clock)| {
                let size = p.clusters;
                format!("{}:{}:{}:{clock}", p.rounds, size.turns, size.rivers)
            });
            f.pad(&text)
        }
    }

    fn cuda_card_summary() -> String {
        let smi = Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader",
            ])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let vram = solver::gpu::vram_info_mb()
            .map(|(free, total)| format!("vram_info_mb={free}/{total} MB free"))
            .unwrap_or_else(|| "vram_info_mb=none".into());
        match smi {
            Some(line) => format!("{line} ({vram})"),
            None => vram,
        }
    }

    fn format_status(record: &RunRecord) -> String {
        match check_eligibility(record) {
            Ok(()) => record
                .gpu_detail
                .clone()
                .unwrap_or_else(|| record.executor.to_string()),
            Err(reason) => format!("EXCLUDED: {reason}"),
        }
    }

    fn print_pairs(title: &str, pairs: &[PairComparison]) {
        println!("{title}:");
        for p in pairs {
            match &p.status {
                PairStatus::Complete {
                    baseline_secs,
                    candidate_secs,
                    delta_secs,
                    ratio,
                    pct_change,
                } => {
                    println!(
                        "  {} | {} ({baseline_secs:.2} s) vs {} ({candidate_secs:.2} s): {delta_secs:+.2} s ({pct_change:+.1}%, {ratio:.3}x)",
                        p.fixed, p.baseline_label, p.candidate_label
                    );
                }
                PairStatus::Incomplete {
                    baseline_issue,
                    candidate_issue,
                } => {
                    let b = baseline_issue
                        .map(|i| format!("{}={i}", p.baseline_label))
                        .unwrap_or_else(|| format!("{}=ok", p.baseline_label));
                    let c = candidate_issue
                        .map(|i| format!("{}={i}", p.candidate_label))
                        .unwrap_or_else(|| format!("{}=ok", p.candidate_label));
                    println!(
                        "  {} | {} vs {}: incomplete ({b}; {c}) — no comparison drawn",
                        p.fixed, p.baseline_label, p.candidate_label
                    );
                }
            }
        }
    }

    fn print_start_summaries(what: &str, records: &[RunRecord], start_names: &[String]) {
        let summaries = summarize_by_start(records, start_names);
        println!("{what}, eligible totals:");
        for s in summaries {
            let total_runs = s.included + s.excluded;
            if s.excluded == 0 && s.included > 0 {
                println!(
                    "  {:14} {:7.2} s  {:5} rounds  ({}/{total_runs} eligible)",
                    s.start, s.eligible_secs, s.eligible_rounds, s.included
                );
            } else {
                println!(
                    "  {:14} incomplete ({}/{total_runs} eligible, {} excluded; eligible sum {:7.2} s, {:5} rounds)",
                    s.start, s.included, s.excluded, s.eligible_secs, s.eligible_rounds
                );
            }
        }
    }

    /// Run `solve` for every start and board; summarize eligible runs only.
    fn compare_hu(
        what: &str,
        boards: &[String],
        default: &str,
        solve: impl Fn(&str, Start) -> RunRecord,
    ) {
        let starts = starts(default);
        let start_names: Vec<String> = starts.iter().map(ToString::to_string).collect();
        let mut records = Vec::new();
        for board in boards {
            println!("{board} {what}");
            for &start in &starts {
                records.push(solve(board, start));
            }
        }
        print_start_summaries(what, &records, &start_names);
        if let Some((baseline, rest)) = start_names.split_first() {
            let menus = vec![what.to_string()];
            for candidate in rest {
                let pairs = compare_start_pairs(&records, boards, &menus, baseline, candidate);
                print_pairs(
                    &format!("Pairwise start effect ({what}, {baseline} vs {candidate})"),
                    &pairs,
                );
            }
        }
    }

    fn config(board: &str, tree: &str) -> SpotConfig {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench_spot.json");
        let mut cfg: SpotConfig =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        cfg.board = board.into();
        let menu = match tree {
            "small" => "33/60|75/60|75/60",
            "mid" | "3bet" => "33 75/60|75/60|75/60",
            "rich" => "33 75/60|33 75/60|33 75 125/60",
            other => panic!("no tree {other}"),
        };
        let street = |text: &str| {
            let (bet, raise) = text.split_once('/').unwrap();
            StreetSizing {
                bet: parse_sizes(bet).unwrap(),
                raise: parse_sizes(raise).unwrap(),
                donk: vec![],
            }
        };
        let streets: Vec<StreetSizing> = menu.split('|').map(street).collect();
        let streets: [StreetSizing; 3] = streets.try_into().unwrap();
        (cfg.tree.starting_pot, cfg.tree.effective_stack) = match tree {
            "3bet" => (200.0, 900.0),
            _ => (60.0, 970.0),
        };
        cfg.tree.max_raises = 3;
        cfg.tree.allin_threshold = 0.67;
        cfg.tree.oop = streets.clone();
        cfg.tree.ip = streets;
        cfg
    }

    struct Clock(Instant);
    impl Clock {
        fn lap(&mut self) -> f64 {
            let s = self.0.elapsed().as_secs_f64();
            self.0 = Instant::now();
            s
        }
    }

    fn heads_up(board: &str, tree: &str, start: Start, target: f64) -> RunRecord {
        let spot = Arc::new(Spot::new(config(board, tree)).unwrap());
        let pot = spot.tree.config.starting_pot;
        let mut s = Solver::with_storage(spot, Storage::Compressed);
        let vram_before = solver::gpu::vram_info_mb();
        let budget = vram_before.map_or(u64::MAX, |(free, _)| free * 1_000_000);
        let _turn = solver::gpu_turn::take();
        let all = Instant::now();
        let mut lap = Clock(Instant::now());
        let mut parts = String::new();
        let mut ready = None;
        let first_pass_requested = start.0.is_some();
        let mut first_pass_executed = false;
        let mut regret_transfer_via_cpu = false;
        if let Some((plan, clock)) = start.0 {
            let mut first = FirstPass::new(&s, plan, budget).unwrap();
            let build = lap.lap();
            let mut fp_rounds = 0u32;
            while first.round().unwrap() {
                fp_rounds += 1;
            }
            let rounds = lap.lap();
            ready = Some(first.hand_over(&mut s).unwrap());
            s.iteration = clock;
            first_pass_executed = plan.rounds > 0 && fp_rounds == plan.rounds;
            regret_transfer_via_cpu = true;
            parts = format!(
                "first: build {build:.2} + rounds {rounds:.2} + carry {:.2}, ",
                lap.lap()
            );
        }
        let base = s.iteration;
        let mut g = GpuSolver::new_auto_from(&s, budget, ready).unwrap();
        let gpu_detail = confirm_cuda_solver(
            solver::gpu::vram_info_mb().or(vram_before),
            &g.describe(),
            g.device_bytes().total(),
            false,
        );
        parts += &format!("build {:.2}, ", lap.lap());
        let mut checks = CheckPlan::postflop(base, target);
        let mut path = String::new();
        let mut check_secs = 0.0;
        let final_pct = loop {
            g.iterate().unwrap();
            let done = g.iteration - base;
            if checks.due(g.iteration) || done >= MAX_ROUNDS {
                g.synchronize().unwrap();
                let t = Instant::now();
                let pct = g.exploitability(&s).unwrap() / pot * 100.0;
                check_secs += t.elapsed().as_secs_f64();
                checks.measured(g.iteration, pct);
                path += &format!(" {done}:{pct:.2}");
                if pct <= target || done >= MAX_ROUNDS {
                    break pct;
                }
            }
        };
        let solve = lap.lap();
        let (secs, rounds) = (all.elapsed().as_secs_f64(), g.iteration - base);
        let record = RunRecord {
            board: board.to_string(),
            menu: tree.to_string(),
            start: start.to_string(),
            target_pct_pot: target,
            max_rounds: MAX_ROUNDS,
            secs,
            rounds,
            final_exploit_pct_pot: final_pct,
            executor: Executor::Cuda,
            gpu_confirmed: gpu_detail.is_some(),
            gpu_detail,
            first_pass_requested,
            first_pass_executed,
            regret_transfer_via_cpu,
        };
        println!(
            "  {start:14} {secs:6.2} s  {rounds:4} rounds  gap={final_pct:.3}%  [{}] ({parts}rounds {:.2}, checks {check_secs:.2}) [{path} ]",
            format_status(&record),
            solve - check_secs,
        );
        record
    }

    /// `pot`: pot and stacks in big blinds, e.g. `"9:97"`.
    fn three(board: &str, pot: &str, menu: MwMenu, start: Start, target: f64) -> RunRecord {
        let (pot_str, stack_str) = pot.split_once(':').unwrap();
        let pot_bb: f64 = pot_str.parse().unwrap();
        let stack_bb: f64 = stack_str.parse().unwrap();
        let spot = Arc::new(
            MwSpot::new(MwSpotConfig {
                board: board.into(),
                ranges: [R0, R1, R2].map(String::from),
                tree: menu.tree(pot_bb, stack_bb),
                seats: None,
            })
            .unwrap(),
        );
        let mut s = MwSolver::new(spot, Storage::Compressed);
        let vram_before = solver::gpu::vram_info_mb();
        let _turn = solver::gpu_turn::take();
        let all = Instant::now();
        let mut lap = Clock(Instant::now());
        let mut parts = String::new();
        let mut ready = None;
        let first_pass_requested = start.0.is_some();
        let mut first_pass_executed = false;
        let mut regret_transfer_via_cpu = false;
        if let Some((plan, clock)) = start.0 {
            let fp_res: Result<
                (MwSolver, solver::multiway::gpu::MwGpuReady, f64, f64, u32),
                String,
            > = (|| {
                let mut first = MwFirstPass::new(&s, plan)?;
                let build = lap.lap();
                let mut fp_rounds = 0u32;
                while first.round()? {
                    fp_rounds += 1;
                }
                let rounds = lap.lap();
                let (warm, next) = first.hand_over()?;
                Ok((warm, next, build, rounds, fp_rounds))
            })();
            match fp_res {
                Ok((warm, next, build, rounds, fp_rounds)) => {
                    (s, ready) = (warm, Some(next));
                    s.iteration = clock;
                    first_pass_executed = plan.rounds > 0 && fp_rounds == plan.rounds;
                    regret_transfer_via_cpu = true;
                    parts = format!(
                        "first: build {build:.2} + rounds {rounds:.2} + carry {:.2}, ",
                        lap.lap()
                    );
                }
                Err(err) => {
                    let secs = all.elapsed().as_secs_f64();
                    let record = RunRecord {
                        board: board.to_string(),
                        menu: menu.as_str().to_string(),
                        start: start.to_string(),
                        target_pct_pot: target,
                        max_rounds: MAX_ROUNDS,
                        secs,
                        rounds: 0,
                        final_exploit_pct_pot: f64::INFINITY,
                        executor: Executor::Cuda,
                        gpu_confirmed: false,
                        gpu_detail: None,
                        first_pass_requested,
                        first_pass_executed: false,
                        regret_transfer_via_cpu: false,
                    };
                    println!(
                        "  {menu:15} {start:14} {secs:6.2} s     0 rounds  gap=inf%  [{}] (first-pass error: {err})",
                        format_status(&record),
                    );
                    return record;
                }
            }
        }
        let base = s.iteration;
        let mut g = match MwGpuSolver::from_solver_ready(&s, &Default::default(), ready) {
            Ok(g) => g,
            Err(err) => {
                let secs = all.elapsed().as_secs_f64();
                let record = RunRecord {
                    board: board.to_string(),
                    menu: menu.as_str().to_string(),
                    start: start.to_string(),
                    target_pct_pot: target,
                    max_rounds: MAX_ROUNDS,
                    secs,
                    rounds: 0,
                    final_exploit_pct_pot: f64::INFINITY,
                    executor: Executor::Cuda,
                    gpu_confirmed: false,
                    gpu_detail: None,
                    first_pass_requested,
                    first_pass_executed,
                    regret_transfer_via_cpu,
                };
                println!(
                    "  {menu:15} {start:14} {secs:6.2} s     0 rounds  gap=inf%  [{}] (gpu setup error: {err})",
                    format_status(&record),
                );
                return record;
            }
        };
        let gpu_detail = confirm_cuda_solver(
            solver::gpu::vram_info_mb().or(vram_before),
            &g.describe(),
            g.device_bytes(),
            true,
        );
        parts += &format!("build {:.2}, ", lap.lap());
        let mut checks = CheckPlan::postflop(base, target);
        let mut path = String::new();
        let mut check_secs = 0.0;
        let final_pct = loop {
            g.iterate().unwrap();
            let done = g.iteration - base;
            if checks.due(g.iteration) || done >= MAX_ROUNDS {
                g.synchronize().unwrap();
                let t = Instant::now();
                let pct = g.progress(0.0).unwrap().exploit_pct_pot;
                check_secs += t.elapsed().as_secs_f64();
                checks.measured(g.iteration, pct);
                path += &format!(" {done}:{pct:.2}");
                if pct <= target || done >= MAX_ROUNDS {
                    break pct;
                }
            }
        };
        let solve = lap.lap();
        let (secs, rounds) = (all.elapsed().as_secs_f64(), g.iteration - base);
        let record = RunRecord {
            board: board.to_string(),
            menu: menu.as_str().to_string(),
            start: start.to_string(),
            target_pct_pot: target,
            max_rounds: MAX_ROUNDS,
            secs,
            rounds,
            final_exploit_pct_pot: final_pct,
            executor: Executor::Cuda,
            gpu_confirmed: gpu_detail.is_some(),
            gpu_detail,
            first_pass_requested,
            first_pass_executed,
            regret_transfer_via_cpu,
        };
        println!(
            "  {menu:15} {start:14} {secs:6.2} s  {rounds:4} rounds  gap={final_pct:.3}%  [{}] ({parts}rounds {:.2}, checks {check_secs:.2}) [{path} ]",
            format_status(&record),
            solve - check_secs,
        );
        record
    }

    pub fn run_bench() {
        let what = words("FP_BENCH", "hu,mw");
        let target: f64 = env("FP_TARGET", "0.3").parse().unwrap();
        println!(
            "first_pass_bench: target={target:.3}% pot, MAX_ROUNDS={MAX_ROUNDS}, card={}",
            cuda_card_summary()
        );
        // the kernels compile on first use
        let clusters = Clusters {
            turns: 0,
            rivers: 16,
        };
        let small = Start(Some((
            Plan {
                rounds: 2,
                clusters,
            },
            WARM_CLOCK,
        )));
        if what.iter().any(|w| w == "hu") {
            println!("(warming up hu)");
            let warmup = heads_up("Ks7h2d5c", "small", small, 5.0);
            verify_warmup(&warmup).unwrap_or_else(|e| panic!("HU warm-up failed: {e}"));
            for tree in words("FP_TREE", "mid") {
                let boards = words("FP_BOARDS", "Ks7h2d,9h8h6d");
                compare_hu(&tree, &boards, "0,100:20:16", |board, start| {
                    heads_up(board, &tree, start, target)
                });
            }
        }
        if what.iter().any(|w| w == "mw") {
            println!("(warming up mw)");
            let warmup = three("Ks9d4c2h", DEFAULT_POT3, MwMenu::Lean3V1, small, 5.0);
            verify_warmup(&warmup).unwrap_or_else(|e| panic!("MW warm-up failed: {e}"));
            let boards = words("FP_BOARDS3", DEFAULT_BOARDS3);
            let menus: Vec<MwMenu> = words("FP_MENUS3", DEFAULT_MENUS3)
                .iter()
                .map(|m| MwMenu::parse(m).unwrap())
                .collect();
            let menu_names: Vec<String> = menus.iter().map(|m| m.as_str().to_string()).collect();
            let starts = starts(DEFAULT_PLANS3);
            let start_names: Vec<String> = starts.iter().map(ToString::to_string).collect();
            for pot in words("FP_POT3", DEFAULT_POT3) {
                let mut records = Vec::new();
                for board in &boards {
                    println!("{board} three players {pot}");
                    for &menu in &menus {
                        for &start in &starts {
                            records.push(three(board, &pot, menu, start, target));
                        }
                    }
                }
                println!("\nSummary table (three players {pot}, target <= {target:.3}% pot, MAX_ROUNDS={MAX_ROUNDS}):");
                println!(
                    "  {:8} {:15} {:14} {:>8} {:>6} {:>9}  executor / status",
                    "board", "menu", "start", "time_s", "rounds", "gap_pct"
                );
                for r in &records {
                    println!(
                        "  {:8} {:15} {:14} {:8.2} {:6} {:9.3}  {}",
                        r.board,
                        r.menu,
                        r.start,
                        r.secs,
                        r.rounds,
                        r.final_exploit_pct_pot,
                        format_status(r)
                    );
                }
                for menu in &menu_names {
                    let menu_records: Vec<RunRecord> = records
                        .iter()
                        .filter(|r| &r.menu == menu)
                        .cloned()
                        .collect();
                    print_start_summaries(
                        &format!("three players {pot} menu={menu}"),
                        &menu_records,
                        &start_names,
                    );
                }
                if let Some((base_menu, rest_menus)) = menu_names.split_first() {
                    for cand_menu in rest_menus {
                        let pairs = compare_menu_pairs(
                            &records,
                            &boards,
                            &start_names,
                            base_menu,
                            cand_menu,
                        );
                        print_pairs(
                            &format!(
                                "Pairwise menu effect ({pot}, fixed board+start: {base_menu} vs {cand_menu})"
                            ),
                            &pairs,
                        );
                    }
                }
                if let Some((base_start, rest_starts)) = start_names.split_first() {
                    for cand_start in rest_starts {
                        let pairs = compare_start_pairs(
                            &records,
                            &boards,
                            &menu_names,
                            base_start,
                            cand_start,
                        );
                        print_pairs(
                            &format!(
                                "Pairwise start effect ({pot}, fixed board+menu: {base_start} vs {cand_start})"
                            ),
                            &pairs,
                        );
                    }
                }
            }
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "benchmark: needs a CUDA device"]
fn bench_first_pass() {
    gpu_bench::run_bench();
}

#[cfg(test)]
mod non_cuda_tests {
    use solver::{
        cards::{card_mask, parse_cards},
        datagen3,
        multiway::tree::{MwTree, MwTreeBuilder, KIND_ACTION, KIND_CHANCE},
        tree::{Action, BetSize, StreetSizing},
    };

    use super::{
        check_eligibility, compare_menu_pairs, compare_start_pairs, confirm_cuda_solver,
        summarize_by_start, verify_warmup, ExclusionReason, Executor, MwMenu, PairIssue,
        PairStatus, RunRecord, MAX_ROUNDS, R0, R1, R2, RAKE_CAP_BB3, RAKE_PCT3,
    };

    fn synthetic_record(
        board: &str,
        menu: &str,
        start: &str,
        secs: f64,
        rounds: u32,
        final_exploit_pct_pot: f64,
        first_pass_requested: bool,
    ) -> RunRecord {
        RunRecord {
            board: board.into(),
            menu: menu.into(),
            start: start.into(),
            target_pct_pot: 0.3,
            max_rounds: MAX_ROUNDS,
            secs,
            rounds,
            final_exploit_pct_pot,
            executor: Executor::Cuda,
            gpu_confirmed: true,
            gpu_detail: Some(
                "CUDA (CUDA, 16-bit arenas, 18.40 GB on the GPU; VRAM 28000/32000 MB free)".into(),
            ),
            first_pass_requested,
            first_pass_executed: first_pass_requested,
            regret_transfer_via_cpu: first_pass_requested,
        }
    }

    fn assert_street_eq(a: &StreetSizing, b: &StreetSizing) {
        assert_eq!(a.bet, b.bet);
        assert_eq!(a.raise, b.raise);
        assert_eq!(a.donk, b.donk);
    }

    fn assert_player_streets_eq(a: &[StreetSizing; 3], b: &[StreetSizing; 3]) {
        for street in 0..3 {
            assert_street_eq(&a[street], &b[street]);
        }
    }

    fn first_chance_child(tree: &MwTree, node_idx: u32) -> u32 {
        let node = &tree.nodes[node_idx as usize];
        assert_eq!(node.kind, KIND_CHANCE);
        (0..52)
            .map(|c| tree.child(node, c))
            .find(|&child| child != u32::MAX)
            .expect("chance node has at least one live card")
    }

    #[test]
    fn comparison_eligibility_menu_differs_only_at_p0_flop_open() {
        assert_eq!(MwMenu::parse("lean3-v1").unwrap(), MwMenu::Lean3V1);
        assert_eq!(
            MwMenu::parse("lean3-v1+p0f75").unwrap(),
            MwMenu::Lean3V1P0Flop75
        );
        assert!(MwMenu::parse("unknown-menu").is_err());

        // Existing ranges R0-R2 stay non-empty and unchanged.
        assert!(!R0.is_empty() && !R1.is_empty() && !R2.is_empty());

        let prod = datagen3::menu_tree3(9.0, 97.0, RAKE_PCT3, RAKE_CAP_BB3);
        let base = MwMenu::Lean3V1.tree(9.0, 97.0);
        let variant = MwMenu::Lean3V1P0Flop75.tree(9.0, 97.0);

        // Production menu_tree3 is untouched and matches lean3-v1.
        assert_eq!(prod.sizing[0][0].bet, vec![BetSize::PotPct(33.0)]);
        assert_eq!(base.starting_pot, prod.starting_pot);
        assert_eq!(base.stacks, prod.stacks);
        assert_eq!(base.rake_pct, prod.rake_pct);
        assert_eq!(base.rake_cap, prod.rake_cap);
        assert_eq!(base.allin_threshold, prod.allin_threshold);
        assert_eq!(base.add_allin, prod.add_allin);
        assert_eq!(base.max_raises, prod.max_raises);
        assert_eq!(base.icm.is_none(), prod.icm.is_none());
        for player in 0..3 {
            assert_player_streets_eq(&base.sizing[player], &prod.sizing[player]);
        }

        // Variant adds 75% next to 33% ONLY for player 0 on flop.
        assert_eq!(
            variant.sizing[0][0].bet,
            vec![BetSize::PotPct(33.0), BetSize::PotPct(75.0)]
        );
        assert_eq!(variant.sizing[0][0].raise, base.sizing[0][0].raise);
        assert_eq!(variant.sizing[0][0].donk, base.sizing[0][0].donk);
        assert_street_eq(&variant.sizing[0][1], &base.sizing[0][1]);
        assert_street_eq(&variant.sizing[0][2], &base.sizing[0][2]);
        assert_player_streets_eq(&variant.sizing[1], &base.sizing[1]);
        assert_player_streets_eq(&variant.sizing[2], &base.sizing[2]);
        assert_eq!(variant.starting_pot, base.starting_pot);
        assert_eq!(variant.stacks, base.stacks);
        assert_eq!(variant.rake_pct, base.rake_pct);
        assert_eq!(variant.rake_cap, base.rake_cap);
        assert_eq!(variant.allin_threshold, base.allin_threshold);
        assert_eq!(variant.add_allin, base.add_allin);
        assert_eq!(variant.max_raises, base.max_raises);
        assert!(variant.icm.is_none());

        // Target flops parse as valid 3-card boards.
        for board_str in ["Ks9d4c", "Td9d6h"] {
            let cards = parse_cards(board_str).unwrap();
            assert_eq!(cards.len(), 3);
        }

        // Verify actual built MwTree actions across flop, turn and river.
        // Mask all but two live cards (2c, 3d) so chance expansion stays tiny
        // while keeping the exact 3-street action structure of both configs.
        let live_cards = parse_cards("2c3d").unwrap();
        let live_mask = live_cards.iter().fold(0u64, |m, &c| m | card_mask(c));
        let compact_board_mask = ((1u64 << 52) - 1) & !live_mask;
        {
            let board_str = "compact-3street";
            let base_tree =
                MwTreeBuilder::build(&base, compact_board_mask, 0, [1, 1, 1], None).unwrap();
            let var_tree =
                MwTreeBuilder::build(&variant, compact_board_mask, 0, [1, 1, 1], None).unwrap();

            // Root (player 0 on flop): base has [Check, Bet(33%)], variant adds Bet(75%).
            let base_root = &base_tree.nodes[0];
            let var_root = &var_tree.nodes[0];
            assert_eq!(base_root.kind, KIND_ACTION);
            assert_eq!(base_root.player, 0);
            assert_eq!(base_root.street, 0);
            assert_eq!(var_root.player, 0);
            assert_eq!(var_root.street, 0);

            let base_acts = base_tree.node_actions(base_root);
            let var_acts = var_tree.node_actions(var_root);
            assert_eq!(base_acts.len(), 2);
            assert_eq!(var_acts.len(), 3);
            assert!(matches!(base_acts[0], Action::Check));
            assert!(matches!(var_acts[0], Action::Check));
            match (base_acts[1], var_acts[1], var_acts[2]) {
                (Action::Bet(b33), Action::Bet(v33), Action::Bet(v75)) => {
                    assert!((b33 - 29.7).abs() < 1e-6);
                    assert!((v33 - 29.7).abs() < 1e-6);
                    assert!((v75 - 67.5).abs() < 1e-6);
                }
                other => panic!("unexpected flop root actions on {board_str}: {other:?}"),
            }

            // After P0 Check -> P1 flop opening must stay identical (33% only).
            let base_p1_idx = base_tree.child(base_root, 0);
            let var_p1_idx = var_tree.child(var_root, 0);
            assert_eq!(base_tree.nodes[base_p1_idx as usize].player, 1);
            assert_eq!(
                base_tree.node_actions(&base_tree.nodes[base_p1_idx as usize]),
                var_tree.node_actions(&var_tree.nodes[var_p1_idx as usize])
            );

            // After P0 Check, P1 Check -> P2 flop opening must stay identical (33% only).
            let base_p2_idx = base_tree.child(&base_tree.nodes[base_p1_idx as usize], 0);
            let var_p2_idx = var_tree.child(&var_tree.nodes[var_p1_idx as usize], 0);
            assert_eq!(base_tree.nodes[base_p2_idx as usize].player, 2);
            assert_eq!(
                base_tree.node_actions(&base_tree.nodes[base_p2_idx as usize]),
                var_tree.node_actions(&var_tree.nodes[var_p2_idx as usize])
            );

            // After Check-Check-Check -> turn chance -> P0 turn opening must stay identical (75% only).
            let base_turn_chance = base_tree.child(&base_tree.nodes[base_p2_idx as usize], 0);
            let var_turn_chance = var_tree.child(&var_tree.nodes[var_p2_idx as usize], 0);
            let base_turn_p0 = first_chance_child(&base_tree, base_turn_chance);
            let var_turn_p0 = first_chance_child(&var_tree, var_turn_chance);
            assert_eq!(base_tree.nodes[base_turn_p0 as usize].street, 1);
            assert_eq!(base_tree.nodes[base_turn_p0 as usize].player, 0);
            assert_eq!(
                base_tree.node_actions(&base_tree.nodes[base_turn_p0 as usize]),
                var_tree.node_actions(&var_tree.nodes[var_turn_p0 as usize])
            );

            // After turn Check-Check-Check -> river chance -> P0 river opening stays identical (75% only).
            let base_turn_p1 = base_tree.child(&base_tree.nodes[base_turn_p0 as usize], 0);
            let var_turn_p1 = var_tree.child(&var_tree.nodes[var_turn_p0 as usize], 0);
            let base_turn_p2 = base_tree.child(&base_tree.nodes[base_turn_p1 as usize], 0);
            let var_turn_p2 = var_tree.child(&var_tree.nodes[var_turn_p1 as usize], 0);
            let base_river_chance = base_tree.child(&base_tree.nodes[base_turn_p2 as usize], 0);
            let var_river_chance = var_tree.child(&var_tree.nodes[var_turn_p2 as usize], 0);
            let base_river_p0 = first_chance_child(&base_tree, base_river_chance);
            let var_river_p0 = first_chance_child(&var_tree, var_river_chance);
            assert_eq!(base_tree.nodes[base_river_p0 as usize].street, 2);
            assert_eq!(base_tree.nodes[base_river_p0 as usize].player, 0);
            assert_eq!(
                base_tree.node_actions(&base_tree.nodes[base_river_p0 as usize]),
                var_tree.node_actions(&var_tree.nodes[var_river_p0 as usize])
            );
        }
    }

    #[test]
    fn comparison_eligibility_excludes_non_cuda_unconfirmed_missing_fp_and_limit() {
        // confirm_cuda_solver checks VRAM, non-zero device bytes, and description.
        assert!(confirm_cuda_solver(
            Some((24000, 32000)),
            "CUDA, 16-bit arenas, 12.50 GB on the GPU",
            12_500_000_000,
            true
        )
        .is_some());
        assert!(confirm_cuda_solver(None, "CUDA, 16-bit arenas", 1024, true).is_none());
        assert!(confirm_cuda_solver(Some((0, 0)), "CUDA, 16-bit arenas", 1024, true).is_none());
        assert!(confirm_cuda_solver(Some((1000, 2000)), "CUDA, 16-bit arenas", 0, true).is_none());
        assert!(confirm_cuda_solver(Some((1000, 2000)), "Metal, 16-bit", 1024, true).is_none());
        assert!(confirm_cuda_solver(Some((1000, 2000)), "   ", 1024, false).is_none());

        // Valid confirmed CUDA cold solve hitting target right at MAX_ROUNDS.
        let valid_cold =
            synthetic_record("Ks9d4c", "lean3-v1", "today", 230.0, MAX_ROUNDS, 0.3, false);
        assert_eq!(check_eligibility(&valid_cold), Ok(()));

        // Valid confirmed CUDA FirstPass solve with standard CPU regret transfer.
        let valid_fp =
            synthetic_record("Ks9d4c", "lean3-v1", "100:16:16:20", 180.0, 220, 0.29, true);
        assert!(valid_fp.regret_transfer_via_cpu);
        assert_eq!(check_eligibility(&valid_fp), Ok(()));

        // Excluded: CPU traversal.
        let mut cpu = valid_cold.clone();
        cpu.executor = Executor::Cpu;
        assert_eq!(check_eligibility(&cpu), Err(ExclusionReason::CpuTraversal));

        // Excluded: Metal or unknown executor (must not substitute for CUDA).
        let mut metal = valid_cold.clone();
        metal.executor = Executor::Metal;
        assert_eq!(
            check_eligibility(&metal),
            Err(ExclusionReason::NonCudaExecutor)
        );
        let mut unknown = valid_cold.clone();
        unknown.executor = Executor::Unknown;
        assert_eq!(
            check_eligibility(&unknown),
            Err(ExclusionReason::NonCudaExecutor)
        );

        // Excluded: missing GPU confirmation or empty detail.
        let mut unconfirmed = valid_cold.clone();
        unconfirmed.gpu_confirmed = false;
        assert_eq!(
            check_eligibility(&unconfirmed),
            Err(ExclusionReason::MissingGpuConfirmation)
        );
        let mut empty_detail = valid_cold.clone();
        empty_detail.gpu_detail = Some("   ".into());
        assert_eq!(
            check_eligibility(&empty_detail),
            Err(ExclusionReason::MissingGpuConfirmation)
        );

        // Excluded: requested FirstPass did not execute.
        let mut missed_fp = valid_fp.clone();
        missed_fp.first_pass_executed = false;
        assert_eq!(
            check_eligibility(&missed_fp),
            Err(ExclusionReason::FirstPassNotExecuted)
        );

        // Excluded: stopped at MAX_ROUNDS without reaching target, or non-finite gap.
        let mut hit_limit = valid_cold.clone();
        hit_limit.final_exploit_pct_pot = 0.31;
        assert_eq!(
            check_eligibility(&hit_limit),
            Err(ExclusionReason::TargetNotReached)
        );
        let mut nan_gap = valid_cold.clone();
        nan_gap.final_exploit_pct_pot = f64::NAN;
        assert_eq!(
            check_eligibility(&nan_gap),
            Err(ExclusionReason::TargetNotReached)
        );
        let mut over_limit = valid_cold;
        over_limit.rounds = MAX_ROUNDS + 10;
        assert_eq!(
            check_eligibility(&over_limit),
            Err(ExclusionReason::TargetNotReached)
        );

        // Warm-up gate must reject failed FirstPass, unconfirmed GPU, unmet target, or zero rounds.
        let warmup_ok = synthetic_record("Ks9d4c2h", "lean3-v1", "2:0:16:20", 1.2, 10, 0.25, true);
        assert_eq!(verify_warmup(&warmup_ok), Ok(()));

        let mut warmup_fp_failed = warmup_ok.clone();
        warmup_fp_failed.gpu_confirmed = false;
        warmup_fp_failed.gpu_detail = None;
        warmup_fp_failed.first_pass_executed = false;
        warmup_fp_failed.rounds = 0;
        warmup_fp_failed.final_exploit_pct_pot = f64::INFINITY;
        assert!(verify_warmup(&warmup_fp_failed).is_err());

        let mut warmup_missed_fp_with_vram = warmup_ok.clone();
        warmup_missed_fp_with_vram.first_pass_executed = false;
        assert!(verify_warmup(&warmup_missed_fp_with_vram).is_err());

        let mut warmup_zero_rounds = warmup_ok.clone();
        warmup_zero_rounds.rounds = 0;
        assert!(verify_warmup(&warmup_zero_rounds).is_err());

        let mut warmup_missed_target = warmup_ok;
        warmup_missed_target.final_exploit_pct_pot = 6.0;
        assert!(verify_warmup(&warmup_missed_target).is_err());
    }

    #[test]
    fn comparison_eligibility_totals_and_pairs_ignore_excluded_runs() {
        let boards = vec!["Ks9d4c".to_string(), "Td9d6h".to_string()];
        let menus = vec!["lean3-v1".to_string(), "lean3-v1+p0f75".to_string()];
        let starts = vec!["today".to_string(), "100:16:16:20".to_string()];

        let mut td_base_fp =
            synthetic_record("Td9d6h", "lean3-v1", "100:16:16:20", 90.0, 210, 0.28, true);
        td_base_fp.first_pass_executed = false;

        let td_var_cold = synthetic_record(
            "Td9d6h",
            "lean3-v1+p0f75",
            "today",
            500.0,
            MAX_ROUNDS,
            0.42,
            false,
        );

        let mut td_var_fp = synthetic_record(
            "Td9d6h",
            "lean3-v1+p0f75",
            "100:16:16:20",
            180.0,
            260,
            0.29,
            true,
        );
        td_var_fp.gpu_confirmed = false;

        let records = vec![
            // Ks9d4c: all four runs valid confirmed CUDA.
            synthetic_record("Ks9d4c", "lean3-v1", "today", 200.0, 320, 0.29, false),
            synthetic_record("Ks9d4c", "lean3-v1", "100:16:16:20", 150.0, 210, 0.28, true),
            synthetic_record("Ks9d4c", "lean3-v1+p0f75", "today", 260.0, 340, 0.30, false),
            synthetic_record(
                "Ks9d4c",
                "lean3-v1+p0f75",
                "100:16:16:20",
                195.0,
                230,
                0.27,
                true,
            ),
            // Td9d6h: only (lean3-v1, today) is valid; other three fail distinct gates.
            synthetic_record("Td9d6h", "lean3-v1", "today", 120.0, 280, 0.29, false),
            td_base_fp,
            td_var_cold,
            td_var_fp,
        ];

        // Totals must never sum excluded runs (500 s, 90 s, 180 s).
        let summaries = summarize_by_start(&records, &starts);
        assert_eq!(summaries.len(), 2);
        assert_eq!(summaries[0].start, "today");
        assert_eq!(summaries[0].included, 3);
        assert_eq!(summaries[0].excluded, 1);
        assert!((summaries[0].eligible_secs - (200.0 + 260.0 + 120.0)).abs() < 1e-9);
        assert_eq!(summaries[0].eligible_rounds, 320 + 340 + 280);

        assert_eq!(summaries[1].start, "100:16:16:20");
        assert_eq!(summaries[1].included, 2);
        assert_eq!(summaries[1].excluded, 2);
        assert!((summaries[1].eligible_secs - (150.0 + 195.0)).abs() < 1e-9);
        assert_eq!(summaries[1].eligible_rounds, 210 + 230);

        // Pairwise menu comparisons (fixed board + start): 2 complete on Ks9d4c, 2 incomplete on Td9d6h.
        let menu_pairs =
            compare_menu_pairs(&records, &boards, &starts, "lean3-v1", "lean3-v1+p0f75");
        assert_eq!(menu_pairs.len(), 4);
        match &menu_pairs[0].status {
            PairStatus::Complete {
                baseline_secs,
                candidate_secs,
                delta_secs,
                ratio,
                pct_change,
            } => {
                assert_eq!(*baseline_secs, 200.0);
                assert_eq!(*candidate_secs, 260.0);
                assert!((delta_secs - 60.0).abs() < 1e-9);
                assert!((ratio - 1.3).abs() < 1e-9);
                assert!((pct_change - 30.0).abs() < 1e-9);
            }
            other => panic!("expected complete pair for Ks9d4c today, got {other:?}"),
        }
        assert!(matches!(menu_pairs[1].status, PairStatus::Complete { .. }));
        assert_eq!(
            menu_pairs[2].status,
            PairStatus::Incomplete {
                baseline_issue: None,
                candidate_issue: Some(PairIssue::Excluded(ExclusionReason::TargetNotReached)),
            }
        );
        assert_eq!(
            menu_pairs[3].status,
            PairStatus::Incomplete {
                baseline_issue: Some(PairIssue::Excluded(ExclusionReason::FirstPassNotExecuted)),
                candidate_issue: Some(PairIssue::Excluded(ExclusionReason::MissingGpuConfirmation)),
            }
        );

        // Pairwise start comparisons (fixed board + menu): 2 complete on Ks9d4c, 2 incomplete on Td9d6h.
        let start_pairs = compare_start_pairs(&records, &boards, &menus, "today", "100:16:16:20");
        assert_eq!(start_pairs.len(), 4);
        match &start_pairs[0].status {
            PairStatus::Complete {
                baseline_secs,
                candidate_secs,
                delta_secs,
                ratio,
                pct_change,
            } => {
                assert_eq!(*baseline_secs, 200.0);
                assert_eq!(*candidate_secs, 150.0);
                assert!((delta_secs + 50.0).abs() < 1e-9);
                assert!((ratio - 0.75).abs() < 1e-9);
                assert!((pct_change + 25.0).abs() < 1e-9);
            }
            other => panic!("expected complete pair for Ks9d4c lean3-v1, got {other:?}"),
        }
        assert!(matches!(start_pairs[1].status, PairStatus::Complete { .. }));
        assert_eq!(
            start_pairs[2].status,
            PairStatus::Incomplete {
                baseline_issue: None,
                candidate_issue: Some(PairIssue::Excluded(ExclusionReason::FirstPassNotExecuted)),
            }
        );
        assert_eq!(
            start_pairs[3].status,
            PairStatus::Incomplete {
                baseline_issue: Some(PairIssue::Excluded(ExclusionReason::TargetNotReached)),
                candidate_issue: Some(PairIssue::Excluded(ExclusionReason::MissingGpuConfirmation)),
            }
        );

        // Missing record in a pair is reported as PairIssue::Missing.
        let partial_pairs = compare_menu_pairs(
            &records[..1],
            &["Ks9d4c".to_string()],
            &["today".to_string()],
            "lean3-v1",
            "lean3-v1+p0f75",
        );
        assert_eq!(
            partial_pairs[0].status,
            PairStatus::Incomplete {
                baseline_issue: None,
                candidate_issue: Some(PairIssue::Missing),
            }
        );
    }
}
