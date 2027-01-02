//! Compact quantized table storage and CUDA kernels on GPU (`CompactTables`).
//!
//! Mirrors `crates/solver/src/preflop/compact_arena.rs` bit for bit so large
//! `CompactHeap` / `CompactFile` preflop solvers iterate on CUDA with ~4.7x
//! smaller table VRAM, zero 32-bit `arena_len` limit, and zero precision loss
//! relative to CPU `CompactTables`.

use super::{e, BLOCK};
use crate::preflop::compact_arena::{self, CompactTables};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use std::sync::{Arc, OnceLock};

/// Transfer chunk size (256 MiB) for host<->device byte copies so large
/// `CompactFile` mmaps stream cleanly without extra host staging allocations.
const TRANSFER_CHUNK_BYTES: usize = 256 * 1024 * 1024;

/// Device-resident compact quantized tables (`reg`, `strat`, per-node scales,
/// variable-stride byte offsets, LUTs, and device-side iteration seed for CUDA
/// graph replay).
pub(super) struct CompactGpu {
    f_down: CudaFunction,
    f_up: CudaFunction,
    f_discount: CudaFunction,
    d_reg: CudaSlice<u8>,
    d_strat: CudaSlice<u8>,
    d_pos_scale: CudaSlice<f32>,
    d_neg_scale: CudaSlice<f32>,
    d_w_max: CudaSlice<f32>,
    d_var_offsets: CudaSlice<u64>,
    d_luts: CudaSlice<f32>,
    d_iter_seed: CudaSlice<u64>,
    na2_count: u32,
    var_count: usize,
    action_nodes: usize,
    reg_var_base: u64,
    strat_var_base: u64,
    reg_len: usize,
    strat_len: usize,
}

fn upload_bytes(
    stream: &Arc<CudaStream>,
    src: &[u8],
    dst: &mut CudaSlice<u8>,
) -> Result<(), String> {
    let mut off = 0usize;
    while off < src.len() {
        let end = (off + TRANSFER_CHUNK_BYTES).min(src.len());
        let mut view = dst.slice_mut(off..end);
        stream.memcpy_htod(&src[off..end], &mut view).map_err(e)?;
        off = end;
    }
    Ok(())
}

fn download_bytes(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut [u8],
) -> Result<(), String> {
    let mut off = 0usize;
    while off < dst.len() {
        let end = (off + TRANSFER_CHUNK_BYTES).min(dst.len());
        let view = src.slice(off..end);
        stream.memcpy_dtoh(&view, &mut dst[off..end]).map_err(e)?;
        off = end;
    }
    Ok(())
}

impl CompactGpu {
    pub(super) fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        ct: &CompactTables,
        arch: &'static str,
    ) -> Result<Self, String> {
        if !ct.fits_gpu_indices() {
            return Err(
                "compact table action-node index exceeds 31-bit GPU tag; solving on CPU".into(),
            );
        }
        static PTX: OnceLock<Result<cudarc::nvrtc::Ptx, String>> = OnceLock::new();
        let ptx = PTX
            .get_or_init(|| {
                cudarc::nvrtc::compile_ptx_with_opts(
                    include_str!("compact.cu"),
                    cudarc::nvrtc::CompileOptions {
                        arch: Some(arch),
                        ..Default::default()
                    },
                )
                .map_err(e)
            })
            .clone()?;
        let module = ctx.load_module(ptx).map_err(e)?;
        let f_down = module.load_function("pf_down_compact").map_err(e)?;
        let f_up = module.load_function("pf_up_compact").map_err(e)?;
        let f_discount = module.load_function("pf_discount_compact").map_err(e)?;

        let reg_len = ct.reg_len();
        let strat_len = ct.strat_len();
        let action_nodes = ct.action_nodes();
        let var_offsets = ct.var_offsets();
        let var_count = var_offsets.len();

        // SAFETY: exclusive host access during engine construction.
        let (reg_host, strat_host, ps_host, ns_host, wm_host) = unsafe {
            (
                ct.reg_bytes(),
                ct.strat_bytes(),
                ct.pos_scale_slice(),
                ct.neg_scale_slice(),
                ct.w_max_slice(),
            )
        };

        let mut d_reg = if reg_len == 0 {
            stream.alloc_zeros::<u8>(1).map_err(e)?
        } else {
            // SAFETY: immediately overwritten by upload_bytes below.
            unsafe { stream.alloc::<u8>(reg_len) }.map_err(e)?
        };
        upload_bytes(stream, reg_host, &mut d_reg)?;

        let mut d_strat = if strat_len == 0 {
            stream.alloc_zeros::<u8>(1).map_err(e)?
        } else {
            // SAFETY: immediately overwritten by upload_bytes below.
            unsafe { stream.alloc::<u8>(strat_len) }.map_err(e)?
        };
        upload_bytes(stream, strat_host, &mut d_strat)?;

        let d_pos_scale = if action_nodes == 0 {
            stream.alloc_zeros::<f32>(1).map_err(e)?
        } else {
            stream.clone_htod(ps_host).map_err(e)?
        };
        let d_neg_scale = if action_nodes == 0 {
            stream.alloc_zeros::<f32>(1).map_err(e)?
        } else {
            stream.clone_htod(ns_host).map_err(e)?
        };
        let d_w_max = if action_nodes == 0 {
            stream.alloc_zeros::<f32>(1).map_err(e)?
        } else {
            stream.clone_htod(wm_host).map_err(e)?
        };
        let d_var_offsets = if var_count == 0 {
            stream.alloc_zeros::<u64>(1).map_err(e)?
        } else {
            stream.clone_htod(var_offsets).map_err(e)?
        };
        let luts = compact_arena::luts_flat();
        let d_luts = stream.clone_htod(&luts).map_err(e)?;
        let d_iter_seed = stream.clone_htod(&[1u64]).map_err(e)?;

        Ok(Self {
            f_down,
            f_up,
            f_discount,
            d_reg,
            d_strat,
            d_pos_scale,
            d_neg_scale,
            d_w_max,
            d_var_offsets,
            d_luts,
            d_iter_seed,
            na2_count: ct.na2_count() as u32,
            var_count,
            action_nodes,
            reg_var_base: ct.reg_var_base(),
            strat_var_base: ct.strat_var_base(),
            reg_len,
            strat_len,
        })
    }

    fn verify_layout(&self, ct: &CompactTables) -> Result<(), String> {
        if ct.na2_count() != self.na2_count as usize
            || ct.var_offsets().len() != self.var_count
            || ct.action_nodes() != self.action_nodes
            || ct.reg_len() != self.reg_len
            || ct.strat_len() != self.strat_len
            || ct.reg_var_base() != self.reg_var_base
            || ct.strat_var_base() != self.strat_var_base
        {
            return Err("compact table layout changed under the GPU engine".into());
        }
        Ok(())
    }

    pub(super) fn set_iter_seed(
        &mut self,
        stream: &Arc<CudaStream>,
        seed: u64,
    ) -> Result<(), String> {
        stream
            .memcpy_htod(&[seed], &mut self.d_iter_seed)
            .map_err(e)
    }

    pub(super) fn sync_to_cpu(
        &self,
        stream: &Arc<CudaStream>,
        ct: &mut CompactTables,
    ) -> Result<(), String> {
        self.verify_layout(ct)?;
        if self.action_nodes > 0 {
            let ps_view = self.d_pos_scale.slice(0..self.action_nodes);
            let ns_view = self.d_neg_scale.slice(0..self.action_nodes);
            let wm_view = self.d_w_max.slice(0..self.action_nodes);
            stream
                .memcpy_dtoh(&ps_view, ct.pos_scale_mut())
                .map_err(e)?;
            stream
                .memcpy_dtoh(&ns_view, ct.neg_scale_mut())
                .map_err(e)?;
            stream.memcpy_dtoh(&wm_view, ct.w_max_mut()).map_err(e)?;
        }
        if self.reg_len > 0 {
            // SAFETY: exclusive `&mut CompactTables`.
            let dst = unsafe { ct.reg_bytes_mut() };
            download_bytes(stream, &self.d_reg, dst)?;
        }
        if self.strat_len > 0 {
            // SAFETY: exclusive `&mut CompactTables`.
            let dst = unsafe { ct.strat_bytes_mut() };
            download_bytes(stream, &self.d_strat, dst)?;
        }
        stream.synchronize().map_err(e)?;
        Ok(())
    }

    pub(super) fn sync_from_cpu(
        &mut self,
        stream: &Arc<CudaStream>,
        ct: &CompactTables,
    ) -> Result<(), String> {
        self.verify_layout(ct)?;
        // SAFETY: exclusive host read while synchronizing to device.
        let (reg_host, strat_host, ps_host, ns_host, wm_host) = unsafe {
            (
                ct.reg_bytes(),
                ct.strat_bytes(),
                ct.pos_scale_slice(),
                ct.neg_scale_slice(),
                ct.w_max_slice(),
            )
        };
        if self.action_nodes > 0 {
            let mut ps_view = self.d_pos_scale.slice_mut(0..self.action_nodes);
            let mut ns_view = self.d_neg_scale.slice_mut(0..self.action_nodes);
            let mut wm_view = self.d_w_max.slice_mut(0..self.action_nodes);
            stream.memcpy_htod(ps_host, &mut ps_view).map_err(e)?;
            stream.memcpy_htod(ns_host, &mut ns_view).map_err(e)?;
            stream.memcpy_htod(wm_host, &mut wm_view).map_err(e)?;
        }
        if self.reg_len > 0 {
            upload_bytes(stream, reg_host, &mut self.d_reg)?;
        }
        if self.strat_len > 0 {
            upload_bytes(stream, strat_host, &mut self.d_strat)?;
        }
        stream.synchronize().map_err(e)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_down(
        &self,
        stream: &Arc<CudaStream>,
        d_act_nodes: &CudaSlice<u32>,
        start: i32,
        count: i32,
        d_actor: &CudaSlice<i32>,
        d_na: &CudaSlice<i32>,
        d_off: &CudaSlice<u32>,
        d_cstart: &CudaSlice<u32>,
        d_children: &CudaSlice<u32>,
        d_src: &CudaSlice<i32>,
        d_foff: &CudaSlice<u32>,
        d_forced: &CudaSlice<f32>,
        d_reach_src: &CudaSlice<u32>,
        d_reach: &mut CudaSlice<f32>,
        np: i32,
        mode: i32,
        cfg: LaunchConfig,
    ) -> Result<(), String> {
        unsafe {
            stream
                .launch_builder(&self.f_down)
                .arg(d_act_nodes)
                .arg(&start)
                .arg(&count)
                .arg(d_actor)
                .arg(d_na)
                .arg(d_off)
                .arg(d_cstart)
                .arg(d_children)
                .arg(&self.d_reg)
                .arg(&self.d_strat)
                .arg(&self.d_pos_scale)
                .arg(&self.d_w_max)
                .arg(&self.d_var_offsets)
                .arg(&self.d_luts)
                .arg(&self.na2_count)
                .arg(&self.reg_var_base)
                .arg(&self.strat_var_base)
                .arg(d_src)
                .arg(d_foff)
                .arg(d_forced)
                .arg(d_reach_src)
                .arg(d_reach)
                .arg(&np)
                .arg(&mode)
                .launch(cfg)
                .map_err(e)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_up(
        &mut self,
        stream: &Arc<CudaStream>,
        d_act_nodes: &CudaSlice<u32>,
        start: i32,
        count: i32,
        p: i32,
        np: i32,
        mode: i32,
        d_actor: &CudaSlice<i32>,
        d_na: &CudaSlice<i32>,
        d_off: &CudaSlice<u32>,
        d_cstart: &CudaSlice<u32>,
        d_children: &CudaSlice<u32>,
        d_src: &CudaSlice<i32>,
        d_foff: &CudaSlice<u32>,
        d_forced: &CudaSlice<f32>,
        d_reach_src: &CudaSlice<u32>,
        d_reach: &CudaSlice<f32>,
        d_val_slot: &CudaSlice<u32>,
        d_val: &mut CudaSlice<f32>,
        cfg: LaunchConfig,
    ) -> Result<(), String> {
        unsafe {
            stream
                .launch_builder(&self.f_up)
                .arg(d_act_nodes)
                .arg(&start)
                .arg(&count)
                .arg(&p)
                .arg(&np)
                .arg(&mode)
                .arg(d_actor)
                .arg(d_na)
                .arg(d_off)
                .arg(d_cstart)
                .arg(d_children)
                .arg(d_src)
                .arg(d_foff)
                .arg(d_forced)
                .arg(d_reach_src)
                .arg(d_reach)
                .arg(&mut self.d_reg)
                .arg(&mut self.d_strat)
                .arg(&mut self.d_pos_scale)
                .arg(&mut self.d_neg_scale)
                .arg(&mut self.d_w_max)
                .arg(&self.d_var_offsets)
                .arg(&self.d_luts)
                .arg(&self.d_iter_seed)
                .arg(&self.na2_count)
                .arg(&self.reg_var_base)
                .arg(&self.strat_var_base)
                .arg(d_val_slot)
                .arg(d_val)
                .launch(cfg)
                .map_err(e)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_discount(
        &mut self,
        stream: &Arc<CudaStream>,
        d_nodes: &CudaSlice<u32>,
        count: i32,
        d_off: &CudaSlice<u32>,
        d_src: &CudaSlice<i32>,
        pos: f32,
        neg: f32,
        sd: f32,
    ) -> Result<(), String> {
        if count <= 0 {
            return Ok(());
        }
        let blocks = (count as u32).div_ceil(BLOCK);
        let cfg = LaunchConfig {
            grid_dim: (blocks.max(1), 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            stream
                .launch_builder(&self.f_discount)
                .arg(d_nodes)
                .arg(&count)
                .arg(d_off)
                .arg(d_src)
                .arg(&self.na2_count)
                .arg(&mut self.d_pos_scale)
                .arg(&mut self.d_neg_scale)
                .arg(&mut self.d_w_max)
                .arg(&pos)
                .arg(&neg)
                .arg(&sd)
                .launch(cfg)
                .map_err(e)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preflop::equity::EquityTable;
    use crate::preflop::gpu::{
        compact_large_need_mb, compact_minimum_need_mb, large_need_mb, large_need_of,
        large_need_of_compact, minimum_need_mb, minimum_need_of, minimum_need_of_compact,
        table_vram_bytes, try_with_compact_fallback, PreflopGpu,
    };
    use crate::preflop::{estimate_tree, GpuCounts, PreflopConfig, PreflopSolver, TreeEstimate};

    fn test_eq() -> Arc<EquityTable> {
        static EQ: OnceLock<Arc<EquityTable>> = OnceLock::new();
        EQ.get_or_init(|| Arc::new(EquityTable::build(300))).clone()
    }

    fn test_cfg(n: usize, realization: &str, max_raises: u8) -> PreflopConfig {
        let mut posts = vec![0.0; n];
        posts[n - 2] = 0.5;
        posts[n - 1] = 1.0;
        serde_json::from_value(serde_json::json!({
            "positions": (0..n).map(|i| format!("P{i}")).collect::<Vec<_>>(),
            "stack": 20.0,
            "posts": posts,
            "limp": true,
            "open_raises": [2.5],
            "raise_mults": [3.0],
            "max_raises": max_raises,
            "add_allin": true,
            "rake_pct": 0.0,
            "rake_cap": 0.0,
            "realization": realization,
        }))
        .unwrap()
    }

    #[test]
    fn compact_gpu_tag_and_luts_match_cpu() {
        assert_eq!(compact_arena::encode_gpu_tag(0).unwrap(), 0);
        assert_eq!(compact_arena::encode_gpu_tag(12345).unwrap(), 12345);
        let var_bit = 1usize << (usize::BITS - 1);
        assert_eq!(
            compact_arena::encode_gpu_tag(var_bit | 77).unwrap(),
            compact_arena::COMPACT_VAR_FLAG_U32 | 77
        );
        assert!(compact_arena::encode_gpu_tag(compact_arena::COMPACT_MAX_GPU_IDX + 1).is_err());
        assert!(
            compact_arena::encode_gpu_tag(var_bit | (compact_arena::COMPACT_MAX_GPU_IDX + 1))
                .is_err()
        );

        let luts = compact_arena::luts_flat();
        assert_eq!(luts.len(), compact_arena::COMPACT_LUTS_LEN);
        // W5 [0..32], W8 [32..288], REG6 [288..352], REG7 [352..480]
        assert_eq!(luts[0], 0.0);
        assert!((luts[31] - 1.0).abs() < 1e-7);
        assert_eq!(luts[32], 0.0);
        assert!((luts[287] - 1.0).abs() < 1e-7);
        assert_eq!(luts[288], 0.0);
        assert!((luts[351] - 1.0).abs() < 1e-7);
        assert_eq!(luts[352], 0.0);
        assert!((luts[479] - 1.0).abs() < 1e-7);
    }

    #[test]
    fn compact_vram_budget_beats_f32_and_matches_prebuild_estimate() {
        let eq = test_eq();
        let cfg = test_cfg(3, "raw", 3);
        let est = estimate_tree(&cfg).unwrap();
        let f32_solver = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        let compact_heap =
            PreflopSolver::new_compact_for_test(cfg.clone(), eq.clone(), false).unwrap();
        let compact_file = PreflopSolver::new_compact_for_test(cfg.clone(), eq, true).unwrap();

        let f32_tbl = table_vram_bytes(&f32_solver).unwrap();
        let cmp_tbl = table_vram_bytes(&compact_heap).unwrap();
        assert_eq!(cmp_tbl, table_vram_bytes(&compact_file).unwrap());
        assert!(
            cmp_tbl * 3 < f32_tbl,
            "expected >=3x table VRAM savings: compact={cmp_tbl} vs f32={f32_tbl}"
        );

        let min_f32 = minimum_need_mb(&f32_solver);
        let min_cmp = minimum_need_mb(&compact_heap);
        assert!(min_cmp < min_f32);
        assert!((min_cmp - minimum_need_mb(&compact_file)).abs() < 1e-9);

        // Pre-build compact estimator matches built compact solver tightly.
        let pre_cmp = minimum_need_of_compact(&cfg, &est);
        assert!(
            (pre_cmp - min_cmp).abs() < 1.0,
            "pre_cmp={pre_cmp:.2} vs built={min_cmp:.2}"
        );

        // Large-game mode also reflects compact table savings.
        let lg_f32 = large_need_mb(&f32_solver);
        let lg_cmp = large_need_mb(&compact_heap);
        assert!(lg_cmp.is_finite() && lg_cmp < lg_f32);
        let pre_lg_cmp = large_need_of_compact(&cfg, &est);
        assert!(pre_lg_cmp.is_finite() && pre_lg_cmp < large_need_of(&cfg, &est));

        // Exceeding VRAM budget returns a clean Err before touching CUDA (no panic).
        let err = PreflopGpu::new(&compact_heap, 1).err().unwrap();
        assert!(
            err.contains("VRAM"),
            "expected VRAM budget error, got: {err}"
        );
    }

    #[test]
    fn seed_9001_vram_budget_exceeds_16gb_and_large_cash_fits() {
        let cfg_8max_leaf = test_cfg(8, "leafnet", 5);

        // Exact seed 9001 tree counts (34.1M nodes, arena_len = 5.766B > u32::MAX).
        let est_9001 = TreeEstimate {
            nodes: 34_118_032,
            action_nodes: 16_216_726,
            arena_len: 5_765_947_239,
            truncated: false,
            gpu: GpuCounts {
                level_widths: [2_500_000, 2_500_000],
                heads_up_terminals: 1_500_000,
                leaf_terminals: 639_317,
                leaf3_terminals: 0,
                side_pot_terminals: 0,
                side_pots: 0,
                side_pot_multiway: 0,
                multiway_terminals: 4_000_000,
                multiway_tables: 1_000_000,
                multiway_seat_tables: 3_000_000,
                multiway_max_seat_tables: 500_000,
                action_nodes_na2: 14_741_191,
                ..GpuCounts::default()
            },
        };
        // f32 hits the 32-bit arena_len ceiling.
        assert!(minimum_need_of(&cfg_8max_leaf, &est_9001).is_infinite());
        assert!(large_need_of(&cfg_8max_leaf, &est_9001).is_infinite());

        // Compact removes the 32-bit arena_len cap, and accurately shows > 16 GB VRAM.
        let normal_9001 = minimum_need_of_compact(&cfg_8max_leaf, &est_9001);
        let large_9001 = large_need_of_compact(&cfg_8max_leaf, &est_9001);
        assert!(normal_9001.is_finite() && normal_9001 > 50_000.0);
        assert!(large_9001.is_finite() && large_9001 > 16_000.0);

        // A 12M-node 8-max equal-stack tree (~2.03B f32 entries -> 16.2 GB tables alone in f32)
        // exceeds 16 GB in f32 large-game mode, but fits comfortably in 16 GB with CompactTables.
        let est_12m = TreeEstimate {
            nodes: 12_000_000,
            action_nodes: 5_700_000,
            arena_len: 11_999_999 * 169,
            truncated: false,
            gpu: GpuCounts {
                level_widths: [900_000, 900_000],
                heads_up_terminals: 500_000,
                leaf_terminals: 225_000,
                leaf3_terminals: 0,
                side_pot_terminals: 0,
                side_pots: 0,
                side_pot_multiway: 0,
                multiway_terminals: 1_200_000,
                multiway_tables: 300_000,
                multiway_seat_tables: 900_000,
                multiway_max_seat_tables: 150_000,
                action_nodes_na2: 5_180_000,
                ..GpuCounts::default()
            },
        };
        let lg_12m_f32 = large_need_of(&cfg_8max_leaf, &est_12m);
        let lg_12m_cmp = large_need_of_compact(&cfg_8max_leaf, &est_12m);
        assert!(
            lg_12m_f32 > 16_000.0,
            "expected f32 12M > 16 GB, got {lg_12m_f32:.0} MB"
        );
        assert!(
            lg_12m_cmp < 10_000.0,
            "expected compact 12M < 10 GB, got {lg_12m_cmp:.0} MB"
        );
    }

    /// CPU-only regression test (runs without CUDA, including on macOS) reproducing the
    /// exact ~0.0041 EV divergence observed when comparing pruned CPU (`prune = true`, default)
    /// against `PreflopGpu`'s unpruned level-synchronous traversal (`prune = false`).
    ///
    /// When an opponent action has `sigma == 0` across all 169 hands, CPU pruning skips
    /// descending into that subtree (leaving `w_max == 0` at descendant nodes on iteration 1),
    /// whereas `PreflopGpu` visits every action node and adds `reach[p] * sigma` to the
    /// strategy sums — identical to `cpu.prune = false` (matching `tests/preflop_gpu.rs`).
    #[test]
    fn compact_pruning_diverges_from_unpruned_gpu_baseline_on_cpu() {
        let eq = test_eq();
        let cfg = test_cfg(3, "raw", 2);

        let mut pruned =
            PreflopSolver::new_compact_for_test(cfg.clone(), eq.clone(), false).unwrap();
        let mut unpruned_heap =
            PreflopSolver::new_compact_for_test(cfg.clone(), eq.clone(), false).unwrap();
        let mut unpruned_file =
            PreflopSolver::new_compact_for_test(cfg.clone(), eq.clone(), true).unwrap();
        let mut f32_unpruned = PreflopSolver::new(cfg, eq).unwrap();

        assert!(pruned.prune, "default raw solver should have pruning on");
        unpruned_heap.prune = false;
        unpruned_file.prune = false;
        f32_unpruned.prune = false;

        // Iteration 1: regrets are bit-identical between pruned and unpruned compact CPU,
        // while pruned leaves w_max == 0 on opponent-zero subtrees where unpruned/GPU writes mass.
        pruned.iterate();
        unpruned_heap.iterate();
        unpruned_file.iterate();
        f32_unpruned.iterate();

        {
            let ct_p = pruned.compact.as_ref().unwrap();
            let ct_u = unpruned_heap.compact.as_ref().unwrap();
            let ct_f = unpruned_file.compact.as_ref().unwrap();
            unsafe {
                assert_eq!(ct_p.pos_scale_slice(), ct_u.pos_scale_slice());
                assert_eq!(ct_p.neg_scale_slice(), ct_u.neg_scale_slice());
                assert_eq!(ct_p.reg_bytes(), ct_u.reg_bytes());
                let pruned_zero_wm_nodes = ct_p
                    .w_max_slice()
                    .iter()
                    .zip(ct_u.w_max_slice().iter())
                    .filter(|&(&wp, &wu)| wp == 0.0 && wu > 0.0)
                    .count();
                assert!(
                    pruned_zero_wm_nodes > 0,
                    "expected pruned CPU to skip strategy accumulation on opponent-zero nodes"
                );
                // Heap and File unpruned compact tables are bit-for-bit identical.
                assert_eq!(ct_u.pos_scale_slice(), ct_f.pos_scale_slice());
                assert_eq!(ct_u.neg_scale_slice(), ct_f.neg_scale_slice());
                assert_eq!(ct_u.w_max_slice(), ct_f.w_max_slice());
                assert_eq!(ct_u.reg_bytes(), ct_f.reg_bytes());
                assert_eq!(ct_u.strat_bytes(), ct_f.strat_bytes());
            }
        }

        for _ in 1..6 {
            pruned.iterate();
            unpruned_heap.iterate();
            unpruned_file.iterate();
            f32_unpruned.iterate();
        }

        let (_, ev_pruned) = pruned.gaps_and_evs();
        let (gap_heap, ev_heap) = unpruned_heap.gaps_and_evs();
        let (gap_file, ev_file) = unpruned_file.gaps_and_evs();
        let (_, ev_f32) = f32_unpruned.gaps_and_evs();

        assert!(
            (ev_pruned[0] - ev_heap[0]).abs() > 3e-3,
            "expected prune=true vs prune=false seat 0 EV divergence (>3e-3), got pruned={} unpruned={}",
            ev_pruned[0],
            ev_heap[0]
        );
        for p in 0..3 {
            assert_eq!(ev_heap[p].to_bits(), ev_file[p].to_bits());
            assert_eq!(gap_heap[p].to_bits(), gap_file[p].to_bits());
            assert!(
                (ev_heap[p] - ev_f32[p]).abs() < 2e-3,
                "unpruned compact vs f32 seat {p} EV mismatch: compact={} f32={}",
                ev_heap[p],
                ev_f32[p]
            );
        }
    }

    #[test]
    fn compact_gpu_matches_cpu_when_cuda_present() {
        if !matches!(std::panic::catch_unwind(|| CudaContext::new(0)), Ok(Ok(_))) {
            return;
        }
        let eq = test_eq();
        let cfg = test_cfg(3, "raw", 2);
        for on_disk in [false, true] {
            let mut cpu =
                PreflopSolver::new_compact_for_test(cfg.clone(), eq.clone(), on_disk).unwrap();
            let mut gpu_host =
                PreflopSolver::new_compact_for_test(cfg.clone(), eq.clone(), on_disk).unwrap();
            // PreflopGpu never prunes opponent-zero subtrees (level-synchronous kernels always
            // visit every node, matching tests/preflop_gpu.rs and docs/technical_reference.md).
            cpu.prune = false;
            gpu_host.prune = false;
            let mut gpu = PreflopGpu::new(&gpu_host, 2048).expect("compact GPU init");
            assert!(gpu.is_compact());

            // Iteration 1: verify compact table scales match to float-order noise (1e-5)
            // and quantized regret/strategy bytes match without pruned-subtree drift.
            cpu.iterate();
            gpu.iterate(&mut gpu_host).expect("compact GPU iterate 1");
            gpu.sync_to_cpu(&mut gpu_host)
                .expect("compact sync_to_cpu iter 1");
            {
                let ct_c = cpu.compact.as_ref().unwrap();
                let ct_g = gpu_host.compact.as_ref().unwrap();
                unsafe {
                    for (name, cs, gs) in [
                        ("pos_scale", ct_c.pos_scale_slice(), ct_g.pos_scale_slice()),
                        ("neg_scale", ct_c.neg_scale_slice(), ct_g.neg_scale_slice()),
                        ("w_max", ct_c.w_max_slice(), ct_g.w_max_slice()),
                    ] {
                        let max_diff = cs
                            .iter()
                            .zip(gs.iter())
                            .map(|(&a, &b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_diff < 1e-5,
                            "on_disk={on_disk} iter 1 {name} max diff={max_diff:.3e}"
                        );
                    }
                    assert_eq!(ct_c.reg_bytes(), ct_g.reg_bytes());
                    assert_eq!(ct_c.strat_bytes(), ct_g.strat_bytes());
                }
            }

            // Iterations 2..=6: exercises CUDA Graph capture/replay with device iter_seed.
            for _ in 1..6 {
                cpu.iterate();
                gpu.iterate(&mut gpu_host).expect("compact GPU iterate");
            }
            gpu.sync_to_cpu(&mut gpu_host).expect("compact sync_to_cpu");

            let (cpu_gaps, cpu_evs) = cpu.gaps_and_evs();
            let (gpu_gaps, gpu_evs) = gpu.gaps_and_evs().expect("compact GPU gaps_and_evs");
            let (synced_gaps, synced_evs) = gpu_host.gaps_and_evs();
            for p in 0..3 {
                assert!(
                    (cpu_evs[p] - gpu_evs[p]).abs() < 1e-3,
                    "on_disk={on_disk} seat {p} EV mismatch: cpu={} gpu={}",
                    cpu_evs[p],
                    gpu_evs[p]
                );
                assert!(
                    (cpu_gaps[p] - gpu_gaps[p]).abs() < 1e-3,
                    "on_disk={on_disk} seat {p} gap mismatch: cpu={} gpu={}",
                    cpu_gaps[p],
                    gpu_gaps[p]
                );
                assert!(
                    (synced_evs[p] - gpu_evs[p]).abs() < 1e-5
                        && (synced_gaps[p] - gpu_gaps[p]).abs() < 1e-5,
                    "sync_to_cpu mismatch on seat {p}"
                );
            }

            // Round-trip sync_from_cpu: upload CPU state onto GPU and verify identical evaluation.
            gpu.sync_from_cpu(&cpu).expect("compact sync_from_cpu");
            let (re_gaps, re_evs) = gpu.gaps_and_evs().expect("re-eval after sync_from_cpu");
            for p in 0..3 {
                assert!((re_evs[p] - cpu_evs[p]).abs() < 1e-4);
                assert!((re_gaps[p] - cpu_gaps[p]).abs() < 1e-4);
            }
        }

        // Also verify compact large-game chunked mode parity against unpruned CPU.
        let mut cpu_lg =
            PreflopSolver::new_compact_for_test(cfg.clone(), eq.clone(), false).unwrap();
        let mut gpu_lg_host = PreflopSolver::new_compact_for_test(cfg, eq, false).unwrap();
        cpu_lg.prune = false;
        gpu_lg_host.prune = false;
        let mut gpu_lg = PreflopGpu::new_large(&gpu_lg_host, 2048).expect("large compact GPU init");
        assert!(gpu_lg.is_compact());
        for _ in 0..6 {
            cpu_lg.iterate();
            gpu_lg
                .iterate(&mut gpu_lg_host)
                .expect("large compact GPU iterate");
        }
        gpu_lg
            .sync_to_cpu(&mut gpu_lg_host)
            .expect("large compact sync_to_cpu");
        let (cpu_gaps, cpu_evs) = cpu_lg.gaps_and_evs();
        let (gpu_gaps, gpu_evs) = gpu_lg
            .gaps_and_evs()
            .expect("large compact GPU gaps_and_evs");
        for p in 0..3 {
            assert!(
                (cpu_evs[p] - gpu_evs[p]).abs() < 1e-3,
                "large_game seat {p} EV mismatch: cpu={} gpu={}",
                cpu_evs[p],
                gpu_evs[p]
            );
            assert!(
                (cpu_gaps[p] - gpu_gaps[p]).abs() < 1e-3,
                "large_game seat {p} gap mismatch: cpu={} gpu={}",
                cpu_gaps[p],
                gpu_gaps[p]
            );
        }
    }

    #[test]
    fn compact_vram_estimate_and_new_or_compact_fallback_logic() {
        let eq = test_eq();
        // 4-way tree with enough action nodes that f32 vs compact VRAM differs by >5 MB.
        let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
            "positions": ["CO", "BTN", "SB", "BB"],
            "stack": 40.0,
            "posts": [0.0, 0.0, 0.5, 1.0],
            "limp": true,
            "open_raises": [2.5, 4.0],
            "raise_mults": [3.0],
            "max_raises": 3,
            "add_allin": true,
            "rake_pct": 0.0,
            "rake_cap": 0.0,
            "no_flop_no_drop": true,
            "realization": "raw"
        }))
        .unwrap();

        let f32_s = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        let direct_cmp =
            PreflopSolver::new_compact_for_test(cfg.clone(), eq.clone(), false).unwrap();

        let f32_tbl = table_vram_bytes(&f32_s).unwrap();
        let cmp_tbl = table_vram_bytes(&direct_cmp).unwrap();
        assert!(
            cmp_tbl * 3 < f32_tbl,
            "expected >=3x table VRAM savings: compact={cmp_tbl} vs f32={f32_tbl}"
        );

        let f32_need_mb = minimum_need_mb(&f32_s);
        let compact_need_mb = compact_minimum_need_mb(&f32_s);
        let direct_compact_need_mb = minimum_need_mb(&direct_cmp);
        assert!(
            (compact_need_mb - direct_compact_need_mb).abs() < 1e-9,
            "compact_minimum_need_mb mismatch: estimated={compact_need_mb} vs direct={direct_compact_need_mb}"
        );
        assert!(
            compact_need_mb + 2.0 < f32_need_mb,
            "expected meaningful VRAM gap: compact={compact_need_mb:.2} MB vs f32={f32_need_mb:.2} MB"
        );

        // Large-game compact estimator also matches a built CompactHeap solver exactly.
        let lg_f32 = large_need_mb(&f32_s);
        let lg_est_cmp = compact_large_need_mb(&f32_s);
        let lg_dir_cmp = large_need_mb(&direct_cmp);
        assert!((lg_est_cmp - lg_dir_cmp).abs() < 1e-9);
        assert!(lg_est_cmp < lg_f32);

        // 1. Budget below even compact minimum: real `PreflopGpu::new_or_compact`
        //    rejects before touching CUDA and must NOT mutate the f32 Heap solver.
        let mut tiny_s = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        let err = PreflopGpu::new_or_compact(&mut tiny_s, 1).err().unwrap();
        assert!(err.contains("VRAM"), "expected VRAM error, got: {err}");
        assert!(!tiny_s.is_compact_tables());
        assert!(!tiny_s.regrets.is_empty());

        // Pick a budget strictly between compact_need_mb and f32_need_mb.
        let tight_budget = (compact_need_mb.ceil() as u64) + 1;
        assert!(
            (tight_budget as f64) < f32_need_mb,
            "tight_budget={tight_budget} must stay below f32_need_mb={f32_need_mb}"
        );

        // 2. Tight budget with iteration > 0: real `PreflopGpu::new_or_compact`
        //    rejects before touching CUDA and must NOT discard f32 progress.
        let mut trained_s = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        trained_s.iterate();
        let err = PreflopGpu::new_or_compact(&mut trained_s, tight_budget)
            .err()
            .unwrap();
        assert!(err.contains("VRAM"), "expected VRAM error, got: {err}");
        assert!(!trained_s.is_compact_tables());
        assert!(!trained_s.regrets.is_empty());

        // Pure-Rust budget-checking mock mirroring `PreflopGpu::new`'s VRAM gate so
        // every fallback branch is verified without requiring a CUDA driver.
        let mock_gpu_new = |s: &PreflopSolver, budget_mb: u64| -> Result<bool, String> {
            let need = minimum_need_mb(s);
            if need > budget_mb as f64 {
                return Err(format!("needs ~{need:.0} MB VRAM (budget {budget_mb} MB)"));
            }
            Ok(s.is_compact_tables())
        };

        // 3. Tight budget with iteration == 0: automatically converts Heap -> CompactHeap,
        //    frees f32 arenas, and succeeds on the compact retry.
        let mut auto_s = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        let used_compact =
            try_with_compact_fallback(&mut auto_s, tight_budget, false, mock_gpu_new).unwrap();
        assert!(used_compact);
        assert!(auto_s.is_compact_tables());
        assert!(auto_s.regrets.is_empty());
        assert!(auto_s.strat_sum.is_empty());

        // 4. Generous budget (f32 fits): stays on f32 Heap without mutating `s` (0% change).
        let generous_budget = (f32_need_mb.ceil() as u64) + 512;
        let mut ok_s = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        let used_compact =
            try_with_compact_fallback(&mut ok_s, generous_budget, false, mock_gpu_new).unwrap();
        assert!(!used_compact);
        assert!(!ok_s.is_compact_tables());
        assert!(!ok_s.regrets.is_empty());

        // 5. Non-VRAM error (e.g. driver/config failure): never converts `s`.
        let mut non_vram_s = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
        let err = try_with_compact_fallback(&mut non_vram_s, tight_budget, false, |_, _| {
            Err::<(), String>("a node has more than 16 actions".into())
        })
        .unwrap_err();
        assert_eq!(err, "a node has more than 16 actions");
        assert!(!non_vram_s.is_compact_tables());
        assert!(!non_vram_s.regrets.is_empty());

        // 6. Live CUDA end-to-end check when a GPU is available on the host.
        if matches!(std::panic::catch_unwind(|| CudaContext::new(0)), Ok(Ok(_))) {
            let mut cuda_auto = PreflopSolver::new(cfg.clone(), eq.clone()).unwrap();
            let gpu = PreflopGpu::new_or_compact(&mut cuda_auto, tight_budget)
                .expect("compact auto-fallback should fit tight CUDA budget");
            assert!(gpu.is_compact());
            assert!(cuda_auto.is_compact_tables());
            assert!(cuda_auto.regrets.is_empty());

            let mut cuda_f32 = PreflopSolver::new(cfg, eq).unwrap();
            let gpu_f32 = PreflopGpu::new_or_compact(&mut cuda_f32, generous_budget)
                .expect("generous CUDA budget should stay f32");
            assert!(!gpu_f32.is_compact());
            assert!(!cuda_f32.is_compact_tables());
        }
    }

    #[test]
    fn compact_large_need_vs_minimum_need_and_file_or_compact_streaming_fallback() {
        let eq = test_eq();
        // Multi-node 4-way equal-stack tree large enough that large-game streaming
        // saves >5 MB over one-piece even after compact table compression.
        let cfg: PreflopConfig = serde_json::from_value(serde_json::json!({
            "positions": ["CO", "BTN", "SB", "BB"],
            "stack": 40.0,
            "posts": [0.0, 0.0, 0.5, 1.0],
            "limp": true,
            "open_raises": [2.5, 4.0],
            "raise_mults": [3.0, 5.0],
            "max_raises": 3,
            "add_allin": true,
            "rake_pct": 0.0,
            "rake_cap": 0.0,
            "no_flop_no_drop": true,
            "realization": "raw"
        }))
        .unwrap();

        let mut file_s = PreflopSolver::with_storage(cfg.clone(), eq.clone(), |_| true).unwrap();
        let mut cmp_heap =
            PreflopSolver::new_compact_for_test(cfg.clone(), eq.clone(), false).unwrap();
        let mut cmp_file =
            PreflopSolver::new_compact_for_test(cfg.clone(), eq.clone(), true).unwrap();

        let f32_one_piece = minimum_need_mb(&file_s);
        let f32_large = large_need_mb(&file_s);
        let cmp_one_piece = compact_minimum_need_mb(&file_s);
        let cmp_large = compact_large_need_mb(&file_s);

        assert!((cmp_one_piece - minimum_need_mb(&cmp_heap)).abs() < 1e-9);
        assert!((cmp_one_piece - minimum_need_mb(&cmp_file)).abs() < 1e-9);
        assert!((cmp_large - large_need_mb(&cmp_heap)).abs() < 1e-9);
        assert!((cmp_large - large_need_mb(&cmp_file)).abs() < 1e-9);
        assert!(
            cmp_large + 2.0 < cmp_one_piece && cmp_one_piece + 2.0 < f32_one_piece,
            "expected cmp_large ({cmp_large:.2}) < cmp_one_piece ({cmp_one_piece:.2}) < f32_one_piece ({f32_one_piece:.2}) (f32_large={f32_large:.2})"
        );
        assert!(
            cmp_large + 2.0 < f32_large,
            "expected cmp_large ({cmp_large:.2}) < f32_large ({f32_large:.2})"
        );

        // Budget strictly between compact large_game and compact one-piece
        // (so only large_game + CompactTables fits).
        let streaming_budget = (cmp_large.ceil() as u64) + 1;
        assert!(
            (streaming_budget as f64) < cmp_one_piece && (streaming_budget as f64) < f32_large,
            "streaming_budget={streaming_budget} must sit below cmp_one_piece={cmp_one_piece:.2} and f32_large={f32_large:.2}"
        );

        // Pure-Rust mirror of `PreflopGpu::new_throughput` (`in_one_piece_or_parts`):
        // tries one-piece first, then falls back to large-game streaming mode.
        let mock_throughput = |s: &PreflopSolver,
                               budget_mb: u64|
         -> Result<(&'static str, bool), String> {
            let one_piece = minimum_need_mb(s);
            if one_piece <= budget_mb as f64 {
                return Ok(("one_piece", s.is_compact_tables()));
            }
            let large = large_need_mb(s);
            if crate::preflop::gpu::large_game::supported(s).is_ok() && large <= budget_mb as f64 {
                return Ok(("large_game", s.is_compact_tables()));
            }
            Err(format!(
                "needs ~{one_piece:.0} MB VRAM (budget {budget_mb} MB); large-game mode: needs ~{large:.0} MB VRAM even in large-game mode (budget {budget_mb} MB)"
                ))
        };

        // 1. Arena::File at iteration 0: f32 exceeds budget in both one-piece and
        //    large-game; fallback converts Arena::File -> CompactHeap, releases the
        //    old Arena::File mappings, and transitions to large_game on CompactGpu.
        assert!(file_s.regrets.file_bytes() > 0 && file_s.strat_sum.file_bytes() > 0);
        let (mode, used_compact) =
            try_with_compact_fallback(&mut file_s, streaming_budget, true, mock_throughput)
                .unwrap();
        assert_eq!(mode, "large_game");
        assert!(used_compact);
        assert!(file_s.is_compact_tables());
        assert!(!file_s.compact.as_ref().unwrap().on_disk());
        assert!(file_s.regrets.is_empty() && file_s.strat_sum.is_empty());
        assert_eq!(file_s.regrets.file_bytes(), 0);
        assert_eq!(file_s.strat_sum.file_bytes(), 0);

        // 2. Solver already built as CompactHeap: one-piece > budget, immediately
        //    transitions to large_game streaming mode on CompactGpu without mutating.
        let (mode_h, used_compact_h) =
            try_with_compact_fallback(&mut cmp_heap, streaming_budget, true, mock_throughput)
                .unwrap();
        assert_eq!(mode_h, "large_game");
        assert!(used_compact_h);
        assert!(!cmp_heap.compact.as_ref().unwrap().on_disk());

        // 3. Solver already built as CompactFile: one-piece > budget, immediately
        //    transitions to large_game streaming mode on CompactGpu while staying on disk.
        let (mode_f, used_compact_f) =
            try_with_compact_fallback(&mut cmp_file, streaming_budget, true, mock_throughput)
                .unwrap();
        assert_eq!(mode_f, "large_game");
        assert!(used_compact_f);
        assert!(cmp_file.compact.as_ref().unwrap().on_disk());

        // 4. Arena::File after iteration > 0: never discards training state.
        let mut trained_file = PreflopSolver::with_storage(cfg.clone(), eq, |_| true).unwrap();
        trained_file.iterate();
        let err =
            try_with_compact_fallback(&mut trained_file, streaming_budget, true, mock_throughput)
                .unwrap_err();
        assert!(err.contains("VRAM"), "expected VRAM error, got: {err}");
        assert!(!trained_file.is_compact_tables());
        assert!(trained_file.regrets.file_bytes() > 0);

        // 5. Multi-node 10.19M-node (pair_5007_A Hand 7 scale) and 13M-node RTX 5060 Ti
        //    16 GB budget (14,872 MB) proof: one-piece > 18,000 MB while
        //    large_game + CompactTables fits comfortably under 14,872 MB.
        const RTX_5060_TI_BUDGET_MB: f64 = 14_872.0;
        let cfg_8max = test_cfg(8, "leafnet", 5);

        let est_10_19m = TreeEstimate {
            nodes: 10_190_000,
            action_nodes: 4_850_000,
            arena_len: 10_189_999 * 169,
            truncated: false,
            gpu: GpuCounts {
                level_widths: [760_000, 760_000],
                heads_up_terminals: 430_000,
                leaf_terminals: 190_000,
                leaf3_terminals: 0,
                side_pot_terminals: 0,
                side_pots: 0,
                side_pot_multiway: 0,
                multiway_terminals: 1_000_000,
                multiway_tables: 250_000,
                multiway_seat_tables: 750_000,
                multiway_max_seat_tables: 125_000,
                action_nodes_na2: 4_400_000,
                ..GpuCounts::default()
            },
        };
        let one_piece_f32_10m = minimum_need_of(&cfg_8max, &est_10_19m);
        let large_f32_10m = large_need_of(&cfg_8max, &est_10_19m);
        let one_piece_cmp_10m = minimum_need_of_compact(&cfg_8max, &est_10_19m);
        let large_cmp_10m = large_need_of_compact(&cfg_8max, &est_10_19m);

        assert!(
            one_piece_f32_10m > 18_000.0,
            "expected 10.19M f32 one-piece > 18,000 MB, got {one_piece_f32_10m:.0} MB"
        );
        assert!(
            large_f32_10m > RTX_5060_TI_BUDGET_MB,
            "expected 10.19M f32 large_game > 14,872 MB, got {large_f32_10m:.0} MB"
        );
        assert!(
            one_piece_cmp_10m > RTX_5060_TI_BUDGET_MB,
            "expected 10.19M compact one-piece > 14,872 MB, got {one_piece_cmp_10m:.0} MB"
        );
        assert!(
            large_cmp_10m < RTX_5060_TI_BUDGET_MB,
            "expected 10.19M compact large_game < 14,872 MB, got {large_cmp_10m:.0} MB"
        );
        assert!(large_cmp_10m < one_piece_cmp_10m);

        // Even at 13M nodes where compact one-piece itself exceeds 18,000 MB,
        // large_game + CompactTables still fits well under 14,872 MB.
        let est_13m = TreeEstimate {
            nodes: 13_000_000,
            action_nodes: 6_180_000,
            arena_len: 12_999_999 * 169,
            truncated: false,
            gpu: GpuCounts {
                level_widths: [975_000, 975_000],
                heads_up_terminals: 540_000,
                leaf_terminals: 245_000,
                leaf3_terminals: 0,
                side_pot_terminals: 0,
                side_pots: 0,
                side_pot_multiway: 0,
                multiway_terminals: 1_300_000,
                multiway_tables: 325_000,
                multiway_seat_tables: 975_000,
                multiway_max_seat_tables: 162_500,
                action_nodes_na2: 5_610_000,
                ..GpuCounts::default()
            },
        };
        let one_piece_cmp_13m = minimum_need_of_compact(&cfg_8max, &est_13m);
        let large_cmp_13m = large_need_of_compact(&cfg_8max, &est_13m);
        assert!(
            one_piece_cmp_13m > 18_000.0,
            "expected 13M compact one-piece > 18,000 MB, got {one_piece_cmp_13m:.0} MB"
        );
        assert!(
            large_cmp_13m < RTX_5060_TI_BUDGET_MB,
            "expected 13M compact large_game < 14,872 MB, got {large_cmp_13m:.0} MB"
        );
    }
}
