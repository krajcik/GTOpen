//! Compact quantized tables for large preflop trees (e.g. 8-max PKO `seed 9001`).
//!
//! Layout per action node (separated into `na == 2` fixed-stride and `na >= 3` variable-stride):
//! - Regrets:
//!   - Per action node (in RAM): `pos_scale: f32`, `neg_scale: f32` (8 B/action node).
//!   - Data (`Heap` or `File` mmap):
//!     - `na == 2`: packed 7-bit log-magnitude (`-63..=+63`), 14 bits/hand, 296 B/node.
//!     - `na >= 3`: 8-bit log-magnitude (`-127..=+127`), `na * 169` B/node.
//!   - Deterministic unbiased (stochastic) rounding eliminates log-quantization swamping while
//!     keeping Heap/File and parallel runs bit-for-bit deterministic.
//!   - DCFR discount multiplies `pos_scale *= pos` and `neg_scale *= neg` in RAM with zero
//!     table I/O and zero repeated rounding error.
//! - Strategy sums:
//!   - Per action node (in RAM): `w_max: f32` (4 B/action node).
//!   - Data (`Heap` or `File` mmap):
//!     - `na == 2`: packed 12 bits/hand (5-bit log-weight + 7-bit `p0`), 254 B/node.
//!     - `na >= 3`: `na` bytes/hand (1-byte log-weight + `(na - 1)` `u8` probabilities), `na * 169` B/node.
//!   - DCFR discount multiplies `w_max *= sd` in RAM with zero table I/O and zero rounding error.

use super::equity::NUM_CLASSES;
use super::{PNode, KIND_ACTION};
use std::cell::UnsafeCell;
use std::sync::LazyLock;

/// Packed bytes per `na == 2` action node for 7-bit sign-magnitude regrets:
/// 169 hands * 14 bits = 2366 bits -> 296 bytes (4 hands -> 7 bytes; 42*7 + 2 = 296).
pub(crate) const REG2_NODE_BYTES: u64 = 296;

/// Packed bytes per `na == 2` action node for 12-bit (5-bit weight + 7-bit p0) strategy sums:
/// 169 hands * 12 bits = 2028 bits -> 254 bytes (2 hands -> 3 bytes; 84*3 + 2 = 254).
pub(crate) const STRAT2_NODE_BYTES: u64 = 254;

/// Bit flag in `compact_slot` distinguishing `na >= 3` (variable stride) from `na == 2` (fixed stride).
const VAR_FLAG: usize = 1usize << (usize::BITS - 1);

/// 5-bit log-weight span (in powers of 2). Covers `2^-15` (~3e-5) to `1.0` relative to `w_max`.
const W5_SPAN: f32 = 15.0;
const W5_STEP: f32 = W5_SPAN / 30.0;
/// 8-bit log-weight span (in powers of 2). Covers `2^-24` (~6e-8) to `1.0` relative to `w_max`.
const W8_SPAN: f32 = 24.0;
const W8_STEP: f32 = W8_SPAN / 254.0;

/// 6-bit magnitude log-quantization for `na == 2` regrets (63 positive + 63 negative levels).
/// Covers `2^-12` (1/4096) to `1.0` relative to `pos_scale` / `neg_scale` (<= 7.2% step).
const REG6_SPAN: f32 = 12.0;
const REG6_STEP: f32 = REG6_SPAN / 62.0;

/// 7-bit magnitude log-quantization for `na >= 3` regrets (127 positive + 127 negative levels).
/// Covers `2^-14` (1/16384) to `1.0` relative to `pos_scale` / `neg_scale` (<= 4.0% step).
const REG7_SPAN: f32 = 14.0;
const REG7_STEP: f32 = REG7_SPAN / 126.0;

static W5_LUT: LazyLock<[f32; 32]> = LazyLock::new(|| {
    let mut t = [0.0f32; 32];
    for (k, slot) in t.iter_mut().enumerate().skip(1) {
        *slot = 2.0f32.powf(-((31 - k) as f32) * W5_STEP);
    }
    t
});

static W8_LUT: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut t = [0.0f32; 256];
    for (k, slot) in t.iter_mut().enumerate().skip(1) {
        *slot = 2.0f32.powf(-((255 - k) as f32) * W8_STEP);
    }
    t
});

static REG6_LUT: LazyLock<[f32; 64]> = LazyLock::new(|| {
    let mut t = [0.0f32; 64];
    for (k, slot) in t.iter_mut().enumerate().skip(1) {
        *slot = 2.0f32.powf(-((63 - k) as f32) * REG6_STEP);
    }
    t
});

static REG7_LUT: LazyLock<[f32; 128]> = LazyLock::new(|| {
    let mut t = [0.0f32; 128];
    for (k, slot) in t.iter_mut().enumerate().skip(1) {
        *slot = 2.0f32.powf(-((127 - k) as f32) * REG7_STEP);
    }
    t
});

/// Fast deterministic pseudo-random `u in [0, 1)` for unbiased (stochastic) rounding.
/// Pure function of `(seed, a, b)` so Heap/File and parallel traversals are bit-identical.
#[inline]
fn round_u01(seed: u64, a: u64, b: u64) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ a.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ b.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    // Top 24 bits -> uniform in [0, 1)
    ((x >> 40) as u32) as f32 * (1.0 / 16_777_216.0)
}

#[inline]
fn encode_lut_unbiased(val: f32, max_v: f32, lut: &[f32], span: f32, u: f32) -> u8 {
    let top = lut.len() - 1;
    if !(val > 0.0 && max_v > 0.0) {
        return 0;
    }
    let ratio = val / max_v;
    if ratio >= 1.0 {
        return top as u8;
    }
    if ratio <= lut[1] {
        // Between 0.0 (lut[0]) and lut[1]: round up with prob ratio / lut[1]
        return if u * lut[1] < ratio { 1 } else { 0 };
    }
    let f = (top as f32) + ratio.log2() * ((top - 1) as f32 / span);
    let mut lo = (f.floor() as usize).clamp(1, top - 1);
    // Guard against log2 rounding putting `ratio` slightly outside [lut[lo], lut[lo+1]]
    while lo + 1 < top && ratio >= lut[lo + 1] {
        lo += 1;
    }
    while lo > 1 && ratio < lut[lo] {
        lo -= 1;
    }
    let v0 = lut[lo];
    let v1 = lut[lo + 1];
    let p_up = (ratio - v0) / (v1 - v0);
    if u < p_up {
        (lo + 1) as u8
    } else {
        lo as u8
    }
}

#[inline]
fn encode_linear_unbiased(v01: f32, max_q: u32, u: f32) -> u32 {
    let scaled = v01.clamp(0.0, 1.0) * max_q as f32;
    let lo = (scaled.floor() as u32).min(max_q);
    if lo == max_q {
        return max_q;
    }
    let frac = scaled - lo as f32;
    if u < frac {
        lo + 1
    } else {
        lo
    }
}

/// Raw byte storage (heap or zero-filled temporary mmap file).
/// Safety invariant matches `Arena`: concurrent writers operate on disjoint subtrees.
enum ByteBuf {
    Heap(Box<[UnsafeCell<u8>]>),
    File(memmap2::MmapRaw),
}
unsafe impl Sync for ByteBuf {}

impl ByteBuf {
    fn new(bytes: usize, on_disk: bool) -> Result<Self, String> {
        if !on_disk {
            // SAFETY: UnsafeCell<u8> has u8's layout and zero bits mean 0u8.
            return Ok(Self::Heap(unsafe {
                Box::new_zeroed_slice(bytes).assume_init()
            }));
        }
        let map = || -> std::io::Result<_> {
            use std::io::Write;
            let mut file = tempfile::tempfile()?;
            const ZERO: &[u8] = &[0; 256 * 1024];
            for i in (0..bytes).step_by(ZERO.len()) {
                file.write_all(&ZERO[..ZERO.len().min(bytes - i)])?;
            }
            file.sync_data()?;
            memmap2::MmapRaw::map_raw(&file)
        };
        let map =
            map().map_err(|e| format!("preflop compact temporary table ({bytes} bytes): {e}"))?;
        if map.len() != bytes {
            return Err("invalid preflop compact table mapping".into());
        }
        Ok(Self::File(map))
    }

    #[inline]
    fn parts(&self) -> (*mut u8, usize) {
        match self {
            Self::Heap(cells) => (cells.as_ptr().cast_mut().cast(), cells.len()),
            Self::File(map) => (map.as_mut_ptr(), map.len()),
        }
    }

    #[inline]
    unsafe fn block(&self, offset: usize, count: usize) -> &[u8] {
        let (ptr, len) = self.parts();
        debug_assert!(offset <= len && count <= len - offset);
        std::slice::from_raw_parts(ptr.add(offset), count)
    }

    #[allow(clippy::mut_from_ref)]
    #[inline]
    unsafe fn block_mut(&self, offset: usize, count: usize) -> &mut [u8] {
        let (ptr, len) = self.parts();
        debug_assert!(offset <= len && count <= len - offset);
        std::slice::from_raw_parts_mut(ptr.add(offset), count)
    }

    #[cfg(feature = "gpu")]
    #[inline]
    unsafe fn slice(&self) -> &[u8] {
        let (ptr, len) = self.parts();
        std::slice::from_raw_parts(ptr, len)
    }

    #[inline]
    unsafe fn slice_mut(&mut self) -> &mut [u8] {
        let (ptr, len) = self.parts();
        std::slice::from_raw_parts_mut(ptr, len)
    }
}

/// Sync f32 array for per-action-node scales (disjoint subtree writes during traversal).
struct ScaleBuf(Box<[UnsafeCell<f32>]>);
unsafe impl Sync for ScaleBuf {}

impl ScaleBuf {
    fn new(n: usize) -> Self {
        Self(unsafe { Box::new_zeroed_slice(n).assume_init() })
    }

    #[inline]
    unsafe fn get(&self, idx: usize) -> f32 {
        *self.0.get_unchecked(idx).get()
    }

    #[inline]
    unsafe fn set(&self, idx: usize, v: f32) {
        *self.0.get_unchecked(idx).get() = v;
    }

    #[cfg(feature = "gpu")]
    #[inline]
    unsafe fn as_slice(&self) -> &[f32] {
        let ptr = self.0.as_ptr().cast::<f32>();
        std::slice::from_raw_parts(ptr, self.0.len())
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [f32] {
        let ptr = self.0.as_mut_ptr().cast::<f32>();
        unsafe { std::slice::from_raw_parts_mut(ptr, self.0.len()) }
    }
}

/// Exact byte sizes for a tree's compact tables (data bytes + in-RAM scale/offset metadata).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompactTableSizes {
    pub reg_bytes: u64,
    pub strat_bytes: u64,
    pub meta_ram_bytes: u64,
}

impl CompactTableSizes {
    pub(crate) fn total_data_bytes(&self) -> Option<u64> {
        self.reg_bytes.checked_add(self.strat_bytes)
    }
}

/// Compute exact compact table sizes from action node counts.
pub(crate) fn compact_table_sizes(
    action_nodes: u64,
    action_nodes_na2: u64,
    arena_len: u64,
) -> Option<CompactTableSizes> {
    let na2_entries = action_nodes_na2.checked_mul(2 * NUM_CLASSES as u64)?;
    let na3p_entries = arena_len.checked_sub(na2_entries)?;
    let na3p_nodes = action_nodes.checked_sub(action_nodes_na2)?;

    let reg_bytes = action_nodes_na2
        .checked_mul(REG2_NODE_BYTES)?
        .checked_add(na3p_entries)?;
    let strat_bytes = action_nodes_na2
        .checked_mul(STRAT2_NODE_BYTES)?
        .checked_add(na3p_entries)?;

    let scales = action_nodes.checked_mul(3 * size_of::<f32>() as u64)?;
    let var_offs = na3p_nodes.checked_mul(size_of::<u64>() as u64)?;
    let meta_ram_bytes = scales.checked_add(var_offs)?;

    Some(CompactTableSizes {
        reg_bytes,
        strat_bytes,
        meta_ram_bytes,
    })
}

/// Bit 31 marks variable-stride (`na != 2`) compact nodes in the GPU `d_off: CudaSlice<u32>` array.
#[cfg(feature = "gpu")]
pub(crate) const COMPACT_VAR_FLAG_U32: u32 = 1u32 << 31;

/// Maximum per-bucket node index representable in the 31-bit GPU compact tag.
#[cfg(feature = "gpu")]
pub(crate) const COMPACT_MAX_GPU_IDX: usize = (COMPACT_VAR_FLAG_U32 - 1) as usize;

/// Total floats in the concatenated GPU LUT buffer: W5 (32) + W8 (256) + REG6 (64) + REG7 (128).
#[cfg(feature = "gpu")]
pub(crate) const COMPACT_LUTS_LEN: usize = 32 + 256 + 64 + 128;

#[cfg(feature = "gpu")]
pub(crate) fn encode_gpu_tag(tag: usize) -> Result<u32, String> {
    if tag & VAR_FLAG != 0 {
        let idx = tag & !VAR_FLAG;
        if idx > COMPACT_MAX_GPU_IDX {
            return Err("compact variable-stride node index exceeds 31-bit GPU tag".into());
        }
        Ok(COMPACT_VAR_FLAG_U32 | (idx as u32))
    } else {
        if tag > COMPACT_MAX_GPU_IDX {
            return Err("compact na==2 node index exceeds 31-bit GPU tag".into());
        }
        Ok(tag as u32)
    }
}

#[cfg(feature = "gpu")]
pub(crate) fn luts_flat() -> Vec<f32> {
    let mut out = Vec::with_capacity(COMPACT_LUTS_LEN);
    out.extend_from_slice(&*W5_LUT);
    out.extend_from_slice(&*W8_LUT);
    out.extend_from_slice(&*REG6_LUT);
    out.extend_from_slice(&*REG7_LUT);
    out
}

#[cfg(feature = "gpu")]
pub(crate) fn compact_gpu_vram_bytes_exact(
    reg_bytes: u64,
    strat_bytes: u64,
    action_nodes: u64,
    var_nodes: u64,
) -> Option<u64> {
    let data = reg_bytes.max(1).checked_add(strat_bytes.max(1))?;
    let scales = action_nodes
        .max(1)
        .checked_mul(3 * size_of::<f32>() as u64)?;
    let var_offs = var_nodes.max(1).checked_mul(size_of::<u64>() as u64)?;
    // LUTs (1920 B) + d_iter_seed (8 B) + 1-element dummy d_regrets/d_strat (8 B)
    let fixed =
        (COMPACT_LUTS_LEN * size_of::<f32>() + size_of::<u64>() + 2 * size_of::<f32>()) as u64;
    data.checked_add(scales)?
        .checked_add(var_offs)?
        .checked_add(fixed)
}

#[cfg(feature = "gpu")]
pub(crate) fn compact_gpu_vram_bytes_from_counts(
    action_nodes: u64,
    action_nodes_na2: u64,
    arena_len: u64,
) -> Option<u64> {
    let sz = compact_table_sizes(action_nodes, action_nodes_na2, arena_len)?;
    let var_nodes = action_nodes.checked_sub(action_nodes_na2)?;
    compact_gpu_vram_bytes_exact(sz.reg_bytes, sz.strat_bytes, action_nodes, var_nodes)
}

/// Exact compact GPU table VRAM footprint for a built tree's nodes without
/// allocating or mutating `nodes`. Returns `None` if GPU 31-bit compact tags
/// or byte counts would overflow.
#[cfg(feature = "gpu")]
pub(crate) fn compact_gpu_vram_bytes_for_nodes(nodes: &[PNode], arena_len: usize) -> Option<usize> {
    let mut action_nodes = 0u64;
    let mut na2_count = 0u64;
    for nd in nodes {
        if nd.kind != KIND_ACTION {
            continue;
        }
        action_nodes += 1;
        if nd.actions.len() == 2 {
            na2_count += 1;
        }
    }
    let var_nodes = action_nodes.checked_sub(na2_count)?;
    if na2_count > COMPACT_MAX_GPU_IDX as u64 || var_nodes > COMPACT_MAX_GPU_IDX as u64 {
        return None;
    }
    let total = compact_gpu_vram_bytes_from_counts(action_nodes, na2_count, arena_len as u64)?;
    usize::try_from(total).ok()
}

struct CompactLayout {
    na2_count: usize,
    var_count: usize,
    action_nodes: usize,
    reg_var_base: u64,
    strat_var_base: u64,
    reg_total: usize,
    strat_total: usize,
}

pub(crate) struct CompactTables {
    na2_count: usize,
    var_offsets: Vec<u64>,
    reg_var_base: u64,
    strat_var_base: u64,
    pos_scale: ScaleBuf,
    neg_scale: ScaleBuf,
    w_max: ScaleBuf,
    reg: ByteBuf,
    strat: ByteBuf,
    #[cfg_attr(not(test), allow(dead_code))]
    on_disk: bool,
}

impl CompactTables {
    fn plan_layout(nodes: &[PNode]) -> Result<CompactLayout, String> {
        let mut na2_count = 0usize;
        let mut var_count = 0usize;
        let mut var_bytes = 0u64;

        for nd in nodes {
            if nd.kind != KIND_ACTION {
                continue;
            }
            let na = nd.actions.len();
            if na == 2 {
                na2_count += 1;
            } else {
                var_count += 1;
                var_bytes = var_bytes
                    .checked_add((na * NUM_CLASSES) as u64)
                    .ok_or_else(|| "compact table size overflow".to_string())?;
            }
        }

        let action_nodes = na2_count + var_count;
        let reg_var_base = (na2_count as u64)
            .checked_mul(REG2_NODE_BYTES)
            .ok_or_else(|| "compact regret table size overflow".to_string())?;
        let strat_var_base = (na2_count as u64)
            .checked_mul(STRAT2_NODE_BYTES)
            .ok_or_else(|| "compact strategy table size overflow".to_string())?;
        let reg_total = usize::try_from(
            reg_var_base
                .checked_add(var_bytes)
                .ok_or_else(|| "compact regret table size overflow".to_string())?,
        )
        .map_err(|_| "compact regret table exceeds address space".to_string())?;
        let strat_total = usize::try_from(
            strat_var_base
                .checked_add(var_bytes)
                .ok_or_else(|| "compact strategy table size overflow".to_string())?,
        )
        .map_err(|_| "compact strategy table exceeds address space".to_string())?;

        Ok(CompactLayout {
            na2_count,
            var_count,
            action_nodes,
            reg_var_base,
            strat_var_base,
            reg_total,
            strat_total,
        })
    }

    /// Validate that `nodes` can be laid out in compact tables without
    /// mutating `nodes` or allocating buffers, returning exact table and
    /// metadata byte sizes for host RAM/disk admission checks.
    pub(crate) fn validate_layout_sizes(nodes: &[PNode]) -> Result<CompactTableSizes, String> {
        let layout = Self::plan_layout(nodes)?;
        let scales = (layout.action_nodes as u64)
            .checked_mul(3 * size_of::<f32>() as u64)
            .ok_or_else(|| "compact scale table size overflow".to_string())?;
        let var_offs = (layout.var_count as u64)
            .checked_mul(size_of::<u64>() as u64)
            .ok_or_else(|| "compact offset table size overflow".to_string())?;
        let meta_ram_bytes = scales
            .checked_add(var_offs)
            .ok_or_else(|| "compact metadata size overflow".to_string())?;
        Ok(CompactTableSizes {
            reg_bytes: layout.reg_total as u64,
            strat_bytes: layout.strat_total as u64,
            meta_ram_bytes,
        })
    }

    pub(crate) fn new(nodes: &mut [PNode], on_disk: bool) -> Result<Self, String> {
        let layout = Self::plan_layout(nodes)?;

        let _ = *W5_LUT;
        let _ = *W8_LUT;
        let _ = *REG6_LUT;
        let _ = *REG7_LUT;

        let reg = ByteBuf::new(layout.reg_total, on_disk)?;
        let strat = ByteBuf::new(layout.strat_total, on_disk)?;
        let pos_scale = ScaleBuf::new(layout.action_nodes);
        let neg_scale = ScaleBuf::new(layout.action_nodes);
        let w_max = ScaleBuf::new(layout.action_nodes);

        // Assign compact slot tags only after all fallible checks and
        // allocations succeed so errors leave `nodes` untouched.
        let mut na2_idx = 0usize;
        let mut var_offsets: Vec<u64> = Vec::with_capacity(layout.var_count);
        let mut var_bytes = 0u64;
        for nd in nodes.iter_mut() {
            if nd.kind != KIND_ACTION {
                continue;
            }
            let na = nd.actions.len();
            if na == 2 {
                nd.data_off = na2_idx;
                na2_idx += 1;
            } else {
                let var_idx = var_offsets.len();
                var_offsets.push(var_bytes);
                var_bytes += (na * NUM_CLASSES) as u64;
                nd.data_off = VAR_FLAG | var_idx;
            }
        }
        debug_assert_eq!(na2_idx, layout.na2_count);
        debug_assert_eq!(var_offsets.len(), layout.var_count);

        Ok(Self {
            na2_count: layout.na2_count,
            var_offsets,
            reg_var_base: layout.reg_var_base,
            strat_var_base: layout.strat_var_base,
            pos_scale,
            neg_scale,
            w_max,
            reg,
            strat,
            on_disk,
        })
    }

    #[cfg(test)]
    pub(crate) fn on_disk(&self) -> bool {
        self.on_disk
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn na2_count(&self) -> usize {
        self.na2_count
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn var_offsets(&self) -> &[u64] {
        &self.var_offsets
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn reg_var_base(&self) -> u64 {
        self.reg_var_base
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn strat_var_base(&self) -> u64 {
        self.strat_var_base
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn action_nodes(&self) -> usize {
        self.na2_count + self.var_offsets.len()
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn reg_len(&self) -> usize {
        self.reg.parts().1
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn strat_len(&self) -> usize {
        self.strat.parts().1
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn fits_gpu_indices(&self) -> bool {
        self.na2_count <= COMPACT_MAX_GPU_IDX && self.var_offsets.len() <= COMPACT_MAX_GPU_IDX
    }

    /// Exact device byte footprint of these compact tables on GPU (data + scales + offsets + LUTs + seed + dummy f32 placeholders).
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_vram_bytes(&self) -> Option<usize> {
        let total = compact_gpu_vram_bytes_exact(
            self.reg_len() as u64,
            self.strat_len() as u64,
            self.action_nodes() as u64,
            self.var_offsets.len() as u64,
        )?;
        usize::try_from(total).ok()
    }

    #[cfg(feature = "gpu")]
    #[inline]
    pub(crate) unsafe fn reg_bytes(&self) -> &[u8] {
        self.reg.slice()
    }

    #[cfg(feature = "gpu")]
    #[inline]
    pub(crate) unsafe fn reg_bytes_mut(&mut self) -> &mut [u8] {
        self.reg.slice_mut()
    }

    #[cfg(feature = "gpu")]
    #[inline]
    pub(crate) unsafe fn strat_bytes(&self) -> &[u8] {
        self.strat.slice()
    }

    #[cfg(feature = "gpu")]
    #[inline]
    pub(crate) unsafe fn strat_bytes_mut(&mut self) -> &mut [u8] {
        self.strat.slice_mut()
    }

    #[cfg(feature = "gpu")]
    #[inline]
    pub(crate) unsafe fn pos_scale_slice(&self) -> &[f32] {
        self.pos_scale.as_slice()
    }

    #[cfg(feature = "gpu")]
    #[inline]
    pub(crate) fn pos_scale_mut(&mut self) -> &mut [f32] {
        self.pos_scale.as_mut_slice()
    }

    #[cfg(feature = "gpu")]
    #[inline]
    pub(crate) unsafe fn neg_scale_slice(&self) -> &[f32] {
        self.neg_scale.as_slice()
    }

    #[cfg(feature = "gpu")]
    #[inline]
    pub(crate) fn neg_scale_mut(&mut self) -> &mut [f32] {
        self.neg_scale.as_mut_slice()
    }

    #[cfg(feature = "gpu")]
    #[inline]
    pub(crate) unsafe fn w_max_slice(&self) -> &[f32] {
        self.w_max.as_slice()
    }

    #[cfg(feature = "gpu")]
    #[inline]
    pub(crate) fn w_max_mut(&mut self) -> &mut [f32] {
        self.w_max.as_mut_slice()
    }

    #[inline]
    fn scale_index(&self, tag: usize) -> usize {
        scale_index_of(self.na2_count, tag)
    }

    #[inline]
    fn reg_offset(&self, tag: usize) -> usize {
        reg_offset_of(self.reg_var_base, &self.var_offsets, tag)
    }

    #[inline]
    fn strat_offset(&self, tag: usize) -> usize {
        strat_offset_of(self.strat_var_base, &self.var_offsets, tag)
    }

    #[inline]
    pub(crate) unsafe fn read_regrets(&self, tag: usize, na: usize, out: &mut [f32]) {
        let sidx = self.scale_index(tag);
        let ps = self.pos_scale.get(sidx);
        let ns = self.neg_scale.get(sidx);
        if ps == 0.0 && ns == 0.0 {
            out[..na * NUM_CLASSES].fill(0.0);
            return;
        }
        let off = self.reg_offset(tag);
        if tag & VAR_FLAG == 0 {
            debug_assert_eq!(na, 2);
            let bytes = self.reg.block(off, REG2_NODE_BYTES as usize);
            decode_reg2(bytes, ps, ns, out);
        } else {
            let lut = &*REG7_LUT;
            let bytes = self.reg.block(off, na * NUM_CLASSES);
            for (dst, &b) in out[..na * NUM_CLASSES].iter_mut().zip(bytes) {
                let m = (b & 0x7F) as usize;
                *dst = if m == 0 {
                    0.0
                } else if b & 0x80 == 0 {
                    lut[m] * ps
                } else {
                    -(lut[m] * ns)
                };
            }
        }
    }

    pub(crate) unsafe fn current_strategy(&self, tag: usize, na: usize, sigma: &mut [f32]) {
        let sidx = self.scale_index(tag);
        let ps = self.pos_scale.get(sidx);
        if ps <= 1e-30 {
            let u = 1.0 / na as f32;
            sigma[..na * NUM_CLASSES].fill(u);
            return;
        }
        let off = self.reg_offset(tag);
        if tag & VAR_FLAG == 0 {
            debug_assert_eq!(na, 2);
            let lut = &*REG6_LUT;
            let bytes = self.reg.block(off, REG2_NODE_BYTES as usize);
            let thresh = 1e-12 / ps;
            let mut h = 0usize;
            let mut bi = 0usize;
            while h + 4 <= NUM_CLASSES {
                let chunk = u64::from_le_bytes([
                    bytes[bi],
                    bytes[bi + 1],
                    bytes[bi + 2],
                    bytes[bi + 3],
                    bytes[bi + 4],
                    bytes[bi + 5],
                    bytes[bi + 6],
                    0,
                ]);
                for j in 0..4 {
                    let pair = ((chunk >> (j * 14)) & 0x3FFF) as u32;
                    let c0 = (pair & 0x7F) as u8;
                    let c1 = ((pair >> 7) & 0x7F) as u8;
                    let r0 = if c0 & 0x40 == 0 {
                        lut[(c0 & 0x3F) as usize]
                    } else {
                        0.0
                    };
                    let r1 = if c1 & 0x40 == 0 {
                        lut[(c1 & 0x3F) as usize]
                    } else {
                        0.0
                    };
                    let sum = r0 + r1;
                    let hh = h + j;
                    if sum > thresh {
                        sigma[hh] = r0 / sum;
                        sigma[NUM_CLASSES + hh] = r1 / sum;
                    } else {
                        sigma[hh] = 0.5;
                        sigma[NUM_CLASSES + hh] = 0.5;
                    }
                }
                h += 4;
                bi += 7;
            }
            let pair = u16::from_le_bytes([bytes[bi], bytes[bi + 1]]);
            let c0 = (pair & 0x7F) as u8;
            let c1 = ((pair >> 7) & 0x7F) as u8;
            let r0 = if c0 & 0x40 == 0 {
                lut[(c0 & 0x3F) as usize]
            } else {
                0.0
            };
            let r1 = if c1 & 0x40 == 0 {
                lut[(c1 & 0x3F) as usize]
            } else {
                0.0
            };
            let sum = r0 + r1;
            if sum > thresh {
                sigma[h] = r0 / sum;
                sigma[NUM_CLASSES + h] = r1 / sum;
            } else {
                sigma[h] = 0.5;
                sigma[NUM_CLASSES + h] = 0.5;
            }
        } else {
            let lut = &*REG7_LUT;
            let bytes = self.reg.block(off, na * NUM_CLASSES);
            let thresh = 1e-12 / ps;
            let u = 1.0 / na as f32;
            for h in 0..NUM_CLASSES {
                let mut sum = 0f32;
                for a in 0..na {
                    let b = bytes[a * NUM_CLASSES + h];
                    if b & 0x80 == 0 {
                        sum += lut[(b & 0x7F) as usize];
                    }
                }
                if sum > thresh {
                    for a in 0..na {
                        let b = bytes[a * NUM_CLASSES + h];
                        sigma[a * NUM_CLASSES + h] = if b & 0x80 == 0 {
                            lut[(b & 0x7F) as usize] / sum
                        } else {
                            0.0
                        };
                    }
                } else {
                    for a in 0..na {
                        sigma[a * NUM_CLASSES + h] = u;
                    }
                }
            }
        }
    }

    pub(crate) unsafe fn add_regrets(
        &self,
        tag: usize,
        na: usize,
        skipped: &[bool],
        vals: &[[f32; NUM_CLASSES]],
        out: &[f32],
        iter_seed: u64,
    ) {
        let len = na * NUM_CLASSES;
        let mut buf = [0f32; 8 * NUM_CLASSES];
        let mut heap_buf = Vec::new();
        let regs: &mut [f32] = if len <= buf.len() {
            &mut buf[..len]
        } else {
            heap_buf.resize(len, 0.0);
            &mut heap_buf
        };
        self.read_regrets(tag, na, regs);

        let mut max_pos = 0f32;
        let mut max_neg = 0f32;
        for (a, va) in vals.iter().enumerate() {
            let base = a * NUM_CLASSES;
            if !skipped[a] {
                for h in 0..NUM_CLASSES {
                    let v = regs[base + h] + (va[h] - out[h]);
                    regs[base + h] = v;
                    if v > max_pos {
                        max_pos = v;
                    } else if -v > max_neg {
                        max_neg = -v;
                    }
                }
            } else {
                for h in 0..NUM_CLASSES {
                    let v = regs[base + h];
                    if v > max_pos {
                        max_pos = v;
                    } else if -v > max_neg {
                        max_neg = -v;
                    }
                }
            }
        }
        let sidx = self.scale_index(tag);
        let off = self.reg_offset(tag);
        self.pos_scale.set(sidx, max_pos);
        self.neg_scale.set(sidx, max_neg);
        if tag & VAR_FLAG == 0 {
            debug_assert_eq!(na, 2);
            let bytes = self.reg.block_mut(off, REG2_NODE_BYTES as usize);
            encode_reg2(regs, max_pos, max_neg, bytes, iter_seed, sidx as u64);
        } else {
            let lut = &*REG7_LUT;
            let bytes = self.reg.block_mut(off, na * NUM_CLASSES);
            for (idx, (dst, &v)) in bytes.iter_mut().zip(&regs[..na * NUM_CLASSES]).enumerate() {
                let u = round_u01(iter_seed, sidx as u64, idx as u64);
                *dst = if v > 0.0 {
                    encode_lut_unbiased(v, max_pos, lut, REG7_SPAN, u)
                } else if v < 0.0 {
                    let m = encode_lut_unbiased(-v, max_neg, lut, REG7_SPAN, u);
                    if m == 0 {
                        0
                    } else {
                        0x80 | m
                    }
                } else {
                    0
                };
            }
        }
    }

    pub(crate) unsafe fn add_strat_sum(
        &self,
        tag: usize,
        na: usize,
        reaches: &[f32],
        sigma: &[f32],
        iter_seed: u64,
    ) {
        let sidx = self.scale_index(tag);
        let old_wmax = self.w_max.get(sidx);
        let off = self.strat_offset(tag);
        let sseed = iter_seed ^ 0x517C_C1B7_2722_0A95;

        if tag & VAR_FLAG == 0 {
            debug_assert_eq!(na, 2);
            let lut = &*W5_LUT;
            let bytes = self.strat.block_mut(off, STRAT2_NODE_BYTES as usize);
            let mut w_new = [0f32; NUM_CLASSES];
            let mut p0_new = [0f32; NUM_CLASSES];
            let mut new_wmax = 0f32;

            let mut h = 0usize;
            let mut bi = 0usize;
            while h + 2 <= NUM_CLASSES {
                let b0 = bytes[bi] as u32;
                let b1 = bytes[bi + 1] as u32;
                let b2 = bytes[bi + 2] as u32;
                let c0 = b0 | ((b1 & 0x0F) << 8);
                let c1 = (b1 >> 4) | (b2 << 4);
                for (j, c) in [(0usize, c0), (1usize, c1)] {
                    let hh = h + j;
                    let wc = (c & 0x1F) as usize;
                    let pc = (c >> 5) & 0x7F;
                    let w0 = if old_wmax > 0.0 {
                        lut[wc] * old_wmax
                    } else {
                        0.0
                    };
                    let p0 = pc as f32 * (1.0 / 127.0);
                    let add = reaches[hh];
                    if add > 0.0 {
                        let wt = w0 + add;
                        w_new[hh] = wt;
                        p0_new[hh] = (w0 * p0 + add * sigma[hh]) / wt;
                    } else {
                        w_new[hh] = w0;
                        p0_new[hh] = p0;
                    }
                    if w_new[hh] > new_wmax {
                        new_wmax = w_new[hh];
                    }
                }
                h += 2;
                bi += 3;
            }
            let c = u16::from_le_bytes([bytes[bi], bytes[bi + 1]]) as u32;
            let wc = (c & 0x1F) as usize;
            let pc = (c >> 5) & 0x7F;
            let w0 = if old_wmax > 0.0 {
                lut[wc] * old_wmax
            } else {
                0.0
            };
            let p0 = pc as f32 * (1.0 / 127.0);
            let add = reaches[h];
            if add > 0.0 {
                let wt = w0 + add;
                w_new[h] = wt;
                p0_new[h] = (w0 * p0 + add * sigma[h]) / wt;
            } else {
                w_new[h] = w0;
                p0_new[h] = p0;
            }
            if w_new[h] > new_wmax {
                new_wmax = w_new[h];
            }

            self.w_max.set(sidx, new_wmax);
            h = 0;
            bi = 0;
            while h + 2 <= NUM_CLASSES {
                let uw0 = round_u01(sseed, sidx as u64, (h * 2) as u64);
                let up0 = round_u01(sseed, sidx as u64, (h * 2 + 1) as u64);
                let w0c = encode_lut_unbiased(w_new[h], new_wmax, lut, W5_SPAN, uw0) as u32;
                let p0c = encode_linear_unbiased(p0_new[h], 127, up0);
                let c0 = w0c | (p0c << 5);

                let uw1 = round_u01(sseed, sidx as u64, ((h + 1) * 2) as u64);
                let up1 = round_u01(sseed, sidx as u64, ((h + 1) * 2 + 1) as u64);
                let w1c = encode_lut_unbiased(w_new[h + 1], new_wmax, lut, W5_SPAN, uw1) as u32;
                let p1c = encode_linear_unbiased(p0_new[h + 1], 127, up1);
                let c1 = w1c | (p1c << 5);

                bytes[bi] = (c0 & 0xFF) as u8;
                bytes[bi + 1] = (((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)) as u8;
                bytes[bi + 2] = ((c1 >> 4) & 0xFF) as u8;
                h += 2;
                bi += 3;
            }
            let uw = round_u01(sseed, sidx as u64, (h * 2) as u64);
            let up = round_u01(sseed, sidx as u64, (h * 2 + 1) as u64);
            let wc = encode_lut_unbiased(w_new[h], new_wmax, lut, W5_SPAN, uw) as u16;
            let pc = encode_linear_unbiased(p0_new[h], 127, up) as u16;
            let packed = wc | (pc << 5);
            let le = packed.to_le_bytes();
            bytes[bi] = le[0];
            bytes[bi + 1] = le[1];
        } else {
            let lut = &*W8_LUT;
            let bytes = self.strat.block_mut(off, na * NUM_CLASSES);
            let mut w_new = [0f32; NUM_CLASSES];
            let mut p_buf = [0f32; 7 * NUM_CLASSES];
            let mut p_heap = Vec::new();
            let pm1 = na - 1;
            let probs: &mut [f32] = if pm1 * NUM_CLASSES <= p_buf.len() {
                &mut p_buf[..pm1 * NUM_CLASSES]
            } else {
                p_heap.resize(pm1 * NUM_CLASSES, 0.0);
                &mut p_heap
            };
            let mut new_wmax = 0f32;

            for h in 0..NUM_CLASSES {
                let h_off = h * na;
                let wc = bytes[h_off] as usize;
                let w0 = if old_wmax > 0.0 {
                    lut[wc] * old_wmax
                } else {
                    0.0
                };
                let add = reaches[h];
                if add > 0.0 {
                    let wt = w0 + add;
                    w_new[h] = wt;
                    let inv_wt = 1.0 / wt;
                    for a in 0..pm1 {
                        let pa = bytes[h_off + 1 + a] as f32 * (1.0 / 255.0);
                        probs[a * NUM_CLASSES + h] =
                            (w0 * pa + add * sigma[a * NUM_CLASSES + h]) * inv_wt;
                    }
                } else {
                    w_new[h] = w0;
                    for a in 0..pm1 {
                        probs[a * NUM_CLASSES + h] = bytes[h_off + 1 + a] as f32 * (1.0 / 255.0);
                    }
                }
                if w_new[h] > new_wmax {
                    new_wmax = w_new[h];
                }
            }
            self.w_max.set(sidx, new_wmax);
            for h in 0..NUM_CLASSES {
                let h_off = h * na;
                let uw = round_u01(sseed, sidx as u64, (h * na) as u64);
                bytes[h_off] = encode_lut_unbiased(w_new[h], new_wmax, lut, W8_SPAN, uw);
                let mut rem = 255u32;
                for a in 0..pm1 {
                    let up = round_u01(sseed, sidx as u64, (h * na + 1 + a) as u64);
                    let q = encode_linear_unbiased(probs[a * NUM_CLASSES + h], 255, up).min(rem);
                    rem -= q;
                    bytes[h_off + 1 + a] = q as u8;
                }
            }
        }
    }

    pub(crate) unsafe fn average_strategy(&self, tag: usize, na: usize, out: &mut [f32]) {
        let sidx = self.scale_index(tag);
        let wm = self.w_max.get(sidx);
        let u = 1.0 / na as f32;
        if wm <= 1e-12 {
            out[..na * NUM_CLASSES].fill(u);
            return;
        }
        let off = self.strat_offset(tag);
        if tag & VAR_FLAG == 0 {
            debug_assert_eq!(na, 2);
            let lut = &*W5_LUT;
            let bytes = self.strat.block(off, STRAT2_NODE_BYTES as usize);
            let mut h = 0usize;
            let mut bi = 0usize;
            while h + 2 <= NUM_CLASSES {
                let b0 = bytes[bi] as u32;
                let b1 = bytes[bi + 1] as u32;
                let b2 = bytes[bi + 2] as u32;
                let c0 = b0 | ((b1 & 0x0F) << 8);
                let c1 = (b1 >> 4) | (b2 << 4);
                for (j, c) in [(0usize, c0), (1usize, c1)] {
                    let hh = h + j;
                    let w = lut[(c & 0x1F) as usize] * wm;
                    if w > 1e-12 {
                        let p0 = ((c >> 5) & 0x7F) as f32 * (1.0 / 127.0);
                        out[hh] = p0;
                        out[NUM_CLASSES + hh] = 1.0 - p0;
                    } else {
                        out[hh] = 0.5;
                        out[NUM_CLASSES + hh] = 0.5;
                    }
                }
                h += 2;
                bi += 3;
            }
            let c = u16::from_le_bytes([bytes[bi], bytes[bi + 1]]) as u32;
            let w = lut[(c & 0x1F) as usize] * wm;
            if w > 1e-12 {
                let p0 = ((c >> 5) & 0x7F) as f32 * (1.0 / 127.0);
                out[h] = p0;
                out[NUM_CLASSES + h] = 1.0 - p0;
            } else {
                out[h] = 0.5;
                out[NUM_CLASSES + h] = 0.5;
            }
        } else {
            let lut = &*W8_LUT;
            let bytes = self.strat.block(off, na * NUM_CLASSES);
            let pm1 = na - 1;
            for h in 0..NUM_CLASSES {
                let h_off = h * na;
                let w = lut[bytes[h_off] as usize] * wm;
                if w > 1e-12 {
                    let mut sum = 0f32;
                    for a in 0..pm1 {
                        let pa = bytes[h_off + 1 + a] as f32 * (1.0 / 255.0);
                        out[a * NUM_CLASSES + h] = pa;
                        sum += pa;
                    }
                    out[pm1 * NUM_CLASSES + h] = (1.0 - sum).max(0.0);
                } else {
                    for a in 0..na {
                        out[a * NUM_CLASSES + h] = u;
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) unsafe fn node_has_strat(&self, tag: usize) -> bool {
        self.w_max.get(self.scale_index(tag)) > 0.0
    }

    pub(crate) unsafe fn pin_forced_strat(&self, tag: usize, na: usize, sig: &[f32]) {
        if self.node_has_strat(tag) {
            return;
        }
        let ones = [1.0f32; NUM_CLASSES];
        self.add_strat_sum(tag, na, &ones, sig, 0);
    }

    pub(crate) fn discount_all(
        &mut self,
        pos: f32,
        neg: f32,
        sd: f32,
        nodes: &[PNode],
        seat_frozen: &[bool],
    ) {
        for s in self.pos_scale.as_mut_slice().iter_mut() {
            *s *= pos;
            if *s < 1e-35 {
                *s = 0.0;
            }
        }
        for s in self.neg_scale.as_mut_slice().iter_mut() {
            *s *= neg;
            if *s < 1e-35 {
                *s = 0.0;
            }
        }
        if seat_frozen.iter().any(|&f| f) {
            let na2 = self.na2_count;
            let wm = self.w_max.as_mut_slice();
            for nd in nodes {
                if nd.kind != KIND_ACTION || seat_frozen[nd.actor as usize] {
                    continue;
                }
                let sidx = scale_index_of(na2, nd.data_off);
                wm[sidx] *= sd;
            }
        } else {
            for w in self.w_max.as_mut_slice().iter_mut() {
                *w *= sd;
            }
        }
    }

    pub(crate) fn discount_nodes(
        &mut self,
        pos: f32,
        neg: f32,
        sd: f32,
        focus_nodes: &[usize],
        nodes: &[PNode],
        seat_frozen: &[bool],
    ) {
        let na2 = self.na2_count;
        let ps = self.pos_scale.as_mut_slice();
        let ns = self.neg_scale.as_mut_slice();
        let wm = self.w_max.as_mut_slice();
        for &u in focus_nodes {
            let nd = &nodes[u];
            let sidx = scale_index_of(na2, nd.data_off);
            ps[sidx] *= pos;
            if ps[sidx] < 1e-35 {
                ps[sidx] = 0.0;
            }
            ns[sidx] *= neg;
            if ns[sidx] < 1e-35 {
                ns[sidx] = 0.0;
            }
            if !seat_frozen[nd.actor as usize] {
                wm[sidx] *= sd;
            }
        }
    }

    pub(crate) fn reset_learning(&mut self, nodes: &[PNode], seat_frozen: &[bool]) {
        self.pos_scale.as_mut_slice().fill(0.0);
        self.neg_scale.as_mut_slice().fill(0.0);
        unsafe {
            self.reg.slice_mut().fill(0);
        }
        if seat_frozen.iter().any(|&f| f) {
            let na2 = self.na2_count;
            let strat_var_base = self.strat_var_base;
            let var_offsets = &self.var_offsets;
            let wm = self.w_max.as_mut_slice();
            let strat = &self.strat;
            for nd in nodes {
                if nd.kind != KIND_ACTION || seat_frozen[nd.actor as usize] {
                    continue;
                }
                let sidx = scale_index_of(na2, nd.data_off);
                wm[sidx] = 0.0;
                let off = strat_offset_of(strat_var_base, var_offsets, nd.data_off);
                let len = if nd.data_off & VAR_FLAG == 0 {
                    STRAT2_NODE_BYTES as usize
                } else {
                    nd.actions.len() * NUM_CLASSES
                };
                unsafe {
                    strat.block_mut(off, len).fill(0);
                }
            }
        } else {
            self.w_max.as_mut_slice().fill(0.0);
            unsafe {
                self.strat.slice_mut().fill(0);
            }
        }
    }

    pub(crate) fn reset_seat(&mut self, nodes: &[PNode], seat: usize) {
        let na2 = self.na2_count;
        let reg_var_base = self.reg_var_base;
        let strat_var_base = self.strat_var_base;
        let var_offsets = &self.var_offsets;
        let ps = self.pos_scale.as_mut_slice();
        let ns = self.neg_scale.as_mut_slice();
        let wm = self.w_max.as_mut_slice();
        let reg = &self.reg;
        let strat = &self.strat;
        for nd in nodes {
            if nd.kind != KIND_ACTION || nd.actor as usize != seat {
                continue;
            }
            let sidx = scale_index_of(na2, nd.data_off);
            ps[sidx] = 0.0;
            ns[sidx] = 0.0;
            wm[sidx] = 0.0;
            let roff = reg_offset_of(reg_var_base, var_offsets, nd.data_off);
            let soff = strat_offset_of(strat_var_base, var_offsets, nd.data_off);
            let (rlen, slen) = if nd.data_off & VAR_FLAG == 0 {
                (REG2_NODE_BYTES as usize, STRAT2_NODE_BYTES as usize)
            } else {
                let l = nd.actions.len() * NUM_CLASSES;
                (l, l)
            };
            unsafe {
                reg.block_mut(roff, rlen).fill(0);
                strat.block_mut(soff, slen).fill(0);
            }
        }
    }
}

#[inline]
fn decode_reg2(bytes: &[u8], ps: f32, ns: f32, out: &mut [f32]) {
    let lut = &*REG6_LUT;
    let mut h = 0usize;
    let mut bi = 0usize;
    while h + 4 <= NUM_CLASSES {
        let chunk = u64::from_le_bytes([
            bytes[bi],
            bytes[bi + 1],
            bytes[bi + 2],
            bytes[bi + 3],
            bytes[bi + 4],
            bytes[bi + 5],
            bytes[bi + 6],
            0,
        ]);
        for j in 0..4 {
            let pair = ((chunk >> (j * 14)) & 0x3FFF) as u32;
            let c0 = (pair & 0x7F) as u8;
            let c1 = ((pair >> 7) & 0x7F) as u8;
            let hh = h + j;
            out[hh] = if c0 & 0x40 == 0 {
                lut[(c0 & 0x3F) as usize] * ps
            } else {
                -(lut[(c0 & 0x3F) as usize] * ns)
            };
            out[NUM_CLASSES + hh] = if c1 & 0x40 == 0 {
                lut[(c1 & 0x3F) as usize] * ps
            } else {
                -(lut[(c1 & 0x3F) as usize] * ns)
            };
        }
        h += 4;
        bi += 7;
    }
    let pair = u16::from_le_bytes([bytes[bi], bytes[bi + 1]]);
    let c0 = (pair & 0x7F) as u8;
    let c1 = ((pair >> 7) & 0x7F) as u8;
    out[h] = if c0 & 0x40 == 0 {
        lut[(c0 & 0x3F) as usize] * ps
    } else {
        -(lut[(c0 & 0x3F) as usize] * ns)
    };
    out[NUM_CLASSES + h] = if c1 & 0x40 == 0 {
        lut[(c1 & 0x3F) as usize] * ps
    } else {
        -(lut[(c1 & 0x3F) as usize] * ns)
    };
}

#[inline]
fn encode_sm7(v: f32, max_pos: f32, max_neg: f32, u: f32) -> u64 {
    let lut = &*REG6_LUT;
    if v > 0.0 {
        encode_lut_unbiased(v, max_pos, lut, REG6_SPAN, u) as u64
    } else if v < 0.0 {
        let m = encode_lut_unbiased(-v, max_neg, lut, REG6_SPAN, u) as u64;
        if m == 0 {
            0
        } else {
            0x40 | m
        }
    } else {
        0
    }
}

#[inline]
fn encode_reg2(
    regs: &[f32],
    max_pos: f32,
    max_neg: f32,
    bytes: &mut [u8],
    iter_seed: u64,
    sidx: u64,
) {
    let mut h = 0usize;
    let mut bi = 0usize;
    while h + 4 <= NUM_CLASSES {
        let mut chunk = 0u64;
        for j in 0..4 {
            let hh = h + j;
            let u0 = round_u01(iter_seed, sidx, (hh * 2) as u64);
            let u1 = round_u01(iter_seed, sidx, (hh * 2 + 1) as u64);
            let c0 = encode_sm7(regs[hh], max_pos, max_neg, u0);
            let c1 = encode_sm7(regs[NUM_CLASSES + hh], max_pos, max_neg, u1);
            chunk |= (c0 | (c1 << 7)) << (j * 14);
        }
        let le = chunk.to_le_bytes();
        bytes[bi..bi + 7].copy_from_slice(&le[..7]);
        h += 4;
        bi += 7;
    }
    let u0 = round_u01(iter_seed, sidx, (h * 2) as u64);
    let u1 = round_u01(iter_seed, sidx, (h * 2 + 1) as u64);
    let c0 = encode_sm7(regs[h], max_pos, max_neg, u0) as u16;
    let c1 = encode_sm7(regs[NUM_CLASSES + h], max_pos, max_neg, u1) as u16;
    let pair = c0 | (c1 << 7);
    let le = pair.to_le_bytes();
    bytes[bi] = le[0];
    bytes[bi + 1] = le[1];
}

#[inline]
fn scale_index_of(na2_count: usize, tag: usize) -> usize {
    if tag & VAR_FLAG == 0 {
        tag
    } else {
        na2_count + (tag & !VAR_FLAG)
    }
}

#[inline]
fn reg_offset_of(reg_var_base: u64, var_offsets: &[u64], tag: usize) -> usize {
    if tag & VAR_FLAG == 0 {
        (tag as u64 * REG2_NODE_BYTES) as usize
    } else {
        (reg_var_base + var_offsets[tag & !VAR_FLAG]) as usize
    }
}

#[inline]
fn strat_offset_of(strat_var_base: u64, var_offsets: &[u64], tag: usize) -> usize {
    if tag & VAR_FLAG == 0 {
        (tag as u64 * STRAT2_NODE_BYTES) as usize
    } else {
        (strat_var_base + var_offsets[tag & !VAR_FLAG]) as usize
    }
}
