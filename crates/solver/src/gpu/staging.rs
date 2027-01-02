//! Host staging buffers for GPU arena uploads and downloads.
//!
//! Prefers cached (not write-combined) page-locked host memory (`cuMemHostAlloc`)
//! pooled across solves to avoid repeated Windows WDDM pinning overhead.
//!
//! On Windows WDDM (NVIDIA CUDA 12/13 drivers), `cuMemHostAlloc` can fail with
//! `CUDA_ERROR_ALREADY_MAPPED` (208) under VRAM/WDDM shared-memory pressure or
//! host VA contention, and once triggered it poisons every subsequent
//! `cuMemHostAlloc` call in the same process. Because `GpuSolver` uses
//! `h_staging` strictly as a host `&[f32]`/`&mut [f32]` slice with synchronous
//! `clone_htod` / `memcpy_dtoh`, host pinning is purely a DMA optimization:
//! any `cuMemHostAlloc` failure falls back transparently to pageable `Vec<f32>`
//! instead of failing `GpuSolver::new_auto` onto CPU, and
//! `CUDA_ERROR_ALREADY_MAPPED` disables further `cuMemHostAlloc` calls for the
//! remainder of the process.

use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Mutex,
};

use cudarc::driver::{sys, CudaContext, DriverError};

use super::e;

/// Cap pooled host staging memory at 256 MB (64M floats) so ordinary report
/// and sweep boards reuse pinned memory without holding an occasional huge
/// tree's staging buffer pinned indefinitely.
const STAGING_POOL_MAX_FLOATS: usize = 64 * 1024 * 1024;

static STAGING_POOL: StagingPool<CudaPinned> = StagingPool::new(STAGING_POOL_MAX_FLOATS);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PinnedAllocError {
    /// `CUDA_ERROR_ALREADY_MAPPED` (208): poisons all later `cuMemHostAlloc`
    /// calls in this process on Windows WDDM.
    AlreadyMapped,
    /// Any other `cuMemHostAlloc` failure (e.g. `CUDA_ERROR_OUT_OF_MEMORY`).
    Other,
}

fn classify_pinned_error(err: DriverError) -> PinnedAllocError {
    if err.0 == sys::CUresult::CUDA_ERROR_ALREADY_MAPPED {
        PinnedAllocError::AlreadyMapped
    } else {
        PinnedAllocError::Other
    }
}

pub(crate) trait PinnedBlock: Send + Sync {
    fn as_slice(&self, len: usize) -> &[f32];
    fn as_mut_slice(&mut self, len: usize) -> &mut [f32];
}

pub(crate) struct CudaPinned {
    ctx: Arc<CudaContext>,
    ptr: *mut f32,
}

unsafe impl Send for CudaPinned {}
unsafe impl Sync for CudaPinned {}

impl CudaPinned {
    fn alloc(ctx: &Arc<CudaContext>, len: usize) -> Result<Self, PinnedAllocError> {
        let bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or(PinnedAllocError::Other)?;
        let ptr = unsafe { cudarc::driver::result::malloc_host(bytes, 0) }
            .map_err(classify_pinned_error)?;
        Ok(Self {
            ctx: ctx.clone(),
            ptr: ptr as *mut f32,
        })
    }
}

impl PinnedBlock for CudaPinned {
    fn as_slice(&self, len: usize) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.ptr, len) }
    }

    fn as_mut_slice(&mut self, len: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }
}

impl Drop for CudaPinned {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        unsafe {
            cudarc::driver::result::free_host(self.ptr as _).ok();
        }
    }
}

struct PooledEntry<P> {
    block: P,
    len: usize,
}

struct StagingPool<P> {
    max_pooled_floats: usize,
    slot: Mutex<Option<PooledEntry<P>>>,
    keepers: AtomicUsize,
    pinned_disabled: AtomicBool,
}

impl<P: PinnedBlock> StagingPool<P> {
    const fn new(max_pooled_floats: usize) -> Self {
        Self {
            max_pooled_floats,
            slot: Mutex::new(None),
            keepers: AtomicUsize::new(0),
            pinned_disabled: AtomicBool::new(false),
        }
    }

    fn staging_pooled(&self, len: usize) -> bool {
        len <= self.max_pooled_floats || self.keepers.load(Ordering::SeqCst) > 0
    }

    fn is_pinned_disabled(&self) -> bool {
        self.pinned_disabled.load(Ordering::Acquire)
    }

    fn disable_pinned(&self, log: bool) {
        let was_disabled = self.pinned_disabled.swap(true, Ordering::SeqCst);
        let dropped = self.slot.lock().ok().and_then(|mut s| s.take());
        // Free outside the pool mutex so cuMemFreeHost never runs under lock.
        drop(dropped);
        if !was_disabled && log {
            eprintln!(
                "gpu: pinned host staging disabled after CUDA_ERROR_ALREADY_MAPPED; \
                 using pageable host staging"
            );
        }
    }

    fn acquire_keeper(&self) {
        self.keepers.fetch_add(1, Ordering::SeqCst);
    }

    fn release_keeper(&self) {
        if self.keepers.fetch_sub(1, Ordering::SeqCst) > 1 {
            return;
        }
        let big = self
            .slot
            .lock()
            .ok()
            .and_then(|mut slot| slot.take_if(|entry| entry.len > self.max_pooled_floats));
        drop(big);
    }

    fn take_or_evict(&self, need: usize) -> Option<PooledEntry<P>> {
        let cached = self.slot.lock().ok().and_then(|mut slot| slot.take());
        match cached {
            Some(entry) if entry.len >= need => Some(entry),
            Some(too_small) => {
                // Release the smaller cached pinned buffer BEFORE attempting a
                // larger allocation so WDDM never holds both pinned buffers at
                // once (including when `need > max_pooled_floats`).
                drop(too_small);
                None
            }
            None => None,
        }
    }

    fn return_to_pool(&self, entry: PooledEntry<P>) {
        if self.is_pinned_disabled() || !self.staging_pooled(entry.len) {
            drop(entry);
            return;
        }
        let evicted = if let Ok(mut slot) = self.slot.lock() {
            let keep = slot.as_ref().is_none_or(|b| entry.len >= b.len);
            if keep {
                slot.replace(entry)
            } else {
                Some(entry)
            }
        } else {
            Some(entry)
        };
        // Free any evicted/unkept block outside the pool mutex.
        drop(evicted);
    }

    fn acquire_with<'a>(
        &'a self,
        min_len: usize,
        alloc_fn: impl FnOnce(usize) -> Result<P, PinnedAllocError>,
        log: bool,
    ) -> Result<StagingBuf<'a, P>, String> {
        let need = min_len.max(1);
        if self.is_pinned_disabled() {
            return StagingBuf::pageable(need);
        }
        let pooled = self.staging_pooled(need);
        if let Some(entry) = self.take_or_evict(need) {
            return Ok(StagingBuf::pinned(self, entry.block, entry.len, pooled));
        }
        match alloc_fn(need) {
            Ok(block) => Ok(StagingBuf::pinned(self, block, need, pooled)),
            Err(PinnedAllocError::AlreadyMapped) => {
                self.disable_pinned(log);
                StagingBuf::pageable(need)
            }
            Err(PinnedAllocError::Other) => StagingBuf::pageable(need),
        }
    }

    #[cfg(any(feature = "preflop-research", test))]
    fn new_or_pageable_with<'a>(
        &'a self,
        len: usize,
        alloc_fn: impl FnOnce(usize) -> Result<P, PinnedAllocError>,
        log: bool,
    ) -> Result<StagingBuf<'a, P>, String> {
        let alloc_len = len.max(1);
        if alloc_len <= 1 || self.is_pinned_disabled() {
            return StagingBuf::pageable(alloc_len);
        }
        match alloc_fn(alloc_len) {
            Ok(block) => Ok(StagingBuf::pinned(self, block, alloc_len, false)),
            Err(PinnedAllocError::AlreadyMapped) => {
                self.disable_pinned(log);
                StagingBuf::pageable(alloc_len)
            }
            Err(PinnedAllocError::Other) => StagingBuf::pageable(alloc_len),
        }
    }

    fn try_pinned_with<'a>(
        &'a self,
        len: usize,
        alloc_fn: impl FnOnce(usize) -> Result<P, PinnedAllocError>,
        log: bool,
    ) -> Result<StagingBuf<'a, P>, PinnedAllocError> {
        let alloc_len = len.max(1);
        if self.is_pinned_disabled() {
            return Err(PinnedAllocError::AlreadyMapped);
        }
        match alloc_fn(alloc_len) {
            Ok(block) => Ok(StagingBuf::pinned(self, block, alloc_len, false)),
            Err(PinnedAllocError::AlreadyMapped) => {
                self.disable_pinned(log);
                Err(PinnedAllocError::AlreadyMapped)
            }
            Err(PinnedAllocError::Other) => Err(PinnedAllocError::Other),
        }
    }
}

/// While one of these lives, the pinned staging buffer goes from solve to
/// solve whatever its size: a report's flops need several hundred MB each,
/// and pinning and freeing that much takes the card's time on every flop.
/// The last one dropped gives back a buffer over the usual cap.
pub struct KeepStaging(());

impl KeepStaging {
    #[allow(clippy::new_without_default)] // it does something: not a value to default to
    pub fn new() -> KeepStaging {
        STAGING_POOL.acquire_keeper();
        KeepStaging(())
    }
}

impl Drop for KeepStaging {
    fn drop(&mut self) {
        STAGING_POOL.release_keeper();
    }
}

enum Backing<'a, P: PinnedBlock> {
    Pinned {
        pool: &'a StagingPool<P>,
        block: Option<P>,
        len: usize,
        pooled: bool,
    },
    Pageable(Vec<f32>),
}

/// Host staging buffer: cached page-locked memory when available, or ordinary
/// pageable `Vec<f32>` if host pinning fails (for example after Windows WDDM
/// `CUDA_ERROR_ALREADY_MAPPED`).
pub(crate) struct StagingBuf<'a, P: PinnedBlock> {
    backing: Backing<'a, P>,
}

impl<'a, P: PinnedBlock> StagingBuf<'a, P> {
    fn pinned(pool: &'a StagingPool<P>, block: P, len: usize, pooled: bool) -> Self {
        Self {
            backing: Backing::Pinned {
                pool,
                block: Some(block),
                len,
                pooled,
            },
        }
    }

    fn pageable(len: usize) -> Result<Self, String> {
        let alloc_len = len.max(1);
        let mut buf = Vec::new();
        buf.try_reserve_exact(alloc_len).map_err(|err| {
            format!(
                "host staging allocation ({} bytes): {err}",
                alloc_len.saturating_mul(std::mem::size_of::<f32>())
            )
        })?;
        buf.resize(alloc_len, 0.0);
        Ok(Self {
            backing: Backing::Pageable(buf),
        })
    }

    pub(crate) fn as_slice(&self) -> &[f32] {
        match &self.backing {
            Backing::Pinned {
                block: Some(block),
                len,
                ..
            } => block.as_slice(*len),
            Backing::Pinned { block: None, .. } => &[],
            Backing::Pageable(buf) => buf.as_slice(),
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [f32] {
        match &mut self.backing {
            Backing::Pinned {
                block: Some(block),
                len,
                ..
            } => block.as_mut_slice(*len),
            Backing::Pinned { block: None, .. } => &mut [],
            Backing::Pageable(buf) => buf.as_mut_slice(),
        }
    }

    #[cfg(test)]
    fn is_pinned(&self) -> bool {
        matches!(self.backing, Backing::Pinned { .. })
    }
}

impl<P: PinnedBlock> Drop for StagingBuf<'_, P> {
    fn drop(&mut self) {
        if let Backing::Pinned {
            pool,
            block,
            len,
            pooled,
        } = &mut self.backing
        {
            if let Some(block) = block.take() {
                if *pooled {
                    pool.return_to_pool(PooledEntry { block, len: *len });
                }
            }
        }
    }
}

/// Process-backed host staging buffer used by [`super::GpuSolver`] and
/// [`crate::preflop::PreflopGpu`].
pub(crate) type PinnedBuf = StagingBuf<'static, CudaPinned>;

impl PinnedBuf {
    /// Allocate an unpooled staging buffer of `len` floats, falling back to
    /// pageable host memory if `cuMemHostAlloc` fails. Single-float
    /// placeholders (`len <= 1`) use pageable memory directly without invoking
    /// `cuMemHostAlloc`.
    #[cfg(feature = "preflop-research")]
    pub(crate) fn new(ctx: &Arc<CudaContext>, len: usize) -> Result<PinnedBuf, String> {
        if len <= 1 {
            return StagingBuf::pageable(1);
        }
        ctx.bind_to_thread().map_err(e)?;
        STAGING_POOL.new_or_pageable_with(len, |n| CudaPinned::alloc(ctx, n), true)
    }

    /// Allocate an unpooled page-locked buffer without falling back to
    /// pageable memory. Used where callers prefer temporary `clone_dtoh`
    /// downloads over retaining a large pageable snapshot buffer.
    pub(crate) fn try_pinned(ctx: &Arc<CudaContext>, len: usize) -> Result<PinnedBuf, String> {
        ctx.bind_to_thread().map_err(e)?;
        STAGING_POOL
            .try_pinned_with(len, |n| CudaPinned::alloc(ctx, n), true)
            .map_err(|err| match err {
                PinnedAllocError::AlreadyMapped => {
                    "cuda: pinned host memory unavailable (CUDA_ERROR_ALREADY_MAPPED)".into()
                }
                PinnedAllocError::Other => "cuda: pinned host memory allocation failed".into(),
            })
    }

    /// Acquire a pooled staging buffer of at least `min_len` floats, reusing
    /// the last returned pinned buffer to avoid repeated Windows WDDM
    /// page-locking (`cuMemHostAlloc`/`cuMemFreeHost`) across solves.
    ///
    /// If `cuMemHostAlloc` fails (including `CUDA_ERROR_ALREADY_MAPPED`),
    /// transparently falls back to a pageable `Vec<f32>` so the GPU solver
    /// continues running on CUDA instead of falling back to CPU.
    pub(crate) fn acquire(ctx: &Arc<CudaContext>, min_len: usize) -> Result<PinnedBuf, String> {
        ctx.bind_to_thread().map_err(e)?;
        STAGING_POOL.acquire_with(min_len, |n| CudaPinned::alloc(ctx, n), true)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    };

    use super::*;

    struct MockStats {
        alloc_calls: AtomicUsize,
        free_calls: AtomicUsize,
        live_blocks: AtomicUsize,
        live_floats: AtomicUsize,
        peak_live_blocks: AtomicUsize,
        peak_live_floats: AtomicUsize,
        fail_plan: Mutex<Vec<Result<(), PinnedAllocError>>>,
        poison_after_other: AtomicBool,
        poisoned: AtomicBool,
    }

    impl MockStats {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                alloc_calls: AtomicUsize::new(0),
                free_calls: AtomicUsize::new(0),
                live_blocks: AtomicUsize::new(0),
                live_floats: AtomicUsize::new(0),
                peak_live_blocks: AtomicUsize::new(0),
                peak_live_floats: AtomicUsize::new(0),
                fail_plan: Mutex::new(Vec::new()),
                poison_after_other: AtomicBool::new(false),
                poisoned: AtomicBool::new(false),
            })
        }

        fn push_outcomes(&self, outcomes: &[Result<(), PinnedAllocError>]) {
            let mut plan = self.fail_plan.lock().unwrap();
            plan.extend_from_slice(outcomes);
        }

        fn alloc(self: &Arc<Self>, len: usize) -> Result<MockPinned, PinnedAllocError> {
            self.alloc_calls.fetch_add(1, Ordering::SeqCst);
            if self.poisoned.load(Ordering::SeqCst) {
                return Err(PinnedAllocError::AlreadyMapped);
            }
            let next = {
                let mut plan = self.fail_plan.lock().unwrap();
                if plan.is_empty() {
                    Ok(())
                } else {
                    plan.remove(0)
                }
            };
            match next {
                Ok(()) => {
                    let blocks = self.live_blocks.fetch_add(1, Ordering::SeqCst) + 1;
                    self.peak_live_blocks.fetch_max(blocks, Ordering::SeqCst);
                    let floats = self.live_floats.fetch_add(len, Ordering::SeqCst) + len;
                    self.peak_live_floats.fetch_max(floats, Ordering::SeqCst);
                    Ok(MockPinned {
                        data: vec![0.0; len],
                        stats: self.clone(),
                        on_drop: None,
                    })
                }
                Err(PinnedAllocError::AlreadyMapped) => {
                    self.poisoned.store(true, Ordering::SeqCst);
                    Err(PinnedAllocError::AlreadyMapped)
                }
                Err(PinnedAllocError::Other) => {
                    if self.poison_after_other.load(Ordering::SeqCst) {
                        self.poisoned.store(true, Ordering::SeqCst);
                    }
                    Err(PinnedAllocError::Other)
                }
            }
        }
    }

    struct MockPinned {
        data: Vec<f32>,
        stats: Arc<MockStats>,
        on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
    }

    impl PinnedBlock for MockPinned {
        fn as_slice(&self, len: usize) -> &[f32] {
            &self.data[..len]
        }

        fn as_mut_slice(&mut self, len: usize) -> &mut [f32] {
            &mut self.data[..len]
        }
    }

    impl Drop for MockPinned {
        fn drop(&mut self) {
            if let Some(cb) = self.on_drop.take() {
                cb();
            }
            self.stats.free_calls.fetch_add(1, Ordering::SeqCst);
            self.stats.live_blocks.fetch_sub(1, Ordering::SeqCst);
            self.stats
                .live_floats
                .fetch_sub(self.data.len(), Ordering::SeqCst);
        }
    }

    #[test]
    fn classify_already_mapped_vs_other_driver_errors() {
        assert_eq!(
            classify_pinned_error(DriverError(sys::CUresult::CUDA_ERROR_ALREADY_MAPPED)),
            PinnedAllocError::AlreadyMapped
        );
        assert_eq!(
            classify_pinned_error(DriverError(sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY)),
            PinnedAllocError::Other
        );
    }

    #[test]
    fn already_mapped_falls_back_to_pageable_and_disables_future_pinning() {
        let pool = StagingPool::<MockPinned>::new(1024);
        let stats = MockStats::new();
        stats.push_outcomes(&[Err(PinnedAllocError::AlreadyMapped)]);

        // Simulate 32 consecutive HU postflop solves (matching the 31-failure live run).
        for round in 0..32usize {
            let need = 64 + (round % 5) * 17;
            let mut buf = pool
                .acquire_with(need, |n| stats.alloc(n), false)
                .expect("pageable fallback must succeed");
            assert!(!buf.is_pinned());
            assert_eq!(buf.as_slice().len(), need);
            buf.as_mut_slice()[0] = round as f32;
            buf.as_mut_slice()[need - 1] = (round * 2) as f32;
            assert_eq!(buf.as_slice()[0], round as f32);
            assert_eq!(buf.as_slice()[need - 1], (round * 2) as f32);
        }

        // Only the first solve attempted cuMemHostAlloc; the next 31 skipped it immediately.
        assert_eq!(stats.alloc_calls.load(Ordering::SeqCst), 1);
        assert_eq!(stats.live_blocks.load(Ordering::SeqCst), 0);
        assert!(pool.is_pinned_disabled());
    }

    #[test]
    fn wddm_oom_then_poisoned_already_mapped_never_fails_solver() {
        // Reproduces the Windows WDDM driver bug: a large OOM poisons all later
        // cuMemHostAlloc calls into returning CUDA_ERROR_ALREADY_MAPPED.
        let pool = StagingPool::<MockPinned>::new(1024);
        let stats = MockStats::new();
        stats.poison_after_other.store(true, Ordering::SeqCst);
        stats.push_outcomes(&[
            Ok(()),                       // solve 1 succeeds pinned (256 floats)
            Err(PinnedAllocError::Other), // solve 2 hits WDDM OOM on 2048 floats -> poisons driver
        ]);

        // Solve 1: pinned and returned to pool.
        {
            let buf = pool.acquire_with(256, |n| stats.alloc(n), false).unwrap();
            assert!(buf.is_pinned());
        }
        assert_eq!(stats.live_blocks.load(Ordering::SeqCst), 1);

        // Solve 2: larger than pool cap; evicts cached 256-float buffer BEFORE allocating,
        // hits OOM, falls back to pageable.
        {
            let buf = pool.acquire_with(2048, |n| stats.alloc(n), false).unwrap();
            assert!(!buf.is_pinned());
            assert_eq!(buf.as_slice().len(), 2048);
        }
        assert_eq!(stats.peak_live_blocks.load(Ordering::SeqCst), 1);
        assert_eq!(stats.live_blocks.load(Ordering::SeqCst), 0);
        assert!(!pool.is_pinned_disabled());

        // Solve 3: poisoned driver returns ALREADY_MAPPED -> disables pinning & falls back.
        {
            let buf = pool.acquire_with(128, |n| stats.alloc(n), false).unwrap();
            assert!(!buf.is_pinned());
            assert_eq!(buf.as_slice().len(), 128);
        }
        assert!(pool.is_pinned_disabled());
        assert_eq!(stats.alloc_calls.load(Ordering::SeqCst), 3);

        // Solves 4..10: skip cuMemHostAlloc completely and still succeed on pageable memory.
        for _ in 0..7 {
            let buf = pool.acquire_with(512, |n| stats.alloc(n), false).unwrap();
            assert!(!buf.is_pinned());
            assert_eq!(buf.as_slice().len(), 512);
        }
        assert_eq!(stats.alloc_calls.load(Ordering::SeqCst), 3);
        assert_eq!(stats.live_blocks.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn transient_oom_falls_back_without_disabling_future_pinned_allocs() {
        let pool = StagingPool::<MockPinned>::new(1024);
        let stats = MockStats::new();
        stats.push_outcomes(&[Err(PinnedAllocError::Other), Ok(())]);

        let fallback = pool.acquire_with(512, |n| stats.alloc(n), false).unwrap();
        assert!(!fallback.is_pinned());
        assert!(!pool.is_pinned_disabled());
        drop(fallback);

        let recovered = pool.acquire_with(256, |n| stats.alloc(n), false).unwrap();
        assert!(recovered.is_pinned());
        assert_eq!(recovered.as_slice().len(), 256);
        drop(recovered);

        // Reused from pool on the next solve without another alloc.
        let reused = pool.acquire_with(128, |n| stats.alloc(n), false).unwrap();
        assert!(reused.is_pinned());
        assert_eq!(reused.as_slice().len(), 256);
        assert_eq!(stats.alloc_calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn oversized_request_evicts_smaller_pooled_buffer_before_allocating() {
        let pool = StagingPool::<MockPinned>::new(256);
        let stats = MockStats::new();

        {
            let small = pool.acquire_with(200, |n| stats.alloc(n), false).unwrap();
            assert!(small.is_pinned());
        }
        assert_eq!(stats.live_blocks.load(Ordering::SeqCst), 1);

        // Request > max_pooled_floats (500 > 256): must free the 200-float pooled
        // buffer BEFORE allocating the 500-float replacement so peak live blocks stays 1.
        {
            let big = pool.acquire_with(500, |n| stats.alloc(n), false).unwrap();
            assert!(big.is_pinned());
            assert_eq!(stats.peak_live_blocks.load(Ordering::SeqCst), 1);
            assert_eq!(stats.peak_live_floats.load(Ordering::SeqCst), 500);
        }
        // Oversized buffer is not pooled when no KeepStaging guard is active.
        assert_eq!(stats.live_blocks.load(Ordering::SeqCst), 0);
        assert_eq!(stats.free_calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn keep_staging_retains_oversized_buffer_and_releases_on_last_drop() {
        let pool = StagingPool::<MockPinned>::new(256);
        let stats = MockStats::new();

        pool.acquire_keeper();
        pool.acquire_keeper();
        {
            let big = pool.acquire_with(600, |n| stats.alloc(n), false).unwrap();
            assert!(big.is_pinned());
        }
        // Retained across solves while a keeper is alive.
        assert_eq!(stats.live_blocks.load(Ordering::SeqCst), 1);
        {
            let reused = pool.acquire_with(400, |n| stats.alloc(n), false).unwrap();
            assert!(reused.is_pinned());
            assert_eq!(reused.as_slice().len(), 600);
        }
        assert_eq!(stats.alloc_calls.load(Ordering::SeqCst), 1);

        // Dropping one of two keepers leaves the oversized buffer cached.
        pool.release_keeper();
        assert_eq!(stats.live_blocks.load(Ordering::SeqCst), 1);

        // Dropping the last keeper frees the oversized buffer.
        pool.release_keeper();
        assert_eq!(stats.live_blocks.load(Ordering::SeqCst), 0);
        assert_eq!(stats.free_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn single_float_placeholder_and_try_pinned_respect_disabled_flag() {
        let pool = StagingPool::<MockPinned>::new(256);
        let stats = MockStats::new();

        // 1-float placeholder (used when continuation releases h_staging) skips cuMemHostAlloc.
        let placeholder = pool
            .new_or_pageable_with(1, |n| stats.alloc(n), false)
            .unwrap();
        assert!(!placeholder.is_pinned());
        assert_eq!(placeholder.as_slice().len(), 1);
        assert_eq!(stats.alloc_calls.load(Ordering::SeqCst), 0);

        // PreflopGpu::sync_to_cpu uses try_pinned: on AlreadyMapped it disables
        // pinning globally and returns Err without retaining a large pageable buffer.
        stats.push_outcomes(&[Err(PinnedAllocError::AlreadyMapped)]);
        assert_eq!(
            pool.try_pinned_with(4096, |n| stats.alloc(n), false).err(),
            Some(PinnedAllocError::AlreadyMapped)
        );
        assert!(pool.is_pinned_disabled());
        assert_eq!(stats.alloc_calls.load(Ordering::SeqCst), 1);

        // Subsequent try_pinned skips cuMemHostAlloc immediately.
        assert_eq!(
            pool.try_pinned_with(4096, |n| stats.alloc(n), false).err(),
            Some(PinnedAllocError::AlreadyMapped)
        );
        assert_eq!(stats.alloc_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn evicted_pooled_block_is_dropped_outside_pool_mutex() {
        let pool = Arc::new(StagingPool::<MockPinned>::new(1024));
        let stats = MockStats::new();

        let small = pool
            .acquire_with(
                100,
                |n| {
                    let mut block = stats.alloc(n)?;
                    let pool_for_drop = pool.clone();
                    block.on_drop = Some(Box::new(move || {
                        // Would deadlock if StagingPool::return_to_pool dropped the
                        // evicted block while holding `pool.slot`.
                        let _guard = pool_for_drop
                            .slot
                            .try_lock()
                            .expect("pool mutex must not be held during free");
                    }));
                    Ok(block)
                },
                false,
            )
            .unwrap();
        let bigger = pool.acquire_with(200, |n| stats.alloc(n), false).unwrap();

        drop(small); // placed in pool
        drop(bigger); // replaces and evicts `small` outside mutex
        assert_eq!(stats.live_blocks.load(Ordering::SeqCst), 1);
        assert_eq!(stats.free_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn concurrent_pinned_buf_drop_after_already_mapped_frees_instead_of_pooling() {
        let pool = StagingPool::<MockPinned>::new(1024);
        let stats = MockStats::new();
        stats.push_outcomes(&[Ok(()), Err(PinnedAllocError::AlreadyMapped)]);

        // Solver A acquired a pinned buffer before WDDM got poisoned.
        let solver_a = pool.acquire_with(128, |n| stats.alloc(n), false).unwrap();
        assert!(solver_a.is_pinned());

        // Solver B concurrently hits ALREADY_MAPPED -> disables pinning & uses pageable.
        let solver_b = pool.acquire_with(256, |n| stats.alloc(n), false).unwrap();
        assert!(!solver_b.is_pinned());
        assert!(pool.is_pinned_disabled());

        // When solver A finishes, its pinned buffer is freed instead of retained in the pool.
        drop(solver_a);
        assert_eq!(stats.live_blocks.load(Ordering::SeqCst), 0);
        assert_eq!(stats.free_calls.load(Ordering::SeqCst), 1);
        drop(solver_b);
    }
}
