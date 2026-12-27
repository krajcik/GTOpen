//! macOS Metal batch evaluator for paired closing all-in Monte Carlo (`3..=8` live seats).
//!
//! GPU generates card-disjoint opponent deals (via O(1) Vose alias tables for
//! arbitrary continuous weights), 5-card boards, 7-card hand ranks, and per-pot
//! winner masks for Call and Fold. All ICM/PKO monetary payouts remain strictly
//! in `f64` on CPU through [`BranchPricer`].

use std::{
    collections::HashMap,
    ffi::CString,
    hash::{BuildHasherDefault, Hasher},
    os::raw::c_char,
    sync::{Mutex, OnceLock},
};

use super::{weighted_combos, BranchPricer, ClosingCallSpot, SettledShowdown, WonKey};
use crate::cards::Card;

pub(super) const METAL_MIN_SAMPLES: u64 = 4_096;
pub(super) const METAL_MAX_CHUNK: usize = 1_024_000;
const METAL_MAX_WORDS: usize = 20_480;

extern "C" {
    fn gtopen_joint_allin_metal_init(
        source_utf8: *const c_char,
        max_count: usize,
        max_words: usize,
    ) -> i32;
    fn gtopen_joint_allin_metal_run(
        input_words: *const u32,
        nwords: usize,
        out_quads: *mut [u32; 4],
        count: usize,
    ) -> i32;
}

static METAL_ENGINE: OnceLock<Result<Mutex<()>, i32>> = OnceLock::new();

fn engine_result() -> &'static Result<Mutex<()>, i32> {
    METAL_ENGINE.get_or_init(|| {
        let Ok(src) = CString::new(include_str!("paired.metal")) else {
            return Err(3);
        };
        // SAFETY: called once inside OnceLock before any dispatch runs.
        let rc = unsafe {
            gtopen_joint_allin_metal_init(src.as_ptr(), METAL_MAX_CHUNK, METAL_MAX_WORDS)
        };
        if rc == 0 {
            Ok(Mutex::new(()))
        } else {
            Err(rc)
        }
    })
}

fn engine() -> Option<&'static Mutex<()>> {
    engine_result().as_ref().ok()
}

#[cfg(test)]
std::thread_local! {
    static FORCE_UNAVAILABLE_ON_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static METAL_RUN_DONE_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(super) fn is_available() -> bool {
    #[cfg(test)]
    if FORCE_UNAVAILABLE_ON_THREAD.with(|f| f.get()) {
        return false;
    }
    engine().is_some()
}

#[cfg(test)]
pub(super) fn set_force_unavailable(force: bool) {
    FORCE_UNAVAILABLE_ON_THREAD.with(|f| f.set(force));
}

#[cfg(test)]
pub(super) fn reset_run_done_hits() {
    METAL_RUN_DONE_HITS.with(|c| c.set(0));
}

#[cfg(test)]
pub(super) fn take_run_done_hits() -> u64 {
    METAL_RUN_DONE_HITS.with(|c| c.replace(0))
}

#[cfg(test)]
pub(super) fn init_error_code() -> Option<i32> {
    engine_result().as_ref().err().copied()
}

#[derive(Default)]
struct FastU64Hasher(u64);

impl Hasher for FastU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (self.0 >> 32)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = 0u64;
        for &b in bytes {
            h = h.rotate_left(8) ^ (b as u64);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

type CompactPayCache = HashMap<u64, (f64, f64, f64), BuildHasherDefault<FastU64Hasher>>;

/// Pooled `f64` paired Monte Carlo summary produced from Metal winner masks + CPU `BranchPricer`.
pub(super) struct MetalBatchStats {
    pub samples: u64,
    pub call_ev: f64,
    pub fold_ev: f64,
    pub diff_ev: f64,
    pub diff_ci95: f64,
    pub chip_diff_bb: f64,
    pub main_pot_share: f64,
    pub any_bounty_prob: f64,
    pub bounty_without_main_prob: f64,
    pub mean_call_cash_bounty: f64,
}

pub(super) enum MetalRunOutcome {
    Done(MetalBatchStats),
    /// A GPU lane hit the per-lane sampling retry limit; caller falls back to CPU.
    Exhausted,
    /// Metal device or command buffer unavailable; caller falls back to CPU.
    Unavailable,
    /// Cooperative stop flag fired between chunks.
    Stopped,
}

/// Reusable GPU input header + Vose alias tables for one `(spot, hero_cards)`.
pub(super) struct PreparedMetalSpot {
    words: Vec<u32>,
    compact_to_seat: [usize; 8],
    k: usize,
    n_call_pots: usize,
    n_fold_pots: usize,
    call_cache: CompactPayCache,
    fold_cache: CompactPayCache,
    out_buf: Vec<[u32; 4]>,
}

/// Build Vose's O(1) alias table in `f64` and pack each entry as `(thresh_u32, prim | alias<<16)`.
/// Returns `false` if any strictly positive probability underflows to `thresh == 0`,
/// signaling the caller to fall back to the `f64` CPU sampler without dropping rare combos.
fn push_vose_alias_words(combos: &[(Card, Card, f64)], out: &mut Vec<u32>) -> bool {
    let m = combos.len();
    debug_assert!(m >= 1);
    let total: f64 = combos.iter().map(|c| c.2).sum();
    let mut scaled: Vec<f64> = combos.iter().map(|c| c.2 * (m as f64) / total).collect();
    let mut small = Vec::with_capacity(m);
    let mut large = Vec::with_capacity(m);
    for (i, &p) in scaled.iter().enumerate() {
        if p < 1.0 {
            small.push(i);
        } else {
            large.push(i);
        }
    }
    let mut prob = vec![1.0f64; m];
    let mut alias: Vec<usize> = (0..m).collect();
    while let (Some(s), Some(l)) = (small.pop(), large.pop()) {
        prob[s] = scaled[s];
        alias[s] = l;
        scaled[l] = (scaled[l] + scaled[s]) - 1.0;
        if scaled[l] < 1.0 {
            small.push(l);
        } else {
            large.push(l);
        }
    }
    for i in 0..m {
        let prim = (combos[i].0 as u32) | ((combos[i].1 as u32) << 8);
        let a_idx = alias[i];
        let ali = (combos[a_idx].0 as u32) | ((combos[a_idx].1 as u32) << 8);
        let thresh_f = (prob[i] * 4_294_967_296.0).round();
        if thresh_f >= 4_294_967_296.0 {
            // Ensure even max u32 value selects `prim` when probability rounds to 1.0.
            out.push(u32::MAX);
            out.push(prim | (prim << 16));
        } else {
            let thresh = (thresh_f.max(0.0) as u64).min(u32::MAX as u64) as u32;
            if prob[i] > 0.0 && thresh == 0 {
                return false;
            }
            out.push(thresh);
            out.push(prim | (ali << 16));
        }
    }
    true
}

fn pack_pot_elig(pots: &[(f64, u32)], seat_to_compact: &[u8; 9]) -> (u32, u32) {
    let (mut lo, mut hi) = (0u32, 0u32);
    for (p, &(_, elig)) in pots.iter().enumerate() {
        let mut m = elig;
        let mut cmask = 0u32;
        while m != 0 {
            let s = m.trailing_zeros() as usize;
            m &= m - 1;
            cmask |= 1u32 << seat_to_compact[s];
        }
        if p < 4 {
            lo |= cmask << (p * 8);
        } else {
            hi |= cmask << ((p - 4) * 8);
        }
    }
    (lo, hi)
}

#[inline]
fn decode_compact_key(key_u64: u64, n_pots: usize, compact_to_seat: &[usize; 8]) -> WonKey {
    let mut masks = [0u32; 8];
    for (p, slot) in masks.iter_mut().enumerate().take(n_pots) {
        let mut cm = ((key_u64 >> (p * 8)) & 0xFF) as u32;
        let mut sm = 0u32;
        while cm != 0 {
            let bit = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            sm |= 1u32 << compact_to_seat[bit];
        }
        *slot = sm;
    }
    WonKey {
        len: n_pots as u8,
        masks,
    }
}

impl PreparedMetalSpot {
    /// Returns `Ok(None)` when a positive weight underflows 32-bit Vose precision so
    /// the caller transparently falls back to the `f64` CPU sampler.
    pub(super) fn new(
        spot: &ClosingCallSpot,
        hero_cards: (Card, Card),
        settled_call: &SettledShowdown,
        settled_fold: &SettledShowdown,
    ) -> Result<Option<Self>, String> {
        let k = spot.call_live.count_ones() as usize;
        debug_assert!((3..=8).contains(&k));
        let hero_mask = (1u64 << hero_cards.0) | (1u64 << hero_cards.1);

        let mut opp_entries = Vec::with_capacity(spot.opponent_ranges.len());
        for &(seat, ref range) in &spot.opponent_ranges {
            let combos = weighted_combos(range, hero_mask);
            if combos.is_empty() {
                return Err(format!("opponent seat {seat} has no compatible combos"));
            }
            opp_entries.push((seat, combos));
        }
        // Sample narrowest opponent ranges first to minimize card-overlap retries.
        opp_entries.sort_by_key(|(_, c)| c.len());

        let mut compact_to_seat = [0usize; 8];
        let mut seat_to_compact = [0u8; 9];
        for (idx, &(seat, _)) in opp_entries.iter().enumerate() {
            compact_to_seat[idx] = seat;
            seat_to_compact[seat] = idx as u8;
        }
        compact_to_seat[k - 1] = spot.hero;
        seat_to_compact[spot.hero] = (k - 1) as u8;

        let n_call_pots = settled_call.pots.len();
        let n_fold_pots = settled_fold.pots.len();
        let (call_elig_lo, call_elig_hi) = pack_pot_elig(&settled_call.pots, &seat_to_compact);
        let (fold_elig_lo, fold_elig_hi) = pack_pot_elig(&settled_fold.pots, &seat_to_compact);

        let total_entries: usize = opp_entries.iter().map(|(_, c)| c.len()).sum();
        let mut words = Vec::with_capacity(16 + total_entries * 2);
        let meta = (hero_cards.0 as u32)
            | ((hero_cards.1 as u32) << 8)
            | ((k as u32) << 16)
            | ((n_call_pots as u32) << 24)
            | ((n_fold_pots as u32) << 28);
        words.extend_from_slice(&[
            0,
            0,
            0,
            meta,
            call_elig_lo,
            call_elig_hi,
            fold_elig_lo,
            fold_elig_hi,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]);

        let mut entry_off = 0usize;
        for (j, (_, combos)) in opp_entries.iter().enumerate() {
            let len = combos.len();
            words[8 + j] = (len as u32) | ((entry_off as u32) << 16);
            if !push_vose_alias_words(combos, &mut words) {
                return Ok(None);
            }
            entry_off += len;
        }
        debug_assert!(words.len() <= METAL_MAX_WORDS);

        Ok(Some(Self {
            words,
            compact_to_seat,
            k,
            n_call_pots,
            n_fold_pots,
            call_cache: CompactPayCache::default(),
            fold_cache: CompactPayCache::default(),
            out_buf: Vec::new(),
        }))
    }

    pub(super) fn run(
        &mut self,
        samples: u64,
        seed: u64,
        pricer_call: &mut BranchPricer,
        pricer_fold: &mut BranchPricer,
        stop_check: &(dyn Fn() -> bool + Sync),
    ) -> MetalRunOutcome {
        let Some(lock) = engine() else {
            return MetalRunOutcome::Unavailable;
        };
        if self.words.len() > METAL_MAX_WORDS {
            return MetalRunOutcome::Unavailable;
        }

        let buf_len = (samples as usize).min(METAL_MAX_CHUNK);
        if self.out_buf.len() < buf_len {
            self.out_buf.resize(buf_len, [0u32; 4]);
        }

        let hero_bit = 1u8 << (self.k - 1);
        let mut done = 0u64;
        let mut chunk_idx = 0u64;

        let mut tot_n = 0.0f64;
        let mut tot_mean_d = 0.0f64;
        let mut tot_m2 = 0.0f64;
        let mut tot_mean_call = 0.0f64;
        let mut tot_mean_fold = 0.0f64;
        let mut tot_chip = 0.0f64;
        let mut tot_main = 0.0f64;
        let mut tot_b_any = 0.0f64;
        let mut tot_b_nomain = 0.0f64;
        let mut tot_cash = 0.0f64;

        while done < samples {
            if stop_check() {
                return MetalRunOutcome::Stopped;
            }
            let chunk_n = ((samples - done) as usize).min(METAL_MAX_CHUNK);
            let chunk_seed =
                seed.wrapping_add((chunk_idx << 32).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            self.words[0] = chunk_seed as u32;
            self.words[1] = (chunk_seed >> 32) as u32;
            self.words[2] = chunk_n as u32;

            let rc = {
                let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: `words` and `out_buf` are valid slices within buffer limits;
                // `_guard` serializes access to the shared Metal command queue and buffers.
                unsafe {
                    gtopen_joint_allin_metal_run(
                        self.words.as_ptr(),
                        self.words.len(),
                        self.out_buf.as_mut_ptr(),
                        chunk_n,
                    )
                }
            };
            if rc != 0 {
                return MetalRunOutcome::Unavailable;
            }

            let mut call0 = 0.0f64;
            let mut fold0 = 0.0f64;
            let mut sum_dc = 0.0f64;
            let mut sum_df = 0.0f64;
            let mut c_chip = 0.0f64;
            let mut c_main = 0.0f64;
            let mut c_b_any = 0.0f64;
            let mut c_b_nomain = 0.0f64;
            let mut c_cash = 0.0f64;
            let mut d0 = 0.0f64;
            let mut sum_u = 0.0f64;
            let mut sum_u2 = 0.0f64;

            for (i, &quad) in self.out_buf[..chunk_n].iter().enumerate() {
                if (i & 4095) == 0 && stop_check() {
                    return MetalRunOutcome::Stopped;
                }
                let call_key = (quad[0] as u64) | ((quad[1] as u64) << 32);
                if call_key == 0 {
                    return MetalRunOutcome::Exhausted;
                }
                let fold_key = (quad[2] as u64) | ((quad[3] as u64) << 32);

                let (vc, cash_c, fin_c) = if let Some(&v) = self.call_cache.get(&call_key) {
                    v
                } else {
                    let wk = decode_compact_key(call_key, self.n_call_pots, &self.compact_to_seat);
                    let v = pricer_call.eval_key(wk);
                    self.call_cache.insert(call_key, v);
                    v
                };
                let (vf, _, fin_f) = if let Some(&v) = self.fold_cache.get(&fold_key) {
                    v
                } else {
                    let wk = decode_compact_key(fold_key, self.n_fold_pots, &self.compact_to_seat);
                    let v = pricer_fold.eval_key(wk);
                    self.fold_cache.insert(fold_key, v);
                    v
                };

                let d = vc - vf;
                if i == 0 {
                    call0 = vc;
                    fold0 = vf;
                    d0 = d;
                }
                let u = d - d0;
                sum_u += u;
                sum_u2 += u * u;
                sum_dc += vc - call0;
                sum_df += vf - fold0;
                c_chip += fin_c - fin_f;

                let main_w = (quad[0] & 0xFF) as u8;
                let ms = if main_w & hero_bit != 0 {
                    1.0 / main_w.count_ones() as f64
                } else {
                    0.0
                };
                c_main += ms;
                c_cash += cash_c;
                if cash_c > 0.0 {
                    c_b_any += 1.0;
                    if ms == 0.0 {
                        c_b_nomain += 1.0;
                    }
                }
            }

            let nf = chunk_n as f64;
            let c_mean_d = d0 + sum_u / nf;
            let c_mean_call = call0 + sum_dc / nf;
            let c_mean_fold = fold0 + sum_df / nf;
            let c_m2 = (sum_u2 - sum_u * sum_u / nf).max(0.0);
            if tot_n == 0.0 {
                tot_n = nf;
                tot_mean_d = c_mean_d;
                tot_mean_call = c_mean_call;
                tot_mean_fold = c_mean_fold;
                tot_m2 = c_m2;
            } else {
                let new_n = tot_n + nf;
                let w = nf / new_n;
                let delta = c_mean_d - tot_mean_d;
                tot_mean_d += delta * w;
                tot_mean_call += (c_mean_call - tot_mean_call) * w;
                tot_mean_fold += (c_mean_fold - tot_mean_fold) * w;
                tot_m2 += c_m2 + delta * delta * (tot_n * nf / new_n);
                tot_n = new_n;
            }

            tot_chip += c_chip;
            tot_main += c_main;
            tot_b_any += c_b_any;
            tot_b_nomain += c_b_nomain;
            tot_cash += c_cash;

            done += chunk_n as u64;
            chunk_idx += 1;
        }

        if stop_check() {
            return MetalRunOutcome::Stopped;
        }

        let nf = samples as f64;
        let sample_var = (tot_m2 / (nf - 1.0)).max(0.0);
        let diff_ci95 = 1.96 * (sample_var / nf).sqrt();

        #[cfg(test)]
        METAL_RUN_DONE_HITS.with(|c| c.set(c.get() + 1));

        MetalRunOutcome::Done(MetalBatchStats {
            samples,
            call_ev: tot_mean_call,
            fold_ev: tot_mean_fold,
            diff_ev: tot_mean_d,
            diff_ci95,
            chip_diff_bb: tot_chip / nf,
            main_pot_share: tot_main / nf,
            any_bounty_prob: tot_b_any / nf,
            bounty_without_main_prob: tot_b_nomain / nf,
            mean_call_cash_bounty: tot_cash / nf,
        })
    }

    /// Test-only helper: run one raw GPU chunk and mirror the exact same SplitMix64 +
    /// alias sampling + Rust `evaluate7` on CPU for bit-for-bit mask parity and
    /// `< 1e-9` `f64` Call/Fold EV parity verification on identical deals.
    #[cfg(test)]
    pub(super) fn verify_raw_chunk_parity(
        &mut self,
        count: usize,
        seed: u64,
        pricer_call: &mut BranchPricer,
        pricer_fold: &mut BranchPricer,
    ) -> Result<(f64, f64), String> {
        use crate::evaluator::evaluate7;

        let lock = engine().ok_or("Metal unavailable")?;
        if count == 0 || count > METAL_MAX_CHUNK {
            return Err("invalid test count".into());
        }
        if self.out_buf.len() < count {
            self.out_buf.resize(count, [0u32; 4]);
        }
        self.words[0] = seed as u32;
        self.words[1] = (seed >> 32) as u32;
        self.words[2] = count as u32;
        let rc = {
            let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                gtopen_joint_allin_metal_run(
                    self.words.as_ptr(),
                    self.words.len(),
                    self.out_buf.as_mut_ptr(),
                    count,
                )
            }
        };
        if rc != 0 {
            return Err(format!("metal_run failed with rc={rc}"));
        }

        fn next_u64(x: &mut u64) -> u64 {
            *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn choose(x: &mut u64, len: u32) -> u32 {
            let t = (next_u64(x) >> 32) as u32;
            (((t as u64) * (len as u64)) >> 32) as u32
        }

        let meta = self.words[3];
        let h0 = (meta & 0xFF) as u8;
        let h1 = ((meta >> 8) & 0xFF) as u8;
        let k = ((meta >> 16) & 0xFF) as usize;
        let n_opp = k - 1;
        let n_call_pots = ((meta >> 24) & 0xF) as usize;
        let n_fold_pots = ((meta >> 28) & 0xF) as usize;
        let call_elig_lo = self.words[4];
        let call_elig_hi = self.words[5];
        let fold_elig_lo = self.words[6];
        let fold_elig_hi = self.words[7];
        let mut s_call = 0.0f64;
        let mut s_fold = 0.0f64;

        for gid in 0..count {
            let mut x = seed.wrapping_add(((gid as u64) << 12).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let mut hole = [0u8; 16];
            hole[2 * n_opp] = h0;
            hole[2 * n_opp + 1] = h1;
            let init_mask = (1u64 << h0) | (1u64 << h1);
            let mut used = init_mask;
            let mut calls = 0u32;
            let mut ok = false;
            let mut exhausted = false;
            while !ok {
                used = init_mask;
                ok = true;
                for j in 0..n_opp {
                    calls += 1;
                    if calls >= 4096 {
                        exhausted = true;
                        ok = true;
                        break;
                    }
                    let desc = self.words[8 + j];
                    let len = desc & 0xFFFF;
                    let off = (desc >> 16) as usize;
                    let z = next_u64(&mut x);
                    let idx = (((z >> 32) * (len as u64)) >> 32) as usize;
                    let base = 16 + (off + idx) * 2;
                    let thresh = self.words[base];
                    let packed = self.words[base + 1];
                    let hh = if (z as u32) < thresh {
                        packed & 0xFFFF
                    } else {
                        packed >> 16
                    };
                    let a = (hh & 0xFF) as u8;
                    let b = ((hh >> 8) & 0xFF) as u8;
                    let mask = (1u64 << a) | (1u64 << b);
                    if used & mask != 0 {
                        ok = false;
                        break;
                    }
                    used |= mask;
                    hole[2 * j] = a;
                    hole[2 * j + 1] = b;
                }
            }
            let mut board = [0u8; 5];
            if !exhausted {
                for slot in &mut board {
                    let card = loop {
                        calls += 1;
                        if calls >= 4096 {
                            exhausted = true;
                            break 0;
                        }
                        let c = choose(&mut x, 52) as u8;
                        if (used >> c) & 1 == 0 {
                            used |= 1u64 << c;
                            break c;
                        }
                    };
                    if exhausted {
                        break;
                    }
                    *slot = card;
                }
            }
            let expected = if exhausted {
                [0u32; 4]
            } else {
                let mut ranks = [0u32; 8];
                let mut seat_ranks = [0u32; 9];
                for i in 0..k {
                    let r = evaluate7(&[
                        board[0],
                        board[1],
                        board[2],
                        board[3],
                        board[4],
                        hole[2 * i],
                        hole[2 * i + 1],
                    ]);
                    ranks[i] = r;
                    seat_ranks[self.compact_to_seat[i]] = r;
                }
                s_call += pricer_call.eval_ranks(&seat_ranks).1 .0;
                s_fold += pricer_fold.eval_ranks(&seat_ranks).1 .0;
                let pack_winners = |n_pots: usize, elig_lo: u32, elig_hi: u32| -> (u32, u32) {
                    let (mut lo, mut hi) = (0u32, 0u32);
                    for p in 0..n_pots {
                        let elig = if p < 4 {
                            (elig_lo >> (p * 8)) & 0xFF
                        } else {
                            (elig_hi >> ((p - 4) * 8)) & 0xFF
                        };
                        let (mut best, mut win) = (0u32, 0u32);
                        let mut m = elig;
                        while m != 0 {
                            let q = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let r = ranks[q];
                            if r > best {
                                best = r;
                                win = 1u32 << q;
                            } else if r == best {
                                win |= 1u32 << q;
                            }
                        }
                        if p < 4 {
                            lo |= win << (p * 8);
                        } else {
                            hi |= win << ((p - 4) * 8);
                        }
                    }
                    (lo, hi)
                };
                let (cl, ch) = pack_winners(n_call_pots, call_elig_lo, call_elig_hi);
                let (fl, fh) = pack_winners(n_fold_pots, fold_elig_lo, fold_elig_hi);
                [cl, ch, fl, fh]
            };
            if self.out_buf[gid] != expected {
                return Err(format!(
                    "Metal/CPU mask mismatch at gid={gid}: gpu={:?} cpu={:?}",
                    self.out_buf[gid], expected
                ));
            }
        }
        Ok((s_call / count as f64, s_fold / count as f64))
    }
}
