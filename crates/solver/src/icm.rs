//! Independent Chip Model (Malmuth–Harville) for tournament payoffs.
//!
//! A player's chance of finishing first is their share of the chips; given
//! the players placed above, the chance of taking the next place is their
//! share of the chips still unplaced. Expected prize is the sum over places
//! of payout times that probability.
//!
//! The exact sum over finishing orders is computed by dynamic programming
//! over who has been placed so far. Players with their own stacks (the table)
//! are tracked individually; players at other tables come in groups of equal
//! stacks, tracked only by how many of each group have been placed. Equal
//! stacks are interchangeable under Malmuth–Harville, so this is exact, and a
//! field of hundreds of equal stacks costs no more than a few dozen places.
//! Only states with fewer players placed than there are paid places matter.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use rayon::prelude::*;

pub mod bounty;
pub mod postflop;

/// Largest dynamic-programming state count priced exactly (table subsets
/// times group placements, capped at the paid places).
pub const MAX_STATES: usize = 1 << 19;

/// Canonical IEEE-754 bit pattern for `f64`, normalizing `-0.0` to `+0.0`.
#[inline]
pub(crate) fn canonical_f64_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0f64.to_bits()
    } else {
        x.to_bits()
    }
}

/// Players of equal stacks at other tables.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Group {
    pub stack: f64,
    pub count: usize,
}

/// Number of states [`malmuth_harville_groups`] would use, or None past
/// [`MAX_STATES`].
pub fn state_count(table: usize, groups: &[Group], payouts: usize) -> Option<usize> {
    let players = table + groups.iter().map(|g| g.count).sum::<usize>();
    let places = payouts.min(players);
    let mut states = 1usize
        .checked_shl(table as u32)
        .filter(|&s| s <= MAX_STATES)?;
    for g in groups {
        states = states.checked_mul(g.count.min(places.saturating_sub(1)) + 1)?;
        if states > MAX_STATES {
            return None;
        }
    }
    Some(states)
}

/// Expected prize of each table player and of each player in each group.
/// Every stack must be > 0; `payouts[k]` is the prize for place k+1, places
/// beyond the number of players are ignored and missing places pay 0.
pub fn malmuth_harville_groups(
    stacks: &[f64],
    groups: &[Group],
    payouts: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = stacks.len();
    let groups: Vec<Group> = groups.iter().copied().filter(|g| g.count > 0).collect();
    let mut table = vec![0.0; n];
    let mut field = vec![0.0; groups.len()];
    let players = n + groups.iter().map(|g| g.count).sum::<usize>();
    let places = payouts.len().min(players);
    let total: f64 =
        stacks.iter().sum::<f64>() + groups.iter().map(|g| g.stack * g.count as f64).sum::<f64>();
    if places == 0 || total <= 0.0 {
        return (table, field);
    }
    let _ = state_count(n, &groups, payouts.len()).expect("ICM state space too large");
    if places == 1 {
        let p0 = payouts[0];
        for (o, &s) in table.iter_mut().zip(stacks) {
            *o = p0 * s / total;
        }
        for (o, g) in field.iter_mut().zip(&groups) {
            *o = p0 * g.stack / total;
        }
        return (table, field);
    }

    // Merge identical stacks across both `stacks` and `groups`. Equal stacks
    // are strictly interchangeable under Malmuth–Harville: multiplicity >= 2
    // becomes a group (count + 1 < 2^count states) and multiplicity == 1 stays
    // in the bitmask (no integer division/modulo).
    let mut distinct_vals: Vec<f64> = Vec::with_capacity(n + groups.len());
    let mut distinct_bits: Vec<u64> = Vec::with_capacity(n + groups.len());
    let mut distinct_cnts: Vec<usize> = Vec::with_capacity(n + groups.len());
    let mut table_bucket = vec![0usize; n];
    let mut group_bucket = vec![0usize; groups.len()];

    for (i, &s) in stacks.iter().enumerate() {
        let bits = canonical_f64_bits(s);
        if let Some(pos) = distinct_bits.iter().position(|&b| b == bits) {
            distinct_cnts[pos] += 1;
            table_bucket[i] = pos;
        } else {
            let pos = distinct_vals.len();
            distinct_vals.push(if s == 0.0 { 0.0 } else { s });
            distinct_bits.push(bits);
            distinct_cnts.push(1);
            table_bucket[i] = pos;
        }
    }
    for (g, grp) in groups.iter().enumerate() {
        let bits = canonical_f64_bits(grp.stack);
        if let Some(pos) = distinct_bits.iter().position(|&b| b == bits) {
            distinct_cnts[pos] += grp.count;
            group_bucket[g] = pos;
        } else {
            let pos = distinct_vals.len();
            distinct_vals.push(if grp.stack == 0.0 { 0.0 } else { grp.stack });
            distinct_bits.push(bits);
            distinct_cnts.push(grp.count);
            group_bucket[g] = pos;
        }
    }

    let mut singles: Vec<(f64, usize)> = Vec::new();
    let mut multis: Vec<(f64, usize, usize)> = Vec::new();
    for (b, (&val, &cnt)) in distinct_vals.iter().zip(&distinct_cnts).enumerate() {
        if cnt == 1 {
            singles.push((val, b));
        } else {
            multis.push((val, cnt, b));
        }
    }

    // Place the largest-radix group last so ping-pong buffers are minimal.
    multis.sort_by_key(|&(_, cnt, _)| cnt.min(places - 1) + 1);

    let ns = singles.len();
    let ng = multis.len();
    let full = 1usize << ns;
    let mut sum_mask = vec![0.0f64; full];
    for mask in 1..full {
        let low = mask.trailing_zeros() as usize;
        sum_mask[mask] = sum_mask[mask & (mask - 1)] + singles[low].0;
    }

    let mut bucket_ev = vec![0.0f64; distinct_vals.len()];
    let all_bits = full - 1;

    if ng == 0 {
        let mut f = vec![0.0f64; full];
        let mut s_acc = vec![0.0f64; ns];
        f[0] = 1.0;
        for mask in 0..full {
            let pm = f[mask];
            if pm == 0.0 {
                continue;
            }
            let placed = mask.count_ones() as usize;
            if placed >= places {
                continue;
            }
            let rest = total - sum_mask[mask];
            if rest <= 0.0 {
                continue;
            }
            let inv = pm / rest;
            let pay_inv = inv * payouts[placed];
            let more = placed + 1 < places;
            let mut rem = (!mask) & all_bits;
            while rem != 0 {
                let i = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                s_acc[i] += pay_inv;
                if more {
                    f[mask | (1 << i)] += inv * singles[i].0;
                }
            }
        }
        for i in 0..ns {
            bucket_ev[singles[i].1] = s_acc[i] * singles[i].0;
        }
    } else if ng == 1 {
        let (g_stack, g_count, g_bucket) = multis[0];
        let g_radix = g_count.min(places - 1) + 1;
        let mut cur = vec![0.0f64; full];
        let mut next = vec![0.0f64; full];
        let mut s_acc = vec![0.0f64; ns];
        let mut g_acc = 0.0f64;
        cur[0] = 1.0;
        for k in 0..g_radix {
            let rem_g_chips = (g_count - k) as f64 * g_stack;
            let rest_base = total - k as f64 * g_stack;
            if k + ns < places {
                for mask in 0..full {
                    let pm = cur[mask];
                    if pm == 0.0 {
                        continue;
                    }
                    let placed = k + mask.count_ones() as usize;
                    let rest = rest_base - sum_mask[mask];
                    if rest <= 0.0 {
                        continue;
                    }
                    let inv = pm / rest;
                    let pay_inv = inv * payouts[placed];
                    let mut rem = (!mask) & all_bits;
                    while rem != 0 {
                        let i = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        s_acc[i] += pay_inv;
                        cur[mask | (1 << i)] += inv * singles[i].0;
                    }
                    g_acc += pay_inv * rem_g_chips;
                    next[mask] += inv * rem_g_chips;
                }
            } else {
                for mask in 0..full {
                    let pm = cur[mask];
                    if pm == 0.0 {
                        continue;
                    }
                    let placed = k + mask.count_ones() as usize;
                    if placed >= places {
                        continue;
                    }
                    let rest = rest_base - sum_mask[mask];
                    if rest <= 0.0 {
                        continue;
                    }
                    let inv = pm / rest;
                    let pay_inv = inv * payouts[placed];
                    let more = placed + 1 < places;
                    let mut rem = (!mask) & all_bits;
                    while rem != 0 {
                        let i = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        s_acc[i] += pay_inv;
                        if more {
                            cur[mask | (1 << i)] += inv * singles[i].0;
                        }
                    }
                    if rem_g_chips > 0.0 {
                        g_acc += pay_inv * rem_g_chips;
                        if more {
                            next[mask] += inv * rem_g_chips;
                        }
                    }
                }
            }
            if k + 1 < g_radix {
                std::mem::swap(&mut cur, &mut next);
                next.fill(0.0);
            }
        }
        for i in 0..ns {
            bucket_ev[singles[i].1] = s_acc[i] * singles[i].0;
        }
        bucket_ev[g_bucket] = g_acc / g_count as f64;
    } else {
        let last_g = ng - 1;
        let (lg_stack, lg_count, _) = multis[last_g];
        let lg_radix = lg_count.min(places - 1) + 1;
        let inner_g = last_g;
        let mut radices = Vec::with_capacity(inner_g);
        let mut mults = Vec::with_capacity(inner_g);
        let mut inner_states = full;
        for &(_, cnt, _) in &multis[..inner_g] {
            let r = cnt.min(places - 1) + 1;
            radices.push(r);
            mults.push(inner_states);
            inner_states *= r;
        }
        let mut cur = vec![0.0f64; inner_states];
        let mut next = vec![0.0f64; inner_states];
        let mut s_acc = vec![0.0f64; ns];
        let mut g_acc = vec![0.0f64; ng];
        cur[0] = 1.0;

        let n_inner_combos = inner_states / full;
        let mut combo_placed = vec![0usize; n_inner_combos];
        let mut combo_chips = vec![0.0f64; n_inner_combos];
        let mut combo_counts = vec![0usize; n_inner_combos * inner_g];
        for c in 0..n_inner_combos {
            let mut rem_c = c;
            let mut p = 0usize;
            let mut ch = 0.0f64;
            for g in 0..inner_g {
                let kg = rem_c % radices[g];
                rem_c /= radices[g];
                combo_counts[c * inner_g + g] = kg;
                p += kg;
                ch += kg as f64 * multis[g].0;
            }
            combo_placed[c] = p;
            combo_chips[c] = ch;
        }

        for kl in 0..lg_radix {
            let rem_lg_chips = (lg_count - kl) as f64 * lg_stack;
            let rest_kl = total - kl as f64 * lg_stack;
            for c in 0..n_inner_combos {
                let p_base = kl + combo_placed[c];
                if p_base >= places {
                    continue;
                }
                let rest_base = rest_kl - combo_chips[c];
                let base_idx = c * full;
                let counts = &combo_counts[c * inner_g..(c + 1) * inner_g];
                for (mask, &sm) in sum_mask.iter().enumerate() {
                    let idx = base_idx + mask;
                    let pm = cur[idx];
                    if pm == 0.0 {
                        continue;
                    }
                    let placed = p_base + mask.count_ones() as usize;
                    if placed >= places {
                        continue;
                    }
                    let rest = rest_base - sm;
                    if rest <= 0.0 {
                        continue;
                    }
                    let inv = pm / rest;
                    let pay_inv = inv * payouts[placed];
                    let more = placed + 1 < places;
                    let mut rem = (!mask) & all_bits;
                    while rem != 0 {
                        let i = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        s_acc[i] += pay_inv;
                        if more {
                            cur[idx | (1 << i)] += inv * singles[i].0;
                        }
                    }
                    for g in 0..inner_g {
                        let left = multis[g].1 - counts[g];
                        if left == 0 {
                            continue;
                        }
                        let ch = left as f64 * multis[g].0;
                        g_acc[g] += pay_inv * ch;
                        if more {
                            cur[idx + mults[g]] += inv * ch;
                        }
                    }
                    if rem_lg_chips > 0.0 {
                        g_acc[last_g] += pay_inv * rem_lg_chips;
                        if more {
                            next[idx] += inv * rem_lg_chips;
                        }
                    }
                }
            }
            if kl + 1 < lg_radix {
                std::mem::swap(&mut cur, &mut next);
                next.fill(0.0);
            }
        }
        for i in 0..ns {
            bucket_ev[singles[i].1] = s_acc[i] * singles[i].0;
        }
        for g in 0..ng {
            bucket_ev[multis[g].2] = g_acc[g] / multis[g].1 as f64;
        }
    }

    for i in 0..n {
        table[i] = bucket_ev[table_bucket[i]];
    }
    for g in 0..groups.len() {
        field[g] = bucket_ev[group_bucket[g]];
    }
    (table, field)
}

/// 4-wide exact Malmuth–Harville DP for `NS` distinct singleton stacks (`NS <= 8`)
/// against a single off-table group `(g_stack, g_count)` with `places >= 2`.
fn mh_batch4_1g<const NS: usize>(
    stacks_t: &[[f64; 4]; NS],
    g_stack: f64,
    g_count: usize,
    payouts: &[f64],
) -> [[f64; 4]; NS] {
    let full = 1usize << NS;
    let places = payouts.len().min(NS + g_count);
    let g_radix = g_count.min(places - 1) + 1;
    let mut total = [g_stack * g_count as f64; 4];
    for row in stacks_t {
        for (t, &s) in total.iter_mut().zip(row) {
            *t += s;
        }
    }

    let mut sum_mask = [[0.0f64; 4]; 256];
    for mask in 1..full {
        let low = mask.trailing_zeros() as usize;
        let prev = mask & (mask - 1);
        for b in 0..4 {
            sum_mask[mask][b] = sum_mask[prev][b] + stacks_t[low][b];
        }
    }

    let mut cur = [[0.0f64; 4]; 256];
    let mut next = [[0.0f64; 4]; 256];
    let mut s_acc = [[0.0f64; 4]; NS];
    cur[0] = [1.0; 4];

    let mut by_pc_len = [0usize; 9];
    let mut by_pc = [[0u8; 72]; 9];
    for mask in 0..full {
        let pc = mask.count_ones() as usize;
        by_pc[pc][by_pc_len[pc]] = mask as u8;
        by_pc_len[pc] += 1;
    }

    for k in 0..g_radix {
        let rem_g_chips = (g_count - k) as f64 * g_stack;
        let rest_base = [0, 1, 2, 3].map(|b| total[b] - k as f64 * g_stack);
        let max_pc = NS.min(places.saturating_sub(k));
        for pc in 0..=max_pc {
            let placed = k + pc;
            if placed >= places {
                break;
            }
            let pay = payouts[placed];
            let more = placed + 1 < places;
            let masks = &by_pc[pc][..by_pc_len[pc]];
            if more {
                for &m8 in masks {
                    let mask = m8 as usize;
                    let pm = cur[mask];
                    let sm = sum_mask[mask];
                    let mut inv = [0.0f64; 4];
                    let mut pay_inv = [0.0f64; 4];
                    for b in 0..4 {
                        inv[b] = pm[b] / (rest_base[b] - sm[b]);
                        pay_inv[b] = inv[b] * pay;
                        next[mask][b] = inv[b] * rem_g_chips;
                    }
                    for i in 0..NS {
                        if mask & (1 << i) == 0 {
                            let dst = mask | (1 << i);
                            let st = stacks_t[i];
                            for b in 0..4 {
                                s_acc[i][b] += pay_inv[b];
                                cur[dst][b] += inv[b] * st[b];
                            }
                        }
                    }
                }
            } else {
                for &m8 in masks {
                    let mask = m8 as usize;
                    let pm = cur[mask];
                    let sm = sum_mask[mask];
                    let mut pay_inv = [0.0f64; 4];
                    for b in 0..4 {
                        pay_inv[b] = (pm[b] / (rest_base[b] - sm[b])) * pay;
                    }
                    for (i, acc) in s_acc.iter_mut().enumerate() {
                        if mask & (1 << i) == 0 {
                            for b in 0..4 {
                                acc[b] += pay_inv[b];
                            }
                        }
                    }
                }
            }
        }
        if k + 1 < g_radix {
            std::mem::swap(&mut cur, &mut next);
            for slot in &mut next[..full] {
                *slot = [0.0; 4];
            }
        }
    }

    let mut out = [[0.0f64; 4]; NS];
    for i in 0..NS {
        for b in 0..4 {
            out[i][b] = s_acc[i][b] * stacks_t[i][b];
        }
    }
    out
}

fn run_batch4_1g_indices<const NS: usize>(
    indices: &[usize],
    items: &[&[f64]],
    g_stack: f64,
    g_count: usize,
    payouts: &[f64],
) -> Vec<(usize, Vec<f64>)> {
    indices
        .par_chunks(4)
        .flat_map_iter(|chunk| {
            let mut st_t = [[0.0f64; 4]; NS];
            let last = items[chunk[chunk.len() - 1]];
            for b in 0..4 {
                let s = if b < chunk.len() {
                    items[chunk[b]]
                } else {
                    last
                };
                for i in 0..NS {
                    st_t[i][b] = s[i];
                }
            }
            let evs = mh_batch4_1g::<NS>(&st_t, g_stack, g_count, payouts);
            let len = chunk.len();
            let mut out = Vec::with_capacity(len);
            for (b, &idx) in chunk.iter().enumerate() {
                let mut v = Vec::with_capacity(NS);
                for row in &evs {
                    v.push(row[b]);
                }
                out.push((idx, v));
            }
            out
        })
        .collect()
}

/// Normalize off-table groups: keep `count > 0`, merge equal stacks by exact
/// canonical `f64` bits, and sort canonically by `(stack_bits, count)`.
fn normalize_groups(groups: &[Group]) -> Vec<Group> {
    let mut out: Vec<Group> = Vec::new();
    for &g in groups {
        if g.count == 0 {
            continue;
        }
        let bits = canonical_f64_bits(g.stack);
        if let Some(existing) = out.iter_mut().find(|e| canonical_f64_bits(e.stack) == bits) {
            existing.count += g.count;
        } else {
            out.push(Group {
                stack: if g.stack == 0.0 { 0.0 } else { g.stack },
                count: g.count,
            });
        }
    }
    out.sort_by_key(|g| (canonical_f64_bits(g.stack), g.count));
    out
}

const GL16_HALF_X: [f64; 8] = [
    0.09501250983763744,
    0.2816035507792589,
    0.45801677765722737,
    0.6178762444026438,
    0.7554044083550031,
    0.8656312023878316,
    0.9445750230732326,
    0.9894009349916499,
];
const GL16_HALF_W: [f64; 8] = [
    0.18945061045506859,
    0.1826034150449236,
    0.16915651939500262,
    0.14959598881657665,
    0.12462897125553395,
    0.095158511682493,
    0.06225352393864761,
    0.027152459411754055,
];
const GL32_HALF_X: [f64; 16] = [
    0.04830766568773832,
    0.1444719615827965,
    0.23928736225213706,
    0.33186860228212767,
    0.42135127613063533,
    0.5068999089322294,
    0.5877157572407623,
    0.6630442669302152,
    0.7321821187402897,
    0.7944837959679424,
    0.84936761373257,
    0.8963211557660521,
    0.9349060759377397,
    0.9647622555875064,
    0.9856115115452683,
    0.9972638618494816,
];
const GL32_HALF_W: [f64; 16] = [
    0.09654008851472758,
    0.0956387200792746,
    0.09384439908080439,
    0.09117387869576371,
    0.08765209300440369,
    0.08331192422694662,
    0.07819389578707012,
    0.0723457941088482,
    0.0658222227763616,
    0.05868409347853546,
    0.05099805926237596,
    0.042835898022226926,
    0.03427386291302163,
    0.02539206530926273,
    0.016274394730906486,
    0.007018610009470362,
];

/// Lanczos approximation of ln(Gamma(z)) for z >= 1.0 (relative accuracy ~1e-15).
#[inline]
fn ln_gamma(z: f64) -> f64 {
    const P: [f64; 9] = [
        0.9999999999998099,
        676.5203681218851,
        -1259.1392167224028,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.13857109526572012,
        9.984369578019572e-06,
        1.5056327351493116e-07,
    ];
    let zm = z - 1.0;
    let mut x = P[0];
    for (i, &c) in P[1..].iter().enumerate() {
        x += c / (zm + (i + 1) as f64);
    }
    let t = zm + 7.5;
    0.5 * std::f64::consts::TAU.ln() + (zm + 0.5) * t.ln() - t + x.ln()
}

/// Precomputed quadrature node for the exponential-clock race representation of
/// Malmuth–Harville:
///
///   EV_i = int_0^inf s_i exp(-s_i t) sum_{k=0}^{n-1} P(table\{i} finished = k by t) W(t)[k] dt
///
/// where `W(t)[k] = sum_{j=0}^{places-1-k} payouts[k + j] * P(field finished = j by t)`
/// depends ONLY on the off-table field groups and payouts and is shared across
/// all terminal stack configurations in a batch.
#[derive(Clone, Copy)]
struct QuadNode {
    t: f64,
    wt: f64,
    w: [f64; 9],
}

/// Compute truncated PMF `pmf[j] = P(field finished = j by t)` for `0 <= j < places`.
/// Returns total probability mass in `[0, places)`.
fn field_pmf(
    groups: &[Group],
    places: usize,
    t: f64,
    pmf: &mut Vec<f64>,
    binom: &mut Vec<f64>,
    next: &mut Vec<f64>,
) -> f64 {
    pmf.clear();
    pmf.resize(places, 0.0);
    pmf[0] = 1.0;
    let mut active_lo = 0usize;
    let mut active_hi = 0usize;
    for &g in groups {
        if g.count == 0 || g.stack <= 0.0 {
            continue;
        }
        let x = g.stack * t;
        if x == 0.0 {
            continue;
        }
        let q = (-x).exp();
        let p = if x < 1e-4 { -(-x).exp_m1() } else { 1.0 - q };
        if p == 0.0 {
            continue;
        }
        if q == 0.0 {
            if active_lo + g.count >= places {
                pmf.fill(0.0);
                return 0.0;
            }
            next.clear();
            next.resize(places, 0.0);
            let new_lo = active_lo + g.count;
            let new_hi = (active_hi + g.count).min(places - 1);
            for j in active_lo..=active_hi.min(places - 1 - g.count) {
                next[j + g.count] = pmf[j];
            }
            std::mem::swap(pmf, next);
            active_lo = new_lo;
            active_hi = new_hi;
            continue;
        }
        let kmax = g.count.min(places - 1 - active_lo);
        let k0 = (((g.count + 1) as f64 * p) as usize).min(kmax);
        let log_p0 = ln_gamma((g.count + 1) as f64)
            - ln_gamma((k0 + 1) as f64)
            - ln_gamma((g.count - k0 + 1) as f64)
            + (k0 as f64) * p.ln()
            + ((g.count - k0) as f64) * q.ln();
        if log_p0 < -740.0 {
            pmf.fill(0.0);
            return 0.0;
        }
        binom.clear();
        binom.resize(kmax + 1, 0.0);
        let p0 = log_p0.exp();
        binom[k0] = p0;
        let mut b_hi = k0;
        let ratio = p / q;
        let mut val = p0;
        for k in k0..kmax {
            val *= (g.count - k) as f64 / (k + 1) as f64 * ratio;
            if val < 1e-300 {
                break;
            }
            binom[k + 1] = val;
            b_hi = k + 1;
        }
        let mut b_lo = k0;
        let inv_ratio = q / p;
        let mut val = p0;
        for k in (1..=k0).rev() {
            val *= k as f64 / (g.count - k + 1) as f64 * inv_ratio;
            if val < 1e-300 {
                break;
            }
            binom[k - 1] = val;
            b_lo = k - 1;
        }
        let new_lo = active_lo + b_lo;
        if new_lo >= places {
            pmf.fill(0.0);
            return 0.0;
        }
        let new_hi = (active_hi + b_hi).min(places - 1);
        next.clear();
        next.resize(places, 0.0);
        for i in active_lo..=active_hi {
            let pi = pmf[i];
            if pi == 0.0 {
                continue;
            }
            let j_end = b_hi.min(places - 1 - i);
            if b_lo <= j_end {
                let dst = &mut next[i + b_lo..=i + j_end];
                let src = &binom[b_lo..=j_end];
                for (d, &b) in dst.iter_mut().zip(src) {
                    *d += pi * b;
                }
            }
        }
        std::mem::swap(pmf, next);
        active_lo = new_lo;
        active_hi = new_hi;
    }
    pmf[active_lo..=active_hi].iter().sum()
}

#[allow(clippy::too_many_arguments)]
fn compute_field_weights(
    groups: &[Group],
    payouts: &[f64],
    places: usize,
    t: f64,
    max_n: usize,
    pmf: &mut Vec<f64>,
    binom: &mut Vec<f64>,
    next: &mut Vec<f64>,
) -> [f64; 9] {
    let mut w = [0.0f64; 9];
    let mass = field_pmf(groups, places, t, pmf, binom, next);
    if mass == 0.0 {
        return w;
    }
    for k in 0..max_n.min(places) {
        let len = places - k;
        let mut acc = 0.0f64;
        for j in 0..len {
            acc += payouts[k + j] * pmf[j];
        }
        w[k] = acc;
    }
    w
}

/// Build an adaptive Gauss–Legendre quadrature table shared across all items in a batch.
/// Returns `None` if the quadrature would need too many nodes or isn't applicable.
fn build_mh_quad_nodes(
    groups: &[Group],
    payouts: &[f64],
    s_min: f64,
    s_hi: f64,
    max_n: usize,
) -> Option<Vec<QuadNode>> {
    if groups.is_empty() || max_n == 0 || max_n > 9 || s_hi <= 0.0 {
        return None;
    }
    let field_count: usize = groups.iter().map(|g| g.count).sum();
    let field_chips: f64 = groups.iter().map(|g| g.stack * g.count as f64).sum();
    if field_count == 0 || field_chips <= 0.0 {
        return None;
    }
    let places = payouts.len().min(max_n + field_count);
    if places < 2 {
        return None;
    }
    let p_max = payouts[..places]
        .iter()
        .map(|v| v.abs())
        .fold(0.0f64, f64::max);
    if p_max == 0.0 {
        return Some(Vec::new());
    }

    let mut pmf = Vec::with_capacity(places);
    let mut binom = Vec::with_capacity(places);
    let mut next = Vec::with_capacity(places);

    // Round s_hi up and s_min down to powers of two so the quadrature grid is
    // maximally stable across batches from the same tournament hand.
    let s_hi_q = 2.0f64.powi(s_hi.log2().ceil() as i32);
    let t_max = if field_count >= places {
        let mut t = (places as f64).max(1.0) / field_chips;
        let mut guard = 0;
        while field_pmf(groups, places, t, &mut pmf, &mut binom, &mut next) > 1e-16 {
            t *= 2.0;
            guard += 1;
            if !t.is_finite() || guard > 100 {
                return None;
            }
        }
        let mut lo = 0.0f64;
        let mut hi = t;
        for _ in 0..20 {
            let mid = 0.5 * (lo + hi);
            if field_pmf(groups, places, mid, &mut pmf, &mut binom, &mut next) > 1e-16 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        hi
    } else {
        if s_min <= 0.0 || s_hi / s_min > 1e6 {
            return None;
        }
        let s_min_q = 2.0f64.powi(s_min.log2().floor() as i32);
        42.0 / s_min_q
    };
    if !t_max.is_finite() || t_max <= 0.0 {
        return None;
    }

    let s_lo = s_min.max(1.0 / t_max);
    let s_mid = (s_lo * s_hi_q).sqrt();
    let tol = 1e-13f64;
    let last_k = (max_n - 1).min(places - 1);

    let mut eval_rule =
        |a: f64, b: f64, half_x: &[f64], half_w: &[f64], out: &mut Vec<QuadNode>| -> [f64; 5] {
            out.clear();
            let mid = 0.5 * (a + b);
            let half = 0.5 * (b - a);
            let mut f = [0.0f64; 5];
            for (&hx, &hw) in half_x.iter().zip(half_w) {
                let wt = half * hw;
                for sign in [-1.0f64, 1.0f64] {
                    let t = mid + sign * half * hx;
                    let w = compute_field_weights(
                        groups, payouts, places, t, max_n, &mut pmf, &mut binom, &mut next,
                    );
                    out.push(QuadNode { t, wt, w });
                    let e_lo = (-s_lo * t).exp();
                    let e_mid = (-s_mid * t).exp();
                    let e_hi = (-s_hi_q * t).exp();
                    f[0] += wt * s_lo * e_lo * w[0];
                    f[1] += wt * s_mid * e_mid * w[0];
                    f[2] += wt * s_hi_q * e_hi * w[0];
                    f[3] += wt * s_lo * e_lo * w[last_k];
                    f[4] += wt * s_hi_q * e_hi * w[last_k];
                }
            }
            f
        };

    let mut out_nodes: Vec<QuadNode> = Vec::with_capacity(96);
    let mut stack: Vec<(f64, f64, u8)> = Vec::new();
    // Initial geometric partition from 8 / s_hi_q up to t_max
    let mut segs: Vec<(f64, f64)> = Vec::new();
    let mut a = 0.0f64;
    let mut b = t_max.min(8.0 / s_hi_q);
    while b < t_max {
        segs.push((a, b));
        a = b;
        b = t_max.min(a * 4.0);
    }
    segs.push((a, t_max));
    for &(sa, sb) in segs.iter().rev() {
        stack.push((sa, sb, 0));
    }

    let mut pts16 = Vec::with_capacity(16);
    let mut pts32 = Vec::with_capacity(32);
    while let Some((sa, sb, depth)) = stack.pop() {
        let f16 = eval_rule(sa, sb, &GL16_HALF_X, &GL16_HALF_W, &mut pts16);
        let f32 = eval_rule(sa, sb, &GL32_HALF_X, &GL32_HALF_W, &mut pts32);
        let mut err = 0.0f64;
        for k in 0..5 {
            err = err.max((f16[k] - f32[k]).abs() / p_max);
        }
        if err <= tol || depth >= 12 || (sb - sa) <= 1e-14 * t_max {
            let chosen = if err <= tol * 0.05 { &pts16 } else { &pts32 };
            for &nd in chosen {
                if nd.w[..max_n].iter().any(|&v| v != 0.0) {
                    out_nodes.push(nd);
                }
            }
            if out_nodes.len() > 512 {
                return None;
            }
        } else {
            let sm = 0.5 * (sa + sb);
            stack.push((sm, sb, depth + 1));
            stack.push((sa, sm, depth + 1));
        }
    }
    Some(out_nodes)
}

/// Evaluate exact Malmuth–Harville EVs for one table stack configuration of length `N`
/// using the shared field quadrature table and division-free prefix/suffix-folded `W`.
#[inline]
fn eval_item_quad_n<const N: usize>(stacks: &[f64], nodes: &[QuadNode]) -> Vec<f64> {
    let mut s = [0.0f64; N];
    s.copy_from_slice(stacks);
    let mut ev = [0.0f64; N];
    let mut pref = [[0.0f64; N]; N];
    let mut r = [0.0f64; N];
    let mut qs = [0.0f64; N];
    let mut ps = [0.0f64; N];
    for nd in nodes {
        let t = nd.t;
        let wt = nd.wt;
        for i in 0..N {
            let x = s[i] * t;
            let q = (-x).exp();
            qs[i] = q;
            ps[i] = if x < 1e-4 { -(-x).exp_m1() } else { 1.0 - q };
        }
        // Forward prefix polynomials: pref[i][0..=i] = prod_{j < i} (q_j + p_j z)
        pref[0][0] = 1.0;
        for i in 0..N - 1 {
            let qi = qs[i];
            let pi = ps[i];
            pref[i + 1][0] = pref[i][0] * qi;
            for a in 1..=i {
                pref[i + 1][a] = pref[i][a] * qi + pref[i][a - 1] * pi;
            }
            pref[i + 1][i + 1] = pref[i][i] * pi;
        }
        // Backward suffix-folded W: r[a] = sum_b suff[i+1][b] * W[a + b]
        r.copy_from_slice(&nd.w[..N]);
        for i in (0..N).rev() {
            let mut val = 0.0f64;
            for a in 0..=i {
                val += pref[i][a] * r[a];
            }
            ev[i] += wt * s[i] * qs[i] * val;
            if i > 0 {
                let qi = qs[i];
                let pi = ps[i];
                for a in 0..i {
                    r[a] = qi * r[a] + pi * r[a + 1];
                }
            }
        }
    }
    ev.to_vec()
}

fn eval_item_quad(stacks: &[f64], nodes: &[QuadNode]) -> Vec<f64> {
    match stacks.len() {
        1 => eval_item_quad_n::<1>(stacks, nodes),
        2 => eval_item_quad_n::<2>(stacks, nodes),
        3 => eval_item_quad_n::<3>(stacks, nodes),
        4 => eval_item_quad_n::<4>(stacks, nodes),
        5 => eval_item_quad_n::<5>(stacks, nodes),
        6 => eval_item_quad_n::<6>(stacks, nodes),
        7 => eval_item_quad_n::<7>(stacks, nodes),
        8 => eval_item_quad_n::<8>(stacks, nodes),
        9 => eval_item_quad_n::<9>(stacks, nodes),
        _ => unreachable!(),
    }
}

/// Exact parallel batch evaluation of `malmuth_harville_groups(item, groups, payouts).0`.
pub(crate) fn malmuth_harville_batch(
    items: &[&[f64]],
    groups: &[Group],
    payouts: &[f64],
) -> Vec<Vec<f64>> {
    if items.is_empty() {
        return Vec::new();
    }
    let norm = normalize_groups(groups);
    // Exponential-clock race quadrature: shared field-weight table `W(t)` for any
    // number of off-table groups (1, 2, 3, ...), evaluated in O(Q * n^2) per item
    // to ~1e-13..1e-14 accuracy (replacing O(2^n * prod(c_g)) DP per item).
    if !norm.is_empty() && payouts.len() >= 2 {
        let mut max_n = 0usize;
        let mut s_min = f64::INFINITY;
        let mut s_hi = 0.0f64;
        let mut eligible = true;
        for &item in items {
            let n = item.len();
            if n == 0 || n > 9 {
                eligible = false;
                break;
            }
            max_n = max_n.max(n);
            for &s in item {
                if s <= 0.0 || !s.is_finite() {
                    eligible = false;
                    break;
                }
                s_min = s_min.min(s);
                s_hi = s_hi.max(s);
            }
            if !eligible {
                break;
            }
        }
        if eligible {
            if let Some(nodes) = build_mh_quad_nodes(&norm, payouts, s_min, s_hi, max_n) {
                return items
                    .par_iter()
                    .map(|&item| eval_item_quad(item, &nodes))
                    .collect();
            }
        }
    }
    if norm.len() == 1 && norm[0].count >= 2 && norm[0].stack > 0.0 && payouts.len() >= 2 {
        let g = norm[0];
        let g_bits = canonical_f64_bits(g.stack);
        let mut by_ns: [Vec<usize>; 9] = std::array::from_fn(|_| Vec::new());
        let mut fallback = Vec::new();
        for (idx, &item) in items.iter().enumerate() {
            let n = item.len();
            let eligible = (1..=8).contains(&n)
                && item
                    .iter()
                    .all(|&s| s > 0.0 && canonical_f64_bits(s) != g_bits)
                && (0..n).all(|i| {
                    let bi = canonical_f64_bits(item[i]);
                    (i + 1..n).all(|j| canonical_f64_bits(item[j]) != bi)
                })
                && state_count(n, &norm, payouts.len()).is_some();
            if eligible {
                by_ns[n].push(idx);
            } else {
                fallback.push(idx);
            }
        }
        let mut out = vec![Vec::new(); items.len()];
        let mut fill = |pairs: Vec<(usize, Vec<f64>)>| {
            for (idx, v) in pairs {
                out[idx] = v;
            }
        };
        if !by_ns[1].is_empty() {
            fill(run_batch4_1g_indices::<1>(
                &by_ns[1], items, g.stack, g.count, payouts,
            ));
        }
        if !by_ns[2].is_empty() {
            fill(run_batch4_1g_indices::<2>(
                &by_ns[2], items, g.stack, g.count, payouts,
            ));
        }
        if !by_ns[3].is_empty() {
            fill(run_batch4_1g_indices::<3>(
                &by_ns[3], items, g.stack, g.count, payouts,
            ));
        }
        if !by_ns[4].is_empty() {
            fill(run_batch4_1g_indices::<4>(
                &by_ns[4], items, g.stack, g.count, payouts,
            ));
        }
        if !by_ns[5].is_empty() {
            fill(run_batch4_1g_indices::<5>(
                &by_ns[5], items, g.stack, g.count, payouts,
            ));
        }
        if !by_ns[6].is_empty() {
            fill(run_batch4_1g_indices::<6>(
                &by_ns[6], items, g.stack, g.count, payouts,
            ));
        }
        if !by_ns[7].is_empty() {
            fill(run_batch4_1g_indices::<7>(
                &by_ns[7], items, g.stack, g.count, payouts,
            ));
        }
        if !by_ns[8].is_empty() {
            fill(run_batch4_1g_indices::<8>(
                &by_ns[8], items, g.stack, g.count, payouts,
            ));
        }
        if !fallback.is_empty() {
            let pairs: Vec<(usize, Vec<f64>)> = fallback
                .par_iter()
                .map(|&idx| (idx, malmuth_harville_groups(items[idx], &norm, payouts).0))
                .collect();
            fill(pairs);
        }
        return out;
    }
    items
        .par_iter()
        .map(|&item| malmuth_harville_groups(item, &norm, payouts).0)
        .collect()
}

/// Complete, exact key for off-table field groups and payout structure.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MhFieldKey {
    groups: Vec<(u64, usize)>,
    payouts: Vec<u64>,
}

/// Exact canonical key for up to 9 sorted alive table stacks (zero heap alloc).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SmallStackKey {
    len: u8,
    bits: [u64; 9],
}

impl SmallStackKey {
    #[inline]
    fn from_sorted_slice(stacks: &[f64]) -> Option<Self> {
        if stacks.len() > 9 {
            return None;
        }
        let mut bits = [0u64; 9];
        for (dst, &s) in bits.iter_mut().zip(stacks) {
            *dst = canonical_f64_bits(s);
        }
        Some(Self {
            len: stacks.len() as u8,
            bits,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct SmallEv {
    len: u8,
    evs: [f64; 9],
}

impl SmallEv {
    #[inline]
    fn from_slice(v: &[f64]) -> Self {
        let mut evs = [0.0f64; 9];
        evs[..v.len()].copy_from_slice(v);
        Self {
            len: v.len() as u8,
            evs,
        }
    }

    #[inline]
    fn to_vec(self) -> Vec<f64> {
        self.evs[..self.len as usize].to_vec()
    }
}

struct MhFieldBucket {
    key: MhFieldKey,
    map: HashMap<SmallStackKey, SmallEv>,
}

/// Bounded cross-call cache for exact Malmuth–Harville table equities.
///
/// Keyed strictly by canonical `(groups, payouts)` and exact 64-bit IEEE-754
/// bits of the sorted alive stacks. Bounties, starting-stack bust ordering,
/// `clockwise_bust_order`, `stack_off`, action menus and payout-net versions
/// live outside this cache and are never conflated.
struct MhCache {
    buckets: Vec<MhFieldBucket>,
    total_entries: usize,
}

const MH_CACHE_MAX_FIELDS: usize = 4;
const MH_CACHE_MAX_ENTRIES: usize = 262_144;

impl MhCache {
    fn new() -> Self {
        Self {
            buckets: Vec::new(),
            total_entries: 0,
        }
    }

    fn touch_bucket(&mut self, key: &MhFieldKey) -> Option<&MhFieldBucket> {
        let pos = self.buckets.iter().position(|b| &b.key == key)?;
        let last = self.buckets.len() - 1;
        if pos != last {
            let b = self.buckets.remove(pos);
            self.buckets.push(b);
        }
        self.buckets.last()
    }

    fn insert_batch(&mut self, key: MhFieldKey, entries: &[(SmallStackKey, SmallEv)]) {
        if entries.is_empty() {
            return;
        }
        let pos = match self.buckets.iter().position(|b| b.key == key) {
            Some(p) => {
                let last = self.buckets.len() - 1;
                if p != last {
                    let b = self.buckets.remove(p);
                    self.buckets.push(b);
                }
                self.buckets.len() - 1
            }
            None => {
                while self.buckets.len() >= MH_CACHE_MAX_FIELDS {
                    let evicted = self.buckets.remove(0);
                    self.total_entries = self.total_entries.saturating_sub(evicted.map.len());
                }
                self.buckets.push(MhFieldBucket {
                    key,
                    map: HashMap::new(),
                });
                self.buckets.len() - 1
            }
        };

        // Evict oldest other field buckets first if we would exceed the entry cap.
        let mut target_idx = pos;
        while target_idx > 0 && self.total_entries + entries.len() > MH_CACHE_MAX_ENTRIES {
            let evicted = self.buckets.remove(0);
            self.total_entries = self.total_entries.saturating_sub(evicted.map.len());
            target_idx -= 1;
        }

        let bucket = &mut self.buckets[target_idx];
        let room = MH_CACHE_MAX_ENTRIES.saturating_sub(self.total_entries);
        let take = entries.len().min(room);
        if take == 0 {
            return;
        }
        bucket.map.reserve(take);
        for &(k, v) in &entries[..take] {
            if bucket.map.insert(k, v).is_none() {
                self.total_entries += 1;
            }
        }
    }
}

fn mh_cache() -> &'static Mutex<MhCache> {
    static CACHE: OnceLock<Mutex<MhCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(MhCache::new()))
}

/// Evaluate a batch of sorted alive-stack slices against `(groups, payouts)`,
/// reusing exact cached results from earlier calls on the same tournament
/// field/payouts without holding the cache lock during parallel DP work.
pub(crate) fn malmuth_harville_cached_batch(
    sorted_items: &[&[f64]],
    groups: &[Group],
    payouts: &[f64],
) -> Vec<Vec<f64>> {
    if sorted_items.is_empty() {
        return Vec::new();
    }
    let norm = normalize_groups(groups);
    let field_key = MhFieldKey {
        groups: norm
            .iter()
            .map(|g| (canonical_f64_bits(g.stack), g.count))
            .collect(),
        payouts: payouts.iter().map(|&p| canonical_f64_bits(p)).collect(),
    };

    let mut out = vec![Vec::new(); sorted_items.len()];
    let mut miss_idx: Vec<usize> = Vec::new();
    let mut miss_keys: Vec<Option<SmallStackKey>> = Vec::new();
    let mut miss_slices: Vec<&[f64]> = Vec::new();

    {
        let mut cache = mh_cache().lock().unwrap_or_else(|e| e.into_inner());
        let bucket = cache.touch_bucket(&field_key);
        for (i, &item) in sorted_items.iter().enumerate() {
            if let Some(sk) = SmallStackKey::from_sorted_slice(item) {
                if let Some(ev) = bucket.and_then(|b| b.map.get(&sk)) {
                    out[i] = ev.to_vec();
                    continue;
                }
                miss_idx.push(i);
                miss_keys.push(Some(sk));
                miss_slices.push(item);
            } else {
                miss_idx.push(i);
                miss_keys.push(None);
                miss_slices.push(item);
            }
        }
    }

    if miss_slices.is_empty() {
        return out;
    }

    let computed = malmuth_harville_batch(&miss_slices, &norm, payouts);
    let mut to_insert: Vec<(SmallStackKey, SmallEv)> = Vec::with_capacity(computed.len());
    for ((idx, key), ev) in miss_idx.into_iter().zip(miss_keys).zip(computed) {
        if let Some(sk) = key {
            to_insert.push((sk, SmallEv::from_slice(&ev)));
        }
        out[idx] = ev;
    }
    if !to_insert.is_empty() {
        let mut cache = mh_cache().lock().unwrap_or_else(|e| e.into_inner());
        cache.insert_batch(field_key, &to_insert);
    }
    out
}

/// Fill prize payouts for every busted player (`after[i] <= 1e-12 * max(before, 1)`),
/// preserving starting-stack order and optional clockwise GG tie-breaking.
pub(crate) fn fill_busted_payouts(
    before: &[f64],
    after: &[f64],
    field_count: usize,
    payouts: &[f64],
    clockwise_bust_order: bool,
    out: &mut [f64],
) {
    let n = before.len();
    debug_assert_eq!(after.len(), n);
    debug_assert_eq!(out.len(), n);
    let scale = before.iter().copied().fold(1.0f64, f64::max);
    let bust_eps = 1e-12 * scale;
    let tie_eps = 1e-9 * scale;
    let mut alive_count = 0usize;
    let mut busted: Vec<usize> = Vec::new();
    for (i, &x) in after.iter().enumerate() {
        if x > bust_eps {
            alive_count += 1;
        } else {
            busted.push(i);
        }
    }
    if busted.is_empty() {
        return;
    }
    busted.sort_by(|&a, &b| before[b].total_cmp(&before[a]));
    let pay = |place: usize| payouts.get(place).copied().unwrap_or(0.0);
    let mut place = alive_count + field_count;
    let clockwise_pos = |seat: usize| -> usize {
        let btn = if n <= 2 { 0 } else { n - 3 };
        match (seat + n - btn) % n {
            0 => n,
            d => d,
        }
    };
    let mut i = 0;
    while i < busted.len() {
        let mut j = i + 1;
        while j < busted.len() && (before[busted[j]] - before[busted[i]]).abs() <= tie_eps {
            j += 1;
        }
        if clockwise_bust_order && j - i > 1 {
            busted[i..j].sort_by_key(|&s| clockwise_pos(s));
            for (k, &b) in busted[i..j].iter().enumerate() {
                out[b] = pay(place + k);
            }
        } else {
            let share = (place..place + (j - i)).map(pay).sum::<f64>() / (j - i) as f64;
            for &b in &busted[i..j] {
                out[b] = share;
            }
        }
        place += j - i;
        i = j;
    }
}

/// Expected prize of each player under Malmuth–Harville, every player
/// tracked individually (see [`malmuth_harville_groups`]).
pub fn malmuth_harville(stacks: &[f64], payouts: &[f64]) -> Vec<f64> {
    malmuth_harville_groups(stacks, &[], payouts).0
}

/// Expected prize of each table player after a hand, and of each player in
/// each field group (whose stacks the hand doesn't change). `before` and
/// `after` are the table players' chips before and after the hand (all
/// `before` > 0). Players who still have chips share the top places;
/// players who busted in this hand finish below them, a larger starting
/// stack finishing higher, with equal starting stacks splitting the places
/// they cover.
pub fn icm_after_hand(
    before: &[f64],
    after: &[f64],
    groups: &[Group],
    payouts: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    icm_after_hand_ordered(before, after, groups, payouts, false)
}

/// Same as [`icm_after_hand`], with optional GG House Rules tie-breaking for
/// simultaneous busts with equal starting stacks: when `clockwise_bust_order`
/// is true, equal starting stacks are ranked clockwise left of the button
/// (standard preflop seat order: `SB` highest, `BB` next, ..., `BTN` lowest;
/// heads-up `BB` ahead of `BTN/SB`) instead of splitting places equally.
pub fn icm_after_hand_ordered(
    before: &[f64],
    after: &[f64],
    groups: &[Group],
    payouts: &[f64],
    clockwise_bust_order: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n = before.len();
    assert_eq!(after.len(), n);
    let scale = before.iter().copied().fold(1.0f64, f64::max);
    let bust_eps = 1e-12 * scale;
    let alive: Vec<usize> = (0..n).filter(|&i| after[i] > bust_eps).collect();
    let mut out = vec![0.0; n];
    let alive_stacks: Vec<f64> = alive.iter().map(|&i| after[i]).collect();
    let (table, field) = malmuth_harville_groups(&alive_stacks, groups, payouts);
    for (k, v) in table.into_iter().enumerate() {
        out[alive[k]] = v;
    }
    let field_count = groups.iter().map(|g| g.count).sum::<usize>();
    fill_busted_payouts(
        before,
        after,
        field_count,
        payouts,
        clockwise_bust_order,
        &mut out,
    );
    (out, field)
}

/// Unaccelerated Malmuth–Harville DP matching the original `fc474f496`
/// algorithm (no stack merging, no vectorization, no cache), for test
/// reference verification.
#[cfg(test)]
pub(crate) fn reference_mh_groups(
    stacks: &[f64],
    groups: &[Group],
    payouts: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = stacks.len();
    let groups: Vec<Group> = groups.iter().copied().filter(|g| g.count > 0).collect();
    let mut table = vec![0.0; n];
    let mut field = vec![0.0; groups.len()];
    let players = n + groups.iter().map(|g| g.count).sum::<usize>();
    let places = payouts.len().min(players);
    let total: f64 =
        stacks.iter().sum::<f64>() + groups.iter().map(|g| g.stack * g.count as f64).sum::<f64>();
    if places == 0 || total <= 0.0 {
        return (table, field);
    }
    let states = state_count(n, &groups, payouts.len()).expect("ICM state space too large");
    let radix: Vec<usize> = groups.iter().map(|g| g.count.min(places - 1) + 1).collect();
    let mut mult = vec![1usize << n; groups.len()];
    for g in 1..groups.len() {
        mult[g] = mult[g - 1] * radix[g - 1];
    }
    let full = 1usize << n;
    let mut sum = vec![0.0f64; full];
    for mask in 1..full {
        let low = mask.trailing_zeros() as usize;
        sum[mask] = sum[mask & (mask - 1)] + stacks[low];
    }
    let mut f = vec![0.0f64; states];
    f[0] = 1.0;
    let mut placed_of = vec![0usize; groups.len()];
    for idx in 0..states {
        let pm = f[idx];
        if pm == 0.0 {
            continue;
        }
        let mask = idx & (full - 1);
        let mut placed = mask.count_ones() as usize;
        let mut rest = total - sum[mask];
        for g in 0..groups.len() {
            placed_of[g] = (idx / mult[g]) % radix[g];
            placed += placed_of[g];
            rest -= placed_of[g] as f64 * groups[g].stack;
        }
        if placed >= places || rest <= 0.0 {
            continue;
        }
        let pay = payouts[placed];
        let more = placed + 1 < places;
        for i in 0..n {
            if mask & (1 << i) != 0 {
                continue;
            }
            let p = pm * stacks[i] / rest;
            table[i] += p * pay;
            if more {
                f[idx | (1 << i)] += p;
            }
        }
        for g in 0..groups.len() {
            let left = groups[g].count - placed_of[g];
            if left == 0 {
                continue;
            }
            let p = pm * left as f64 * groups[g].stack / rest;
            field[g] += p * pay;
            if more {
                f[idx + mult[g]] += p;
            }
        }
    }
    for (e, g) in field.iter_mut().zip(&groups) {
        *e /= g.count as f64;
    }
    (table, field)
}

/// Unaccelerated `icm_after_hand_ordered` matching `fc474f496`, calling
/// [`reference_mh_groups`] directly without grouped DP or caching.
#[cfg(test)]
pub(crate) fn reference_icm_after_hand_ordered(
    before: &[f64],
    after: &[f64],
    groups: &[Group],
    payouts: &[f64],
    clockwise_bust_order: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n = before.len();
    assert_eq!(after.len(), n);
    let scale = before.iter().copied().fold(1.0f64, f64::max);
    let bust_eps = 1e-12 * scale;
    let alive: Vec<usize> = (0..n).filter(|&i| after[i] > bust_eps).collect();
    let mut out = vec![0.0; n];
    let alive_stacks: Vec<f64> = alive.iter().map(|&i| after[i]).collect();
    let (table, field) = reference_mh_groups(&alive_stacks, groups, payouts);
    for (k, v) in table.into_iter().enumerate() {
        out[alive[k]] = v;
    }
    let field_count = groups.iter().map(|g| g.count).sum::<usize>();
    fill_busted_payouts(
        before,
        after,
        field_count,
        payouts,
        clockwise_bust_order,
        &mut out,
    );
    (out, field)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute force over every finishing order.
    fn brute(stacks: &[f64], payouts: &[f64]) -> Vec<f64> {
        fn rec(
            stacks: &[f64],
            payouts: &[f64],
            left: &mut Vec<usize>,
            prob: f64,
            place: usize,
            out: &mut [f64],
        ) {
            if left.is_empty() {
                return;
            }
            let rest: f64 = left.iter().map(|&i| stacks[i]).sum();
            for k in 0..left.len() {
                let i = left[k];
                let p = prob * stacks[i] / rest;
                out[i] += p * payouts.get(place).copied().unwrap_or(0.0);
                left.remove(k);
                rec(stacks, payouts, left, p, place + 1, out);
                left.insert(k, i);
            }
        }
        let mut out = vec![0.0; stacks.len()];
        rec(
            stacks,
            payouts,
            &mut (0..stacks.len()).collect(),
            1.0,
            0,
            &mut out,
        );
        out
    }

    #[test]
    fn matches_brute_force() {
        let cases: Vec<(Vec<f64>, Vec<f64>)> = vec![
            (vec![5000.0, 3000.0, 2000.0], vec![50.0, 30.0, 20.0]),
            (vec![10.0, 20.0, 30.0, 40.0, 5.0], vec![40.0, 25.0, 15.0]),
            (
                vec![12.0, 12.0, 30.0, 7.5, 18.0, 25.0],
                vec![30.0, 20.0, 14.0, 10.0, 0.0, 0.0],
            ),
            (vec![1.0, 2.0], vec![100.0]),
        ];
        for (stacks, payouts) in cases {
            let a = malmuth_harville(&stacks, &payouts);
            let b = brute(&stacks, &payouts);
            for (x, y) in a.iter().zip(&b) {
                assert!(
                    (x - y).abs() < 1e-9,
                    "{stacks:?} {payouts:?}: {a:?} vs {b:?}"
                );
            }
            let paid: f64 = payouts.iter().take(stacks.len()).sum();
            assert!((a.iter().sum::<f64>() - paid).abs() < 1e-9);
        }
    }

    #[test]
    fn known_three_player_value() {
        // 50% / 30% / 20% stacks, 50 / 30 / 20 payouts (hand-checked orders).
        let v = malmuth_harville(&[50.0, 30.0, 20.0], &[50.0, 30.0, 20.0]);
        assert!((v[0] - 38.392857).abs() < 1e-5, "{v:?}");
        assert!((v[1] - 32.75).abs() < 1e-9, "{v:?}");
        assert!((v[2] - 28.857143).abs() < 1e-5, "{v:?}");
    }

    #[test]
    fn winner_take_all_is_linear() {
        let stacks = [3.0, 9.0, 4.5, 13.5];
        let v = malmuth_harville(&stacks, &[1.0]);
        for (x, s) in v.iter().zip(stacks) {
            assert!((x - s / 30.0).abs() < 1e-12);
        }
    }

    #[test]
    fn busted_players_finish_by_starting_stack() {
        // Two players bust in the same hand: the larger starting stack takes
        // the higher place; equal starting stacks split.
        let payouts = [50.0, 30.0, 20.0];
        let v = icm_after_hand(&[10.0, 20.0, 30.0], &[60.0, 0.0, 0.0], &[], &payouts).0;
        assert_eq!(v, vec![50.0, 20.0, 30.0]);
        let v = icm_after_hand(&[30.0, 15.0, 15.0], &[60.0, 0.0, 0.0], &[], &payouts).0;
        assert_eq!(v, vec![50.0, 25.0, 25.0]);
        let v = icm_after_hand(&[30.0, 15.0, 15.0], &[30.0, 30.0, 0.0], &[], &payouts).0;
        assert_eq!(v[2], 20.0);
        assert!((v[0] - 40.0).abs() < 1e-12 && (v[1] - 40.0).abs() < 1e-12);
    }

    #[test]
    fn groups_match_individual_players() {
        // Equal stacks are interchangeable: a group must price exactly like
        // listing its players one by one.
        let table = [12.0, 30.0, 7.5];
        let payouts = [40.0, 25.0, 15.0, 10.0, 6.0, 4.0];
        let groups = [
            Group {
                stack: 20.0,
                count: 4,
            },
            Group {
                stack: 9.0,
                count: 3,
            },
        ];
        let (t, f) = malmuth_harville_groups(&table, &groups, &payouts);
        let mut all = table.to_vec();
        all.extend([20.0; 4]);
        all.extend([9.0; 3]);
        let v = malmuth_harville(&all, &payouts);
        for i in 0..3 {
            assert!((t[i] - v[i]).abs() < 1e-9, "{t:?} vs {v:?}");
        }
        assert!(
            (f[0] - v[3]).abs() < 1e-9 && (f[1] - v[7]).abs() < 1e-9,
            "{f:?} vs {v:?}"
        );
        let paid: f64 = payouts.iter().sum();
        assert!((t.iter().sum::<f64>() + 4.0 * f[0] + 3.0 * f[1] - paid).abs() < 1e-9);
    }

    #[test]
    fn large_field_bubble_is_fast_and_sums_to_the_prizes() {
        // 8 at the table, 144 elsewhere, 150 paid: the bubble.
        let table = [25.0, 25.0, 10.0, 40.0, 25.0, 25.0, 3.0, 25.0];
        let mut payouts: Vec<f64> = (0..150).map(|k| 1.0 / (k as f64 + 1.0).powf(0.9)).collect();
        payouts.iter_mut().for_each(|p| *p = p.max(0.02));
        let groups = [Group {
            stack: 25.0,
            count: 144,
        }];
        assert!(state_count(8, &groups, 150).is_some());
        let t0 = std::time::Instant::now();
        let (t, f) = malmuth_harville_groups(&table, &groups, &payouts);
        assert!(t0.elapsed().as_secs_f64() < 1.0);
        let paid: f64 = payouts.iter().sum();
        assert!((t.iter().sum::<f64>() + 144.0 * f[0] - paid).abs() < 1e-6 * paid);
        // ICM favours the 3bb stack: worth more than its chip share.
        let chip = 3.0 / (178.0 + 144.0 * 25.0) * paid;
        assert!(t[6] > chip, "{} vs {chip}", t[6]);
        assert_eq!(
            state_count(
                9,
                &[Group {
                    stack: 20.0,
                    count: 4000
                }],
                4000
            ),
            None
        );
    }

    #[test]
    fn fast_mh_and_batch_match_reference_on_equal_varied_and_one_chip() {
        let payouts_70: Vec<f64> = (0..70)
            .map(|i| if i == 0 { 35734.0 } else { 35714.0 })
            .collect();
        let g_492 = [Group {
            stack: 100.0,
            count: 492,
        }];
        let g_multi = [
            Group {
                stack: 25.0,
                count: 6,
            },
            Group {
                stack: 12.0,
                count: 4,
            },
        ];
        let cases: Vec<(Vec<f64>, Vec<Group>, Vec<f64>)> = vec![
            // 8-max equal stacks colliding with each other and with field
            (
                vec![99.85, 99.85, 99.85, 99.85, 99.85, 100.0, 95.85, 104.0],
                g_492.to_vec(),
                payouts_70.clone(),
            ),
            // 8-max varied distinct stacks (exercises 4-wide batch path)
            (
                vec![105.55, 94.85, 111.85, 83.85, 124.85, 75.85, 107.85, 90.85],
                g_492.to_vec(),
                payouts_70.clone(),
            ),
            // One-chip variation (99.85 vs 99.84 at BB=100)
            (
                vec![105.55, 94.85, 111.85, 83.85, 124.85, 75.85, 107.85, 90.84],
                g_492.to_vec(),
                payouts_70.clone(),
            ),
            // Deep one-chip variation above 2^24 (f32 would collide!)
            (
                vec![20_000_001.0, 20_000_000.0, 15_000_000.0],
                vec![Group {
                    stack: 20_000_000.0,
                    count: 5,
                }],
                vec![500.0, 300.0, 200.0, 100.0],
            ),
            // Multi-group field
            (
                vec![30.0, 25.0, 12.0, 12.0, 8.0],
                g_multi.to_vec(),
                vec![40.0, 25.0, 15.0, 10.0, 6.0, 4.0],
            ),
            // Winner-take-all (places == 1)
            (
                vec![10.0, 20.0, 30.0],
                vec![Group {
                    stack: 15.0,
                    count: 4,
                }],
                vec![100.0],
            ),
        ];
        for (stacks, groups, payouts) in &cases {
            let (rt, rf) = reference_mh_groups(stacks, groups, payouts);
            let (ft, ff) = malmuth_harville_groups(stacks, groups, payouts);
            let scale = payouts.iter().sum::<f64>().max(1.0);
            for (a, b) in rt.iter().zip(&ft) {
                assert!((a - b).abs() <= 1e-11 * scale, "{a} vs {b}");
            }
            for (a, b) in rf.iter().zip(&ff) {
                assert!((a - b).abs() <= 1e-11 * scale, "{a} vs {b}");
            }
        }
        // Batch path (including non-multiple-of-4 tail and cached batch)
        let batch_inputs: Vec<Vec<f64>> = (0..6)
            .map(|k| {
                let mut v = vec![
                    105.55 + k as f64 * 0.01,
                    94.85 - k as f64 * 0.01,
                    111.85,
                    83.85,
                    124.85,
                    75.85,
                    107.85,
                    90.85,
                ];
                v.sort_by(f64::total_cmp);
                v
            })
            .collect();
        let slices: Vec<&[f64]> = batch_inputs.iter().map(Vec::as_slice).collect();
        let batch_out = malmuth_harville_batch(&slices, &g_492, &payouts_70);
        let cached_cold = malmuth_harville_cached_batch(&slices, &g_492, &payouts_70);
        let cached_warm = malmuth_harville_cached_batch(&slices, &g_492, &payouts_70);
        let scale: f64 = payouts_70.iter().sum();
        for (i, s) in batch_inputs.iter().enumerate() {
            let (rt, _) = reference_mh_groups(s, &g_492, &payouts_70);
            for j in 0..s.len() {
                assert!((batch_out[i][j] - rt[j]).abs() <= 1e-11 * scale);
                assert_eq!(cached_cold[i][j].to_bits(), cached_warm[i][j].to_bits());
                assert!((cached_cold[i][j] - rt[j]).abs() <= 1e-11 * scale);
            }
        }
    }

    #[test]
    fn mh_cache_isolates_one_chip_field_payouts_and_bounds_entries() {
        // Test isolation & eviction on a fresh local cache instance so parallel
        // tests never interfere with each other.
        let mut cache = MhCache::new();
        let make_key = |field_stack: f64, payout0: f64| MhFieldKey {
            groups: vec![(canonical_f64_bits(field_stack), 10)],
            payouts: vec![canonical_f64_bits(payout0), canonical_f64_bits(30.0)],
        };
        let sk_a = SmallStackKey::from_sorted_slice(&[20_000_000.0, 20_000_000.0]).unwrap();
        let sk_b = SmallStackKey::from_sorted_slice(&[20_000_000.0, 20_000_001.0]).unwrap();
        assert_ne!(
            sk_a, sk_b,
            "one-chip difference above 2^24 must not collide"
        );

        let k1 = make_key(100.0, 50.0);
        let k2 = make_key(100.01, 50.0);
        let k3 = make_key(100.0, 50.01);
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);

        cache.insert_batch(k1.clone(), &[(sk_a, SmallEv::from_slice(&[10.0, 10.0]))]);
        cache.insert_batch(k1.clone(), &[(sk_b, SmallEv::from_slice(&[9.9, 10.1]))]);
        assert_eq!(cache.touch_bucket(&k1).unwrap().map[&sk_a].evs[0], 10.0);
        assert_eq!(cache.touch_bucket(&k1).unwrap().map[&sk_b].evs[1], 10.1);
        assert!(cache.touch_bucket(&k2).is_none());
        assert!(cache.touch_bucket(&k3).is_none());

        // Inserting more than MH_CACHE_MAX_FIELDS distinct field keys evicts oldest.
        for f in 0..(MH_CACHE_MAX_FIELDS + 3) {
            let kf = make_key(100.0 + f as f64, 50.0);
            cache.insert_batch(kf, &[(sk_a, SmallEv::from_slice(&[f as f64, f as f64]))]);
            assert!(cache.buckets.len() <= MH_CACHE_MAX_FIELDS);
            assert!(cache.total_entries <= MH_CACHE_MAX_ENTRIES);
        }
        assert!(cache.touch_bucket(&make_key(100.0, 50.0)).is_none());
        assert!(cache
            .touch_bucket(&make_key(100.0 + (MH_CACHE_MAX_FIELDS + 2) as f64, 50.0))
            .is_some());

        // Global cached batch must distinguish 1-chip difference above 2^24.
        let s1 = [20_000_000.0, 20_000_000.0];
        let s2 = [20_000_000.0, 20_000_001.0];
        let g = [Group {
            stack: 20_000_000.0,
            count: 4,
        }];
        let p = [500.0, 300.0, 200.0];
        let out = malmuth_harville_cached_batch(&[&s1, &s2], &g, &p);
        assert!((out[0][0] - out[0][1]).abs() < 1e-12);
        assert!(
            out[1][1] > out[1][0],
            "1-chip deeper stack must have higher ICM equity"
        );
    }

    #[test]
    fn malmuth_harville_batch_multi_group_itm_and_extremes_match_reference() {
        let two_g = [
            Group {
                stack: 82.5,
                count: 14,
            },
            Group {
                stack: 118.5,
                count: 12,
            },
        ];
        let three_g = [
            Group {
                stack: 40.0,
                count: 5,
            },
            Group {
                stack: 90.0,
                count: 5,
            },
            Group {
                stack: 150.0,
                count: 5,
            },
        ];
        let itm_g = [
            Group {
                stack: 50.0,
                count: 6,
            },
            Group {
                stack: 120.0,
                count: 6,
            },
        ];
        let bubble_g = [
            Group {
                stack: 50.0,
                count: 10,
            },
            Group {
                stack: 100.0,
                count: 10,
            },
        ];

        let pay_18: Vec<f64> = (0..18)
            .map(|i| {
                if i == 0 {
                    50000.0
                } else {
                    35714.0 - i as f64 * 1000.0
                }
            })
            .collect();
        let pay_10 = vec![
            500.0, 300.0, 200.0, 120.0, 80.0, 50.0, 40.0, 30.0, 20.0, 10.0,
        ];
        let mut pay_itm = vec![1000.0, 600.0, 400.0, 300.0, 200.0];
        pay_itm.extend(std::iter::repeat_n(100.0, 15));
        let pay_bubble = vec![100.0; 15];

        type Case<'a> = (&'a str, Vec<Vec<f64>>, Vec<Group>, Vec<f64>);
        let cases: Vec<Case<'_>> = vec![
            (
                "8max_2g_unequal",
                vec![
                    vec![76.35, 83.85, 91.35, 94.85, 103.85, 108.35, 112.35, 127.85],
                    vec![10.0, 20.0, 50.0, 80.0, 100.0, 150.0, 200.0, 300.0],
                    vec![0.001, 0.5, 2.0, 10.0, 50.0, 100.0, 250.0, 800.0],
                ],
                two_g.to_vec(),
                pay_18,
            ),
            (
                "6max_3g_unequal",
                vec![
                    vec![15.0, 35.0, 60.0, 90.0, 140.0, 220.0],
                    vec![40.0, 40.0, 90.0, 150.0],
                ],
                three_g.to_vec(),
                pay_10,
            ),
            (
                "8max_itm_2g",
                vec![
                    vec![10.0, 25.0, 40.0, 60.0, 85.0, 120.0, 180.0, 250.0],
                    vec![0.01, 25.0, 40.0, 60.0, 85.0, 120.0, 180.0, 250.0],
                ],
                itm_g.to_vec(),
                pay_itm,
            ),
            (
                "8max_bubble_2g",
                vec![
                    vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
                    vec![0.001, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 500.0],
                ],
                bubble_g.to_vec(),
                pay_bubble,
            ),
            (
                "2g_deep_one_chip",
                vec![
                    vec![20_000_000.0, 20_000_000.0, 15_000_000.0],
                    vec![20_000_000.0, 20_000_001.0, 15_000_000.0],
                ],
                vec![
                    Group {
                        stack: 18_000_000.0,
                        count: 5,
                    },
                    Group {
                        stack: 24_000_000.0,
                        count: 5,
                    },
                ],
                vec![500.0, 300.0, 200.0, 100.0],
            ),
        ];

        for (label, batch, groups, payouts) in cases {
            let slices: Vec<&[f64]> = batch.iter().map(Vec::as_slice).collect();
            let got = malmuth_harville_batch(&slices, &groups, &payouts);
            let cached_cold = malmuth_harville_cached_batch(&slices, &groups, &payouts);
            let cached_warm = malmuth_harville_cached_batch(&slices, &groups, &payouts);
            let scale = payouts.iter().sum::<f64>().max(1.0);
            for (i, s) in batch.iter().enumerate() {
                let (ref_ev, _) = reference_mh_groups(s, &groups, &payouts);
                for j in 0..s.len() {
                    let diff = (got[i][j] - ref_ev[j]).abs();
                    assert!(
                        diff <= 1e-11 * scale,
                        "{label}[{i}][{j}]: got={} ref={} diff={diff:.3e} scale={scale}",
                        got[i][j],
                        ref_ev[j]
                    );
                    assert_eq!(
                        cached_cold[i][j].to_bits(),
                        cached_warm[i][j].to_bits(),
                        "{label}[{i}][{j}] cache non-determinism"
                    );
                    assert!(
                        (cached_cold[i][j] - ref_ev[j]).abs() <= 1e-11 * scale,
                        "{label}[{i}][{j}] cached mismatch"
                    );
                }
            }
        }
    }
}
