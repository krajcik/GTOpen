// Compact quantized table CUDA kernels for PreflopGpu.
// Bit-for-bit mirror of crates/solver/src/preflop/compact_arena.rs:
//  - na == 2:
//      regrets: 7-bit sign-magnitude log-LUT (REG6, span 12), 4 hands -> 7 B, 296 B/node
//      strat:   12-bit (5-bit W5 log-weight + 7-bit linear p0), 2 hands -> 3 B, 254 B/node
//  - na != 2 (na >= 3 or na == 1):
//      regrets: 8-bit sign-magnitude log-LUT (REG7, span 14), na * 169 B/node (a * 169 + h)
//      strat:   na bytes/hand (1 B W8 log-weight + (na - 1) B u8 probs), na * 169 B/node (h * na + ...)
//  - Per action node scales in f32: pos_scale[sidx], neg_scale[sidx], w_max[sidx].
//  - Node tag in off_arr[nd]: bit 31 = variable-stride flag; low 31 bits = bucket index.
//  - Concatenated LUT buffer (480 floats): W5[0..32], W8[32..288], REG6[288..352], REG7[352..480].

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define NC 169
#define MAX_NA 16
#define COMPACT_VAR_FLAG 0x80000000u
#define REG2_NODE_BYTES 296ULL
#define STRAT2_NODE_BYTES 254ULL

#define W5_OFF 0
#define W8_OFF 32
#define REG6_OFF 288
#define REG7_OFF 352

#define W5_SPAN 15.0f
#define W8_SPAN 24.0f
#define REG6_SPAN 12.0f
#define REG7_SPAN 14.0f

// Deterministic SplitMix64 hash -> uniform f32 in [0, 1).
// Identical to compact_arena::round_u01.
__device__ __forceinline__ float compact_round_u01(u64 seed, u64 a, u64 b) {
    u64 x = (seed * 0x9E3779B97F4A7C15ULL)
          ^ (a * 0xBF58476D1CE4E5B9ULL)
          ^ (b * 0x94D049BB133111EBULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return (float)((u32)(x >> 40)) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ u8 compact_encode_lut_unbiased(
    float val, float max_v, const float* __restrict__ lut, int lut_len, float span, float u)
{
    int top = lut_len - 1;
    if (!(val > 0.f && max_v > 0.f)) return 0u;
    float ratio = val / max_v;
    if (ratio >= 1.f) return (u8)top;
    if (ratio <= lut[1]) {
        return (u * lut[1] < ratio) ? 1u : 0u;
    }
    float f = (float)top + log2f(ratio) * ((float)(top - 1) / span);
    int lo = (int)floorf(f);
    if (lo < 1) lo = 1;
    if (lo > top - 1) lo = top - 1;
    while (lo + 1 < top && ratio >= lut[lo + 1]) lo++;
    while (lo > 1 && ratio < lut[lo]) lo--;
    float v0 = lut[lo];
    float v1 = lut[lo + 1];
    float p_up = (ratio - v0) / (v1 - v0);
    return (u < p_up) ? (u8)(lo + 1) : (u8)lo;
}

__device__ __forceinline__ u32 compact_encode_linear_unbiased(float v01, u32 max_q, float u) {
    float c = v01 < 0.f ? 0.f : (v01 > 1.f ? 1.f : v01);
    float scaled = c * (float)max_q;
    u32 lo = (u32)floorf(scaled);
    if (lo >= max_q) return max_q;
    float frac = scaled - (float)lo;
    return (u < frac) ? (lo + 1u) : lo;
}

__device__ __forceinline__ u32 compact_encode_sm7(
    float v, float max_pos, float max_neg, const float* __restrict__ reg6_lut, float u)
{
    if (v > 0.f) {
        return (u32)compact_encode_lut_unbiased(v, max_pos, reg6_lut, 64, REG6_SPAN, u);
    } else if (v < 0.f) {
        u32 m = (u32)compact_encode_lut_unbiased(-v, max_neg, reg6_lut, 64, REG6_SPAN, u);
        return (m == 0u) ? 0u : (0x40u | m);
    }
    return 0u;
}

__device__ __forceinline__ u8 compact_encode_sm8(
    float v, float max_pos, float max_neg, const float* __restrict__ reg7_lut, float u)
{
    if (v > 0.f) {
        return compact_encode_lut_unbiased(v, max_pos, reg7_lut, 128, REG7_SPAN, u);
    } else if (v < 0.f) {
        u8 m = compact_encode_lut_unbiased(-v, max_neg, reg7_lut, 128, REG7_SPAN, u);
        return (m == 0u) ? 0u : (u8)(0x80u | m);
    }
    return 0u;
}

// Read 14-bit regret pair (c0 in bits 0..6, c1 in bits 7..13) for hand h of an na==2 node.
__device__ __forceinline__ u32 compact_read_reg2_pair(const u8* __restrict__ bytes, int h) {
    if (h < 168) {
        int g = h >> 2;
        int j = h & 3;
        int bi = g * 7;
        u64 chunk = (u64)bytes[bi]
                  | ((u64)bytes[bi + 1] << 8)
                  | ((u64)bytes[bi + 2] << 16)
                  | ((u64)bytes[bi + 3] << 24)
                  | ((u64)bytes[bi + 4] << 32)
                  | ((u64)bytes[bi + 5] << 40)
                  | ((u64)bytes[bi + 6] << 48);
        return (u32)((chunk >> (j * 14)) & 0x3FFFULL);
    }
    return (u32)bytes[294] | ((u32)bytes[295] << 8);
}

// Read 12-bit strat code (5-bit w in bits 0..4, 7-bit p0 in bits 5..11) for hand h of an na==2 node.
__device__ __forceinline__ u32 compact_read_strat2_code(const u8* __restrict__ bytes, int h) {
    if (h < 168) {
        int g = h >> 1;
        int bi = g * 3;
        if ((h & 1) == 0) {
            return (u32)bytes[bi] | (((u32)bytes[bi + 1] & 0x0Fu) << 8);
        }
        return ((u32)bytes[bi + 1] >> 4) | ((u32)bytes[bi + 2] << 4);
    }
    return (u32)bytes[252] | ((u32)bytes[253] << 8);
}

__device__ __forceinline__ void compact_sigma_regret(
    const u8* __restrict__ reg_node, bool is_var, int na, float ps,
    const float* __restrict__ luts, int h, float* out)
{
    if (ps <= 1e-30f) {
        float u = 1.0f / (float)na;
        for (int a = 0; a < na; a++) out[a] = u;
        return;
    }
    float thresh = 1e-12f / ps;
    if (!is_var) {
        const float* reg6_lut = luts + REG6_OFF;
        u32 pair = compact_read_reg2_pair(reg_node, h);
        u32 c0 = pair & 0x7Fu;
        u32 c1 = (pair >> 7) & 0x7Fu;
        float r0 = ((c0 & 0x40u) == 0u) ? reg6_lut[c0 & 0x3Fu] : 0.f;
        float r1 = ((c1 & 0x40u) == 0u) ? reg6_lut[c1 & 0x3Fu] : 0.f;
        float sum = r0 + r1;
        if (sum > thresh) {
            out[0] = r0 / sum;
            out[1] = r1 / sum;
        } else {
            out[0] = 0.5f;
            out[1] = 0.5f;
        }
    } else {
        const float* reg7_lut = luts + REG7_OFF;
        float sum = 0.f;
        for (int a = 0; a < na; a++) {
            u8 b = reg_node[(u64)a * NC + h];
            if ((b & 0x80u) == 0u) sum += reg7_lut[b & 0x7Fu];
        }
        if (sum > thresh) {
            for (int a = 0; a < na; a++) {
                u8 b = reg_node[(u64)a * NC + h];
                out[a] = ((b & 0x80u) == 0u) ? (reg7_lut[b & 0x7Fu] / sum) : 0.f;
            }
        } else {
            float u = 1.0f / (float)na;
            for (int a = 0; a < na; a++) out[a] = u;
        }
    }
}

__device__ __forceinline__ void compact_sigma_strat(
    const u8* __restrict__ strat_node, bool is_var, int na, float wm,
    const float* __restrict__ luts, int h, float* out)
{
    if (wm <= 1e-12f) {
        float u = 1.0f / (float)na;
        for (int a = 0; a < na; a++) out[a] = u;
        return;
    }
    if (!is_var) {
        const float* w5_lut = luts + W5_OFF;
        u32 c = compact_read_strat2_code(strat_node, h);
        float w = w5_lut[c & 0x1Fu] * wm;
        if (w > 1e-12f) {
            float p0 = (float)((c >> 5) & 0x7Fu) * (1.0f / 127.0f);
            out[0] = p0;
            out[1] = 1.0f - p0;
        } else {
            out[0] = 0.5f;
            out[1] = 0.5f;
        }
    } else {
        const float* w8_lut = luts + W8_OFF;
        u64 h_off = (u64)h * (u64)na;
        float w = w8_lut[strat_node[h_off]] * wm;
        if (w > 1e-12f) {
            int pm1 = na - 1;
            float sum = 0.f;
            for (int a = 0; a < pm1; a++) {
                float pa = (float)strat_node[h_off + 1 + a] * (1.0f / 255.0f);
                out[a] = pa;
                sum += pa;
            }
            out[pm1] = fmaxf(1.0f - sum, 0.0f);
        } else {
            float u = 1.0f / (float)na;
            for (int a = 0; a < na; a++) out[a] = u;
        }
    }
}

extern "C" __global__ void pf_down_compact(
    const u32* __restrict__ nodes, int start, int count,
    const int* __restrict__ actor_arr, const int* __restrict__ na_arr,
    const u32* __restrict__ off_arr, const u32* __restrict__ cstart_arr,
    const u32* __restrict__ children,
    const u8* __restrict__ reg_buf, const u8* __restrict__ strat_buf,
    const float* __restrict__ pos_scale, const float* __restrict__ w_max,
    const u64* __restrict__ var_offsets, const float* __restrict__ luts,
    u32 na2_count, u64 reg_var_base, u64 strat_var_base,
    const int* __restrict__ src_arr, const u32* __restrict__ foff_arr,
    const float* __restrict__ forced,
    const u32* __restrict__ reach_src,
    float* reach, int np, int mode)
{
    if (blockIdx.x >= (u32)count) return;
    u32 nd = nodes[start + blockIdx.x];
    int act = actor_arr[nd];
    int na = na_arr[nd];
    u32 tag = off_arr[nd];
    u32 cs = cstart_arr[nd];
    int src = src_arr[nd];
    bool is_var = (tag & COMPACT_VAR_FLAG) != 0u;
    u32 idx = tag & 0x7FFFFFFFu;
    u32 sidx = is_var ? (na2_count + idx) : idx;
    const u8* reg_node = reg_buf + (is_var ? (reg_var_base + var_offsets[idx]) : ((u64)idx * REG2_NODE_BYTES));
    const u8* strat_node = strat_buf + (is_var ? (strat_var_base + var_offsets[idx]) : ((u64)idx * STRAT2_NODE_BYTES));
    float ps = pos_scale[sidx];
    float wm = w_max[sidx];
    size_t parent_blk = (size_t)reach_src[(size_t)nd * np + act] * NC;

    for (int h = threadIdx.x; h < NC; h += blockDim.x) {
        float sig[MAX_NA];
        if (src == 2) {
            u32 fo = foff_arr[nd];
            for (int a = 0; a < na; a++) sig[a] = forced[fo + (u32)a * NC + h];
        } else if (src == 1 || mode != 0) {
            compact_sigma_strat(strat_node, is_var, na, wm, luts, h, sig);
        } else {
            compact_sigma_regret(reg_node, is_var, na, ps, luts, h, sig);
        }
        float r = reach[parent_blk + h];
        for (int a = 0; a < na; a++) {
            u32 c = children[cs + a];
            reach[(size_t)reach_src[(size_t)c * np + act] * NC + h] = r * sig[a];
        }
    }
}

extern "C" __global__ void pf_up_compact(
    const u32* __restrict__ nodes, int start, int count, int p, int np, int mode,
    const int* __restrict__ actor_arr, const int* __restrict__ na_arr,
    const u32* __restrict__ off_arr, const u32* __restrict__ cstart_arr,
    const u32* __restrict__ children, const int* __restrict__ src_arr,
    const u32* __restrict__ foff_arr, const float* __restrict__ forced,
    const u32* __restrict__ reach_src,
    const float* __restrict__ reach,
    u8* reg_buf, u8* strat_buf,
    float* pos_scale, float* neg_scale, float* w_max,
    const u64* __restrict__ var_offsets, const float* __restrict__ luts,
    const u64* __restrict__ iter_seed_ptr,
    u32 na2_count, u64 reg_var_base, u64 strat_var_base,
    const u32* __restrict__ val_slot, float* val)
{
    if (blockIdx.x >= (u32)count) return;
    u32 nd = nodes[start + blockIdx.x];
    int act = actor_arr[nd];
    int na = na_arr[nd];
    u32 tag = off_arr[nd];
    u32 cs = cstart_arr[nd];
    int src = src_arr[nd];
    int learning = (src == 0);
    bool is_var = (tag & COMPACT_VAR_FLAG) != 0u;
    u32 idx = tag & 0x7FFFFFFFu;
    u32 sidx = is_var ? (na2_count + idx) : idx;
    u8* reg_node = reg_buf + (is_var ? (reg_var_base + var_offsets[idx]) : ((u64)idx * REG2_NODE_BYTES));
    u8* strat_node = strat_buf + (is_var ? (strat_var_base + var_offsets[idx]) : ((u64)idx * STRAT2_NODE_BYTES));
    size_t nd_val_blk = (size_t)val_slot[nd] * NC;

    // Fast read-only path: non-traverser, evaluation, BR, frozen, or forced node.
    if (act != p || mode != 0 || !learning) {
        float ps = pos_scale[sidx];
        float wm = w_max[sidx];
        for (int h = threadIdx.x; h < NC; h += blockDim.x) {
            float out;
            if (act == p) {
                if (mode == 2 || (mode == 3 && learning)) {
                    out = -3.0e38f;
                    for (int a = 0; a < na; a++) {
                        float v = val[(size_t)val_slot[children[cs + a]] * NC + h];
                        if (v > out) out = v;
                    }
                } else {
                    float sig[MAX_NA];
                    if (src == 2) {
                        u32 fo = foff_arr[nd];
                        for (int a = 0; a < na; a++) sig[a] = forced[fo + (u32)a * NC + h];
                    } else if (src == 1 || mode != 0) {
                        compact_sigma_strat(strat_node, is_var, na, wm, luts, h, sig);
                    } else {
                        compact_sigma_regret(reg_node, is_var, na, ps, luts, h, sig);
                    }
                    out = 0.f;
                    for (int a = 0; a < na; a++) {
                        out += sig[a] * val[(size_t)val_slot[children[cs + a]] * NC + h];
                    }
                }
            } else {
                out = 0.f;
                for (int a = 0; a < na; a++) {
                    out += val[(size_t)val_slot[children[cs + a]] * NC + h];
                }
            }
            val[nd_val_blk + h] = out;
        }
        return;
    }

    // Learning update path (act == p && mode == 0 && src == 0).
    // Uniform across the whole block -> all __syncthreads() below are deadlock-free.
    __shared__ float s_red[3][256];
    __shared__ float s_r0[NC];
    __shared__ float s_r1[NC];
    __shared__ float s_w[NC];
    __shared__ float s_p0[NC];
    __shared__ u16 s_q[172];

    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const float old_ps = pos_scale[sidx];
    const float old_ns = neg_scale[sidx];
    const float old_wm = w_max[sidx];
    const u64 iter_seed = *iter_seed_ptr;
    const u64 sseed = iter_seed ^ 0x517CC1B727220A95ULL;
    const size_t reach_blk = (size_t)reach_src[(size_t)nd * np + p] * NC;

    float l_max_pos = 0.f;
    float l_max_neg = 0.f;
    float l_max_w = 0.f;

    if (!is_var) {
        // na == 2 fast packed path.
        const float* reg6_lut = luts + REG6_OFF;
        const float* w5_lut = luts + W5_OFF;
        const size_t c0_blk = (size_t)val_slot[children[cs]] * NC;
        const size_t c1_blk = (size_t)val_slot[children[cs + 1]] * NC;
        const float thresh = (old_ps > 1e-30f) ? (1e-12f / old_ps) : 0.f;

        for (int h = tid; h < NC; h += bdim) {
            u32 pair = compact_read_reg2_pair(reg_node, h);
            u32 c0 = pair & 0x7Fu;
            u32 c1 = (pair >> 7) & 0x7Fu;
            float m0 = reg6_lut[c0 & 0x3Fu];
            float m1 = reg6_lut[c1 & 0x3Fu];
            float r0_old = ((c0 & 0x40u) == 0u) ? (m0 * old_ps) : -(m0 * old_ns);
            float r1_old = ((c1 & 0x40u) == 0u) ? (m1 * old_ps) : -(m1 * old_ns);

            float sig0, sig1;
            if (old_ps <= 1e-30f) {
                sig0 = 0.5f;
                sig1 = 0.5f;
            } else {
                float p0r = ((c0 & 0x40u) == 0u) ? m0 : 0.f;
                float p1r = ((c1 & 0x40u) == 0u) ? m1 : 0.f;
                float sum = p0r + p1r;
                if (sum > thresh) {
                    sig0 = p0r / sum;
                    sig1 = p1r / sum;
                } else {
                    sig0 = 0.5f;
                    sig1 = 0.5f;
                }
            }

            float v0 = val[c0_blk + h];
            float v1 = val[c1_blk + h];
            float out = sig0 * v0 + sig1 * v1;
            val[nd_val_blk + h] = out;

            float r0_new = r0_old + (v0 - out);
            float r1_new = r1_old + (v1 - out);
            s_r0[h] = r0_new;
            s_r1[h] = r1_new;
            if (r0_new > l_max_pos) l_max_pos = r0_new;
            else if (-r0_new > l_max_neg) l_max_neg = -r0_new;
            if (r1_new > l_max_pos) l_max_pos = r1_new;
            else if (-r1_new > l_max_neg) l_max_neg = -r1_new;

            u32 sc = compact_read_strat2_code(strat_node, h);
            float w0 = (old_wm > 0.f) ? (w5_lut[sc & 0x1Fu] * old_wm) : 0.f;
            float p0 = (float)((sc >> 5) & 0x7Fu) * (1.0f / 127.0f);
            float add = reach[reach_blk + h];
            float wt, p0n;
            if (add > 0.f) {
                wt = w0 + add;
                p0n = (w0 * p0 + add * sig0) / wt;
            } else {
                wt = w0;
                p0n = p0;
            }
            s_w[h] = wt;
            s_p0[h] = p0n;
            if (wt > l_max_w) l_max_w = wt;
        }

        s_red[0][tid] = l_max_pos;
        s_red[1][tid] = l_max_neg;
        s_red[2][tid] = l_max_w;
        __syncthreads();
        for (int s = bdim >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                s_red[0][tid] = fmaxf(s_red[0][tid], s_red[0][tid + s]);
                s_red[1][tid] = fmaxf(s_red[1][tid], s_red[1][tid + s]);
                s_red[2][tid] = fmaxf(s_red[2][tid], s_red[2][tid + s]);
            }
            __syncthreads();
        }
        float max_pos = s_red[0][0];
        float max_neg = s_red[1][0];
        float new_wmax = s_red[2][0];
        if (tid == 0) {
            pos_scale[sidx] = max_pos;
            neg_scale[sidx] = max_neg;
            w_max[sidx] = new_wmax;
        }

        // Encode regrets into 14-bit pairs in shared memory, then pack 4 hands -> 7 bytes.
        for (int h = tid; h < NC; h += bdim) {
            float u0 = compact_round_u01(iter_seed, (u64)sidx, (u64)(h * 2));
            float u1 = compact_round_u01(iter_seed, (u64)sidx, (u64)(h * 2 + 1));
            u32 qc0 = compact_encode_sm7(s_r0[h], max_pos, max_neg, reg6_lut, u0);
            u32 qc1 = compact_encode_sm7(s_r1[h], max_pos, max_neg, reg6_lut, u1);
            s_q[h] = (u16)(qc0 | (qc1 << 7));
        }
        __syncthreads();
        for (int g = tid; g < 42; g += bdim) {
            u64 chunk = (u64)s_q[g * 4]
                      | ((u64)s_q[g * 4 + 1] << 14)
                      | ((u64)s_q[g * 4 + 2] << 28)
                      | ((u64)s_q[g * 4 + 3] << 42);
            int bi = g * 7;
            reg_node[bi + 0] = (u8)(chunk & 0xFFULL);
            reg_node[bi + 1] = (u8)((chunk >> 8) & 0xFFULL);
            reg_node[bi + 2] = (u8)((chunk >> 16) & 0xFFULL);
            reg_node[bi + 3] = (u8)((chunk >> 24) & 0xFFULL);
            reg_node[bi + 4] = (u8)((chunk >> 32) & 0xFFULL);
            reg_node[bi + 5] = (u8)((chunk >> 40) & 0xFFULL);
            reg_node[bi + 6] = (u8)((chunk >> 48) & 0xFFULL);
        }
        if (tid == 0) {
            u16 tail = s_q[168];
            reg_node[294] = (u8)(tail & 0xFFu);
            reg_node[295] = (u8)((tail >> 8) & 0xFFu);
        }
        __syncthreads();

        // Encode strat into 12-bit codes in shared memory, then pack 2 hands -> 3 bytes.
        for (int h = tid; h < NC; h += bdim) {
            float uw = compact_round_u01(sseed, (u64)sidx, (u64)(h * 2));
            float up = compact_round_u01(sseed, (u64)sidx, (u64)(h * 2 + 1));
            u32 wc = (u32)compact_encode_lut_unbiased(s_w[h], new_wmax, w5_lut, 32, W5_SPAN, uw);
            u32 pc = compact_encode_linear_unbiased(s_p0[h], 127u, up);
            s_q[h] = (u16)(wc | (pc << 5));
        }
        __syncthreads();
        for (int g = tid; g < 84; g += bdim) {
            u32 c0 = (u32)s_q[g * 2];
            u32 c1 = (u32)s_q[g * 2 + 1];
            int bi = g * 3;
            strat_node[bi + 0] = (u8)(c0 & 0xFFu);
            strat_node[bi + 1] = (u8)(((c0 >> 8) & 0x0Fu) | ((c1 & 0x0Fu) << 4));
            strat_node[bi + 2] = (u8)((c1 >> 4) & 0xFFu);
        }
        if (tid == 0) {
            u16 tail = s_q[168];
            strat_node[252] = (u8)(tail & 0xFFu);
            strat_node[253] = (u8)((tail >> 8) & 0xFFu);
        }
    } else {
        // Variable-stride path (na >= 3 or na == 1): byte-per-entry, zero cross-hand packing.
        const float* reg7_lut = luts + REG7_OFF;
        const float* w8_lut = luts + W8_OFF;

        // Pass 1: compute out, store val[nd][h], and find node-wide max_pos / max_neg / new_wmax.
        // Global reg_node and strat_node bytes remain unmodified until Pass 2.
        for (int h = tid; h < NC; h += bdim) {
            float sig[MAX_NA];
            compact_sigma_regret(reg_node, true, na, old_ps, luts, h, sig);
            float out = 0.f;
            float v_arr[MAX_NA];
            for (int a = 0; a < na; a++) {
                float va = val[(size_t)val_slot[children[cs + a]] * NC + h];
                v_arr[a] = va;
                out += sig[a] * va;
            }
            val[nd_val_blk + h] = out;

            for (int a = 0; a < na; a++) {
                u8 b = reg_node[(u64)a * NC + h];
                float m = reg7_lut[b & 0x7Fu];
                float r_old = ((b & 0x80u) == 0u) ? (m * old_ps) : -(m * old_ns);
                float r_new = r_old + (v_arr[a] - out);
                if (r_new > l_max_pos) l_max_pos = r_new;
                else if (-r_new > l_max_neg) l_max_neg = -r_new;
            }

            u64 h_off = (u64)h * (u64)na;
            float w0 = (old_wm > 0.f) ? (w8_lut[strat_node[h_off]] * old_wm) : 0.f;
            float add = reach[reach_blk + h];
            float wt = (add > 0.f) ? (w0 + add) : w0;
            if (wt > l_max_w) l_max_w = wt;
        }

        s_red[0][tid] = l_max_pos;
        s_red[1][tid] = l_max_neg;
        s_red[2][tid] = l_max_w;
        __syncthreads();
        for (int s = bdim >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                s_red[0][tid] = fmaxf(s_red[0][tid], s_red[0][tid + s]);
                s_red[1][tid] = fmaxf(s_red[1][tid], s_red[1][tid + s]);
                s_red[2][tid] = fmaxf(s_red[2][tid], s_red[2][tid + s]);
            }
            __syncthreads();
        }
        float max_pos = s_red[0][0];
        float max_neg = s_red[1][0];
        float new_wmax = s_red[2][0];
        if (tid == 0) {
            pos_scale[sidx] = max_pos;
            neg_scale[sidx] = max_neg;
            w_max[sidx] = new_wmax;
        }

        // Pass 2: each thread owns its disjoint hands h and writes updated bytes directly.
        int pm1 = na - 1;
        for (int h = tid; h < NC; h += bdim) {
            float sig[MAX_NA];
            float r_old[MAX_NA];
            compact_sigma_regret(reg_node, true, na, old_ps, luts, h, sig);
            for (int a = 0; a < na; a++) {
                u8 b = reg_node[(u64)a * NC + h];
                float m = reg7_lut[b & 0x7Fu];
                r_old[a] = ((b & 0x80u) == 0u) ? (m * old_ps) : -(m * old_ns);
            }
            float out = val[nd_val_blk + h];
            for (int a = 0; a < na; a++) {
                float va = val[(size_t)val_slot[children[cs + a]] * NC + h];
                float r_new = r_old[a] + (va - out);
                u64 idx_u64 = (u64)a * NC + (u64)h;
                float u = compact_round_u01(iter_seed, (u64)sidx, idx_u64);
                reg_node[idx_u64] = compact_encode_sm8(r_new, max_pos, max_neg, reg7_lut, u);
            }

            u64 h_off = (u64)h * (u64)na;
            float w0 = (old_wm > 0.f) ? (w8_lut[strat_node[h_off]] * old_wm) : 0.f;
            float add = reach[reach_blk + h];
            float wt = (add > 0.f) ? (w0 + add) : w0;
            float uw = compact_round_u01(sseed, (u64)sidx, (u64)(h * na));
            strat_node[h_off] = compact_encode_lut_unbiased(wt, new_wmax, w8_lut, 256, W8_SPAN, uw);
            u32 rem = 255u;
            float inv_wt = (add > 0.f) ? (1.0f / wt) : 0.f;
            for (int a = 0; a < pm1; a++) {
                float pa = (float)strat_node[h_off + 1 + a] * (1.0f / 255.0f);
                float p_new = (add > 0.f) ? ((w0 * pa + add * sig[a]) * inv_wt) : pa;
                float up = compact_round_u01(sseed, (u64)sidx, (u64)(h * na + 1 + a));
                u32 q = compact_encode_linear_unbiased(p_new, 255u, up);
                if (q > rem) q = rem;
                rem -= q;
                strat_node[h_off + 1 + a] = (u8)q;
            }
        }
    }
}

// DCFR discounting on compact tables: scales only pos_scale, neg_scale, w_max in VRAM
// (zero quantized byte traffic and zero repeated rounding error, identical to CompactTables::discount_all).
extern "C" __global__ void pf_discount_compact(
    const u32* __restrict__ nodes, int count,
    const u32* __restrict__ off_arr,
    const int* __restrict__ src_arr,
    u32 na2_count,
    float* pos_scale, float* neg_scale, float* w_max,
    float pos, float neg, float sd)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= count) return;
    u32 nd = nodes[idx];
    u32 tag = off_arr[nd];
    u32 sidx = ((tag & COMPACT_VAR_FLAG) != 0u) ? (na2_count + (tag & 0x7FFFFFFFu)) : tag;
    float ps = pos_scale[sidx] * pos;
    pos_scale[sidx] = (ps < 1e-35f) ? 0.f : ps;
    float ns = neg_scale[sidx] * neg;
    neg_scale[sidx] = (ns < 1e-35f) ? 0.f : ns;
    if (src_arr[nd] != 1) {
        w_max[sidx] *= sd;
    }
}
