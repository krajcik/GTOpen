#include <metal_stdlib>
using namespace metal;

inline uint hi(uint a) { return 31u - clz(a); }

inline uint top(uint a, uint k) {
    while (popcount(a) > k) {
        a &= a - 1u;
    }
    return a;
}

inline uint straight(uint a) {
    uint low = a & (a >> 1) & (a >> 2) & (a >> 3) & (a >> 4);
    return low ? (hi(low) + 5u) : ((a & 0x100fu) == 0x100fu ? 4u : 0u);
}

inline uint value(uint4 s) {
    uint a = s.x, b = s.y, c = s.z, d = s.w;
    uint u = a | b, v = c | d, uv = u | v, ab = a & b, cd = c & d;
    uint fl = popcount(a) >= 5 ? a
            : popcount(b) >= 5 ? b
            : popcount(c) >= 5 ? c
            : popcount(d) >= 5 ? d
            : 0u;
    if (fl) {
        uint high = straight(fl);
        return high ? (0x8000000u | high) : (0x5000000u | top(fl, 5));
    }
    uint quad = ab & cd;
    if (quad) {
        return 0x7000000u | (hi(quad) << 16) | hi(uv ^ quad);
    }
    uint pair = ab | cd | (u & v);
    uint trips = (ab & v) | (cd & u);
    if (trips) {
        uint t = hi(trips);
        uint two = pair ^ (1u << t);
        if (two) {
            return 0x6000000u | (t << 16) | hi(two);
        }
    }
    uint str = straight(uv);
    if (str) {
        return 0x4000000u | str;
    }
    if (trips) {
        uint t = hi(trips);
        return 0x3000000u | (t << 16) | top(uv ^ (1u << t), 2);
    }
    if (popcount(pair) >= 2) {
        uint p = top(pair, 2);
        return 0x2000000u | (p << 5) | hi(uv ^ p);
    }
    if (pair) {
        return 0x1000000u | (hi(pair) << 16) | top(uv ^ pair, 3);
    }
    return top(uv, 5);
}

inline uint4 put_card(uint4 s, uchar card) {
    s[card & 3] |= 1u << (card >> 2);
    return s;
}

inline ulong next_u64(thread ulong &x) {
    x += 0x9e3779b97f4a7c15ul;
    ulong z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
    return z ^ (z >> 31);
}

inline uint choose(thread ulong &x, uint len) {
    uint t = uint(next_u64(x) >> 32);
    return uint((ulong(t) * len) >> 32);
}

kernel void gtopen_paired_allin(
    device const uint* input [[buffer(0)]],
    device uint4* out [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    uint count = input[2];
    if (gid >= count) {
        return;
    }

    ulong start = (ulong(input[1]) << 32) | ulong(input[0]);
    ulong x = start + (ulong(gid) << 12) * 0x9e3779b97f4a7c15ul;

    uint meta = input[3];
    uchar h0 = uchar(meta & 0xFFu);
    uchar h1 = uchar((meta >> 8) & 0xFFu);
    uint k = (meta >> 16) & 0xFFu;
    uint n_opp = k - 1u;
    uint n_call_pots = (meta >> 24) & 0xFu;
    uint n_fold_pots = (meta >> 28) & 0xFu;

    uchar hole[16];
    hole[2u * n_opp] = h0;
    hole[2u * n_opp + 1u] = h1;

    ulong init_mask = (1ul << h0) | (1ul << h1);
    ulong used = init_mask;
    uint calls = 0u;
    bool ok = false;
    while (!ok) {
        used = init_mask;
        ok = true;
        for (uint j = 0u; j < n_opp; j++) {
            if (++calls >= 4096u) {
                out[gid] = uint4(0u);
                return;
            }
            uint desc = input[8u + j];
            uint len = desc & 0xFFFFu;
            uint off = desc >> 16;
            ulong z = next_u64(x);
            uint idx = uint((ulong(uint(z >> 32)) * len) >> 32);
            uint base = 16u + (off + idx) * 2u;
            uint thresh = input[base];
            uint packed = input[base + 1u];
            uint hh = (uint(z) < thresh) ? (packed & 0xFFFFu) : (packed >> 16);
            uchar a = uchar(hh & 0xFFu);
            uchar b = uchar((hh >> 8) & 0xFFu);
            ulong mask = (1ul << a) | (1ul << b);
            if ((used & mask) != 0ul) {
                ok = false;
                break;
            }
            used |= mask;
            hole[2u * j] = a;
            hole[2u * j + 1u] = b;
        }
    }

    uint4 board = uint4(0u);
    for (uint b = 0u; b < 5u; b++) {
        uint card;
        do {
            if (++calls >= 4096u) {
                out[gid] = uint4(0u);
                return;
            }
            card = choose(x, 52u);
        } while ((used >> card) & 1ul);
        used |= 1ul << card;
        board = put_card(board, uchar(card));
    }

    uint ranks[8];
    for (uint i = 0u; i < k; i++) {
        ranks[i] = value(put_card(put_card(board, hole[2u * i]), hole[2u * i + 1u]));
    }

    uint call_elig_lo = input[4];
    uint call_elig_hi = input[5];
    uint call_lo = 0u, call_hi = 0u;
    for (uint p = 0u; p < n_call_pots; p++) {
        uint elig = (p < 4u) ? ((call_elig_lo >> (p * 8u)) & 0xFFu)
                             : ((call_elig_hi >> ((p - 4u) * 8u)) & 0xFFu);
        uint best = 0u, win = 0u;
        uint m = elig;
        while (m != 0u) {
            uint q = ctz(m);
            m &= m - 1u;
            uint r = ranks[q];
            if (r > best) {
                best = r;
                win = 1u << q;
            } else if (r == best) {
                win |= 1u << q;
            }
        }
        if (p < 4u) {
            call_lo |= win << (p * 8u);
        } else {
            call_hi |= win << ((p - 4u) * 8u);
        }
    }

    uint fold_elig_lo = input[6];
    uint fold_elig_hi = input[7];
    uint fold_lo = 0u, fold_hi = 0u;
    for (uint p = 0u; p < n_fold_pots; p++) {
        uint elig = (p < 4u) ? ((fold_elig_lo >> (p * 8u)) & 0xFFu)
                             : ((fold_elig_hi >> ((p - 4u) * 8u)) & 0xFFu);
        uint best = 0u, win = 0u;
        uint m = elig;
        while (m != 0u) {
            uint q = ctz(m);
            m &= m - 1u;
            uint r = ranks[q];
            if (r > best) {
                best = r;
                win = 1u << q;
            } else if (r == best) {
                win |= 1u << q;
            }
        }
        if (p < 4u) {
            fold_lo |= win << (p * 8u);
        } else {
            fold_hi |= win << ((p - 4u) * 8u);
        }
    }

    out[gid] = uint4(call_lo, call_hi, fold_lo, fold_hi);
}
