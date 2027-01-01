// Adapted for Moeon from Pyroclast's MIT-licensed RDNA kernels.
// Copyright (c) 2026 AlienTekOrigin and the Pyroclast contributors.
// See third_party/Pyroclast-LICENSE and docs/qwen4.md.
// Top-N, drawing tokens, and the small helpers of the engine.
#pragma once
#include "gemv.h"

// ================================================================ exact top-N of up to 1M floats, N <= 2048
// Radix select in three digit passes (11 + 11 + 10 bits), then an order-preserving emit: the list comes out sorted by
// index, with ties at the threshold going to the lower index, so it is the same every run.
// Row t has (n0 + t * inc) / DIV values. A row with at most N values emits 0..n-1.
struct TopArgs { const f32* v; u32* hist; u32* meta; u32* cnt; i32* out; i32 stride, n0, inc, level; };
#define TB 8192                                            // values per workgroup
DEV u32 okey(f32 f) { const u32 u = as_u32(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
DEV int lshift(int level) { return level == 0 ? 21 : level == 1 ? 10 : 0; }

template <int N, int DIV> DEV void t_hist_(const TopArgs& a) {
    LDS u32 hb[2048];
    const int t = gidy(), l = tid(), n = (a.n0 + t * a.inc) / DIV;
    const int j0 = gid() * TB;
    if (n <= N || j0 >= n) return;
    for (int i = l; i < 2048; i += 256) hb[i] = 0;
    barrier();
    const int sh = lshift(a.level);
    const u32 mask = a.level == 0 ? 0u : ~0u << lshift(a.level - 1), pre = a.level == 0 ? 0u : a.meta[t * 4];
    const u32 dm = a.level == 2 ? 1023 : 2047;
    const f32* v = a.v + (i64)t * a.stride + j0;
#pragma unroll 4
    for (int i = l; i < TB; i += 256) {
        if (j0 + i >= n) break;
        const u32 k = okey(v[i]);
        if ((k & mask) == pre) __atomic_fetch_add(&hb[(k >> sh) & dm], 1u, __ATOMIC_RELAXED);
    }
    barrier();
    u32* g = a.hist + (i64)t * 2048;
    for (int i = l; i < 2048; i += 256) if (hb[i]) __atomic_fetch_add(&g[i], hb[i], __ATOMIC_RELAXED);
}
// Finds the digit that holds the Nth largest value; clears the histogram for the next pass. meta = {prefix, remaining}
template <int N, int DIV> DEV void t_pick_(const TopArgs& a) {
    LDS u32 grp[32];
    LDS u32 sel[2];
    LDS u32 bins[64];
    const int t = gidy(), l = tid();
    if ((a.n0 + t * a.inc) / DIV <= N) return;
    u32* g = a.hist + (i64)t * 2048;
    u32 b[64], s = 0;                                      // lane l owns bins 2047 - 64 l downwards
#pragma unroll
    for (int i = 0; i < 64; ++i) { b[i] = g[2047 - l * 64 - i]; s += b[i]; }
#pragma unroll
    for (int i = 0; i < 64; ++i) g[2047 - l * 64 - i] = 0;
    grp[l] = s;
    barrier();
    if (l == 0) {
        u32 rem = a.level == 0 ? N : a.meta[t * 4 + 1];
        int i = 0;
        while (i < 31 && grp[i] < rem) rem -= grp[i++];
        sel[0] = i; sel[1] = rem;
    }
    barrier();
    if (l == (int)sel[0])
#pragma unroll
        for (int i = 0; i < 64; ++i) bins[i] = b[i];
    barrier();
    if (l == 0) {
        u32 rem = sel[1];
        int i = 0;
        while (i < 63 && bins[i] < rem) rem -= bins[i++];
        const u32 digit = 2047 - sel[0] * 64 - i;
        a.meta[t * 4] = (a.level == 0 ? 0u : a.meta[t * 4]) | digit << lshift(a.level);
        a.meta[t * 4 + 1] = rem;                           // after the last pass: how many ties to keep
    }
}
template <int N, int DIV> DEV void t_count_(const TopArgs& a) {
    LDS u32 r[8][2];
    const int t = gidy(), l = tid(), n = (a.n0 + t * a.inc) / DIV, j0 = gid() * TB;
    if (n <= N || j0 >= n) return;
    const u32 th = a.meta[t * 4];
    const f32* v = a.v + (i64)t * a.stride + j0;
    u32 gt = 0, eq = 0;
#pragma unroll 4
    for (int i = l; i < TB; i += 256) {
        if (j0 + i >= n) break;
        const u32 k = okey(v[i]);
        gt += k > th; eq += k == th;
    }
    gt += xmask<1>(gt); gt += xmask<2>(gt); gt += xmask<4>(gt); gt += xmask<8>(gt); gt += swap16(gt);
    eq += xmask<1>(eq); eq += xmask<2>(eq); eq += xmask<4>(eq); eq += xmask<8>(eq); eq += swap16(eq);
    if ((l & 31) == 0) { r[l >> 5][0] = gt; r[l >> 5][1] = eq; }
    barrier();
    if (l == 0) {
        gt = eq = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) { gt += r[i][0]; eq += r[i][1]; }
        a.cnt[((i64)t * 128 + gid()) * 2] = gt;
        a.cnt[((i64)t * 128 + gid()) * 2 + 1] = eq;
    }
}
template <int N, int DIV> DEV void t_emit_(const TopArgs& a) {
    LDS u32 c[256][2];
    const int t = gidy(), l = tid(), n = (a.n0 + t * a.inc) / DIV, g = gid(), j0 = g * TB;
    i32* out = a.out + (i64)t * N;
    if (n <= N) {
        if (g == 0) for (int i = l; i < n; i += 256) out[i] = i;
        return;
    }
    if (j0 >= n) return;
    const u32 th = a.meta[t * 4], ties = a.meta[t * 4 + 1];
    const f32* v = a.v + (i64)t * a.stride + j0 + l * (TB / 256);   // contiguous run per thread: keeps index order
    u32 gm = 0, em = 0;
#pragma unroll 8
    for (int i = 0; i < TB / 256; ++i) {
        if (j0 + l * (TB / 256) + i >= n) break;
        const u32 k = okey(v[i]);
        gm |= (u32)(k > th) << i; em |= (u32)(k == th) << i;
    }
    c[l][0] = __builtin_popcount(gm);
    c[l][1] = __builtin_popcount(em);
    barrier();
    u32 gt = 0, eq = 0;
    if (gm | em) {
        const u32* cnt = a.cnt + (i64)t * 256;
        for (int i = 0; i < g; ++i) { gt += cnt[i * 2]; eq += cnt[i * 2 + 1]; }
        for (int i = 0; i < l; ++i) { gt += c[i][0]; eq += c[i][1]; }
    }
    for (u32 m = gm | em; m; m &= m - 1) {
        const int i = __builtin_ctz(m);
        const u32 at = gt + (eq < ties ? eq : ties);
        if (gm >> i & 1) { out[at] = j0 + l * (TB / 256) + i; ++gt; }
        else { if (eq < ties) out[at] = j0 + l * (TB / 256) + i; ++eq; }
    }
}

// All of the above for one row in one group of 256 threads: the same list in one launch instead of eight.
DEV u32 before(u32& sum) {                                 // the sum over the lower lanes of the wave; `sum` becomes that of all 32
    const int lane = tid() & 31;
    u32 pre = 0, o;
    o = xmask<1>(sum); if (lane & 1) pre += o; sum += o;
    o = xmask<2>(sum); if (lane & 2) pre += o; sum += o;
    o = xmask<4>(sum); if (lane & 4) pre += o; sum += o;
    o = xmask<8>(sum); if (lane & 8) pre += o; sum += o;
    o = swap16(sum); if (lane & 16) pre += o; sum += o;
    return pre;
}
template <int N> DEV void top_row(const f32* v, i32* out, int n) {
    LDS u32 hb[2048];
    LDS u32 sel[2];
    LDS u32 c[256][2];
    const int l = tid();
    if (n <= N) { for (int i = l; i < n; i += 256) out[i] = i; return; }
    const int run = ((n + 255) / 256 + 15) & ~15, i0 = l * run, i1 = i0 + run < n ? i0 + run : n;   // this thread's values, a contiguous run
    u32 pre = 0, rem = N;
#pragma unroll 1
    for (int level = 0; level < 3; ++level) {
#pragma unroll
        for (int i = l; i < 2048; i += 256) hb[i] = 0;
        barrier();
        const int sh = lshift(level);
        const u32 mask = level == 0 ? 0u : ~0u << lshift(level - 1), dm = level == 2 ? 1023 : 2047;
#pragma unroll 1
        for (int i = i0; i < i1; i += 16) {
            u32 k[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) k[j] = okey(v[i + j < n ? i + j : n - 1]);
#pragma unroll
            for (int j = 0; j < 16; ++j) if (i + j < n && (k[j] & mask) == pre) __atomic_fetch_add(&hb[(k[j] >> sh) & dm], 1u, __ATOMIC_RELAXED);
        }
        barrier();
        if (l < 32) {                                      // the 64 bins, from the top, that hold the Nth largest value
            u32 s = 0;
#pragma unroll
            for (int i = 0; i < 64; ++i) s += hb[2047 - l * 64 - i];
            u32 all = s;
            const u32 p = before(all);
            if (p < rem && p + s >= rem) { sel[0] = l; sel[1] = rem - p; }
        }
        barrier();
        const u32 first = 2047 - sel[0] * 64, r = sel[1];
        barrier();
        if (l < 32) {                                      // the bin
            const u32 b0 = hb[first - 2 * l], b1 = hb[first - 2 * l - 1];
            u32 all = b0 + b1;
            const u32 p = before(all);
            if (p < r && p + b0 >= r) { sel[0] = first - 2 * l; sel[1] = r - p; }
            else if (p + b0 < r && p + b0 + b1 >= r) { sel[0] = first - 2 * l - 1; sel[1] = r - p - b0; }
        }
        barrier();
        pre |= sel[0] << sh; rem = sel[1];
        barrier();
    }
    // pre = the Nth largest value, rem = how many equal to it are kept
    u32 gt = 0, eq = 0;
#pragma unroll 1
    for (int i = i0; i < i1; i += 16) {
        u32 k[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) k[j] = okey(v[i + j < n ? i + j : n - 1]);
#pragma unroll
        for (int j = 0; j < 16; ++j) if (i + j < n) { gt += k[j] > pre; eq += k[j] == pre; }
    }
    u32 gw = gt, ew = eq;
    const u32 gp = before(gw), ep = before(ew);            // over the lower lanes; now the sums of the whole wave
    if ((l & 31) == 0) { c[l >> 5][0] = gw; c[l >> 5][1] = ew; }
    barrier();
    u32 g = gp, e = ep;
#pragma unroll
    for (int w = 0; w < 8; ++w) if (w < l >> 5) { g += c[w][0]; e += c[w][1]; }
    if (gt | eq)
#pragma unroll 1
        for (int i = i0; i < i1; i += 16) {
            u32 k[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) k[j] = okey(v[i + j < n ? i + j : n - 1]);
#pragma unroll
            for (int j = 0; j < 16; ++j) if (i + j < n) {
                if (k[j] > pre) { out[g + (e < rem ? e : rem)] = i + j; ++g; }
                else if (k[j] == pre) { if (e < rem) out[g + e] = i + j; ++e; }
            }
        }
}
#define TOP(p, N, DIV)                                                     \
    KERNEL WG(256) void p##_hist(TopArgs a) { t_hist_<N, DIV>(a); }        \
    KERNEL WG(32) void p##_pick(TopArgs a) { t_pick_<N, DIV>(a); }         \
    KERNEL WG(256) void p##_count(TopArgs a) { t_count_<N, DIV>(a); }      \
    KERNEL WG(256) void p##_emit(TopArgs a) { t_emit_<N, DIV>(a); }
