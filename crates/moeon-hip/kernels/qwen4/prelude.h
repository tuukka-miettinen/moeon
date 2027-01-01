// Adapted for Moeon from Pyroclast's MIT-licensed RDNA kernels.
// Copyright (c) 2026 AlienTekOrigin and the Pyroclast contributors.
// See third_party/Pyroclast-LICENSE and docs/qwen4.md.
#pragma once

#define RDNA4 0
#define RDNA2 0

#define KERNEL extern "C" __attribute__((global))
#define DEV static __attribute__((device)) __attribute__((always_inline)) inline
#define LDS __attribute__((shared))
#define WG(n) __attribute__((amdgpu_flat_work_group_size(n, n)))
#define W8

typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef long long i64;
typedef _Float16 f16;
typedef float f32;

typedef u32 u32x2 __attribute__((ext_vector_type(2)));
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
typedef f32 f32x4 __attribute__((ext_vector_type(4)));
typedef f32 f32x8 __attribute__((ext_vector_type(8)));
typedef f16 f16x4 __attribute__((ext_vector_type(4)));
typedef f16 f16x8 __attribute__((ext_vector_type(8)));
typedef f16 f16x16 __attribute__((ext_vector_type(16)));
typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));

// Match the rest of Moeon. No ROCm device bitcode or ROCm headers needed.
DEV float qexp(float v) { return __builtin_exp2f(1.4426950408889634f * v); }
DEV float qlog(float v) { return __builtin_log2f(v) * 0.6931471805599453f; }
DEV float qlog1p(float x) {
    float z = 1.0f + x;
    asm("" : "+v"(z));
    return z == 1.0f ? x : qlog(z) * (x / (z - 1.0f));
}
DEV float qtanh(float x) {
    float v = qexp(-2.0f * __builtin_fabsf(x));
    return __builtin_copysignf((1.0f - v) / (1.0f + v), x);
}
// Abramowitz and Stegun 7.1.26. Used by the vision transformer's GELU.
DEV float qerfc(float x) {
    float t = 1.0f / (1.0f + 0.3275911f * __builtin_fabsf(x));
    float v = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
        - 0.284496736f) * t + 0.254829592f) * t) * qexp(-x * x);
    return x < 0 ? 2.0f - v : v;
}

DEV u32 tid() { return __builtin_amdgcn_workitem_id_x(); }                 // thread in the workgroup
DEV u32 gid() { return __builtin_amdgcn_workgroup_id_x(); }
DEV u32 gidy() { return __builtin_amdgcn_workgroup_id_y(); }
// Orders local (LDS) memory only: every barrier here hands LDS data from one wave to another. A fence over global memory
// as well would flush the first-level cache twice per barrier.
DEV void barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

DEV u32 as_u32(f32 x) { return __builtin_bit_cast(u32, x); }
DEV f32 as_f32(u32 x) { return __builtin_bit_cast(f32, x); }

// ---- cross-lane moves in one wave32 (DPP, no memory) ----
template <int MASK> DEV u32 xmask(u32 v) {                                  // lane ^ MASK, MASK in 1..15
    return __builtin_amdgcn_update_dpp(v, v, 0x160 + MASK, 0xF, 0xF, true);
}
DEV u32 swap16(u32 v) {                                                     // lane ^ 16
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, true, false);
}
// Sum over each group of N consecutive lanes (N = 1, 2, 4, 8, 16, 32); every lane gets the result.
template <int N> DEV f32 lane_sum(f32 v) {
    if constexpr (N >= 2) v += as_f32(xmask<1>(as_u32(v)));
    if constexpr (N >= 4) v += as_f32(xmask<2>(as_u32(v)));
    if constexpr (N >= 8) v += as_f32(xmask<4>(as_u32(v)));
    if constexpr (N >= 16) v += as_f32(xmask<8>(as_u32(v)));
    if constexpr (N >= 32) v += as_f32(swap16(as_u32(v)));
    return v;
}

// ---- host-visible (coherent) memory ----
DEV u32 host_load(const volatile u32* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
DEV void host_store(volatile u32* p, u32 v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

// ---- matrix units: 16 x 16 results from 16 columns, FP32 sums ----
// RDNA 3: operand lane n holds all 16 columns of row n % 16 (both halves of the wave hold the same); result lane n,
//         component i is [token 2i + n / 16][weight row n % 16].
// RDNA 4: operand lane n holds columns 8 * (n / 16) .. + 8 of row n % 16: half the registers and half the reads from LDS;
//         result lane n, component i is [token 8 * (n / 16) + i][weight row n % 16].
// `pyroclast probe` checks this on the card; on RDNA 4 the engine also does so at every start.
typedef f16x16 Operand;
typedef bf16x16 OperandB;
DEV int mm_token(int first, int n, int i) { return first + 2 * i + (n >> 4); }
DEV f32x8 mmul(f16x16 t, f16x16 w, f32x8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(t, w, c); }
DEV f32x8 mmul_b(bf16x16 t, bf16x16 w, f32x8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(t, w, c); }
// Words only, no new variables or functions: those alone make RDNA 4's code come out in another order.
#define mm_lead(l, row) (row)
#define mmul_led mmul
