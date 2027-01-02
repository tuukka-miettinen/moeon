// GGML row formats used by Qwen and Agnes. Keep each expert in
// its checkpoint format. One wave evaluates a full row for one route.
// Layouts and codebooks follow ggml (see third_party/ggml-LICENSE).
namespace flash {
DEVICE float fp16(const u8 GLOBAL *b) {
    return *reinterpret_cast<const f16 GLOBAL *>(b);
}
DEVICE u32 word(const u8 GLOBAL *b) {
    // All these records are two-byte aligned, including IQ3_XXS.
    return u32(*reinterpret_cast<const u16 GLOBAL *>(b)) |
          (u32(*reinterpret_cast<const u16 GLOBAL *>(b+2)) << 16);
}
template<unsigned Kind> DEVICE float weight(Args a, unsigned at) {
    const u8 GLOBAL *data = a.at<u8>(0);
    const unsigned lane = at & 31;
    if constexpr (Kind == 0) {
        return a.at(0)[at];
    } else if constexpr (Kind == 8) { // Q8_0
        const u8 GLOBAL *b = data + (at/32)*34;
        return fp16(b)*static_cast<signed char>(b[2+lane]);
    } else if constexpr (Kind == 14) { // Q6_K
        const u8 GLOBAL *b = data + (at/256)*210;
        const unsigned half_block = (at >> 7) & 1, group = (at >> 5) & 3;
        unsigned lo = b[64*half_block+32*(group&1)+lane];
        unsigned hi = b[128+32*half_block+lane];
        const unsigned q = ((lo >> (4*(group/2))) & 15) | (((hi >> (2*group)) & 3) << 4);
        const float sub = static_cast<signed char>(b[192+((at >> 4)&15)]);
        return (fp16(b+208)*sub)*(float(q)-32.f);
    } else if constexpr (Kind == 18) { // IQ3_XXS
        const u8 GLOBAL *b = data + (at/256)*98;
        const unsigned i = at&255;
        const u32 bits = word(b+66+4*(i/32));
        const u32 lo = (bits >> (7*(lane/8))) & 127;
        const u32 signs = lo | ((__builtin_popcount(lo)&1) << 7);
        const u32 code = a.at<u32>(4)[b[2+i/4]];
        float q = (code >> (8*(i&3))) & 255;
        if (signs & (1u << (i&7))) q = -q;
        return fp16(b)*((float(bits >> 28)+.5f)*.5f)*q;
    } else if constexpr (Kind == 22) { // IQ2_S
        const u8 GLOBAL *b = data + (at/256)*82;
        const unsigned i = at&255, g = i/32;
        const unsigned hi = (b[66+g] >> (2*(lane/8))) & 3;
        const u64 code = a.at<u64>(5)[b[2+i/8]+256*hi];
        float q = (code >> (8*(i&7))) & 255;
        if (b[34+i/8] & (1u << (i&7))) q = -q;
        const float s = (b[74+g] >> (4*(lane/16))) & 15;
        return fp16(b)*((s+.5f)*.25f)*q;
    } else if constexpr (Kind == 20 || Kind == 23) { // IQ4_NL or IQ4_XS
        const u8 GLOBAL *b = data + (Kind==20 ? (at/32)*18 : (at/256)*136);
        float scale = fp16(b);
        const unsigned g = (at >> 5)&7;
        if constexpr (Kind == 23) {
            const unsigned lo = (b[4+g/2] >> (4*(g&1))) & 15;
            const unsigned hi = (*reinterpret_cast<const u16 GLOBAL *>(b+2) >> (2*g)) & 3;
            scale *= float(lo+16*hi)-32.f;
        }
        const unsigned start = Kind==20 ? 2 : 8+16*g;
        const unsigned code = (b[start+(lane&15)] >> (4*(lane/16))) & 15;
        return scale*a.at<signed char>(6)[code];
    } else if constexpr (Kind == 42) { // Q2_0
        const u8 GLOBAL *b = data + (at/64)*18;
        return fp16(b)*(float((b[2+(at&63)/4] >> (2*(at&3))) & 3)-1.f);
    } else if constexpr (Kind == 11) { // Q3_K
        const u8 GLOBAL *b = data + (at/256)*110;
        const unsigned i = at&255, g = i/16;
        const unsigned lo = (b[96+g%8] >> (4*(g/8))) & 15;
        const unsigned hi = (b[104+g%4] >> (2*(g/4))) & 3;
        const float scale = fp16(b+108)*(float(lo+16*hi)-32.f);
        const unsigned q = (b[32+32*(i/128)+lane] >> (2*((i/32)&3))) & 3;
        return scale*(float(q)-((b[lane] & (1u << (i/32))) ? 0.f : 4.f));
    } else if constexpr (Kind == 12 || Kind == 13) { // Q4_K or Q5_K
        const u8 GLOBAL *b = data + (at/256)*(Kind==12 ? 144 : 176);
        const unsigned g = (at >> 5)&7;
        // The aligned 12-byte scale header contains three groups of
        // four bytes. Load all three words unconditionally, then choose
        // the scale and minimum for this group of 32 lanes.
        const u32 GLOBAL *sc = reinterpret_cast<const u32 GLOBAL *>(b+4);
        const unsigned shift = 8*(g&3);
        const unsigned low = (sc[0] >> shift) & 255;
        const unsigned min = (sc[1] >> shift) & 255;
        const unsigned high = (sc[2] >> shift) & 255;
        const unsigned s = g<4 ? (low&63) : (high&15) | ((low>>6)<<4);
        const unsigned m = g<4 ? (min&63) : (high>>4) | ((min>>6)<<4);
        const unsigned start = (Kind==12 ? 16 : 48)+32*(g/2);
        unsigned q = (b[start+lane] >> (4*(g&1))) & 15;
        if constexpr (Kind == 13) q |= ((b[16+lane] >> g)&1)<<4;
        return (fp16(b)*s)*q-fp16(b+2)*m;
    } else { // Q4_0, Q4_1, Q5_0 or Q5_1
        static_assert(Kind==2 || Kind==3 || Kind==6 || Kind==7);
        constexpr bool affine = Kind==3 || Kind==7;
        constexpr bool five = Kind==6 || Kind==7;
        constexpr unsigned stride = 18+2*affine+4*five;
        const u8 GLOBAL *b = data + (at/32)*stride;
        unsigned q = (b[stride-16+(lane&15)] >> (4*(lane/16))) & 15;
        if constexpr (five) q |= ((word(b+(affine?4:2)) >> lane)&1)<<4;
        return fp16(b)*(float(q)-(affine?0.f:(five?16.f:8.f)))+(affine?fp16(b+2):0.f);
    }
}

// qwen4exp dense projections. Each wave reuses one row for up to eight
// prompt tokens. Inputs and accumulators are FP32 in both build profiles.
template<unsigned Kind, unsigned N> DEVICE void flash_dot(Args a) {
    const unsigned row = 4*gx() + wave_id();
    const unsigned lane = tid() & 31;
    const unsigned width = a.n[0], rows = a.n[1], batch = a.n[2];
    if (row >= rows) return;
    const unsigned base = gy()*N;
    const float GLOBAL *x = a.at(1) + base*width;
    float sum[N] = {};
    for (unsigned i=lane; i<width; i+=32) {
        const float w = weight<Kind>(a,row*width+i);
        #pragma unroll
        for (unsigned j=0; j<N; ++j) {
            if (N==1 || base+j<batch) sum[j] = fma(w, x[j*width+i], sum[j]);
        }
    }
    #pragma unroll
    for (unsigned j=0; j<N; ++j) {
        const float total = reduce32(sum[j]);
        if (!lane && base+j<batch) a.at(2)[(base+j)*rows+row] = total;
    }
}

// The first two projections read token vectors. The last projection
// reads a different intermediate vector for each selected expert.
template<unsigned Kind> DEVICE void routed(Args a) {
    const unsigned width = a.n[0], rows = a.n[1], stage = a.n[2];
    const unsigned row = 4*gx()+wave_id(), route = gy(), lane = tid()&31;
    if (row >= rows) return;
    unsigned expert = a.at<u32>(3)[2*route];
    // The second bank contains just the gathered host planes, with
    // one temporary slot per distinct expert. Both banks stay packed.
    if (expert >= a.n[4]) {
        expert -= a.n[4];
        a.p[0] = a.p[8];
    }
    const unsigned token = stage==2 ? route : a.at<u32>(3)[2*route+1];
    const float GLOBAL *x = a.at(1)+token*width;
    const unsigned base = (expert*rows+row)*width;
    float sum = 0.f;
    for (unsigned i=lane; i<width; i+=32) {
        sum = fma(weight<Kind>(a,base+i), x[i], sum);
    }
    const float y = reduce32(sum);
    if (!lane) {
        unsigned idx = route*rows+row;
        if (stage==1) {
            float gate = a.at(7)[idx];
            a.at(2)[idx] = (gate*sigmoid(gate))*y;
        } else {
            a.at(2)[idx] = y;
        }
    }
}
} // namespace flash

KERNEL WG128 void flash_routed(Args a) {
    switch (a.n[3]) {
#define ROUTED_KIND(k) case k: flash::routed<k>(a); break
        ROUTED_KIND(2);  ROUTED_KIND(3);  ROUTED_KIND(6);  ROUTED_KIND(7);
        ROUTED_KIND(8);  ROUTED_KIND(11); ROUTED_KIND(12); ROUTED_KIND(13);
        ROUTED_KIND(14); ROUTED_KIND(18); ROUTED_KIND(20); ROUTED_KIND(22);
        ROUTED_KIND(23); ROUTED_KIND(42);
#undef ROUTED_KIND
    }
}

KERNEL WG128 void flash_f32(Args a)   { flash::flash_dot<0,1>(a); }
KERNEL WG128 void flash_q8(Args a)    { flash::flash_dot<8,1>(a); }
KERNEL WG128 void flash_q6k(Args a)   { flash::flash_dot<14,1>(a); }
KERNEL WG128 void flash_f32_8(Args a) { flash::flash_dot<0,8>(a); }
KERNEL WG128 void flash_q8_8(Args a)  { flash::flash_dot<8,8>(a); }
KERNEL WG128 void flash_q6k_8(Args a) { flash::flash_dot<14,8>(a); }

// Coalesce the small activation transfers around one or more products.
// The CPU consumes the output only after the stream has completed.
KERNEL WG256 void flash_copy(Args a) {
    const unsigned i = gx()*256 + tid();
    if (i < a.n[0]) a.at<u32>(1)[i] = a.at<u32>(0)[i];
}

// A page-locked slot holds the evicted plane after the exchange.
// Host and VRAM slots are unique within each gather, so every thread
// touches a disjoint 16-byte block. Overflow goes to temporary VRAM.
KERNEL WG256 void flash_gather(Args a) {
    using Block = u32 __attribute__((ext_vector_type(4)));
    const u32 width = a.n[0], resident = a.n[1], slot = gy(), i = gx()*256 + tid();
    if (i >= width) return;
    const u32 host = a.at<u32>(2)[2*slot], dest = a.at<u32>(2)[2*slot+1];
    Block GLOBAL *src = a.at<Block>(0) + host*width + i;
    const Block incoming = *src;
    if (dest < resident) {
        Block GLOBAL *dst = a.at<Block>(3) + dest*width + i;
        *src = *dst;
        *dst = incoming;
    } else {
        a.at<Block>(1)[(dest-resident)*width+i] = incoming;
    }
}
