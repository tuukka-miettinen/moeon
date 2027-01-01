// Word selection for the Qwen4 vocabulary. The CPU applies the request's
// control mask, sampling policy and RNG to target scores. The draft returns
// only its best token and probability, with no transfer of the vocabulary.
struct Peak { f32 v; u32 id; f32 mass; };
struct Scores {
    const f32* logits;
    Peak* tmp;
    u32* out;
    u32* host;
    u32 words, capacity;
    f32 offset;
};
#define TEXT_SIZE 248044u
#define ROW_SIZE 262144u
DEV Peak better_peak(Peak a, f32 v, u32 id) {
    if (v > a.v || (v == a.v && id < a.id)) return {v,id,0};
    return a;
}
template <int B> DEV Peak peak_pair(Peak x) {
    u32 v = B == 16 ? swap16(as_u32(x.v)) : xmask<B>(as_u32(x.v));
    u32 i = B == 16 ? swap16(x.id) : xmask<B>(x.id);
    return better_peak(x,as_f32(v),i);
}
DEV Peak peak_wave(Peak x) {
    return peak_pair<1>(peak_pair<2>(peak_pair<4>(peak_pair<8>(peak_pair<16>(x)))));
}
DEV Peak peak_block(Peak x) {
    LDS Peak partial[8];
    u32 l=tid();
    x=peak_wave(x);
    if ((l&31)==0) partial[l>>5]=x;
    barrier();
    return peak_wave(partial[l&7]);
}
template<bool draft> DEV void peak_parts(Scores a) {
    u32 g=gid(), t=gidy(), l=tid();
    const f32* row=a.logits+t*ROW_SIZE;
    Peak best={-__builtin_inff(),0,0};
    f32 v[4];
#pragma unroll
    for (u32 j=0;j<4;j++) {
        u32 i=g*1024+j*256+l;
        v[j]=i<a.words?row[i]:-__builtin_inff();
        if (i<a.words && !__builtin_isfinite(v[j])) v[j]=__builtin_inff();
        best=better_peak(best,v[j],i);
    }
    best=peak_block(best);
    if constexpr (draft) {
        LDS f32 sums[8];
        f32 z=0;
#pragma unroll
        for (u32 j=0;j<4;j++) z+=qexp(v[j]-best.v);
        z=lane_sum<32>(z);
        if ((l&31)==0) sums[l>>5]=z;
        barrier();
        z=l<8?sums[l]:0;
        best.mass=lane_sum<32>(z);
    }
    if (!l) a.tmp[t*256+g]=best;
}
KERNEL WG(256) void q_max(Scores a) {peak_parts<false>(a);}
KERNEL WG(256) void m_max(Scores a) {peak_parts<true>(a);}

KERNEL WG(32) void m_confidence(Scores a) {
    u32 l=tid();
    // Exactly 32768 draft rows. The target verifies every guess.
    Peak mine=a.tmp[l], best=peak_wave(mine);
    f32 z=lane_sum<32>(mine.mass*qexp(mine.v-best.v));
    if (!l) {
        a.out[0]=best.id;
        a.host[0]=best.id;
        a.host[1]=as_u32(1.f/z);
    }
}

// Store control logits first, then the best score, floor, count and best ID.
KERNEL WG(256) void q_best(Scores a) {
    u32 l=tid(), t=gid();
    Peak best=peak_block(l<(a.words+1023)/1024?a.tmp[t*256+l]:Peak{-__builtin_inff(),0,0});
    u32* out=a.out+t*(68+2*a.capacity);
    if (l<64) out[l]=as_u32(a.logits[t*ROW_SIZE+TEXT_SIZE+l]);
    if (!l) {
        out[64]=as_u32(best.v);
        out[65]=as_u32(best.v+a.offset);
        out[66]=0;
        out[67]=best.id;
    }
}
KERNEL WG(256) void q_collect(Scores a) {
    u32 l=tid(), lane=l&31, t=gidy();
    u32* row=a.out+t*(68+2*a.capacity);
    const f32* scores=a.logits+t*ROW_SIZE;
    const f32 cutoff=as_f32(row[65]);
#pragma unroll
    for (u32 j=0;j<4;j++) {
        u32 i=gid()*1024+j*256+l;
        f32 v=scores[i];
        bool active=i<a.words && v>=cutoff;
        u32 mask=__builtin_amdgcn_ballot_w32(active);
        if (!mask) continue;
        u32 start=0;
        if (!lane) start=__scoped_atomic_fetch_add(row+66,u32(__builtin_popcount(mask)),__ATOMIC_RELAXED,__MEMORY_SCOPE_DEVICE);
        u32 at=__builtin_amdgcn_readfirstlane(start)+__builtin_popcount(mask&((1u<<lane)-1));
        if (active && at<a.capacity) {
            row[68+2*at]=i;
            row[69+2*at]=as_u32(v);
        }
    }
}
KERNEL WG(256) void q_read(Scores a) {
    const u32 at=gidy()*(68+2*a.capacity);
    u32 count=a.out[at+66];
    u32 end=68+(count<=a.capacity?2*count:0);
    for (u32 i=gid()*256+tid();i<end;i+=4096) a.host[at+i]=a.out[at+i];
}
