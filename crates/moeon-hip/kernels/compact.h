// The text/control split lets a greedy server choose exactly the same
// token without downloading 1 MiB per row. Preserve all supported control
// scores. Arbitrary tool-name masks still use dense rows.
KERNEL void text_max(Args a){
    auto logits=a.at(0)+gy()*262144;
    Candidate c{-__builtin_inff(),0};
    #pragma unroll
    for(u32 j=0;j<4;j++){
        u32 i=gx()*1024+j*256+tid();
        float s=logits[i];
        if(!__builtin_isfinite(s))s=__builtin_inff();
        else if(i<a.n[0])s=-__builtin_inff();
        c=better(c,{s,(float)i});
    }
    c=block_best(c);
    if(!tid())a.at<Candidate>(1)[gy()*256+gx()]=c;
}
KERNEL void compact_scores(Args a){
    u32 t=gx();
    auto out=a.at(2)+t*66;
    if(tid()<64)out[tid()]=a.at(0)[t*262144+tid()];
    auto best=block_best(a.at<Candidate>(1)[t*256+tid()]);
    if(!tid()){out[64]=best.id;out[65]=best.rank;}
}
// Fused text_max + compact_scores via lock-free 256th-WG atomic per token.
KERNEL WG256 void text_max_compact(Args a){
    const u32 t=gy();
    auto logits=a.at(0)+t*262144;
    Candidate c{-__builtin_inff(),0};
    #pragma unroll
    for(u32 j=0;j<4;j++){
        u32 i=gx()*1024+j*256+tid();
        float s=logits[i];
        if(!__builtin_isfinite(s))s=__builtin_inff();
        else if(i<a.n[0])s=-__builtin_inff();
        c=better(c,{s,(float)i});
    }
    c=block_best(c);
    if(!tid())a.at<Candidate>(1)[t*256+gx()]=c;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
    sync();
    SHARED u32 is_last;
    if(!tid()){
        u32 old=__scoped_atomic_fetch_add(a.at<u32>(3)+t,1u,__ATOMIC_ACQ_REL,__MEMORY_SCOPE_DEVICE);
        is_last=(old+1u==256u)?1u:0u;
    }
    sync();
    if(!is_last)return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
    if(!tid())__scoped_atomic_store_n(a.at<u32>(3)+t,0u,__ATOMIC_RELEASE,__MEMORY_SCOPE_DEVICE);
    auto out=a.at(2)+t*66;
    if(tid()<64)out[tid()]=logits[tid()];
    auto best=block_best(a.at<Candidate>(1)[t*256+tid()]);
    if(!tid()){out[64]=best.id;out[65]=best.rank;}
}

// Preserve unmodified f32 scores for target sampling. The CPU still owns
// masking, sorting, probability arithmetic and the request's random stream.
// tmp and out each have 68 header words and capacity pairs per row.
DEVICE float GLOBAL* sample_row(Args a, int p, u32 row){
    return a.at(p)+row*(68+2*a.n[1]);
}
KERNEL WG256 void sample_bounds(Args a){
    const u32 t=gx();
    auto out=sample_row(a,2,t);
    if(tid()<64)out[tid()]=a.at(0)[t*262144+tid()];
    auto best=block_best(a.at<Candidate>(1)[t*256+tid()]);
    if(!tid()){
        out[64]=best.rank;
        out[65]=best.rank+__builtin_bit_cast(float,a.n[2]);
        out[66]=0.f;
        out[67]=0.f;
    }
}
// Reserve one contiguous range per nonempty wave. Every qualifying
// token contributes to the count even if the bounded list overflows.
KERNEL WG256 void sample_gather(Args a){
    const u32 lane=tid()&31, t=gy();
    auto row=sample_row(a,2,t);
    auto logits=a.at(0)+t*262144;
    const float cutoff=row[65];
    #pragma unroll
    for(u32 j=0;j<4;j++){
        u32 i=gx()*1024+j*256+tid();
        float s=logits[i];
        bool active=i>=a.n[0] && s>=cutoff;
        u32 mask=__builtin_amdgcn_ballot_w32(active);
        if(!mask)continue;
        u32 start=0;
        if(!lane)start=__scoped_atomic_fetch_add(
            reinterpret_cast<u32 GLOBAL*>(row+66),u32(__builtin_popcount(mask)),
            __ATOMIC_RELAXED,__MEMORY_SCOPE_DEVICE);
        start=__builtin_amdgcn_readfirstlane(start);
        u32 at=start+__builtin_popcount(mask&((1u<<lane)-1));
        if(active && at<a.n[1]){
            row[68+2*at]=(float)i;
            row[69+2*at]=s;
        }
    }
}
// Coalesce PCIe writes. An overflow needs only the header. The caller
// fetches the original dense row if verification actually reaches it.
KERNEL WG256 void sample_export(Args a){
    auto src=reinterpret_cast<const u32 GLOBAL*>(sample_row(a,2,gy()));
    auto dst=reinterpret_cast<u32 GLOBAL*>(sample_row(a,3,gy()));
    u32 count=src[66];
    u32 end=68+(count<=a.n[1]?2*count:0);
    for(u32 i=gx()*256+tid();i<end;i+=32*256)dst[i]=src[i];
}
