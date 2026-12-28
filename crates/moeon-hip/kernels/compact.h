// The text/control split lets a greedy server choose exactly the same
// token without downloading 1 MiB per row. Preserve all supported control
// scores. Arbitrary tool-name masks and stochastic sampling use dense rows.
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
