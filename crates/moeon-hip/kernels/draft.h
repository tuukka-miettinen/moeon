// Single-stream MTP. The target's last normalized vector belongs to the
// preceding position, while the embedding belongs to the pending token.
KERNEL void draft_pair(Args a){
    u32 t=gy(), i=tid();
    Row r=a.at<Row>(0)[t];
    float sum=0, buf[12];
    if(!gx()){
        u32 id=a.at<u32>(2)[t];
        auto src=a.at<u8>(3)+id*(HIDDEN/32*34);
        #pragma unroll
        for(int k=0;k<12;k++){
            int j=i+k*256;
            auto p=src+(j/32)*34;
            float v=(float)*reinterpret_cast<const f16 GLOBAL*>(p)*(signed char)p[2+(j%32)];
            sum=fma(v,v,sum);
            buf[k]=v;
        }
    }else{
        auto s=a.at<Sequence>(1)[r.sequence];
        const float GLOBAL* src=a.n[0]?a.at(4)+t*HIDDEN:
            (r.offset?a.at(4)+(t-1)*HIDDEN:gdp_memory(s,32));
        #pragma unroll
        for(int k=0;k<12;k++){
            float v=src[i+k*256];
            sum=fma(v,v,sum);
            buf[k]=v;
        }
    }
    float inv=invsqrt(sum_group(sum)/HIDDEN+1e-5f);
    const auto weight=a.at(5+gx());
    auto dst=a.at(7)+(2*t+gx())*HIDDEN;
    #pragma unroll
    for(int k=0;k<12;k++){
        int j=i+k*256;
        dst[j]=buf[k]*inv*weight[j];
    }
}

// Save normalized target outputs only for accepted-position candidates.
// Rollback records include this row along with all 32 recurrent blocks.
KERNEL void remember_hidden(Args a){
    u32 t=gy(), i=gx()*256+tid();
    Row r=a.at<Row>(0)[t];
    auto s=a.at<Sequence>(1)[r.sequence];
    float* dest;
    if(r.offset+1==s.count)dest=gdp_memory(s,32);
    else if(int slot=record_at(s,r.offset);slot>=0)dest=a.at(3)+slot*RECORD+32*MEMORY;
    else return;
    dest[i]=a.at(2)[t*HIDDEN+i];
}

// Normalize a plain row, an attention residual, or a full FFN residual.
KERNEL void draft_norm(Args a){
    auto residual=a.at(0)+gx()*HIDDEN;
    float sum=0,buf[12];
    #pragma unroll
    for(int k=0;k<12;k++){
        u32 j=k*256+tid(), all=gx()*HIDDEN+j;
        float v=residual[j];
        if(a.p[1]){
            float update=a.at(1)[all];
            if(a.p[2])update+=a.at(2)[all];
            v+=update;
            residual[j]=v;
        }
        sum=fma(v,v,sum);
        buf[k]=v;
    }
    float inv=invsqrt(sum_group(sum)/HIDDEN+1e-5f);
    #pragma unroll
    for(int k=0;k<12;k++){
        u32 j=k*256+tid();
        a.at(4)[gx()*HIDDEN+j]=buf[k]*inv*a.at(3)[j];
    }
}

// Draft experts are fully resident, so there is no scheduling round trip.
KERNEL void draft_tasks(Args a){
    if(tid()>=10)return;
    u32 j=10*gx()+tid();
    auto pick=a.at<Selected>(0)[j];
    u64 offset=(u64)pick.id*a.n[0];
    a.at<Task>(3)[j]={a.p[1]+offset,a.p[2]+offset,gx(),j};
    a.at(4)[j]=pick.weight;
}

// Fused draft_tasks + draft_norm(streams, y, 0, ffn_w, scratch.x).
KERNEL WG256 void draft_norm_tasks(Args a){
    const u32 t=gx();
    if(tid()<10){
        u32 j=10*t+tid();
        auto pick=a.at<Selected>(5)[j];
        u64 offset=(u64)pick.id*a.n[0];
        a.at<Task>(8)[j]={a.p[6]+offset,a.p[7]+offset,t,j};
        a.at(9)[j]=pick.weight;
    }
    auto residual=a.at(0)+t*HIDDEN;
    float sum=0,buf[12];
    #pragma unroll
    for(int k=0;k<12;k++){
        u32 j=k*256+tid(), all=t*HIDDEN+j;
        float v=residual[j];
        if(a.p[1]){
            float update=a.at(1)[all];
            if(a.p[2])update+=a.at(2)[all];
            v+=update;
            residual[j]=v;
        }
        sum=fma(v,v,sum);
        buf[k]=v;
    }
    float inv=invsqrt(sum_group(sum)/HIDDEN+1e-5f);
    #pragma unroll
    for(int k=0;k<12;k++){
        u32 j=k*256+tid();
        a.at(4)[t*HIDDEN+j]=buf[k]*inv*a.at(3)[j];
    }
}

DEVICE Candidate block_best(Candidate local){
    SHARED Candidate waves[8];
    Candidate v=winner(local);
    if(!(tid()&31))waves[tid()>>5]=v;
    sync();
    return winner(waves[tid()&7]);
}
// Compute the draft's softmax confidence at its selected token.
// Keep the original argmax (including tie order) independent of mass.
struct DraftTile{Candidate best; float mass;};
KERNEL void draft_max(Args a){
    u32 start=gx()*1024+tid();
    auto scores=a.at(0)+gy()*a.n[0];
    float logits[4];
    Candidate c{-__builtin_inff(),0};
    #pragma unroll
    for(int k=0;k<4;k++){
        u32 i=start+k*256;
        logits[k]=scores[i];
        c=better(c,{logits[k],(float)i});
    }
    c=block_best(c);
    float weight=0;
    #pragma unroll
    for(int k=0;k<4;k++)weight+=fast_exp(logits[k]-c.rank);
    float mass=sum_group(weight);
    if(!tid())a.at<DraftTile>(1)[gy()*256+gx()]={c,mass};
}
KERNEL void draft_next(Args a){
    u32 t=gx();
    DraftTile tile=tid()<a.n[1]?a.at<DraftTile>(0)[t*256+tid()]:DraftTile{{-__builtin_inff(),0},0};
    auto best=block_best(tile.best);
    float mass=sum_group(tile.mass*fast_exp(tile.best.rank-best.rank));
    if(!tid()){
        u32 p=(t+a.n[0])*2;
        a.at<u32>(1)[t]=(u32)best.id;
        a.at<u32>(2)[p]=(u32)best.id;
        a.at(2)[p+1]=1.f/mass;
        a.at<Sequence>(3)[t].history++;
    }
}
// Fused draft_max + draft_next via lock-free last-tile atomic per lane.
KERNEL WG256 void draft_max_next(Args a){
    const u32 t=gy(), start=gx()*1024+tid();
    auto scores=a.at(0)+t*a.n[0];
    float logits[4];
    Candidate c{-__builtin_inff(),0};
    #pragma unroll
    for(int k=0;k<4;k++){
        u32 i=start+k*256;
        logits[k]=scores[i];
        c=better(c,{logits[k],(float)i});
    }
    c=block_best(c);
    float weight=0;
    #pragma unroll
    for(int k=0;k<4;k++)weight+=fast_exp(logits[k]-c.rank);
    float mass=sum_group(weight);
    if(!tid())a.at<DraftTile>(1)[t*256+gx()]={c,mass};
    __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
    sync();
    SHARED u32 is_last;
    if(!tid()){
        u32 old=__scoped_atomic_fetch_add(a.at<u32>(5)+t,1u,__ATOMIC_ACQ_REL,__MEMORY_SCOPE_DEVICE);
        is_last=(old+1u==a.n[2])?1u:0u;
    }
    sync();
    if(!is_last)return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
    if(!tid())__scoped_atomic_store_n(a.at<u32>(5)+t,0u,__ATOMIC_RELEASE,__MEMORY_SCOPE_DEVICE);
    DraftTile tile=tid()<a.n[2]?a.at<DraftTile>(1)[t*256+tid()]:DraftTile{{-__builtin_inff(),0},0};
    auto best=block_best(tile.best);
    float total=sum_group(tile.mass*fast_exp(tile.best.rank-best.rank));
    if(!tid()){
        u32 p=(t+a.n[1])*2;
        a.at<u32>(2)[t]=(u32)best.id;
        a.at<u32>(3)[p]=(u32)best.id;
        a.at(3)[p+1]=1.f/total;
        a.at<Sequence>(4)[t].history++;
    }
}
