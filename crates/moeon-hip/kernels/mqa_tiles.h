// A 16-head query is one WMMA tile. Share each key/value row across
// all heads. The score buffer borrows unused expert scratch in this phase.
constexpr u32 WINDOW=2048;
KERNEL void mqa_logits(Args a){
    u32 t=gy(), lane=tid()&31, u=lane%16;
    Row row=a.at<Row>(1)[t];
    Sequence seq=a.at<Sequence>(0)[row.sequence];
    u32 history=seq.history+row.offset+1;
    u32 n=history<WINDOW?history:WINDOW;
    u32 base=128*gx()+16*(tid()/32);
    if(base>=n)return;
    u32 j=base+u;
    u32 i=j<n?j:base;
    if(history>WINDOW)i=a.at<u32>(4)[t*WINDOW+i];
    auto k=position(seq,a.n[0],i);
    auto q=a.at(2)+(16*t+u)*256;
    acc8 acc={};
    #pragma unroll
    for(int col=0;col<256;col+=16){
        h16 keys=*reinterpret_cast<const h16*>(k+col);
        acc=product(afragment(q+col),keys,acc);
    }
    #pragma unroll
    for(int r=0;r<8;r++){
        u32 h=2*r+lane/16;
        // A WMMA requires all lanes even when only one key is valid.
        // Store the entire tile and mask its tail in the softmax pass.
        a.at(3)[(t*16+h)*WINDOW+j]=acc[r]*0.0625f;
    }
}

KERNEL void mqa_prob(Args a){
    u32 t=gy(), h=gx();
    Row r=a.at<Row>(1)[t];
    u32 n=a.at<Sequence>(0)[r.sequence].history+r.offset+1;
    if(n>WINDOW)n=WINDOW;
    auto scores=a.at(2)+(t*16+h)*WINDOW;
    float high=-__builtin_inff(),v[8];
    #pragma unroll
    for(int i=0;i<8;i++){
        u32 j=tid()+256*i;
        v[i]=j<n?scores[j]:-__builtin_inff();
        high=__builtin_fmaxf(high,v[i]);
    }
    high=max_group(high);
    float mass=0;
    #pragma unroll
    for(int i=0;i<8;i++){
        v[i]=fast_exp(v[i]-high);
        mass+=v[i];
    }
    mass=sum_group(mass);
    // Both reductions fence the initial reads before the packed write.
    #pragma unroll
    for(int i=0;i<8;i++){
        u32 j=tid()+256*i;
        if(j<n+15)reinterpret_cast<f16*>(scores)[j]=(f16)(v[i]/mass);
    }
}

KERNEL void mqa_sum(Args a){
    SHARED u64 values[WINDOW];
    u32 t=gx(),lane=tid()&31,u=lane%16;
    Row row=a.at<Row>(1)[t];
    Sequence seq=a.at<Sequence>(0)[row.sequence];
    u32 history=seq.history+row.offset+1;
    u32 n=history<WINDOW?history:WINDOW;
    for(u32 j=tid();j<((n+15)&~15u);j+=256){
        u32 i=j<n?j:0;
        if(history>WINDOW)i=a.at<u32>(4)[t*WINDOW+i];
        values[j]=reinterpret_cast<u64>(position(seq,a.n[0],i)+256);
    }
    sync();
    const auto weights=reinterpret_cast<const h16*>(a.at(2)+(16*t+u)*WINDOW);
    int column=32*(tid()/32)+2*u;
    acc8 even={},odd={};
    using HalfPair=f16 __attribute__((ext_vector_type(2)));
    for(u32 j=0;j<n;j+=16){
        h16 x=weights[j/16],v0,v1;
        #pragma unroll
        for(int r=0;r<16;r++){
            HalfPair pair=*reinterpret_cast<const HalfPair*>(reinterpret_cast<const f16*>(values[j+r])+column);
            v0[r]=pair[0];v1[r]=pair[1];
        }
        even=product(x,v0,even);
        odd=product(x,v1,odd);
    }
    #pragma unroll
    for(int r=0;r<8;r++){
        auto dst=a.at(3)+(16*t+2*r+lane/16)*256+column;
        dst[0]=even[r];dst[1]=odd[r];
    }
}
