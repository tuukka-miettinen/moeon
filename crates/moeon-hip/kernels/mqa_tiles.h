// A 16-head query is one WMMA tile. Share each key/value row across
// all heads. The score buffer borrows unused expert scratch in this phase.
constexpr u32 WINDOW=2048;

// Keep the 16 heads for each contraction step adjacent. Convert once
// per query instead of repeating the same conversion for every key tile.
KERNEL void pack_queries(Args a){
    u32 t=gx(), col=tid()%16, head=tid()/16;
    a.at<h16>(1)[256*t+16*col+head]=afragment(a.at(0)+(16*t+head)*256+16*col);
}

template<bool Packed,int Unroll> DEVICE void attention_scores(Args a){
    constexpr int Tiles=Packed?2:1;
    u32 t=gy(), lane=tid()&31, u=lane%16;
    Row row=a.at<Row>(1)[t];
    Sequence seq=a.at<Sequence>(0)[row.sequence];
    u32 history=seq.history+row.offset+1;
    u32 n=history<WINDOW?history:WINDOW;
    u32 base=(8*gx()+tid()/32)*Tiles*16;
    if(base>=n)return;
    const f16 GLOBAL* keys[Tiles];
    #pragma unroll
    for(int s=0;s<Tiles;s++){
        // All lanes need valid keys for WMMA, even on a partial tile.
        u32 first=base+16*s, j=first+u;
        u32 i=j<n?j:(first<n?first:base);
        if(history>WINDOW)i=a.at<u32>(4)[t*WINDOW+i];
        keys[s]=position(seq,a.n[0],i);
    }
    acc8 acc[Tiles]={};
    #pragma unroll Unroll
    for(int col=0;col<256;col+=16){
        h16 query;
        if constexpr(Packed)query=a.at<h16>(2)[256*t+col+u];
        else query=afragment(a.at(2)+(16*t+u)*256+col);
        #pragma unroll
        for(int s=0;s<Tiles;s++){
            h16 k=*reinterpret_cast<const h16 GLOBAL*>(keys[s]+col);
            acc[s]=product(query,k,acc[s]);
        }
    }
    #pragma unroll
    for(int s=0;s<Tiles;s++){
        u32 first=base+16*s;
        if(first>=n)break;
        // The softmax pass masks the tail of the last written tile.
        #pragma unroll
        for(int r=0;r<8;r++){
            u32 h=2*r+lane/16;
            a.at(3)[(t*16+h)*WINDOW+first+u]=acc[s][r]*0.0625f;
        }
    }
}
KERNEL void mqa_logits(Args a){attention_scores<false,16>(a);}
KERNEL void mqa_packed(Args a){attention_scores<true,4>(a);}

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
        if(j<n+15)reinterpret_cast<f16 GLOBAL*>(scores)[j]=(f16)(v[i]/mass);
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
    const auto weights=reinterpret_cast<const h16 GLOBAL*>(a.at(2)+(16*t+u)*WINDOW);
    int column=32*wave_id()+2*u;
    acc8 even={},odd={};
    using HalfPair=f16 __attribute__((ext_vector_type(2)));
    for(u32 j=0;j<n;j+=16){
        h16 x=weights[j/16],v0,v1;
        #pragma unroll
        for(int r=0;r<16;r++){
            HalfPair pair=*reinterpret_cast<const HalfPair GLOBAL*>(global_ptr<const f16>(values[j+r])+column);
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

// Four output columns per lane in 4 waves (128 threads), halving address
// setup and doubling value-vector load width over mqa_sum.
KERNEL WG128 void mqa_sum4(Args a){
    constexpr int V=4;
    SHARED u64 values[WINDOW];
    const u32 width=512/V;
    u32 t=gx(),lane=tid()&31,u=lane%16;
    Row row=a.at<Row>(1)[t];
    Sequence seq=a.at<Sequence>(0)[row.sequence];
    u32 history=seq.history+row.offset+1;
    u32 n=history<WINDOW?history:WINDOW;
    for(u32 j=tid();j<((n+15)&~15u);j+=width){
        u32 i=j<n?j:0;
        if(history>WINDOW)i=a.at<u32>(4)[t*WINDOW+i];
        values[j]=reinterpret_cast<u64>(position(seq,a.n[0],i)+256);
    }
    sync();
    const auto weights=reinterpret_cast<const h16 GLOBAL*>(a.at(2)+(16*t+u)*WINDOW);
    const int column=(wave_id()*16+u)*V;
    acc8 acc[V]={};
    using Vec=u32 __attribute__((ext_vector_type(V/2)));
    using Word8=u32 __attribute__((ext_vector_type(8)));
    #pragma unroll 1
    for(u32 j=0;j<n;j+=16){
        h16 x=weights[j/16];
        Word8 val[V];
        #pragma unroll
        for(int r=0;r<8;r++){
            const auto ptr=global_ptr<const f16>(values[j+2*r]);
            const auto ptr2=global_ptr<const f16>(values[j+2*r+1]);
            Vec y=*reinterpret_cast<const Vec GLOBAL*>(ptr+column);
            Vec z=*reinterpret_cast<const Vec GLOBAL*>(ptr2+column);
            #pragma unroll
            for(int i=0;i<V;i++)val[i][r]=__builtin_amdgcn_perm(z[i/2],y[i/2],i%2?0x07060302u:0x05040100u);
        }
        #pragma unroll
        for(int i=0;i<V;i++)acc[i]=product(x,__builtin_bit_cast(h16,val[i]),acc[i]);
    }
    #pragma unroll
    for(int r=0;r<8;r++){
        auto dst=a.at(3)+(16*t+2*r+lane/16)*256+column;
        #pragma unroll
        for(int i=0;i<V;i++)dst[i]=acc[i][r];
    }
}
