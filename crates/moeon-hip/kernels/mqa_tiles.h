// A 16-head query is one WMMA tile. Share each key/value row across
// all heads. The score buffer borrows unused expert scratch in this phase.
constexpr u32 WINDOW=2048;

// Keep the 16 heads for each contraction step adjacent. Convert once
// per query instead of repeating the same conversion for every key tile.
// The two fragments occupy the same space as the original FP32 values.
KERNEL void pack_queries(Args a){
    u32 t=gx(), col=tid()%16, head=tid()/16;
    vec16 q=panel_input(a.at(0)+(16*t+head)*256+16*col);
    h16 hi=__builtin_convertvector(q,h16);
    h16 lo=split_tail(q,hi);
    auto packed=a.at<h16>(1)+512*t+16*col+head;
    packed[0]=hi;
    packed[256]=lo;
}

// Slot zero contains zeros for previous inputs whose residuals are no
// longer available. Current positions refer to the full batch even when
// the query stripe starts in the middle of a sequence.
DEVICE u32 kv_slot(Sequence seq,u32 i){
    return i<seq.history?0:seq.start+1+(i-seq.history);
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
    const f16 GLOBAL* residual[Tiles];
    #pragma unroll
    for(int s=0;s<Tiles;s++){
        // All lanes need valid keys for WMMA, even on a partial tile.
        u32 first=base+16*s, j=first+u;
        u32 i=j<n?j:(first<n?first:base);
        if(history>WINDOW)i=a.at<u32>(4)[t*WINDOW+i];
        keys[s]=position(seq,a.n[0],i);
        residual[s]=a.at<f16>(5)+512*kv_slot(seq,i);
    }
    // Sum Q*K and the two first-order corrections separately.
    acc8 acc[Tiles]={},lower[Tiles]={};
    #pragma unroll Unroll
    for(int col=0;col<256;col+=16){
        h16 query,tail;
        if constexpr(Packed){
            auto packed=a.at<h16>(2)+512*t+col+u;
            query=packed[0];
            tail=packed[256];
        }else{
            vec16 q=panel_input(a.at(2)+(16*t+u)*256+col);
            query=__builtin_convertvector(q,h16);
            tail=split_tail(q,query);
        }
        #pragma unroll
        for(int s=0;s<Tiles;s++){
            h16 k=*reinterpret_cast<const h16 GLOBAL*>(keys[s]+col);
            acc[s]=product(query,k,acc[s]);
            lower[s]=product(tail,k,lower[s]);
            h16 low_key=*reinterpret_cast<const h16 GLOBAL*>(residual[s]+col);
            lower[s]=product(query,low_key,lower[s]);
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
            a.at(3)[(t*16+h)*WINDOW+first+u]=fma(0x1p-11f,lower[s][r],acc[s][r])*0.0625f;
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
        if(j<n+15){
            auto dst=reinterpret_cast<f16 GLOBAL*>(scores);
            // Scale probabilities into [0,32768] to retain small terms.
            // Both the leading value and its scaled residual fit in FP16.
            float scaled=(v[i]/mass)*0x1p15f;
            f16 hi=(f16)scaled;
            dst[j]=hi;
            float residual=(scaled-(float)hi)*0x1p11f;
            asm("" : "+v"(residual));
            dst[WINDOW+j]=(f16)residual;
        }
    }
}

// Form V columns of 16 values from eight pairs of adjacent rows.
using PackedColumn=u32 __attribute__((ext_vector_type(8)));
template<int V> DEVICE void load_values(
        const u64* rows,u32 column,PackedColumn (&out)[V]){
    using Vec=u32 __attribute__((ext_vector_type(V/2)));
    #pragma unroll
    for(int r=0;r<8;r++){
        const auto p=global_ptr<const f16>(rows[2*r]);
        const auto q=global_ptr<const f16>(rows[2*r+1]);
        Vec a=*reinterpret_cast<const Vec GLOBAL*>(p+column);
        Vec b=*reinterpret_cast<const Vec GLOBAL*>(q+column);
        #pragma unroll
        for(int i=0;i<V;i++)
            out[i][r]=__builtin_amdgcn_perm(b[i/2],a[i/2],i%2?0x07060302u:0x05040100u);
    }
}

// V=4 covers 256 columns with four waves. The two-column kernel checks
// the same products with a different lane and load layout.
template<int V> DEVICE void attention_values(Args a){
    SHARED u64 values[WINDOW],residual[WINDOW];
    u32 t=gx(),lane=tid()&31,u=lane%16;
    Row row=a.at<Row>(1)[t];
    Sequence seq=a.at<Sequence>(0)[row.sequence];
    u32 history=seq.history+row.offset+1;
    u32 n=history<WINDOW?history:WINDOW;
    for(u32 j=tid();j<((n+15)&~15u);j+=512/V){
        u32 i=j<n?j:0;
        if(history>WINDOW)i=a.at<u32>(4)[t*WINDOW+i];
        values[j]=reinterpret_cast<u64>(position(seq,a.n[0],i)+256);
        residual[j]=reinterpret_cast<u64>(a.at<f16>(5)+512*kv_slot(seq,i)+256);
    }
    sync();
    const auto weights=reinterpret_cast<const h16 GLOBAL*>(a.at(2)+(16*t+u)*WINDOW);
    const u32 column=(wave_id()*16+u)*V;
    acc8 acc[V]={},lower[V]={};
    #pragma unroll 1
    for(u32 j=0;j<n;j+=16){
        h16 x=weights[j/16],lo=weights[(WINDOW+j)/16];
        PackedColumn val[V],tail[V];
        load_values<V>(values+j,column,val);
        load_values<V>(residual+j,column,tail);
        #pragma unroll
        for(int i=0;i<V;i++){
            h16 v=__builtin_bit_cast(h16,val[i]);
            acc[i]=product(x,v,acc[i]);
            lower[i]=product(lo,v,lower[i]);
            lower[i]=product(x,__builtin_bit_cast(h16,tail[i]),lower[i]);
        }
    }
    #pragma unroll
    for(int r=0;r<8;r++){
        auto dst=a.at(3)+(16*t+2*r+lane/16)*256+column;
        #pragma unroll
        for(int i=0;i<V;i++)dst[i]=fma(0x1p-11f,lower[i][r],acc[i][r])*0x1p-15f;
    }
}
KERNEL WG256 void mqa_sum(Args a){attention_values<2>(a);}
KERNEL WG128 void mqa_sum4(Args a){attention_values<4>(a);}
