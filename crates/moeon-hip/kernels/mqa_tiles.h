// A 16-head query is one WMMA tile. Share each key/value row across
// all heads. The score buffer borrows unused expert scratch in this phase.
constexpr u32 WINDOW=2048;

// Keep the 16 heads for each contraction step adjacent. Convert once
// per query instead of repeating the same conversion for every key tile.
// Each workgroup processes 4 columns (64 floats) per pass through 4 KB LDS
// so both global reads (16 heads x 16 f4) and writes (16 heads x 32B) coalesce.
KERNEL WG256 void pack_queries(Args a){
    SHARED h4 s_hi[4][16][4];
    SHARED h4 s_lo[4][16][4];
    const u32 t=gx(), id=tid();
    const u32 h_in=id>>4, c4_in=id&15u;
    const u32 col_in=c4_in>>2, sub_in=c4_in&3u;
    const u32 col_out=id>>6, h_out=(id>>2)&15u, sub_out=id&3u;
    const float GLOBAL* src=a.at(0)+((u64)(16u*t+h_in)*256u+c4_in*4u);
    h4 GLOBAL* dst=a.at<h4>(1)+((u64)512u*t+h_out)*4u+sub_out;
    #pragma unroll 1
    for(u32 grp=0;grp<4u;grp++){
        f4 q=*reinterpret_cast<const f4 GLOBAL*>(src+grp*64u);
        h4 hi=__builtin_convertvector(q,h4);
        f4 low=(q-__builtin_convertvector(hi,f4))*0x1p11f;
        #pragma unroll
        for(int i=0;i<4;i++){
            // Keep the FP32 subtraction separate from the final half cast.
            float v=low[i];
            asm("" : "+v"(v));
            low[i]=v;
        }
        s_hi[col_in][h_in][sub_in]=hi;
        s_lo[col_in][h_in][sub_in]=__builtin_convertvector(low,h4);
        sync_lds();
        u32 col=grp*4u+col_out;
        dst[(u64)(16u*col)*4u]=s_hi[col_out][h_out][sub_out];
        dst[(u64)(16u*col+256u)*4u]=s_lo[col_out][h_out][sub_out];
        if(grp<3u)sync_lds();
    }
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

// Group eight consecutive queries per workgroup over 128-key stripes (16 keys
// per wave). Inside the dense prefix (history <= WINDOW) all eight queries
// share a single key and residual load. For sparse rows (> WINDOW) and tail
// tiles, load 64-byte (32-half) chunks per step and walk the eight consecutive
// queries on the same CU to preserve L1 locality across overlapping top-K keys.
template<bool Gathered> DEVICE void packed_attention(Args a){
    constexpr u32 Q=8u;
    const u32 count=a.n[1];
    const u32 t0=gy()*Q, lane=tid()&31u, u=lane%16u;
    const u32 base=(8u*gx()+wave_id())*16u;
    if(t0>=count)return;
    Row r0=a.at<Row>(1)[t0];
    Sequence seq0=a.at<Sequence>(0)[r0.sequence];
    u32 hist0=seq0.history+r0.offset+1u;
    bool shared=(t0+(Q-1u)<count)&&(hist0+(Q-1u)<=WINDOW)&&(base+16u<=hist0);
    if(shared){
        #pragma unroll
        for(u32 p=1u;p<Q;p++){
            Row rp=a.at<Row>(1)[t0+p];
            shared=shared&&(rp.sequence==r0.sequence)&&(rp.offset==r0.offset+p);
        }
    }
    if(shared){
        u32 i=base+u;
        const f16 GLOBAL* key=position(seq0,a.n[0],i);
        const f16 GLOBAL* res=a.at<f16>(5)+512*kv_slot(seq0,i);
        acc8 acc[Q]={}, lower[Q]={};
        #pragma unroll 1
        for(int col=0;col<256;col+=16){
            h16 k=*reinterpret_cast<const h16 GLOBAL*>(key+col);
            h16 lk=*reinterpret_cast<const h16 GLOBAL*>(res+col);
            h16 q[Q], qt[Q];
            #pragma unroll
            for(u32 p=0;p<Q;p++){
                auto qb=a.at<h16>(2)+512*(t0+p)+col+u;
                q[p]=qb[0];
                qt[p]=qb[256];
            }
            #pragma unroll
            for(u32 p=0;p<Q;p++)acc[p]=product(q[p],k,acc[p]);
            #pragma unroll
            for(u32 p=0;p<Q;p++)lower[p]=product(qt[p],k,lower[p]);
            #pragma unroll
            for(u32 p=0;p<Q;p++)lower[p]=product(q[p],lk,lower[p]);
        }
        #pragma unroll
        for(u32 p=0;p<Q;p++){
            u32 t=t0+p;
            #pragma unroll
            for(int r=0;r<8;r++){
                u32 h=2*r+lane/16;
                a.at(3)[(t*16+h)*WINDOW+base+u]=fma(0x1p-11f,lower[p][r],acc[p][r])*0.0625f;
            }
        }
        return;
    }
    for(u32 p=0;p<Q;p++){
        u32 t=t0+p;
        if(t>=count)break;
        Row row=a.at<Row>(1)[t];
        Sequence seq=a.at<Sequence>(0)[row.sequence];
        u32 history=seq.history+row.offset+1u;
        u32 n=history<WINDOW?history:WINDOW;
        if(base>=n)continue;
        u32 j=base+u;
        // Dense tails use a valid gathered slot even when a lane is masked.
        const u32 slot=j<n?j:base;
        u32 i=slot;
        if(history>WINDOW)i=a.at<u32>(4)[t*WINDOW+i];
        // The residual still uses the original position, including
        // earlier tokens in the current prompt.
        const f16 GLOBAL* key=Gathered?a.at<f16>(6)+(t*WINDOW+slot)*512:position(seq,a.n[0],i);
        const f16 GLOBAL* res=a.at<f16>(5)+512*kv_slot(seq,i);
        acc8 acc={}, lower={};
        const auto qbase=a.at<h16>(2)+512*t+u;
        #pragma unroll 2
        for(int col=0;col<256;col+=32){
            h16 q0=qbase[col], qt0=qbase[col+256];
            h16 q1=qbase[col+16], qt1=qbase[col+272];
            h16 k0=*reinterpret_cast<const h16 GLOBAL*>(key+col);
            h16 k1=*reinterpret_cast<const h16 GLOBAL*>(key+col+16);
            h16 lk0=*reinterpret_cast<const h16 GLOBAL*>(res+col);
            h16 lk1=*reinterpret_cast<const h16 GLOBAL*>(res+col+16);
            acc=product(q0,k0,acc);
            lower=product(qt0,k0,lower);
            acc=product(q1,k1,acc);
            lower=product(q0,lk0,lower);
            lower=product(qt1,k1,lower);
            lower=product(q1,lk1,lower);
        }
        #pragma unroll
        for(int r=0;r<8;r++){
            u32 h=2*r+lane/16;
            a.at(3)[(t*16+h)*WINDOW+base+u]=fma(0x1p-11f,lower[r],acc[r])*0.0625f;
        }
    }
}
KERNEL WG256 void mqa_packed(Args a){packed_attention<false>(a);}
KERNEL WG256 void mqa_packed_gathered(Args a){packed_attention<true>(a);}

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
template<int V,bool Gathered=false> DEVICE void attention_values(Args a){
    SHARED u64 values[WINDOW],residual[WINDOW];
    u32 t=gx(),lane=tid()&31,u=lane%16;
    Row row=a.at<Row>(1)[t];
    Sequence seq=a.at<Sequence>(0)[row.sequence];
    u32 history=seq.history+row.offset+1;
    u32 n=history<WINDOW?history:WINDOW;
    for(u32 j=tid();j<((n+15)&~15u);j+=512/V){
        // Dense tails use a valid gathered slot even when a lane is masked.
        const u32 slot=j<n?j:0;
        u32 i=slot;
        if(history>WINDOW)i=a.at<u32>(4)[t*WINDOW+i];
        auto src=Gathered?a.at<f16>(6)+(t*WINDOW+slot)*512:position(seq,a.n[0],i);
        values[j]=reinterpret_cast<u64>(src+256);
        residual[j]=reinterpret_cast<u64>(a.at<f16>(5)+512*kv_slot(seq,i)+256);
    }
    sync_lds();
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
KERNEL WG128 void mqa_sum4_gathered(Args a){attention_values<4,true>(a);}
