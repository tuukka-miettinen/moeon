// Screen very long index rows. These estimates are never used as
// attention scores. Only the original FP32 dot products, reduction
// order and tie rule can select a position. A failed bound or too many
// candidates reruns that row through the full FP32 search.
// Arguments in order are sequence, queries, gates, current FP32 index keys,
// packed keys, packed queries, key scales, scaled gates, score scratch,
// output positions, status and row descriptors. The packed vectors and scales
// survive all stripes of one layer. The row data is per stripe.
using IndexAcc=int __attribute__((ext_vector_type(8)));
using IndexWords=int __attribute__((ext_vector_type(4)));
using IndexBytes=signed char __attribute__((ext_vector_type(4)));
DEVICE IndexAcc index_imma(IndexWords q,IndexWords k,IndexAcc sum){
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,q,true,k,sum,false);
}
DEVICE float index_abs(float x){return __builtin_fabsf(x);}
DEVICE float index_max(float x,float y){return __builtin_fmaxf(x,y);}
DEVICE float index_max32(float x){
    x=index_max(x,partner<16>(x));
    x=index_max(x,partner<8>(x));
    x=index_max(x,partner<4>(x));
    x=index_max(x,partner<2>(x));
    x=index_max(x,partner<1>(x));
    return x;
}
struct IndexRange{u32 invalid;};
struct QueryBounds{f4 g;float norm,error;};
struct IndexFilter{u32 cutoff,count,certified;};
KERNEL WG32 void index_reset(Args a){
    if(tid()==0)*a.at<IndexRange>(10)={};
}
// Cheap outward rounding for norms. Check the squared estimate
// explicitly. A poor reciprocal square root disables filtering for the
// layer. The margin covers the four FMAs and five sums in reduce32,
// as well as rounding the input residuals and reconstructed keys.
DEVICE float norm_upper(Args a,float sum){
    float above=sum*invsqrt(sum)*1.0001f;
    if(!(above>0 && above*above>=sum*1.00005f))
        __atomic_store_n(&a.at<IndexRange>(10)->invalid,1u,__ATOMIC_RELAXED);
    return above;
}

// For each vector store 128 signed bytes and a float scale. For a key k
// and its reconstruction K record upper bounds on ||K|| and ||k-K||.
// For queries store ||q|| (the original) and ||q-Q||.
template<bool IsQuery, bool Save=false> DEVICE void pack_filter(Args a){
    const u32 z=gx()*8+tid()/32, lane=tid()%32;
    const u32 h=IsQuery?z%4:0,t=IsQuery?z/4:z;
    // Group 32 successive keys of each reference column. Two
    // adjacent half-waves can then emit its mask without a transpose.
    const u32 id=IsQuery?(t/2)*8+h*2+(t%2):(t&~8191u)+(t%256)*32+(t/256)%32;
    const u32 word=(id/16)*512+(lane/4)*64+(id%16)*4+lane%4;
    auto d=a.at<u32>(IsQuery?5:4);
    if(t>=(IsQuery?a.n[2]:a.n[1])){
        d[word]=0;
        if(!IsQuery&&!lane)a.at<f4>(6)[id]={};
        return;
    }
    f4 v;
    if constexpr(IsQuery){
        #pragma unroll
        for(int i=0;i<4;i++)v[i]=a.at(1)[z*128+i*32+lane];
    }else{
        auto seq=a.at<Sequence>(0)[0];
        auto src=cached_index(seq,a.n[0],t,a.n[9]).key;
        if constexpr(Save){
            if(t<seq.history){
                // Save the original FP16 bits in dot-product order.
                IndexQuad quad;
                #pragma unroll
                for(int i=0;i<4;i++)quad[i]=src[i*32+lane];
                a.at<IndexQuad>(11)[t*32+lane]=quad;
            }
        }
        #pragma unroll
        for(int i=0;i<4;i++)v[i]=index_key(a.p[3],seq,t,i*32+lane,src);
    }
    const float g=IsQuery?a.at(2)[z]:1.f;
    float m=0x1p-20f;
    bool bad=!(index_abs(g)<=65536.f);
    #pragma unroll
    for(int i=0;i<4;i++){
        float x=index_abs(v[i]);
        if(!(x<=65536.f)){bad=true;v[i]=0.f;x=0.f;}
        m=index_max(m,x);
    }
    if(bad)__atomic_store_n(&a.at<IndexRange>(10)->invalid,1u,__ATOMIC_RELAXED);
    float s=index_max32(m)*(1.f/127.f);
    float r=__builtin_amdgcn_rcpf(s);
    IndexBytes bytes={};
    float n2=0,e2=0;
    #pragma unroll
    for(int i=0;i<4;i++){
        // The bound uses the measured residual. It doesn't require
        // the approximate reciprocal to choose the nearest integer.
        float b=__builtin_fminf(127.f,index_max(-127.f,__builtin_rintf(v[i]*r)));
        bytes[i]=(signed char)b;
        float e=fma(-b,s,v[i]);
        float recon=IsQuery?v[i]:s*b;
        n2=fma(recon,recon,n2);
        e2=fma(e,e,e2);
    }
    d[word]=__builtin_bit_cast(u32,bytes);
    n2=reduce32(n2)+0x1p-70f;
    e2=reduce32(e2)+0x1p-70f;
    if(!lane){
        float norm=norm_upper(a,n2),error=norm_upper(a,e2);
        if constexpr(IsQuery){
            float g0=bad?0.f:g;
            // Keep the weighted bounds for all four heads. Allow an
            // extra 2^-15 times the norm for FP32 arithmetic.
            a.at<f4>(7)[2*a.n[2]+z]={s*g0,index_abs(g0)*norm,
                index_abs(g0)*fma(norm,0x1p-15f,error),0.f};
        }else{
            a.at<f4>(6)[id]={s,norm,error,0.f};
        }
    }
}
KERNEL WG256 void index_quant_keys(Args a){pack_filter<false>(a);}
KERNEL WG256 void index_quant_quads(Args a){pack_filter<false,true>(a);}
KERNEL WG256 void index_quant_queries(Args a){pack_filter<true>(a);}
KERNEL WG256 void index_query_norms(Args a){
    u32 t=gx()*256+tid();
    if(t>=a.n[2])return;
    QueryBounds z={};
    #pragma unroll
    for(int h=0;h<4;h++){
        auto v=a.at<f4>(7)[2*a.n[2]+4*t+h];
        z.g[h]=v[0];z.norm+=v[1];z.error+=v[2];
    }
    a.at<QueryBounds>(7)[t]=z;
}

// An 8192-key sample chooses a tentative cutoff. The final
// comparison against excluded bounds certifies it or requests a replay.
constexpr u32 FILTER_ITEMS=32, FILTER_CAP=FILTER_ITEMS*1024;
struct FilterScratch {
    u16 GLOBAL* sample;
    u32 GLOBAL* flags;
    u32 GLOBAL* offset;
    u32 GLOBAL* ids;
    u32 GLOBAL* scores;
    IndexFilter GLOBAL* row;
};
DEVICE FilterScratch filter_scratch(Args a,u32 t){
    // Word counts mirror Layout::fit in engine/screen.rs. Stripe
    // storage is disposable once the certified positions are written.
    u32 n=a.n[5],width=a.n[6];
    auto e=a.at<u16>(8);
    auto b=reinterpret_cast<u32 GLOBAL*>(e+n*8192);
    auto off=b+n*(width/32);
    auto id=off+n*(width/128);
    auto dst=id+n*FILTER_CAP;
    return {e+t*8192,b+t*(width/32),off+t*(width/128),
        id+t*FILTER_CAP,dst+t*FILTER_CAP,reinterpret_cast<IndexFilter GLOBAL*>(a.at<IndexRange>(10)+1)+t};
}
using IndexDots=float __attribute__((ext_vector_type(8)));
// One wave covers 16 queries, each with four heads, and 16 keys.
template<bool Sample> DEVICE void estimate_bounds(Args a){
    const u32 u=tid()%16,half=(tid()/16)%2;
    const u32 item=gx()*4+tid()/32;
    u32 tile=item;
    if constexpr(Sample){
        // One 16-key slice per sample tile. Use only whole chunks
        // visible to the first query. Sampling affects retry cost only.
        const u32 full=(a.n[3]+a.n[4])/8192;
        tile+=512*((((item*157)&511)*full)/512);
    }
    const u32 k=tile*16+u;
    const u32 block=tile/512, col=(tile/2)%256;
    const u32 j=block*8192+col+(k%32)*256;
    const u32 word=(block/4*256+col)*4+block%4;
    auto pk=a.at<IndexWords>(4),pq=a.at<IndexWords>(5);
    IndexAcc product[4]={};
    #pragma unroll
    for(int b=0;b<8;b++){
        IndexWords kh=pk[tile*128+b*16+u];
        #pragma unroll
        for(int i=0;i<4;i++){
            u32 row=(gy()*4+i+a.n[4]/4)*128;
            product[i]=index_imma(pq[row+b*16+u],kh,product[i]);
        }
    }

    auto key=a.at<f4>(6)[k];
    #pragma unroll
    for(int i=0;i<4;i++){
        // 128*127^2 fits exactly in an FP32 significand.
        IndexDots dot=__builtin_convertvector(product[i],IndexDots);
        #pragma unroll
        for(int r=0;r<2;r++){
            u32 t=gy()*16+half+4*i+2*r;
            if(t>=a.n[5])continue;
            auto meta=a.at<QueryBounds>(7)[a.n[4]+t];
            float z=0.f;
            #pragma unroll
            for(int h=0;h<4;h++)z=fma(index_max(dot[4*r+h],0.f),meta.g[h],z);
            // q.k - Q.K = q.(k-K) + (q-Q).K. Cauchy-Schwarz, the
            // 1-Lipschitz ReLU and absolute gates bound the sum even
            // when different heads cancel. Both FP32 dot products and
            // weighting paths fit the margins above. Include a small
            // positive floor for underflow.
            float bound=fma(key[1],meta.error,key[2]*meta.norm);
            float upper=fma(z,key[0],bound+0x1p-55f);
            auto w=filter_scratch(a,t);
            u32 estimate=ordered(upper);
            if constexpr(Sample)w.sample[item*16+u]=u16(estimate>>16);
            else{
                // Each half-wave contributes 16 bits for its own
                // query, with invisible positions cleared.
                u32 n=a.n[3]+a.n[4]+t+1;
                u32 bits=__builtin_amdgcn_ballot_w32(j<n && estimate>=w.row->cutoff);
                if(!u)reinterpret_cast<u16 GLOBAL*>(w.flags)[2*word+tile%2]=u16(bits>>(half*16));
            }
        }
    }
}

KERNEL WG128 void index_probe(Args a){estimate_bounds<true>(a);}
KERNEL WG128 void index_bounds(Args a){estimate_bounds<false>(a);}
KERNEL __attribute__((amdgpu_flat_work_group_size(1024,1024))) void index_sample(Args a){
    SHARED u32 count[8][256],prefix,remaining,sums[32];
    const u32 t=gx(), col=tid()%256, part=tid()/256;
    auto w=filter_scratch(a,t);
    const u32 n=a.n[3]+a.n[4]+t+1;
    constexpr int Items=8;
    u32 v[Items];
    #pragma unroll
    for(int i=0;i<Items;i++)v[i]=w.sample[tid()+1024*i];
    if(!tid()){prefix=0;remaining=(a.n[7]*8192u)/n;}
    u32 mask=0;
    for(int shift=8;shift>=0;shift-=8){
        count[part][col]=count[part+4][col]=0;
        sync_lds();
        u32 seek=prefix,need=remaining;
        #pragma unroll
        for(int i=0;i<Items;i++){
            if((v[i]&mask)==seek)
                __atomic_fetch_add(count[(tid()/32)%8]+((v[i]>>shift)&255),1u,__ATOMIC_RELAXED);
        }
        sync_lds();
        u32 bin=255-col,total=0;
        if(!part){
            #pragma unroll
            for(int bank=0;bank<8;bank++)total+=count[bank][bin];
        }
        u32 higher=earlier(total,sums);
        if(higher<need && higher+total>=need){
            prefix=seek|(bin<<shift);
            remaining=need-higher;
        }
        mask|=255u<<shift;
        sync_lds();
    }
    if(!tid()){
        auto range=*a.at<IndexRange>(10);
        // A sample supplies only a tentative high half. Comparing
        // full ordered scores against its lower endpoint guarantees
        // every omitted upper bound is strictly below this cutoff.
        *w.row={range.invalid?0:prefix<<16,0,0};
    }
}
// Four groups of 256 columns cover up to 32 blocks of 32K
// positions. Each worker sums at most eight four-word masks.
KERNEL __attribute__((amdgpu_flat_work_group_size(1024,1024))) void index_prefix(Args a){
    u32 t=gx(), blocks=a.n[6]/32768;
    auto w=filter_scratch(a,t);
    SHARED u32 sums[32],partial[4][256],offsets[256];
    const u32 col=tid()%256,part=tid()/256;
    u32 local[8],total=0;
    #pragma unroll
    for(int i=0;i<8;i++){
        u32 b=part*8+i;
        local[i]=total;
        if(b<blocks){
            auto v=reinterpret_cast<IndexWords GLOBAL*>(w.flags)[b*256+col];
            #pragma unroll
            for(int j=0;j<4;j++)total+=__builtin_popcount(v[j]);
        }
    }
    partial[part][col]=total;
    sync_lds();
    u32 before=0,all=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        u32 v=partial[j][col];
        all+=v;
        if(j<part)before+=v;
    }
    u32 base=earlier(all,sums);
    if(!part)offsets[col]=base;
    if(tid()==255)w.row->count=base+all;
    sync_lds();
    base=before+offsets[col];
    #pragma unroll
    for(int i=0;i<8;i++){
        u32 b=part*8+i;
        if(b<blocks)w.offset[b*256+col]=base+local[i];
    }
}
DEVICE u32 candidate_slot(u32 rank){
    // rank_cached assigns four consecutive pieces to each
    // reference lane, each holding FILTER_ITEMS in registers.
    return rank/(4*FILTER_ITEMS)+(rank%(4*FILTER_ITEMS))*256;
}
KERNEL WG256 void index_collect(Args a){
    auto w=filter_scratch(a,gy());
    // The exclusive prefix runs over lanes, then 256-position
    // strides within each lane, including across chunk boundaries.
    const u32 n=w.row->count;
    if(n>FILTER_CAP||n<2048)return;
    u32 base=w.offset[gx()*256+tid()];
    #pragma unroll
    for(int r=0;r<4;r++){
        u32 j=(gx()*4+r)*8192+tid();
        u32 mask=w.flags[(gx()*256+tid())*4+r];
        while(mask){
            u32 i=__builtin_ctz(mask);mask&=mask-1;
            w.ids[base++]=j+i*256;
        }
    }
}
// A half wave loads each surviving key. Add the two 16-lane
// fragments first to preserve the original 32-lane XOR tree.
template<bool Packed> DEVICE void rescore_index(Args a){
    auto w=filter_scratch(a,gy());
    const u32 t=a.n[4]+gy(), count=w.row->count;
    if(count>FILTER_CAP||count<2048)return;
    const auto src=a.at(1)+512*t,gate=a.at(2)+4*t;
    const auto seq=a.at<Sequence>(0)[0];
    const u32 lane=tid()%16;
    for(u32 i=gx()*8+tid()/16;i<count;i+=a.n[10]*8){
        const u32 j=w.ids[i];
        f4 values[2];
        if constexpr(Packed){
            if(j<seq.history){
                #pragma unroll
                for(int p=0;p<2;p++)
                    values[p]=__builtin_convertvector(a.at<IndexQuad>(11)[j*32+16*p+lane],f4);
            }else{
                const auto key=a.at(3)+(seq.start+j-seq.history)*128;
                #pragma unroll
                for(int p=0;p<2;p++){
                    #pragma unroll
                    for(int c=0;c<4;c++)values[p][c]=key[32*c+16*p+lane];
                }
            }
        }else{
            auto key=cached_index(seq,a.n[0],j,a.n[9]).key;
            #pragma unroll
            for(int p=0;p<2;p++){
                #pragma unroll
                for(int c=0;c<4;c++)values[p][c]=index_key(a.p[3],seq,j,32*c+16*p+lane,key);
            }
        }
        float z=0.f;
        #pragma unroll
        for(int h=0;h<4;h++){
            float pair[2]={};
            #pragma unroll
            for(int p=0;p<2;p++){
                #pragma unroll
                for(int c=0;c<4;c++)
                    pair[p]=fma(values[p][c],src[128*h+32*c+16*p+lane],pair[p]);
            }
            float dot=pair[0]+pair[1];
            dot+=partner<8>(dot);
            dot+=partner<4>(dot);
            dot+=partner<2>(dot);
            dot+=partner<1>(dot);
            z=fma(index_max(dot,0.f),gate[h],z);
        }
        if(!lane)w.scores[candidate_slot(i)]=ordered(z);
    }
}
KERNEL WG128 void index_rescore(Args a){rescore_index<false>(a);}
KERNEL WG128 void index_rescore_quads(Args a){rescore_index<true>(a);}


// Certify that no excluded key can beat or tie the exact 2048th.
// Include every possible tie in the compact row before selection.
KERNEL __attribute__((amdgpu_flat_work_group_size(1024,1024))) void index_certify(Args a){
    auto w=filter_scratch(a,gx());
    u32 n=w.row->count;
    if(n>FILTER_CAP||n<2048)return;
    auto dst=a.at<u32>(9)+2048*(a.n[4]+gx());
    u32 threshold=rank_cached<FILTER_ITEMS,true>(n,w.scores,dst,w.ids);
    if(!tid())w.row->certified=w.row->cutoff!=0 && threshold>w.row->cutoff;
}

// Only uncertified rows do any work here. All candidate lists have
// been consumed, so their storage can now be reused for full scores.
KERNEL WG256 void index_retry_scores(Args a){
    const u32 skip=a.n[8],start=a.n[4]+skip;
    auto w=filter_scratch(a,skip+gy());
    if(w.row->certified)return;
    Args safe={};
    safe.p[0]=a.p[0];safe.p[1]=a.p[11]+8*start;
    safe.p[2]=a.p[1]+4*512*start;safe.p[3]=a.p[2]+4*4*start;
    safe.p[4]=a.p[8];safe.p[5]=a.p[3];
    safe.n[0]=a.n[0];safe.n[1]=a.n[10];safe.n[2]=a.n[1];
    safe.p[6]=a.n[9];
    if(a.n[9])score_keys<true>(safe);
    else score_keys<false>(safe);
}
KERNEL WG256 void index_retry_choose(Args a){
    const u32 skip=a.n[8],start=a.n[4]+skip;
    auto w=filter_scratch(a,skip+gx());
    if(w.row->certified)return;
    Args safe={};
    safe.p[0]=a.p[0];safe.p[1]=a.p[11]+8*start;
    safe.p[2]=a.p[8];safe.p[3]=a.p[9]+4*2048*start;
    safe.n[0]=a.n[1];
    choose_parallel<8,32>(safe);
}
