// Exact sparse attention index. Each score is monotonic in its unsigned
// integer representation below, including negative index projection weights.
DEVICE u32 ordered(float x){
    u32 bits=__builtin_bit_cast(u32,x==0.f?0.f:x);
    return bits ^ ((bits>>31)?0xffffffffu:0x80000000u);
}

// Use normalized keys before the cache cast whenever the row belongs
// to the current prefill. Other rows come from the stored pages.
DEVICE float index_key(u64 current,Sequence seq,u32 row,u32 col,const KvElement GLOBAL* cached){
    if(current&&row>=seq.history)
        return global_ptr<const float>(current)[128*(seq.start+row-seq.history)+col];
    return (float)cached[col];
}

// When spilling sealed pages, retain only the 128 index columns on
// device. Preserve the bit pattern and layer/position order verbatim.
KERNEL WG128 void index_copy(Args a){
    a.at<KvElement>(1)[gx()*128+tid()]=a.at<KvElement>(0)[gx()*KV+512+tid()];
}

struct IndexSource {
    const KvElement GLOBAL* key;
    u32 stride;
};

template<bool Indexed> DEVICE IndexSource index_source(Sequence seq,u32 layer,u32 j,u64 offset){
    if constexpr(Indexed){
        const auto page=global_ptr<const u64>(seq.pages+offset)[j/PAGE];
        if(page)return {global_ptr<const KvElement>(page)+128*(layer*PAGE+j%PAGE),128};
    }
    return {position(seq,layer,j)+512,KV};
}

DEVICE IndexSource cached_index(Sequence seq,u32 layer,u32 j,u64 offset){
    return offset?index_source<true>(seq,layer,j,offset):index_source<false>(seq,layer,j,0);
}

template<bool Indexed> DEVICE void score_keys(Args a){
    int t=gy(), lane=tid()&31;
    Row row=a.at<Row>(1)[t];
    Sequence seq=a.at<Sequence>(0)[row.sequence];
    u32 n=seq.history+row.offset+1;
    if(n<=2048)return;
    const float* q=a.at(2)+t*512;
    const float* gate=a.at(3)+t*4;
    for(u32 j=gx()*8+tid()/32;j<n;j+=a.n[1]*8){
        auto src=index_source<Indexed>(seq,a.n[0],j,a.p[6]).key;
        float d[4]={};
        #pragma unroll
        for(int i=lane;i<128;i+=32){
            float key=index_key(a.p[5],seq,j,i,src);
            #pragma unroll
            for(int h=0;h<4;h++)d[h]=fma(q[128*h+i],key,d[h]);
        }
        float value=0;
        #pragma unroll
        for(int h=0;h<4;h++)value=fma(__builtin_fmaxf(reduce32(d[h]),0.f),gate[h],value);
        if(!lane)a.at<u32>(4)[t*a.n[2]+j]=ordered(value);
    }
}
KERNEL void index_scores(Args a){score_keys<false>(a);}
KERNEL void index_scores_live(Args a){score_keys<true>(a);}

// One workgroup per query. Narrow the threshold one byte at a time.
// The final pass emits all scores above it, then fills remaining slots
// from ties in a deterministic lane order. No out-of-range padded keys.
KERNEL void index_choose(Args a){
    SHARED u32 count[256], prefix, remaining;
    int t=gx();
    Row r=a.at<Row>(1)[t];
    Sequence s=a.at<Sequence>(0)[r.sequence];
    u32 n=s.history+r.offset+1;
    if(n<=2048)return;
    auto keys=a.at<u32>(2)+t*a.n[0];
    auto dst=a.at<u32>(3)+2048*t;
    if(!tid()){prefix=0;remaining=2048;}
    u32 mask=0;
    for(int shift=24;shift>=0;shift-=8){
        count[tid()]=0;
        sync();
        u32 seek=prefix;
        for(u32 j=tid();j<n;j+=256){
            u32 v=keys[j];
            if((v&mask)==seek)
                __atomic_fetch_add(count+((v>>shift)&255),1u,__ATOMIC_RELAXED);
        }
        sync();
        if(!tid()){
            u32 need=remaining;
            for(int b=255;b>=0;b--){
                u32 k=count[b];
                if(k>=need){
                    prefix=seek|((u32)b<<shift);
                    remaining=need;break;
                }
                need-=k;
            }
        }
        mask|=255u<<shift;
        sync();
    }
    u32 better=0, equal=0, threshold=prefix;
    for(u32 j=tid();j<n;j+=256){
        better+=keys[j]>threshold;
        equal+=keys[j]==threshold;
    }
    // A lane visits at most 4096 elements at the model's 1M limit.
    count[tid()]=better+(equal<<16);
    sync();
    u32 base=0, tie=2048-remaining;
    for(int i=0;i<tid();i++){
        base+=count[i]&0xffff;
        tie+=count[i]>>16;
    }
    for(u32 j=tid();j<n;j+=256){
        if(keys[j]>threshold)dst[base++]=j;
        else if(keys[j]==threshold && tie<2048)dst[tie++]=j;
    }
}

// Exclusive prefix for the first 256 threads. All waves participate in
// the barrier and need a word in sums. Only the first eight contribute
// to the result. Synchronize before reusing sums.
DEVICE u32 earlier(u32 input,u32* sums){
    u32 lane=tid()%32, wave=tid()/32, value=input;
    #pragma unroll
    for(int gap=1;gap<32;gap*=2){
        u32 prev=__builtin_amdgcn_ds_bpermute(((lane-gap)&31)*4,value);
        if(lane>=gap)value+=prev;
    }
    if(lane==31)sums[wave]=value;
    sync_lds();
    u32 out=value-input;
    #pragma unroll
    for(int i=0;i<8;i++)if(i<wave)out+=sums[i];
    return out;
}

// Batch independent memory reads before processing a bank of scores.
template<int Banks, int Depth=1> DEVICE void choose_parallel(Args a) {
    SHARED u32 count[Banks][256], prefix, remaining, sums[8], ties[8];
    u32 t=gx();
    Row r=a.at<Row>(1)[t];
    Sequence s=a.at<Sequence>(0)[r.sequence];
    u32 n=s.history+r.offset+1;
    if(n<=2048)return;
    const auto keys=a.at<u32>(2)+t*a.n[0];
    auto dst=a.at<u32>(3)+2048*t;
    if(!tid()){prefix=0;remaining=2048;}
    u32 mask=0;
    for(int shift=24;shift>=0;shift-=8){
        #pragma unroll
        for(int bank=0;bank<Banks;bank++)count[bank][tid()]=0;
        sync_lds();
        u32 seek=prefix, need=remaining;
        u32 j=tid();
        for(;j+(Depth-1)*256<n;j+=Depth*256){
            u32 v[Depth];
            #pragma unroll
            for(int i=0;i<Depth;i++)v[i]=keys[j+256*i];
            #pragma unroll
            for(int i=0;i<Depth;i++){
                if((v[i]&mask)==seek)
                    __atomic_fetch_add(count[(tid()/32)%Banks]+((v[i]>>shift)&255),1u,__ATOMIC_RELAXED);
            }
        }
        for(;j<n;j+=256){
            u32 v=keys[j];
            if((v&mask)==seek)
                __atomic_fetch_add(count[(tid()/32)%Banks]+((v>>shift)&255),1u,__ATOMIC_RELAXED);
        }
        sync_lds();
        u32 bin=255-tid(), total=0;
        #pragma unroll
        for(int bank=0;bank<Banks;bank++)total+=count[bank][bin];
        u32 higher=earlier(total,sums);
        if(higher<need && higher+total>=need){
            prefix=seek|(bin<<shift);
            remaining=need-higher;
        }
        mask|=255u<<shift;
        sync_lds();
    }
    // Reproduce the reference lane order, including ties.
    u32 better=0, equal=0, threshold=prefix, j=tid();
    for(;j+(Depth-1)*256<n;j+=Depth*256){
        #pragma unroll
        for(int i=0;i<Depth;i++){
            u32 v=keys[j+256*i];better+=v>threshold;equal+=v==threshold;
        }
    }
    for(;j<n;j+=256){
        u32 v=keys[j]; better+=v>threshold; equal+=v==threshold;
    }
    u32 base=earlier(better,sums);
    u32 tie=2048-remaining+earlier(equal,ties);
    j=tid();
    for(;j+(Depth-1)*256<n;j+=Depth*256){
        u32 v[Depth];
        #pragma unroll
        for(int i=0;i<Depth;i++)v[i]=keys[j+256*i];
        #pragma unroll
        for(int i=0;i<Depth;i++){
            if(v[i]>threshold)dst[base++]=j+256*i;
            else if(v[i]==threshold && tie<2048)dst[tie++]=j+256*i;
        }
    }
    for(;j<n;j+=256){
        if(keys[j]>threshold)dst[base++]=j;
        else if(keys[j]==threshold && tie<2048)dst[tie++]=j;
    }
}
KERNEL void index_scan(Args a){choose_parallel<1>(a);}
KERNEL void index_banks(Args a){choose_parallel<8>(a);}
KERNEL void index_bank8(Args a){choose_parallel<8,8>(a);}
KERNEL void index_bank32(Args a){choose_parallel<8,32>(a);}

// Narrow the exact score threshold across independent parts of one query.
// Use [threshold, needed, parts * 256 words] per query. Each
// workgroup covers 32 strides of 256 scores. At most 4,096 scores
// can belong to a given lane across all parts of a 1M-token row.
// Packed 16-bit counts and per-lane scans therefore preserve the
// exact order of index_choose even if every score is equal.
template<int Stage> DEVICE void index_parts(Args a){
    constexpr int Depth=32;
    SHARED u32 counts[8][256];
    const u32 t=gy(), g=gx(), col=tid(), length=a.n[0], pieces=a.n[1];
    const Row r=a.at<Row>(1)[t];
    const auto s=a.at<Sequence>(0)[r.sequence];
    const u32 n=s.history+r.offset+1;
    const auto keys=a.at<u32>(2)+(u64)t*length;
    auto dst=a.at<u32>(3)+(u64)t*2048;
    auto aux=a.at<u32>(4)+(u64)t*(2+pieces*256);
    auto local=aux+2+256*g;
    const u32 first=col+g*256*Depth;
    if(n<=2048)return;
    const u32 round=a.n[2];
    const u32 threshold=(Stage==0&&round==0)?0:aux[0];
    if constexpr(Stage==0){
        #pragma unroll
        for(int bank=0;bank<8;bank++)counts[bank][col]=0;
        sync_lds();
    }
    const u32 shift=24-8*round;
    const u32 mask=round==0?0:~0u<<(32-8*round);
    u32 better=0,equal=0;
    if constexpr(Stage==2){
        const u32 off=local[col];
        better=off&65535;equal=off>>16;
    }
    #pragma unroll
    for(int i=0;i<Depth;i++){
        const u32 j=first+i*256;
        if(j>=n)continue;
        const u32 v=keys[j];
        if constexpr(Stage==0){
            if((v&mask)==threshold)__atomic_fetch_add(counts[wave_id()]+((v>>shift)&255),1u,__ATOMIC_RELAXED);
        }else if constexpr(Stage==1){
            better+=v>threshold;equal+=v==threshold;
        }else{
            if(v>threshold)dst[better++]=j;
            else if(v==threshold && equal<2048)dst[equal++]=j;
        }
    }
    if constexpr(Stage==0){
        sync_lds();
        u32 total=0;
        #pragma unroll
        for(int i=0;i<8;i++)total+=counts[i][col];
        local[col]=total;
    }else if constexpr(Stage==1)local[col]=better|(equal<<16);
}
template<bool Offsets> DEVICE void index_merge(Args a){
    SHARED u32 sums[8],ties[8];
    const u32 t=gx(), pieces=a.n[1], round=a.n[2], col=tid();
    const Row r=a.at<Row>(1)[t];
    const auto s=a.at<Sequence>(0)[r.sequence];
    if(s.history+r.offset+1<=2048)return;
    auto aux=a.at<u32>(4)+(u64)t*(2+pieces*256);
    auto p=aux+2+(Offsets?col:255-col);
    const u32 need=(!Offsets && round==0)?2048:aux[1];
    u32 total=0;
    #pragma unroll 8
    for(u32 g=0;g<pieces;g++)total+=p[256*g];
    if constexpr(!Offsets){
        const u32 threshold=round==0?0:aux[0];
        // All waves must finish reading the old global header.
        sync();
        u32 before=earlier(total,sums);
        if(before<need && before+total>=need){
            aux[0]=threshold|((255-col)<<(24-8*round));
            aux[1]=need-before;
        }
    }else{
        // Scan across lanes, then within each lane in part order.
        u32 base=earlier(total&65535,sums);
        u32 tie=2048-need+earlier(total>>16,ties);
        #pragma unroll 8
        for(u32 g=0;g<pieces;g++){
            const u32 here=p[256*g];
            p[256*g]=base|((tie<2048?tie:2048)<<16);
            base+=here&65535;
            tie+=here>>16;
        }
    }
}

KERNEL WG256 void index_long_bins(Args a){index_parts<0>(a);}
KERNEL WG256 void index_long_threshold(Args a){index_merge<false>(a);}
KERNEL WG256 void index_long_counts(Args a){index_parts<1>(a);}
KERNEL WG256 void index_long_offsets(Args a){index_merge<true>(a);}
KERNEL WG256 void index_long_emit(Args a){index_parts<2>(a);}

// Exclusive prefix over 256 columns. DPP shifts stay within each group
// of 16 lanes. Lane 15 supplies the carry to the upper half of the wave.
// Only the first 8 waves publish totals. During emission all four sets
// of 256 threads have the same column counts and can reuse those totals.
DEVICE u32 cached_prefix(u32 input,u32* sums){
    const u32 lane=tid()%32, wave=tid()/32;
    u32 value=input;
    value+=__builtin_amdgcn_update_dpp(0,(int)value,0x111,15,15,true);
    value+=__builtin_amdgcn_update_dpp(0,(int)value,0x112,15,15,true);
    value+=__builtin_amdgcn_update_dpp(0,(int)value,0x114,15,15,true);
    value+=__builtin_amdgcn_update_dpp(0,(int)value,0x118,15,15,true);
    u32 carry=__builtin_amdgcn_readlane(value,15);
    if(lane>=16)value+=carry;
    if(lane==31 && wave<8)sums[wave]=value;
    sync_lds();
    u32 out=value-input;
    #pragma unroll
    for(u32 i=0;i<8;i++)if(i<wave%8)out+=sums[i];
    return out;
}

// Keep one query in registers for all four radix passes and emission.
// Split each reference lane's strided walk into four consecutive pieces.
// The score stride can be larger than the live range of this stripe.
// For a prefiltered row, keys are already arranged in reference
// visitation order, transposed into 256-wide stripes. Return the
// threshold as well as the positions so the caller can check omissions.
template<int Items,bool Filtered=false,int Banks=8>
DEVICE u32 rank_cached(u32 n,const u32 GLOBAL* keys,u32 GLOBAL* dst,
                       const u32 GLOBAL* ids=nullptr){
    static_assert(Items<=64);
    static_assert(Banks==8 || Banks==16 || Banks==32);
    // Nearby ordered scores often share their leading byte. Give adjacent
    // lanes separate histograms and offset each row by a word in LDS.
    // The shortest and filtered variants retain the smaller histogram.
    constexpr bool striped=Banks>8;
    SHARED u32 count[Banks][256+striped], prefix, remaining, matches, sums[8];
    const u32 bucket=striped?tid()%Banks:(tid()/32)%Banks;
    const u32 col=tid()%256, part=tid()/256;
    const u32 first=col+256*part*Items;
    const u32 rank=Filtered?(col*4+part)*Items:first;
    constexpr u32 step=Filtered?1:256;
    u32 v[Items];
    #pragma unroll
    for(int i=0;i<Items;i++){
        v[i]=rank+step*i<n?keys[first+256*i]:0;
    }
    if(!tid()){prefix=0;remaining=2048;}
    u32 mask=0;
    #pragma unroll 1
    for(int shift=24;shift>=0;shift-=8){
        #pragma unroll
        for(int bank=0;bank<Banks;bank+=4)count[part+bank][col]=0;
        sync_lds();
        u32 seek=prefix, need=remaining;
        #pragma unroll
        for(int i=0;i<Items;i++){
            if((v[i]&mask)==seek && rank+step*i<n)
                __atomic_fetch_add(count[bucket]+((v[i]>>shift)&255),1u,__ATOMIC_RELAXED);
        }
        sync_lds();
        u32 bin=255-col,total=0;
        if(!part){
            #pragma unroll
            for(int bank=0;bank<Banks;bank++)total+=count[bank][bin];
        }
        u32 higher=cached_prefix(total,sums);
        if(higher<need && higher+total>=need){
            prefix=seek|(bin<<shift);
            remaining=need-higher;
            if constexpr(!Filtered)matches=total;
        }
        mask|=255u<<shift;
        sync_lds();
        // A unique prefix identifies the cutoff key. No lower byte can
        // change its rank. The filtered path must return the full score
        // to certify omitted keys, so it always finishes all four bytes.
        if constexpr(!Filtered)if(shift && matches==1)break;
    }
    // At most 2,047 keys beat the threshold. An exclusive prefix for
    // any live key has at most 65,535 ties, even on an all-equal row.
    u32 threshold=prefix,counts=0;
    #pragma unroll
    for(int i=0;i<Items;i++){
        if constexpr(!Filtered)v[i]&=mask;
        counts+=(v[i]>threshold)+((v[i]==threshold && rank+step*i<n)<<16);
    }
    count[part][col]=counts;
    sync_lds();
    u32 total=0,local=0;
    #pragma unroll
    for(int i=0;i<4;i++){
        u32 c=count[i][col];
        total+=c;
        if(i<part)local+=c;
    }
    u32 before=cached_prefix(total,sums)+local;
    u32 base=before&65535, tie=2048-remaining+(before>>16);
    #pragma unroll
    for(int i=0;i<Items;i++){
        u32 j=rank+step*i;
        if(v[i]>threshold)dst[base++]=Filtered?ids[j]:j;
        else if(v[i]==threshold && tie<2048 && j<n)dst[tie++]=Filtered?ids[j]:j;
    }
    return threshold;
}

template<int Items,int Banks=8> DEVICE void choose_cached(Args a){
    const u32 t=gx();
    Row r=a.at<Row>(1)[t];
    Sequence s=a.at<Sequence>(0)[r.sequence];
    const u32 n=s.history+r.offset+1;
    if(n<=2048)return;
    const auto keys=a.at<u32>(2)+t*a.n[0];
    auto dst=a.at<u32>(3)+2048*t;
    rank_cached<Items,false,Banks>(n,keys,dst);
}
KERNEL __attribute__((amdgpu_flat_work_group_size(1024,1024)))
void index_cached4(Args a){choose_cached<4>(a);}
KERNEL __attribute__((amdgpu_flat_work_group_size(1024,1024)))
void index_cached5(Args a){choose_cached<5,16>(a);}
KERNEL __attribute__((amdgpu_flat_work_group_size(1024,1024)))
void index_cached8(Args a){choose_cached<8,16>(a);}
KERNEL __attribute__((amdgpu_flat_work_group_size(1024,1024)))
void index_cached12(Args a){choose_cached<12,16>(a);}
KERNEL __attribute__((amdgpu_flat_work_group_size(1024,1024)))
void index_cached16(Args a){choose_cached<16,16>(a);}
KERNEL __attribute__((amdgpu_flat_work_group_size(1024,1024)))
void index_cached18(Args a){choose_cached<18,16>(a);}
KERNEL __attribute__((amdgpu_flat_work_group_size(1024,1024)))
void index_cached24(Args a){choose_cached<24,16>(a);}
KERNEL __attribute__((amdgpu_flat_work_group_size(1024,1024)))
void index_cached32(Args a){choose_cached<32,32>(a);}
KERNEL __attribute__((amdgpu_flat_work_group_size(1024,1024)))
void index_cached64(Args a){choose_cached<64,32>(a);}

// Adjacent queries in one sequence read the same historical index
// keys. Keep the four heads and the original FP32 accumulation order.
template<int Rows> DEVICE void many_scores(Args a){
    int first=gy()*Rows, lane=tid()%32;
    auto row=a.at<Row>(1)[first];
    Sequence seq=a.at<Sequence>(0)[row.sequence];
    u32 start=seq.history+row.offset+1;
    u32 count=a.n[3]-first<Rows?a.n[3]-first:Rows;
    u32 limit=start+count-1;
    if(limit<=2048)return;
    for(u32 j=gx()*8+tid()/32;j<limit;j+=a.n[1]*8){
        const auto src=position(seq,a.n[0],j)+512;
        float keys[4];
        #pragma unroll
        for(int k=0;k<4;k++)keys[k]=(float)src[32*k+lane];
        #pragma unroll
        for(int r=0;r<Rows;r++){
            if(r<count && start+r>2048 && j<start+r){
                int t=first+r;
                auto q=a.at(2)+t*512;
                auto gate=a.at(3)+t*4;
                float value=0;
                #pragma unroll
                for(int h=0;h<4;h++){
                    float dot=0;
                    #pragma unroll
                    for(int k=0;k<4;k++)dot=fma(q[128*h+32*k+lane],keys[k],dot);
                    value=fma(__builtin_fmaxf(reduce32(dot),0.f),gate[h],value);
                }
                if(!lane)a.at<u32>(4)[t*a.n[2]+j]=ordered(value);
            }
        }
    }
}
KERNEL void index_two(Args a){many_scores<2>(a);}
KERNEL void index_four(Args a){many_scores<4>(a);}

// Reuse each FP32 query across consecutive history keys. The wave
// still owns the same four components of each lane-local dot product.
// Only the final group of keys can cross a per-row causal boundary.
template<int Rows, int Keys, bool Indexed=false> DEVICE void key_block(Args a){
    static_assert(PAGE % Keys == 0, "a key group must stay on the same page");
    u32 first=gy()*Rows, lane=tid()%32;
    auto row=a.at<Row>(1)[first];
    Sequence seq=a.at<Sequence>(0)[row.sequence];
    u32 start=seq.history+row.offset+1;
    u32 count=a.n[3]-first<Rows?a.n[3]-first:Rows;
    u32 limit=start+count-1;
    if(limit<=2048)return;
    for(u32 j=(gx()*8+tid()/32)*Keys;j<limit;j+=a.n[1]*(Keys*8)){
        float keys[Keys][4];
        auto src=index_source<Indexed>(seq,a.n[0],j,a.p[6]);
        #pragma unroll
        for(int p=0;p<Keys;p++){
            #pragma unroll
            for(int k=0;k<4;k++)
                keys[p][k]=j+p<limit?index_key(a.p[5],seq,j+p,32*k+lane,src.key+p*src.stride):0.f;
        }
        #pragma unroll
        for(int r=0;r<Rows;r++){
            if(r<count && start+r>2048 && j<start+r){
                u32 t=first+r;
                auto q=a.at(2)+t*512;
                auto gate=a.at(3)+t*4;
                float values[Keys]={};
                #pragma unroll
                for(int h=0;h<4;h++){
                    float v[4];
                    #pragma unroll
                    for(int k=0;k<4;k++)v[k]=q[128*h+32*k+lane];
                    #pragma unroll
                    for(int p=0;p<Keys;p++){
                        float dot=0;
                        #pragma unroll
                        for(int k=0;k<4;k++)dot=fma(v[k],keys[p][k],dot);
                        values[p]=fma(__builtin_fmaxf(reduce32(dot),0.f),gate[h],values[p]);
                    }
                }
                if(!lane) {
                    #pragma unroll
                    for(int p=0;p<Keys;p++)if(j+p<start+r)a.at<u32>(4)[t*a.n[2]+j+p]=ordered(values[p]);
                }
            }
        }
    }
}
KERNEL void index_pair_keys(Args a){key_block<12,2>(a);}
KERNEL void index_pair_live(Args a){key_block<12,2,true>(a);}

// Small decode passes read cached keys only. Reuse each query for
// consecutive keys and each key across rows of a single conversation.
// An 8- or 16-lane group evaluates the same 32 independent partial
// sums as score_keys. Move the first XOR steps into registers.
template<int Rows,int Keys,int Lanes> DEVICE void decode_scores(Args a){
    static_assert(Lanes==8||Lanes==16);
    static_assert(PAGE%Keys==0);
    constexpr int Parts=32/Lanes;
    const u32 first=gy()*Rows, lane=tid()%Lanes;
    auto row=a.at<Row>(1)[first];
    auto seq=a.at<Sequence>(0)[row.sequence];
    u32 start=seq.history+row.offset+1;
    u32 count=a.n[3]-first<Rows?a.n[3]-first:Rows;
    u32 end=start+count-1;
    u32 base=(gx()*(128/Lanes)+tid()/Lanes)*Keys;
    if(end<=2048||base>=end)return;

    auto src=cached_index(seq,a.n[0],base,a.p[6]);
    float keys[Keys][Parts][4];
    #pragma unroll
    for(int j=0;j<Keys;j++){
        // Duplicate a valid key in padding lanes. Never read a future
        // location, including the uninitialized tail of the last page.
        u32 offset=base+j<end?j*src.stride:0;
        #pragma unroll
        for(int p=0;p<Parts;p++){
            #pragma unroll
            for(int i=0;i<4;i++)keys[j][p][i]=src.key[offset+32*i+p*Lanes+lane];
        }
    }

    #pragma clang loop unroll(disable)
    for(u32 r=0;r<count;r++){
        if(start+r<=2048||base>=start+r)continue;
        float values[Keys]={};
        auto q=a.at(2)+(first+r)*512;
        auto gate=a.at(3)+(first+r)*4;
        #pragma unroll
        for(int h=0;h<4;h++){
            float v[Parts][4];
            #pragma unroll
            for(int p=0;p<Parts;p++){
                #pragma unroll
                for(int i=0;i<4;i++)v[p][i]=q[h*128+i*32+p*Lanes+lane];
            }
            #pragma unroll
            for(int j=0;j<Keys;j++){
                float dots[Parts]={};
                #pragma unroll
                for(int p=0;p<Parts;p++){
                    #pragma unroll
                    for(int i=0;i<4;i++)dots[p]=fma(v[p][i],keys[j][p][i],dots[p]);
                }
                float dot;
                if constexpr(Parts==4){
                    dot=(dots[0]+dots[2])+(dots[1]+dots[3]);
                }else{
                    dot=dots[0]+dots[1];
                    dot+=partner<8>(dot);
                }
                dot+=partner<4>(dot);
                dot+=partner<2>(dot);
                dot+=partner<1>(dot);
                values[j]=fma(__builtin_fmaxf(dot,0.f),gate[h],values[j]);
            }
        }
        if(lane<Keys&&base+lane<start+r)
            a.at<u32>(4)[(first+r)*a.n[2]+base+lane]=ordered(values[lane]);
    }
}
KERNEL WG128 void index_decode(Args a){decode_scores<1,4,16>(a);}
KERNEL WG128 void index_verify(Args a){decode_scores<16,4,8>(a);}


// Pack the same four components that each lane of index_scores
// accumulates in order. Fresh FP32 keys and cached keys share a layout.
// With long histories, leave the old keys at their stored precision
// and put the current FP32 keys in a separate buffer. Neither path
// changes which values are used to compute any score.
using IndexQuad=KvElement __attribute__((ext_vector_type(4)));
template<bool Compact,bool Indexed=false> DEVICE void pack_index(Args a){
    const u32 c=tid()%32,t=gx()*8+tid()/32;
    if(t<a.n[1]){
        const auto src=a.at(1)+t*512;
        #pragma unroll
        for(u32 h=0;h<4;h++){
            f4 v;
            #pragma unroll
            for(int i=0;i<4;i++)v[i]=src[h*128+i*32+c];
            a.at<f4>(2)[t*128+h*32+c]=v;
        }
    }
    if(t<a.n[2]){
        auto seq=a.at<Sequence>(0)[0];
        auto src=index_source<Indexed>(seq,a.n[0],t,a.p[6]).key;
        if constexpr(Compact){
            if(t<seq.history){
                IndexQuad v;
                #pragma unroll
                for(int i=0;i<4;i++)v[i]=src[i*32+c];
                a.at<IndexQuad>(3)[t*32+c]=v;
                return;
            }
        }
        f4 v;
        #pragma unroll
        for(int i=0;i<4;i++)v[i]=index_key(a.p[4],seq,t,i*32+c,src);
        if constexpr(Compact)a.at<f4>(5)[(t-seq.history)*32+c]=v;
        else a.at<f4>(3)[t*32+c]=v;
    }
}
KERNEL void index_pack(Args a){pack_index<false>(a);}
KERNEL void index_pack_compact(Args a){pack_index<true>(a);}
KERNEL void index_pack_compact_live(Args a){pack_index<true,true>(a);}

// Each group of eight lanes reuses three keys across ten queries.
// a.n[0] includes any rows preceding this stripe in the same prompt.
template<bool Compact> DEVICE void packed_scores(Args a){
    constexpr int Rows=10, Keys=3, Threads=128;
    const u32 first=gy()*Rows, lane=tid()%8;
    const u32 start=a.n[0]+first+1;
    const u32 count=a.n[1]-first<Rows?a.n[1]-first:Rows;
    const u32 limit=start+count-1;
    const u32 j=((gx()*Threads+tid())/8)*Keys;
    if(limit<=2048||j>=limit)return;
    f4 keys[Keys][4];
    #pragma unroll
    for(int p=0;p<Keys;p++){
        const u32 at=j+p<limit?j+p:j;
        #pragma unroll
        for(int g=0;g<4;g++){
            const u32 c=g*8+lane;
            if constexpr(Compact){
                // a.n[3] is the history before the first stripe.
                keys[p][g]=at<a.n[3]
                    ? __builtin_convertvector(a.at<IndexQuad>(1)[at*32+c],f4)
                    : a.at<f4>(4)[(at-a.n[3])*32+c];
            }else keys[p][g]=a.at<f4>(1)[at*32+c];
        }
    }
    #pragma unroll
    for(int r=0;r<Rows;r++){
        if(r<count && start+r>2048 && j<start+r){
            u32 t=first+r;
            auto gate=a.at(2)+t*4;
            float values[Keys]={};
            #pragma unroll
            for(int h=0;h<4;h++){
                f4 v[4];
                #pragma unroll
                for(int g=0;g<4;g++)v[g]=a.at<f4>(0)[t*128+h*32+g*8+lane];
                #pragma unroll
                for(int p=0;p<Keys;p++){
                    float dot[4]={};
                    #pragma unroll
                    for(int k=0;k<4;k++){
                        #pragma unroll
                        for(int g=0;g<4;g++)dot[g]=fma(v[g][k],keys[p][g][k],dot[g]);
                    }
                    // Match the XOR-16 and XOR-8 steps locally, then
                    // finish the same tree within each eight-lane group.
                    float z=(dot[0]+dot[2])+(dot[1]+dot[3]);
                    z+=partner<4>(z);
                    z+=partner<2>(z);
                    z+=partner<1>(z);
                    values[p]=fma(__builtin_fmaxf(z,0.f),gate[h],values[p]);
                }
            }
            if(!lane) {
                #pragma unroll
                for(int p=0;p<Keys;p++)if(j+p<start+r)a.at<u32>(3)[t*a.n[2]+j+p]=ordered(values[p]);
            }
        }
    }
}
KERNEL WG128 void index_packed(Args a){packed_scores<false>(a);}
KERNEL WG128 void index_packed_compact(Args a){packed_scores<true>(a);}
