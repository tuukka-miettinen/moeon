// Decode has few queries but many keys. Split each head across 128-key
// ranges, then combine unnormalized vectors with the log-sum-exp identity.
// Different sequences in the same dispatch can have different lengths.
constexpr u32 PART=128, REDUCTION=260;
KERNEL void attend_part(Args a){
    SHARED float scores[PART];
    SHARED u64 values[PART];
    u32 t=gy(),h=gx()%16,part=gx()/16,lane=tid()&31;
    Row row=a.at<Row>(1)[t];
    Sequence s=a.at<Sequence>(0)[row.sequence];
    u32 history=s.history+row.offset+1;
    u32 n=history<2048?history:2048;
    u32 begin=part*PART;
    if(begin>=n)return;
    n=n-begin<PART?n-begin:PART;
    auto top=history>2048?a.at<u32>(4)+t*2048+begin:nullptr;
    auto q=a.at(2)+(16*t+h)*256;
    float largest=-__builtin_inff();
    for(u32 j=tid()/32;j<n;j+=8){
        auto src=position(s,a.n[0],top?top[j]:j+begin);
        float dot=0;
        #pragma unroll
        for(int i=lane;i<256;i+=32)dot=fma(q[i],(float)src[i],dot);
        float logit=reduce32(dot)*0.0625f;
        largest=__builtin_fmaxf(logit,largest);
        if(!lane){scores[j]=logit;values[j]=reinterpret_cast<u64>(src+256);}
    }
    float high=max_group(largest);
    float v=0;
    if(tid()<n){
        v=fast_exp(scores[tid()]-high);
        scores[tid()]=v;
    }
    float mass=sum_group(v);
    float y=0;
    for(u32 i=0;i<n;i++)y=fma(scores[i],(float)global_ptr<KvElement>(values[i])[tid()],y);
    float* dest=a.at(3)+((t*16+h)*16+part)*REDUCTION;
    dest[tid()]=y;
    if(!tid()){dest[256]=high;dest[257]=mass;}
}

KERNEL void attend_reduce(Args a){
    u32 t=gy(),h=gx();
    Row r=a.at<Row>(1)[t];
    Sequence s=a.at<Sequence>(0)[r.sequence];
    u32 n=(s.history+r.offset+PART)/PART;
    if(n>16)n=16;
    float* parts=a.at(2)+(16*t+h)*16*REDUCTION;
    float high=-__builtin_inff(),mass=0,y=0;
    for(u32 i=0;i<n;i++)high=__builtin_fmaxf(high,parts[i*REDUCTION+256]);
    for(u32 i=0;i<n;i++){
        float f=fast_exp(parts[i*REDUCTION+256]-high);
        mass=fma(f,parts[i*REDUCTION+257],mass);
        y=fma(f,parts[i*REDUCTION+tid()],y);
    }
    a.at(3)[(16*t+h)*256+tid()]=y/mass;
}


// When pages live in RAM, read each selected key and value over PCIe
// once. Reuse the index score arena while all head groups consume it.
KERNEL WG256 void attend_gather(Args a){
    using Block=u32 __attribute__((ext_vector_type(4)));
    constexpr u32 blocks=512*sizeof(KvElement)/sizeof(Block);
    const u32 t=gy(), j=gx()*8+wave_id();
    const Row r=a.at<Row>(1)[t];
    const auto seq=a.at<Sequence>(0)[r.sequence];
    const u32 n=seq.history+r.offset+1;
    if(j>=n)return;
    const u32 at=n>2048?a.at<u32>(2)[t*2048+j]:j;
    auto src=reinterpret_cast<const Block GLOBAL*>(position(seq,a.n[0],at));
    auto dst=a.at<Block>(3)+(t*2048+j)*blocks;
    #pragma unroll
    for(u32 i=tid()%32;i<blocks;i+=32)dst[i]=src[i];
}

// Adjacent query heads share each index lookup and each K/V read.
// All reductions keep the lane and key order of attend_part, including
// the fallback to chronological order before sparse selection begins.
template<int Heads,int Step,bool FuseReduce=false,bool Gathered=false> DEVICE void joint_heads(Args a){
    SHARED float scores[Heads][PART];
    SHARED u64 values[PART];
    constexpr u32 groups=16/Heads;
    u32 t=gy(),hp=gx()%groups,h=hp*Heads,part=gx()/groups,lane=tid()&31;
    Row row=a.at<Row>(1)[t];
    Sequence s=a.at<Sequence>(0)[row.sequence];
    u32 history=s.history+row.offset+1;
    u32 n_total=history<2048?history:2048;
    u32 begin=part*PART;
    if(begin>=n_total)return;
    u32 n=n_total-begin<PART?n_total-begin:PART;
    auto top=!Gathered&&history>2048?a.at<u32>(4)+t*2048+begin:nullptr;
    auto q=a.at(2)+(16*t+h)*256;
    float qv[Heads<=2?Heads:1][8];
    if constexpr(Heads<=2){
        #pragma unroll
        for(int u=0;u<Heads;u++){
            #pragma unroll
            for(int k=0;k<8;k++)qv[u][k]=q[u*256+k*32+lane];
        }
    }
    float largest[Heads],high[Heads],mass[Heads],y[Heads]={};
    #pragma unroll
    for(int u=0;u<Heads;++u)largest[u]=-__builtin_inff();
    // In short verification passes resolve the selected positions once
    // per workgroup. Each lane publishes one value address. The eight
    // waves reuse the same table for both the keys and the values.
    constexpr bool Stage=FuseReduce && !Gathered && Heads==2;
    if constexpr(Stage){
        if(tid()<n)values[tid()]=reinterpret_cast<u64>(position(s,a.n[0],top?top[tid()]:tid()+begin)+256);
        sync_lds();
    }
    for(u32 j=wave_id();j<n;j+=8){
        auto src=Stage?global_ptr<KvElement>(values[j])-256
                :Gathered?a.at<KvElement>(4)+(t*2048+begin+j)*512
                         :position(s,a.n[0],top?top[j]:j+begin);
        KvElement ks[8];
        #pragma unroll
        for(int k=0;k<8;k++)ks[k]=src[k*32+lane];
        float dot[Heads]={};
        #pragma unroll
        for(int k=0;k<8;k++){
            float key=(float)ks[k];
            #pragma unroll
            for(int u=0;u<Heads;u++){
                float qval=Heads<=2?qv[Heads<=2?u:0][k]:q[u*256+k*32+lane];
                dot[u]=fma(qval,key,dot[u]);
            }
        }
        #pragma unroll
        for(int u=0;u<Heads;u++){
            float logit=reduce32(dot[u])*0.0625f;
            largest[u]=__builtin_fmaxf(logit,largest[u]);
            if(!lane)scores[u][j]=logit;
        }
        if constexpr(!Stage)if(!lane)values[j]=reinterpret_cast<u64>(src+256);
    }
    // All heads publish their maxima together, then their exponent sums.
    SHARED float peaks[Heads][8],sums[Heads][8];
    #pragma unroll
    for(int u=0;u<Heads;u++){
        float peak=max_wave(largest[u]);
        if(!lane)peaks[u][wave_id()]=peak;
    }
    sync();
    #pragma unroll
    for(int u=0;u<Heads;u++){
        high[u]=max_wave(lane<8?peaks[u][lane]:-__builtin_inff());
        float v=0;
        if(tid()<n){
            v=fast_exp(scores[u][tid()]-high[u]);
            scores[u][tid()]=v;
        }
        float weight=reduce32(v);
        if(!lane)sums[u][wave_id()]=weight;
    }
    sync();
    #pragma unroll
    for(int u=0;u<Heads;u++)mass[u]=reduce32(lane<8?sums[u][lane]:0.f);
    // Group independent value loads before the dependent FP32 sums.
    u32 pos=0;
    for(;pos+Step<=n;pos+=Step){
        KvElement v[Step];
        #pragma unroll
        for(int j=0;j<Step;j++)v[j]=global_ptr<KvElement>(values[pos+j])[tid()];
        #pragma unroll
        for(int j=0;j<Step;j++){
            float fv=(float)v[j];
            #pragma unroll
            for(int u=0;u<Heads;u++)y[u]=fma(scores[u][pos+j],fv,y[u]);
        }
    }
    for(;pos<n;pos++){
        float v=(float)global_ptr<KvElement>(values[pos])[tid()];
        #pragma unroll
        for(int u=0;u<Heads;u++)y[u]=fma(scores[u][pos],v,y[u]);
    }
    #pragma unroll
    for(int u=0;u<Heads;u++){
        float* dest=a.at(3)+((t*16+h+u)*16+part)*REDUCTION;
        dest[tid()]=y[u];
        if(!tid()){dest[256]=high[u];dest[257]=mass[u];}
    }
    if constexpr(FuseReduce){
        const u32 seq_parts=(n_total+PART-1u)/PART;
        const u32 slot=t*groups+hp;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
        sync();
        SHARED u32 is_last;
        if(!tid()){
            u32 old=__scoped_atomic_fetch_add(a.at<u32>(6)+slot,1u,__ATOMIC_ACQ_REL,__MEMORY_SCOPE_DEVICE);
            is_last=(old+1u==seq_parts)?1u:0u;
        }
        sync();
        if(!is_last)return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
        if(!tid())__scoped_atomic_store_n(a.at<u32>(6)+slot,0u,__ATOMIC_RELEASE,__MEMORY_SCOPE_DEVICE);
        #pragma unroll
        for(int u=0;u<Heads;u++){
            float GLOBAL* parts=a.at(3)+(16u*t+h+u)*16u*REDUCTION;
            float hi=-__builtin_inff(), m=0.f, acc=0.f;
            for(u32 i=0;i<seq_parts;i++)hi=__builtin_fmaxf(hi,parts[i*REDUCTION+256]);
            for(u32 i=0;i<seq_parts;i++){
                float f=fast_exp(parts[i*REDUCTION+256]-hi);
                m=fma(f,parts[i*REDUCTION+257],m);
                acc=fma(f,parts[i*REDUCTION+tid()],acc);
            }
            a.at(5)[(16u*t+h+u)*256u+tid()]=acc/m;
        }
    }
}
KERNEL WG256 void attend_one(Args a){joint_heads<1,16>(a);}
KERNEL WG256 void attend_two(Args a){joint_heads<2,16>(a);}
KERNEL WG256 void attend_four(Args a){joint_heads<4,8>(a);}
KERNEL WG256 void attend_one_reduce(Args a){joint_heads<1,16,true>(a);}
KERNEL WG256 void attend_two_reduce(Args a){joint_heads<2,32,true>(a);}
KERNEL WG256 void attend_four_reduce(Args a){joint_heads<4,8,true>(a);}
KERNEL WG256 void attend_two_gathered(Args a){joint_heads<2,16,true,true>(a);}
KERNEL WG256 void attend_four_gathered(Args a){joint_heads<4,8,true,true>(a);}
