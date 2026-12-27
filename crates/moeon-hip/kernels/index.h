// Exact sparse attention index. Each score is monotonic in its unsigned
// integer representation below, including negative index projection weights.
DEVICE u32 ordered(float x){
    u32 bits=__builtin_bit_cast(u32,x==0.f?0.f:x);
    return bits ^ ((bits>>31)?0xffffffffu:0x80000000u);
}
KERNEL void index_scores(Args a){
    int t=gy(), lane=tid()&31;
    Row row=a.at<Row>(1)[t];
    Sequence seq=a.at<Sequence>(0)[row.sequence];
    u32 n=seq.history+row.offset+1;
    if(n<=2048)return;
    const float* q=a.at(2)+t*512;
    const float* gate=a.at(3)+t*4;
    for(u32 j=gx()*8+tid()/32;j<n;j+=a.n[1]*8){
        auto src=position(seq,a.n[0],j)+512;
        float d[4]={};
        #pragma unroll
        for(int i=lane;i<128;i+=32){
            float key=(float)src[i];
            #pragma unroll
            for(int h=0;h<4;h++)d[h]=fma(q[128*h+i],key,d[h]);
        }
        float value=0;
        #pragma unroll
        for(int h=0;h<4;h++)value=fma(__builtin_fmaxf(reduce32(d[h]),0.f),gate[h],value);
        if(!lane)a.at<u32>(4)[t*a.n[2]+j]=ordered(value);
    }
}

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
