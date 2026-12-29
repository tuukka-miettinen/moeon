#ifdef MOEON_FP32
using KvElement=float;
#else
using KvElement=f16;
#endif

// Eight MQA layers share a page table per conversation. Pages contain
// 256 positions per layer, each with a key, a value and an index key.
DEVICE KvElement GLOBAL* position(Sequence s,int layer,u32 time){
    auto pages=global_ptr<const u64>(s.pages);
    auto base=global_ptr<KvElement>(pages[time/PAGE]);
    return base+KV*(layer*PAGE+time%PAGE);
}

template<int Width> DEVICE void center(Args a){
    auto in=a.at(0)+gx()*Width;
    auto out=a.at(3)+gx()*Width;
    float sum=0;
    for(int i=tid();i<Width;i+=256)sum+=in[i];
    float mean=sum_group(sum)/Width;
    sync_lds();
    float ss=0;
    for(int i=tid();i<Width;i+=256){
        float x=in[i]-mean;
        ss=fma(x,x,ss);
    }
    float inv=invsqrt(sum_group(ss)/Width+1e-6f);
    for(int i=tid();i<Width;i+=256)
        out[i]=fma((in[i]-mean)*inv,a.at(1)[i],a.at(2)[i]);
}
KERNEL void center_index(Args a){center<128>(a);}
KERNEL void center_query(Args a){center<3072>(a);}

KERNEL void append_kv(Args a){
    int i=tid(), t=gx();
    Row r=a.at<Row>(1)[t];
    Sequence s=a.at<Sequence>(0)[r.sequence];
    auto dst=position(s,a.n[0],s.history+r.offset);
    dst[i]=(KvElement)a.at(2)[t*256+i];
    dst[256+i]=(KvElement)a.at(3)[t*256+i];
    if(i<128)dst[512+i]=(KvElement)a.at(4)[t*128+i];
}

// Fused center_index (128-wide LayerNorm) + append_kv. Keeps the exact
// FP32 rounding and 256-thread sum_group order of center<128> + append_kv.
template<bool Split> DEVICE void append_normalized(Args a){
    #pragma clang fp contract(off)
    u32 i=tid(), t=gx();
    const float GLOBAL* idx=a.at(4)+t*128;
    float x=i<128?idx[i]+0.f:0.f;
    float mean=sum_group(x)*(1.f/128.f);
    sync_lds();
    float d=i<128?x-mean:0.f;
    float ss=i<128?fma(d,d,0.f):0.f;
    float inv=invsqrt(fma(sum_group(ss),1.f/128.f,1e-6f));
    Row r=a.at<Row>(1)[t];
    Sequence s=a.at<Sequence>(0)[r.sequence];
    auto dst=position(s,a.n[0],s.history+r.offset);
    dst[i]=(KvElement)a.at(2)[t*256+i];
    dst[256+i]=(KvElement)a.at(3)[t*256+i];
    if constexpr(Split){
        // Keep only the residuals of the current batch in scratch. The
        // permanent pages above keep their original size and rounding.
        auto out=a.at<f16>(7)+512*(t+1);
        #pragma unroll
        for(int p=0;p<2;p++){
            float v=a.at(2+p)[t*256+i];
            float low=(v-(float)(f16)v)*0x1p11f;
            asm("" : "+v"(low));
            out[256*p+i]=(f16)low;
            if(t==0)a.at<f16>(7)[256*p+i]=0;
        }
    }
    if(i<128){
        float y=fma(d*inv,a.at(5)[i],a.at(6)[i]);
        asm volatile("" : "+v"(y));
        dst[512+i]=(KvElement)y;
        if constexpr(Split)a.at(4)[t*128+i]=y;
    }
}

KERNEL WG256 void append_kv_norm(Args a){append_normalized<false>(a);}
#ifndef MOEON_FP32
KERNEL WG256 void append_kv_split(Args a){append_normalized<true>(a);}
#endif

DEVICE float max_wave(float x){
    x=__builtin_fmaxf(x,partner<16>(x));
    x=__builtin_fmaxf(x,partner<8>(x));
    x=__builtin_fmaxf(x,partner<4>(x));
    x=__builtin_fmaxf(x,partner<2>(x));
    x=__builtin_fmaxf(x,partner<1>(x));
    return x;
}
DEVICE float max_group(float x){
    SHARED float parts[8];
    float top=max_wave(x);
    if(!(tid()&31))parts[tid()/32]=top;
    sync_lds();
    return max_wave((tid()&31)<8? parts[tid()&31] : -__builtin_inff());
}

KERNEL void attend(Args a){
    SHARED float score[2048];
    int h=gx(), t=gy(), lane=tid()&31;
    Row row=a.at<Row>(1)[t];
    Sequence s=a.at<Sequence>(0)[row.sequence];
    auto q=a.at(2)+(16*t+h)*256;
    int length=s.history+row.offset+1;
    int n=length>2048?2048:length;
    auto top=length>2048 ? a.at<u32>(4)+t*2048 : nullptr;
    float largest=-__builtin_inff();
    for(int j=tid()/32;j<n;j+=8){
        auto src=position(s,a.n[0],top?top[j]:j);
        float dot=0;
        #pragma unroll
        for(int i=lane;i<256;i+=32)dot=fma(q[i],(float)src[i],dot);
        float l=reduce32(dot)*0.0625f;
        largest=__builtin_fmaxf(largest,l);
        if(!lane)score[j]=l;
    }
    float hi=max_group(largest);
    float mass=0;
    for(int j=tid();j<n;j+=256){
        float e=fast_exp(score[j]-hi);
        score[j]=e;
        mass+=e;
    }
    mass=sum_group(mass);
    float out=0;
    for(int j=0;j<n;j++){
        auto src=position(s,a.n[0],top?top[j]:j);
        out=fma(score[j],(float)src[256+tid()],out);
    }
    a.at(3)[(16*t+h)*256+tid()]=out/mass;
}
