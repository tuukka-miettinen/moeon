// Row descriptors permit independent conversations within a packed batch.
// The recurrent state is private. Attention pages are immutable when shared.
struct Sequence {
    u64 state, pages;
    u32 start, count, history, undo; // one-based first rollback record, zero during ordinary passes
};

// Short speculative trials save every intermediate token. A long
// prefill can instead save one selected token in each sequence. The
// upper halfword gives a one-based slot, the lower one a prefix length.
DEVICE int record_at(const Sequence& s,u32 offset){
    if(!s.undo || offset+1>=s.count)return -1;
    const u32 slot=s.undo>>16;
    if(slot)return offset+1==(s.undo&0xffff)?(int)slot-1:-1;
    return s.undo-1+offset;
}
struct Row { u32 sequence, offset; };
static_assert(sizeof(Sequence)==32 && sizeof(Row)==8);
constexpr int HIDDEN=3072, LATENT=768, CHANNELS=16896, VALUES=1536;
constexpr int STATE=VALUES*128, MEMORY=STATE+3*CHANNELS;
constexpr int RECORD=32*MEMORY+HIDDEN;
constexpr int PAGE=256, KV=640;

DEVICE float sum_group(float x){
    SHARED float parts[8];
    float sum=reduce32(x);
    if(!(tid()&31))parts[tid()/32]=sum;
    sync_lds();
    return reduce32((tid()&31)<8? parts[tid()&31] : 0.f);
}

KERNEL void embed(Args a){
    int i=gx()*256+tid(), t=gy();
    u32 id=a.at<u32>(1)[t];
    auto packet=a.at<u8>(0)+(id*96+(i/32))*34;
    float x=(float)*reinterpret_cast<f16 GLOBAL*>(packet)*(signed char)packet[2+(i%32)];
    float* dest=a.at(2)+t*3*HIDDEN+i;
    #pragma unroll
    for(int j=0;j<3;j++)dest[j*HIDDEN]=x;
}

// Fold the same three streams for attention and, on large routed
// batches, the shortcut. Each view has its own coefficients and RMS
// weights. The two reductions share a barrier but use separate slots.
template<int Views> DEVICE void read_views(Args a){
    int t=gx();
    auto x=a.at(0)+3*HIDDEN*t;
    float v[Views][12], sums[Views]={};
    #pragma unroll
    for(int k=0;k<12;k++){
        int i=k*256+tid();
        float p=x[i],q=x[HIDDEN+i],r=x[2*HIDDEN+i];
        #pragma unroll
        for(int j=0;j<Views;j++){
            auto w=a.at(1+3*j);
            float h=fma(r,w[2],fma(q,w[1],p*w[0]));
            v[j][k]=h;
            sums[j]=fma(h,h,sums[j]);
        }
    }
    SHARED float parts[Views][8];
    int lane=tid()&31;
    #pragma unroll
    for(int j=0;j<Views;j++){
        float sum=reduce32(sums[j]);
        if(!lane)parts[j][tid()/32]=sum;
    }
    sync_lds();
    #pragma unroll
    for(int j=0;j<Views;j++){
        float total=reduce32(lane<8?parts[j][lane]:0.f);
        float inv=invsqrt(total/HIDDEN+1e-5f);
        #pragma unroll
        for(int k=0;k<12;k++){
            int i=k*256+tid();
            a.at(3+3*j)[t*HIDDEN+i]=v[j][k]*inv*a.at(2+3*j)[i];
        }
    }
}
KERNEL void read_streams(Args a){read_views<1>(a);}
KERNEL __attribute__((amdgpu_flat_work_group_size(256,256)))
void read_pair(Args a){read_views<2>(a);}

DEVICE float mix_stream(Args a,int j,float p,float q,float r,float update){
    auto m=a.at<f16>(1)+j*3;
    float previous=fma(p,(float)m[0],fma(q,(float)m[1],r*(float)m[2]));
    return fma(a.at(2)[j],update,previous);
}

// Matrix rows index destinations. Load all sources before the in-place write.
KERNEL void write_streams(Args a){
    int i=gx()*256+tid(), t=gy();
    float* x=a.at(0)+3*HIDDEN*t+i;
    float update=a.at(3)[t*HIDDEN+i];
    if(a.p[4])update+=a.at(4)[t*HIDDEN+i];
    float p=x[0], q=x[HIDDEN], r=x[HIDDEN*2];
    #pragma unroll
    for(int j=0;j<3;j++)x[j*HIDDEN]=mix_stream(a,j,p,q,r,update);
}

// Commit the attention update in FP32, then normalize the updated
// values directly into the 16x16 half fragments consumed by panel_up34.
// One workgroup handles one token, including any final padding rows.
KERNEL __attribute__((amdgpu_flat_work_group_size(256,256)))
void write_ffn_panel(Args a){
    int t=gx();
    auto panel=a.at<f16>(6)+(t/16)*HIDDEN*16+(t%16)*16;
    float v[12],sum=0;
    bool valid=t<a.n[0];
    if(valid){
        auto x=a.at(0)+3*HIDDEN*t;
        auto w=a.at(4);
        #pragma unroll
        for(int k=0;k<12;k++){
            int i=k*256+tid();
            float update=a.at(3)[t*HIDDEN+i];
            float p=x[i],q=x[HIDDEN+i],r=x[2*HIDDEN+i];
            float out[3];
            #pragma unroll
            for(int j=0;j<3;j++){
                out[j]=mix_stream(a,j,p,q,r,update);
                x[j*HIDDEN+i]=out[j];
            }
            float h=fma(out[2],w[2],fma(out[1],w[1],out[0]*w[0]));
            v[k]=h;
            sum=fma(h,h,sum);
        }
    }
    float inv=invsqrt(sum_group(sum)/HIDDEN+1e-5f);
    #pragma unroll
    for(int k=0;k<12;k++){
        int i=k*256+tid();
        float y=valid?v[k]*inv*a.at(5)[i]:0.f;
        asm("" : "+v"(y)); // Preserve FP32 rounding before the half cast.
        panel[256*(i/16)+i%16]=(f16)y;
    }
}

// Sum experts in rank order so a change of residency cannot reorder additions.
template<bool Mapped> DEVICE void combine_ranks(Args a){
    int t=gx();
    float v[3], sum=0;
    #pragma unroll
    for(int k=0;k<3;k++){
        int i=tid()+256*k;
        float y=0;
        #pragma unroll
        for(int p=0;p<10;p++){
            int rank=t*10+p;
            const float GLOBAL* row;
            if constexpr(Mapped)row=global_ptr<const float>(a.at<u64>(0)[rank]);
            else row=a.at(0)+rank*LATENT;
            y=fma(row[i],a.at(1)[rank],y);
        }
        sum=fma(y,y,sum); v[k]=y;
    }
    float inv=invsqrt(sum_group(sum)/LATENT+1e-5f);
    #pragma unroll
    for(int k=0;k<3;k++){
        int i=tid()+256*k;
        a.at(3)[t*LATENT+i]=v[k]*inv*a.at(2)[i];
    }
}
KERNEL WG256 void combine(Args a){combine_ranks<false>(a);}
KERNEL WG256 void combine_mapped(Args a){combine_ranks<true>(a);}

KERNEL void gather_hidden(Args a){
    int i=gx()*256+tid(), t=gy();
    a.at(2)[t*HIDDEN+i]=a.at(0)[a.at<u32>(1)[t]*HIDDEN+i];
}
