// Row descriptors permit independent conversations within a packed batch.
// The recurrent state is private. Attention pages are immutable when shared.
struct Sequence {
    u64 state, pages;
    u32 start, count, history, undo; // one-based first rollback record, zero during ordinary passes
};

// Short speculative trials save every intermediate token. A long
// prefill saves a prefix length in the low halfword. The high halfword
// is a one-based slot (1..8), or a second, later cut (>8) for one lane.
// A pair always owns the first two slots of the same rollback buffer.
DEVICE int record_at(const Sequence& s,u32 offset){
    if(!s.undo || offset+1>=s.count)return -1;
    const u32 slot=s.undo>>16;
    if(slot>8)return offset+1==(s.undo&0xffff)?0:(offset+1==slot?1:-1);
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
template<int Views> DEVICE void read_views(Args a,int t=gx()){
    const float GLOBAL* __restrict__ x=a.at(0)+3*HIDDEN*t;
    float rw[Views][3];
    #pragma unroll
    for(int j=0;j<Views;j++){
        auto w=a.at(1+3*j);
        rw[j][0]=w[0]; rw[j][1]=w[1]; rw[j][2]=w[2];
    }
    float v[Views][12], sums[Views]={};
    #pragma unroll
    for(int k=0;k<12;k++){
        const int i=k*256+tid();
        float p=x[i],q=x[HIDDEN+i],r=x[2*HIDDEN+i];
        #pragma unroll
        for(int j=0;j<Views;j++){
            float h=fma(r,rw[j][2],fma(q,rw[j][1],p*rw[j][0]));
            v[j][k]=h;
            sums[j]=fma(h,h,sums[j]);
        }
    }
    SHARED float parts[Views][8];
    const int lane=tid()&31;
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
        const float GLOBAL* __restrict__ norm=a.at(2+3*j);
        float GLOBAL* __restrict__ dst=a.at(3+3*j)+t*HIDDEN;
        #pragma unroll
        for(int k=0;k<12;k++){
            const int i=k*256+tid();
            dst[i]=v[j][k]*inv*norm[i];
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

// Commit an FP32 update into the residual streams and immediately normalize
// one or two views for the following sublayer or layer. Each workgroup owns
// one token t and reads all 12 chunks of update/extra before sync_lds(),
// allowing destinations to safely alias update or extra (e.g. b.y/scratch.x).
template<int Views> DEVICE void write_read_views(Args a){
    const int t=gx();
    float GLOBAL* __restrict__ x=a.at(0)+3*HIDDEN*t;
    const auto upd=a.at(3)+t*HIDDEN;
    const float GLOBAL* extra=a.p[4]?a.at(4)+t*HIDDEN:nullptr;
    float m[3][3], wc[3], rw[Views][3];
    #pragma unroll
    for(int j=0;j<3;j++){
        auto mp=a.at<f16>(1)+j*3;
        m[j][0]=(float)mp[0]; m[j][1]=(float)mp[1]; m[j][2]=(float)mp[2];
        wc[j]=a.at(2)[j];
    }
    #pragma unroll
    for(int j=0;j<Views;j++){
        auto wp=a.at(5+3*j);
        rw[j][0]=wp[0]; rw[j][1]=wp[1]; rw[j][2]=wp[2];
    }
    float v[Views][12], sums[Views]={};
    #pragma unroll
    for(int k=0;k<12;k++){
        const int i=k*256+tid();
        float update=upd[i];
        if(extra)update+=extra[i];
        float p=x[i], q=x[HIDDEN+i], r=x[2*HIDDEN+i];
        float out[3];
        #pragma unroll
        for(int j=0;j<3;j++){
            float previous=fma(p,m[j][0],fma(q,m[j][1],r*m[j][2]));
            out[j]=fma(wc[j],update,previous);
            x[j*HIDDEN+i]=out[j];
        }
        #pragma unroll
        for(int j=0;j<Views;j++){
            float h=fma(out[2],rw[j][2],fma(out[1],rw[j][1],out[0]*rw[j][0]));
            v[j][k]=h;
            sums[j]=fma(h,h,sums[j]);
        }
    }
    SHARED float parts[Views][8];
    const int lane=tid()&31;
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
        const float GLOBAL* __restrict__ norm=a.at(6+3*j);
        auto dst=a.at(7+3*j)+t*HIDDEN;
        float nw[12];
        #pragma unroll
        for(int k=0;k<12;k++)nw[k]=norm[k*256+tid()];
        #pragma unroll
        for(int k=0;k<12;k++){
            const int i=k*256+tid();
            dst[i]=v[j][k]*inv*nw[k];
        }
    }
}
KERNEL WG256 void write_read(Args a){write_read_views<1>(a);}
KERNEL WG256 void write_read_pair(Args a){write_read_views<2>(a);}

// Store one scalar in the exact panel_split_x layout. Within each
// 32-column packet, the two 16x16 high halves precede both tails.
DEVICE void store_split(f16 GLOBAL* panel,u32 t,u32 col,u32 width,float y){
    const u32 fragment=(t/16)*width*2+(col/32)*64+((col/16)&1)*16+(t&15);
    const u32 pos=16*fragment+(col&15);
    asm("" : "+v"(y)); // Materialize the FP32 result before both casts.
    f16 hi=(f16)y;
    float tail=(y-(float)hi)*0x1p11f;
    asm("" : "+v"(tail));
    panel[pos]=hi;
    panel[pos+512]=(f16)tail;
}

// Commit the attention update in FP32, then normalize the updated
// values directly into the 16x16 half fragments used by the FFN.
// One workgroup handles one token, including any final padding rows.
template<bool Split> DEVICE void write_panel(Args a){
    const int t=gx();
    f16 GLOBAL* __restrict__ panel=a.at<f16>(6);
    float v[12],sum=0;
    const bool valid=t<a.n[0];
    if(valid){
        float GLOBAL* __restrict__ x=a.at(0)+3*HIDDEN*t;
        const float GLOBAL* __restrict__ upd=a.at(3)+t*HIDDEN;
        float m[3][3], wc[3], rw[3];
        #pragma unroll
        for(int j=0;j<3;j++){
            auto mp=a.at<f16>(1)+j*3;
            m[j][0]=(float)mp[0]; m[j][1]=(float)mp[1]; m[j][2]=(float)mp[2];
            wc[j]=a.at(2)[j];
        }
        auto w=a.at(4);
        rw[0]=w[0]; rw[1]=w[1]; rw[2]=w[2];
        #pragma unroll
        for(int k=0;k<12;k++){
            const int i=k*256+tid();
            float update=upd[i];
            float p=x[i],q=x[HIDDEN+i],r=x[2*HIDDEN+i];
            float out[3];
            #pragma unroll
            for(int j=0;j<3;j++){
                float previous=fma(p,m[j][0],fma(q,m[j][1],r*m[j][2]));
                out[j]=fma(wc[j],update,previous);
                x[j*HIDDEN+i]=out[j];
            }
            float h=fma(out[2],rw[2],fma(out[1],rw[1],out[0]*rw[0]));
            v[k]=h;
            sum=fma(h,h,sum);
        }
    }
    float inv=invsqrt(sum_group(sum)/HIDDEN+1e-5f);
    const float GLOBAL* __restrict__ norm=a.at(5);
    #pragma unroll
    for(int k=0;k<12;k++){
        const int i=k*256+tid();
        float y=valid?v[k]*inv*norm[i]:0.f;
        if constexpr(Split){
            store_split(panel,t,i,HIDDEN,y);
        }else{
            asm("" : "+v"(y)); // Preserve FP32 rounding before the half cast.
            panel[(t/16)*HIDDEN*16+(t%16)*16+256*(i/16)+i%16]=(f16)y;
        }
    }
}
KERNEL WG256 void write_ffn_panel(Args a){write_panel<false>(a);}
KERNEL WG256 void write_ffn_split_panel(Args a){write_panel<true>(a);}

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
