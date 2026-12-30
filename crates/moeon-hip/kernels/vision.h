// NemoChonk's Pixtral image encoder. Widths and grids are checked when the
// projector is loaded. Each weight tile contains 16 consecutive 16-wide
// rows. Activation tiles carry a second plane for the rounding residual.
namespace vision {
constexpr int D=2048, HD=128, FF=6144;
using bf16x16=__bf16 __attribute__((ext_vector_type(16)));

DEVICE int tile(int row, int k, int width, int planes=2){
    return ((row/16*width+(k&~15))*planes+(row&15))*16+(k&15);
}
DEVICE u16 bf(float x){
    const u32 u=__builtin_bit_cast(u32,x);
    return (u+0x7fffu+((u>>16)&1u))>>16;
}
DEVICE float gelu(float x){
    // Normal CDF via the Abramowitz and Stegun 7.1.26 erf polynomial.
    const float z=__builtin_fabsf(x)*0.7071067811865475f;
    const float t=1.f/(1.f+0.3275911f*z);
    float p=fma(t,1.061405429f,-1.453152027f);
    p=fma(t,p,1.421413741f);
    p=fma(t,p,-0.284496736f);
    p=fma(t,p,0.254829592f);
    const float tail=0.5f*t*p*fast_exp(-z*z);
    return x*(x<0.f?tail:1.f-tail);
}

KERNEL WG256 void vision_patch(Args a){
    // The F32 convolution has 588 input channels per patch. Four patches
    // share each load from the transposed [588,2048] weight matrix.
    const int o=gx()*256+tid(), t=gy()*4;
    float sum[4]={};
    for(int k=0;k<588;k++){
        float w=a.at(0)[k*D+o];
        #pragma unroll
        for(int i=0;i<4;i++)sum[i]=fma(w,a.at(1)[(t+i)*588+k],sum[i]);
    }
    #pragma unroll
    for(int i=0;i<4;i++)a.at(2)[(t+i)*D+o]=sum[i];
}

KERNEL WG256 void vision_norm(Args a){
    float vals[8],s=0.f;
    #pragma unroll
    for(int j=0;j<8;j++){
        float v=a.at(0)[gx()*D+tid()+j*256];
        s=fma(v,v,s);
        vals[j]=v;
    }
    const float scale=invsqrt(sum_group(s)*(1.f/D)+1.e-5f);
    #pragma unroll
    for(int j=0;j<8;j++){
        const int c=tid()+j*256;
        a.at(2)[gx()*D+c]=vals[j]*scale*a.at(1)[c];
    }
}

KERNEL WG256 void vision_pack(Args a){
    const int row=gy()*16+(tid()>>4), k=gx()*16+(tid()&15), width=a.n[0];
    const float x=row<a.n[1]?a.at(0)[row*width+k]:0.f;
    const u16 hi=bf(x);
    auto dest=a.at<u16>(1)+tile(row,k,width);
    dest[0]=hi;
    dest[256]=bf(x-__builtin_bit_cast(float,u32(hi)<<16));
}

KERNEL WG256 void vision_linear(Args a){
    // One wave computes a 32 x 32 tile. BF16 weights are used exactly
    // as stored, and the two products accumulate separately in FP32.
    const int u=tid()&15, wave=wave_id();
    const int row=gy()*64+(wave/4)*32, col=gx()*128+(wave%4)*32;
    const int width=a.n[0], height=a.n[1], rows=a.n[2], op=a.n[3];
    if(row>=rows||col>=height)return;
    acc8 sum[2][2]={},tail[2][2]={};
    for(int k=0;k<width;k+=16){
        bf16x16 w[2];
        #pragma unroll
        for(int j=0;j<2;j++)
            __builtin_memcpy(w+j,a.at<u16>(0)+tile(col+16*j+u,k,width,1),32);
        #pragma unroll
        for(int i=0;i<2;i++){
            const auto v=a.at<u16>(1)+tile(row+16*i+u,k,width);
            bf16x16 x,r;
            __builtin_memcpy(&x,v,32);
            __builtin_memcpy(&r,v+256,32);
            #pragma unroll
            for(int j=0;j<2;j++){
                sum[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x,w[j],sum[i][j]);
                tail[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(r,w[j],tail[i][j]);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<2;i++){
        #pragma unroll
        for(int j=0;j<2;j++){
            #pragma unroll
            for(int l=0;l<8;l++){
                int t=row+i*16+2*l+((tid()>>4)&1);
                if(t<rows){
                    auto dst=a.at(2)+t*height+col+j*16+u;
                    float v=sum[i][j][l]+tail[i][j][l];
                    if(op==1)v+=*dst;
                    if(op==2)v=gelu(v);
                    *dst=v;
                }
            }
        }
    }
}

DEVICE void split(f16 GLOBAL* y,float v){
    f16 h=(f16)v;
    y[0]=h;
    y[256]=(f16)(v-(float)h);
}

// Rows and columns use separate rotary frequencies. Keys are transposed
// by the matrix operation. Values are explicitly transposed here for P V.
KERNEL WG256 void vision_heads(Args a){
    const int n=a.n[0], np=a.n[1], cols=a.n[2], value=a.n[3];
    const int t=gx();
    #pragma unroll
    for(int k=0;k<4;k++){
        int pair=k*256+tid(),head=pair/64,j=pair%64;
        float x=0.f,y=0.f;
        if(t<n){
            auto v=a.at(0)+t*D+2*pair;
            x=v[0];y=v[1];
        }
        auto out=a.at<f16>(2)+head*np*HD*2;
        if(value){
            split(out+tile(2*j,t,np),x);
            split(out+tile(2*j+1,t,np),y);
        }else{
            int pos=t<n?(j<32?t/cols:t%cols):0;
            auto r=a.at(1)+pos*HD+2*j;
            auto dst=out+tile(t,2*j,HD);
            split(dst,fma(-y,r[1],x*r[0]));
            split(dst+1,fma(x,r[1],y*r[0]));
        }
    }
}

template<bool Values> DEVICE void attention(Args a){
    // Each stripe shares storage between scores and probabilities.
    // All queries see every patch, including later ones.
    const int n=a.n[0], np=a.n[1], start=a.n[2], stripe=a.n[3];
    const int inner=Values?np:HD, cols=Values?HD:np;
    const int u=tid()&15, wave=wave_id(), head=gz();
    // PV has only 128 output columns. One 16x16 tile per wave
    // provides four times as many independent waves for a stripe.
    constexpr int Tiles=Values?1:2;
    const int row=(gy()*2+wave/4)*Tiles*16, col=(gx()*4+wave%4)*Tiles*16;
    if(row>=stripe||col>=cols)return;
    const auto x=a.at<f16>(0)+2*(Values?head*stripe*np:(head*np+start)*HD);
    const auto w=a.at<f16>(1)+2*head*np*HD;
    acc8 z[Tiles][Tiles]={};
    for(int k=0;k<inner;k+=16){
        h16 h[Tiles],l[Tiles];
        #pragma unroll
        for(int j=0;j<Tiles;j++){
            auto b=w+tile(col+16*j+u,k,inner);
            h[j]=*reinterpret_cast<const h16 GLOBAL*>(b);
            l[j]=*reinterpret_cast<const h16 GLOBAL*>(b+256);
        }
        #pragma unroll
        for(int i=0;i<Tiles;i++){
            auto b=x+(Values?2*tile(row+i*16+u,k,inner,1):tile(row+i*16+u,k,inner));
            h16 hi,lo;
            hi=*reinterpret_cast<const h16 GLOBAL*>(b);
            lo=*reinterpret_cast<const h16 GLOBAL*>(b+(Values?16:256));
            #pragma unroll
            for(int j=0;j<Tiles;j++){
                auto s=product(hi,h[j],z[i][j]);
                s=product(hi,l[j],s);
                z[i][j]=product(lo,h[j],s);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<Tiles;i++){
        #pragma unroll
        for(int j=0;j<Tiles;j++){
            #pragma unroll
            for(int m=0;m<8;m++){
                const int t=row+i*16+m*2+((tid()>>4)&1),r=col+j*16+u;
                const float v=z[i][j][m];
                if constexpr(Values){
                    if(start+t<n)a.at(2)[(start+t)*D+head*HD+r]=v*(1.f/256.f);
                }else{
                    a.at(2)[head*stripe*np+tile(t,r,np,1)]=v*0.08838834764831844f;
                }
            }
        }
    }
}
KERNEL WG256 void vision_qk(Args a){attention<false>(a);}
KERNEL WG256 void vision_pv(Args a){attention<true>(a);}

DEVICE float max_wave(float v){
    v=__builtin_fmaxf(v,partner<16>(v));
    v=__builtin_fmaxf(v,partner<8>(v));
    v=__builtin_fmaxf(v,partner<4>(v));
    v=__builtin_fmaxf(v,partner<2>(v));
    return __builtin_fmaxf(v,partner<1>(v));
}
// A group owns a full row. Within every 16x16 tile, the same
// 64 bytes hold 16 FP32 scores and then two adjacent groups of
// 16 FP16 fragments. Keep the original lane order in both reductions.
template<int Steps> DEVICE void normalize(Args a){
    const int t=gx(),head=gy(),n=a.n[0],np=a.n[1],stripe=a.n[3];
    auto in=a.at(0)+head*stripe*np;
    SHARED float mx[8];
    float high=-__builtin_inff(),v[Steps];
    #pragma unroll
    for(int j=0;j<Steps;j++){
        const int i=tid()+256*j;
        v[j]=i<n?in[tile(t,i,np,1)]:-__builtin_inff();
        high=__builtin_fmaxf(high,v[j]);
    }
    high=max_wave(high);
    if(!(tid()&31))mx[wave_id()]=high;
    sync_lds();
    high=max_wave((tid()&31)<8?mx[tid()&31]:-__builtin_inff());
    float s=0.f;
    #pragma unroll
    for(int j=0;j<Steps;j++){
        v[j]=fast_exp(v[j]-high);
        s+=v[j];
    }
    float f=256.f/sum_group(s);
    // All reads must finish before adjacent lanes overwrite their row.
    sync();
    auto out=reinterpret_cast<f16 GLOBAL*>(in);
    #pragma unroll
    for(int j=0;j<Steps;j++){
        const int i=tid()+256*j;
        if(i<np){
            // Match the rounded product in the original masked softmax.
            float p=i<n?f*v[j]:0.f;
            asm("" : "+v"(p));
            auto dst=out+2*tile(t,i&~15,np,1)+(i&15);
            f16 h=(f16)p;
            dst[0]=h;
            dst[16]=(f16)(p-(float)h);
        }
    }
}
KERNEL WG256 void vision_softmax8(Args a){normalize<8>(a);}
KERNEL WG256 void vision_softmax16(Args a){normalize<16>(a);}
KERNEL WG256 void vision_softmax32(Args a){normalize<32>(a);}
KERNEL WG256 void vision_softmax48(Args a){normalize<48>(a);}

KERNEL WG256 void vision_gate(Args a){
    const int i=gx()*256+tid();
    const float x=a.at(0)[i];
    a.at(0)[i]=x*sigmoid(x)*a.at(1)[i];
}

KERNEL WG256 void vision_merge(Args a){
    const int c=gx(), cols=a.n[0];
    int top=2*(c/cols)*(2*cols)+2*(c%cols);
    #pragma unroll
    for(int j=0;j<8;j++){
        int d=j*256+tid();
        #pragma unroll
        for(int i=0;i<4;i++)
            a.at(1)[(c*D+d)*4+i]=a.at(0)[(top+(i/2)*2*cols+i%2)*D+d];
    }
}

KERNEL WG256 void vision_insert(Args a){
    const int d=gx()*256+tid(), t=gy();
    float v=a.at(0)[t*HIDDEN+d];
    #pragma unroll
    for(int i=0;i<3;i++)a.at(1)[(3*t+i)*HIDDEN+d]=v;
}
} // namespace vision
