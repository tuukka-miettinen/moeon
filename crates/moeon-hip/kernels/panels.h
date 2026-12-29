// Pack 16 consecutive rows across the same contraction interval.
// A lane then reads one half16 vector per 16-wide operand and the
// wave's 16 distinct lane addresses span exactly 512 contiguous bytes.
template<bool Quantized> DEVICE void panels(Args a){
    const int width=a.n[0], rows=a.n[1];
    const int packet=32*gx()+tid()%32, r=8*gy()+tid()/32;
    if(packet>=width/32)return;
    if(r>=rows){
        const auto out=a.at<h16>(1)+(r/16)*width+32*packet+r%16;
        out[0]={};out[16]={};return;
    }
    h16 x,y;
    if(Quantized){
        const auto src=a.at<u8>(0)+34*(r*(width/32)+packet);
        x=qfragment(src,0); y=qfragment(src,1);
    }else{
        const auto src=a.at(0)+r*width+32*packet;
        x=afragment(src); y=afragment(src+16);
    }
    const auto out=a.at<h16>(1)+(r/16)*width+32*packet+r%16;
    out[0]=x;out[16]=y;
}
KERNEL WG256 void panel_w(Args a){panels<true>(a);}
KERNEL WG256 void panel_x(Args a){panels<false>(a);}

template<int TM,int TN,int WX=4,bool Pack=false> DEVICE void product_panels(Args a){
    constexpr int WY=8/WX;
    int lane=tid()&31, u=lane%16, wave=wave_id();
    int mt=(gy()*WY+wave/WX)*TM, nt=(gx()*WX+wave%WX)*TN;
    int width=a.n[0],height=a.n[1],stride=a.n[2],rows=a.n[4];
    if(16*nt>=height||16*mt>=rows)return;
    auto x=a.at<h16>(1)+mt*width+u;
    auto w=a.at<h16>(0)+nt*width+u;
    acc8 acc[TM][TN]={};
    // Both operands use 32-element blocks.
    for(int k=0;k<width;k+=32){
        #pragma unroll
        for(int p=0;p<2;p++){
            h16 b[TN];
            #pragma unroll
            for(int j=0;j<TN;j++)b[j]=w[j*width+k+p*16];
            #pragma unroll
            for(int i=0;i<TM;i++){
                h16 v=x[i*width+k+p*16];
                #pragma unroll
                for(int j=0;j<TN;j++)acc[i][j]=product(v,b[j],acc[i][j]);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<TM;i++){
        #pragma unroll
        for(int j=0;j<TN;j++){
            #pragma unroll
            for(int z=0;z<8;z++){
                int t=16*(mt+i)+2*z+lane/16, r=16*(nt+j)+u;
                float y=acc[i][j][z];
                if constexpr(Pack){
                    // Store the exact fragment layout needed by the down
                    // projection. panel_x supplied zeros for the final
                    // partial tile, and both passes have the same TM.
                    float z=square_relu(y);
                    asm("" : "+v"(z)); // round the square before the f16 cast
                    int row=(mt+i)*height+16*(nt+j)+t%16;
                    a.at<f16>(2)[16*row+u]=(f16)z;
                }else if(t<rows&&r<height)a.at(2)[t*stride+r]=a.n[3]?square_relu(y):y;
            }
        }
    }
}

KERNEL WG256 void panel22(Args a){product_panels<2,2>(a);}
KERNEL WG256 void panel33(Args a){product_panels<3,3>(a);}

// Stack all eight waves along the input-token axis. They read the same
// 64 weight rows and write disjoint 48 by 64 output tiles.
KERNEL WG256 void panel34(Args a){product_panels<3,4,1>(a);}
KERNEL WG256 void panel_up34(Args a){product_panels<3,4,1,true>(a);}

using codes16=signed char __attribute__((ext_vector_type(16)));
DEVICE codes16 panel_codes(const u8 GLOBAL* p){
    codes16 q;
    __builtin_memcpy(&q,p,16);
    return q;
}
DEVICE vec16 panel_input(const float GLOBAL* p){
    vec16 x;
    __builtin_memcpy(&x,p,64);
    return x;
}

// The scaled residual uses the same FP16 format as the leading part.
DEVICE h16 split_tail(vec16 x,h16 hi){
    vec16 low=(x-__builtin_convertvector(hi,vec16))*0x1p11f;
    #pragma unroll
    for(int i=0;i<16;i++){
        // Keep the FP32 subtraction separate from the final half cast.
        float v=low[i];
        asm("" : "+v"(v));
        low[i]=v;
    }
    return __builtin_convertvector(low,h16);
}

// Keep the rounding error of each half as a second half scaled by 2^11.
// Within each group of 16 rows, store the high fragments of a 32-wide
// packet together, then its low fragments in the same order.
// The Q8_0 scale times a signed byte is exactly representable in FP32.
template<bool Quantized> DEVICE void pack_split_panel(Args a){
    const int width=a.n[0], rows=a.n[1];
    const int packet=32*gx()+tid()%32, r=8*gy()+tid()/32;
    if(packet>=width/32)return;
    const auto dst=a.at<h16>(1)+(r/16)*width*2+64*packet+r%16;
    if(r>=rows){
        dst[0]={};dst[16]={};dst[32]={};dst[48]={};
        return;
    }
    #pragma unroll
    for(int side=0;side<2;side++){
        vec16 x;
        if constexpr(Quantized){
            const auto src=a.at<u8>(0)+34*(r*(width/32)+packet);
            codes16 q=panel_codes(src+2+16*side);
            float scale=(float)*reinterpret_cast<const f16 GLOBAL*>(src);
            x=__builtin_convertvector(q,vec16)*scale;
            // Both fragments must start from the same FP32 product,
            // including the sign of a zero code times a negative scale.
            #pragma unroll
            for(int i=0;i<16;i++){
                float v=x[i];
                asm("" : "+v"(v));
                x[i]=v;
            }
        }else{
            x=panel_input(a.at(0)+r*width+32*packet+16*side);
        }
        h16 hi=__builtin_convertvector(x,h16);
        dst[16*side]=hi;
        dst[32+16*side]=split_tail(x,hi);
    }
}
KERNEL WG256 void panel_split_w(Args a){pack_split_panel<true>(a);}
KERNEL WG256 void panel_split_x(Args a){pack_split_panel<false>(a);}

// Accumulate the two first-order corrections separately from the main
// product. The omitted product of both residuals is second order.
// Each wave covers 32 inputs and 32 output channels. Four waves
// across and two down form a 64 by 128 workgroup tile. Swizzle
// workgroups in 4-column strips along N to improve L2/Infinity Cache reuse.
KERNEL WG256 void panel_split(Args a){
    const int lane=tid()&31, u=lane%16, wave=wave_id();
    const int width=a.n[0],height=a.n[1],stride=a.n[2],rows=a.n[4];
    int bx=gx(), by=gy();
    const int gx_n=(height+127)/128, gy_n=(rows+63)/64;
    const int linear=by*gx_n+bx;
    const int super_size=4*gy_n;
    const int x0=(linear/super_size)*4;
    const int rem=linear%super_size;
    const int sw=(gx_n-x0<4)?(gx_n-x0):4;
    by=rem/sw;
    bx=x0+(rem%sw);
    const int out=32*(bx*4+wave%4), tok=32*(by*2+wave/4);
    if(out>=height||tok>=rows)return;
    const auto x=a.at<h16>(1)+(u64)(tok/16)*width*2+u;
    const auto w=a.at<h16>(0)+(u64)(out/16)*width*2+u;
    acc8 acc[2][2]={}, low[2][2]={}, partials[2][2]={};
    int k=0;
    for(;k+256<=width;k+=256){
        #pragma unroll 1
        for(int dk=0;dk<256;dk+=32){
            const int ko=(k+dk)*2;
            #pragma unroll
            for(int p=0;p<2;p++){
                const int off=ko+p*16;
                h16 v[2], b[2];
                #pragma unroll
                for(int i=0;i<2;i++) v[i]=x[(u64)i*2*width+off];
                #pragma unroll
                for(int j=0;j<2;j++) b[j]=w[(u64)j*2*width+off];
                #pragma unroll
                for(int i=0;i<2;i++)
                    #pragma unroll
                    for(int j=0;j<2;j++)
                        acc[i][j]=product(v[i],b[j],acc[i][j]);
                h16 d[2];
                #pragma unroll
                for(int j=0;j<2;j++) d[j]=w[(u64)j*2*width+off+32];
                #pragma unroll
                for(int i=0;i<2;i++)
                    #pragma unroll
                    for(int j=0;j<2;j++)
                        low[i][j]=product(v[i],d[j],low[i][j]);
                h16 dx[2];
                #pragma unroll
                for(int i=0;i<2;i++) dx[i]=x[(u64)i*2*width+off+32];
                #pragma unroll
                for(int i=0;i<2;i++)
                    #pragma unroll
                    for(int j=0;j<2;j++)
                        low[i][j]=product(dx[i],b[j],low[i][j]);
            }
        }
        // Limit each main WMMA sum to 256 products. Add complete blocks
        // in FP32 before applying the first-order residual.
        #pragma unroll
        for(int i=0;i<2;i++){
            #pragma unroll
            for(int j=0;j<2;j++){
                partials[i][j]+=acc[i][j];
                acc[i][j]={};
            }
        }
    }
    for(;k<width;k+=32){
        const int ko=k*2;
        #pragma unroll
        for(int p=0;p<2;p++){
            const int off=ko+p*16;
            h16 v[2], b[2], d[2], dx[2];
            #pragma unroll
            for(int i=0;i<2;i++) v[i]=x[(u64)i*2*width+off];
            #pragma unroll
            for(int j=0;j<2;j++) b[j]=w[(u64)j*2*width+off];
            #pragma unroll
            for(int i=0;i<2;i++)
                #pragma unroll
                for(int j=0;j<2;j++)
                    acc[i][j]=product(v[i],b[j],acc[i][j]);
            #pragma unroll
            for(int j=0;j<2;j++) d[j]=w[(u64)j*2*width+off+32];
            #pragma unroll
            for(int i=0;i<2;i++)
                #pragma unroll
                for(int j=0;j<2;j++)
                    low[i][j]=product(v[i],d[j],low[i][j]);
            #pragma unroll
            for(int i=0;i<2;i++) dx[i]=x[(u64)i*2*width+off+32];
            #pragma unroll
            for(int i=0;i<2;i++)
                #pragma unroll
                for(int j=0;j<2;j++)
                    low[i][j]=product(dx[i],b[j],low[i][j]);
        }
    }
    #pragma unroll
    for(int i=0;i<2;i++){
        #pragma unroll
        for(int j=0;j<2;j++){
            #pragma unroll
            for(int m=0;m<8;m++){
                const int t=tok+16*i+2*m+lane/16,r=out+16*j+u;
                float y=fma(0x1p-11f,low[i][j][m],acc[i][j][m]+partials[i][j][m]);
                if(t<rows&&r<height)a.at(2)[(u64)t*stride+r]=a.n[3]?square_relu(y):y;
            }
        }
    }
}
