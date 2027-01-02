// Pack 16 consecutive rows across the same contraction interval.
// A lane then reads one half16 vector per 16-wide operand and the
// wave's 16 distinct lane addresses span exactly 512 contiguous bytes.
// Each workgroup covers 16 rows by two 32-element packets so each
// half-wave writes one contiguous 128-byte cache line per fragment half.
template<bool Quantized,bool Split> DEVICE void pack_panel(Args a){
    const u32 width=a.n[0], rows=a.n[1];
    const u32 t=tid();
    const u32 packet=gx()*2+(t>>7);
    const u32 npack=width/32;
    if(packet>=npack)return;
    const u32 lane=t&31;
    const u32 side=lane>>4;
    const u32 r_in_16=((t>>5)&3)*4+((lane>>2)&3);
    const u32 c4=lane&3;
    const u32 r=gy()*16+r_in_16;
    const u32 mul=Split?2u:1u;
    auto dst=a.at<h4>(1)+((u64)(r/16)*width*mul+(u64)(32*mul)*packet+side*16+r_in_16)*4+c4;
    if(r>=rows){
        *dst={};
        if constexpr(Split)dst[32*4]={};
        return;
    }
    if constexpr(!Split && Quantized){
        const auto src=a.at<u8>(0)+(u64)34*((u64)r*npack+packet);
        const u32 code=load4(src+2+side*16+c4*4);
        // Keep the entire destination register live for the scale load.
        // On gfx1100 the d16 load can share a register with the first
        // unpacked byte while that load is still outstanding.
        u32 scale_bits=*reinterpret_cast<const u16 GLOBAL*>(src);
        asm("" : "+v"(scale_bits));
        const f16 scale=__builtin_bit_cast(f16,(u16)scale_bits);
        *dst=q8_bytes(code)*scale;
    }else{
        f4 x;
        if constexpr(Quantized){
            const auto src=a.at<u8>(0)+(u64)34*((u64)r*npack+packet);
            const u32 code=load4(src+2+side*16+c4*4);
            const float scale=(float)*reinterpret_cast<const f16 GLOBAL*>(src);
            // Both fragments must start from the same FP32 product,
            // including the sign of a zero code times a negative scale.
            #pragma unroll
            for(int i=0;i<4;i++){
                float v=(float)(signed char)(code>>(8*i))*scale;
                asm("" : "+v"(v));
                x[i]=v;
            }
        }else{
            x=*reinterpret_cast<const f4 GLOBAL*>(a.at(0)+(u64)r*width+packet*32+side*16+c4*4);
        }
        h4 hi=__builtin_convertvector(x,h4);
        *dst=hi;
        if constexpr(Split){
            f4 low=(x-__builtin_convertvector(hi,f4))*0x1p11f;
            #pragma unroll
            for(int i=0;i<4;i++){
                // Keep the FP32 subtraction separate from the final half cast.
                float v=low[i];
                asm("" : "+v"(v));
                low[i]=v;
            }
            dst[32*4]=__builtin_convertvector(low,h4);
        }
    }
}
KERNEL WG256 void panel_w(Args a){pack_panel<true,false>(a);}
KERNEL WG256 void panel_x(Args a){pack_panel<false,false>(a);}

template<int TM,int TN,int WX=4,bool Pack=false,int Swizzle=0,bool Full=false> DEVICE void product_panels(Args a){
    constexpr int WY=8/WX;
    int lane=tid()&31, u=lane%16, wave=wave_id();
    int width=a.n[0],height=a.n[1],stride=a.n[2],rows=a.n[4];
    int bx=gx(), by=gy();
    if constexpr(Swizzle>0){
        const int gx_n=(height+(16*TN*WX-1))/(16*TN*WX);
        const int gy_n=(rows+(16*TM*WY-1))/(16*TM*WY);
        const int linear=by*gx_n+bx;
        const int super_size=Swizzle*gy_n;
        const int x0=(linear/super_size)*Swizzle;
        const int rem=linear%super_size;
        const int sw=(gx_n-x0<Swizzle)?(gx_n-x0):Swizzle;
        by=rem/sw;
        bx=x0+(rem%sw);
    }
    int mt=(by*WY+wave/WX)*TM, nt=(bx*WX+wave%WX)*TN;
    if(16*nt>=height||16*mt>=rows)return;
    auto x=a.at<h16>(1)+(u64)mt*width+u;
    auto w=a.at<h16>(0)+(u64)nt*width+u;
    acc8 acc[TM][TN]={};
    if constexpr(TM==2 && TN==4){
        // Keep the two activation fragments while streaming the four
        // weight fragments. Four consecutive products reuse the same
        // accumulators in increasing K order. A lone 32-element Q8
        // block goes first so the main loop always has a full pair.
        auto step=[&](int k){
            h16 v[TM];
            #pragma unroll
            for(int i=0;i<TM;i++)v[i]=x[(u64)i*width+k];
            #pragma unroll
            for(int j=0;j<TN;j++){
                h16 b=w[(u64)j*width+k];
                #pragma unroll
                for(int i=0;i<TM;i++)acc[i][j]=product(v[i],b,acc[i][j]);
            }
        };
        int k=0;
        if(width&32){
            step(0);
            step(16);
            k=32;
        }
        #pragma clang loop unroll(disable)
        for(;k<width;k+=64){
            #pragma unroll
            for(int p=0;p<4;p++)step(k+p*16);
        }
    }else for(int k=0;k<width;k+=32){
        #pragma unroll
        for(int p=0;p<2;p++){
            h16 b[TN];
            #pragma unroll
            for(int j=0;j<TN;j++)b[j]=w[(u64)j*width+k+p*16];
            #pragma unroll
            for(int i=0;i<TM;i++){
                h16 v=x[(u64)i*width+k+p*16];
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
                    a.at<f16>(2)[(u64)16*row+u]=(f16)z;
                }else if(Full||(t<rows&&r<height))a.at(2)[(u64)t*stride+r]=a.n[3]?square_relu(y):y;
            }
        }
    }
}

KERNEL WG256 void panel22(Args a){product_panels<2,2,4,false,4>(a);}
KERNEL WG256 void panel33(Args a){product_panels<3,3>(a);}

// 2x4 wave arrangement covering 128 inputs by 128 outputs with 4-column L2 swizzling.
KERNEL WG256 void panel24(Args a){product_panels<2,4,2,false,4>(a);}
// Every active wave writes a complete 32 by 64 output rectangle.
// The coarse check above still rejects whole waves outside the grid.
KERNEL WG256 void panel24_full(Args a){product_panels<2,4,2,false,4,true>(a);}
KERNEL WG256 void panel_up24(Args a){product_panels<2,4,2,true,4>(a);}

// Keep the rounding error of each half as a second half scaled by 2^11.
// Within each group of 16 rows, store the high fragments of a 32-wide
// packet together, then its low fragments in the same order.
// The Q8_0 scale times a signed byte is exactly representable in FP32.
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

KERNEL WG256 void panel_split_w(Args a){pack_panel<true,true>(a);}
KERNEL WG256 void panel_split_x(Args a){pack_panel<false,true>(a);}

// Accumulate the two first-order corrections separately from the main
// product. The omitted product of both residuals is second order.
// Each wave covers 32 inputs and 32 output channels. Four waves
// across and two down form a 64 by 128 workgroup tile. Swizzle
// workgroups in 4-column strips along N to improve L2/Infinity Cache reuse.
// When PackUp is true, apply square_relu and write the output directly in the
// split hi+lo FP16 panel layout consumed by the following FFN down projection.
template<bool PackUp> DEVICE void panel_split_impl(Args a){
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
                if constexpr(PackUp){
                    // The destination may be one column stripe of a wider
                    // FFN. Its pitch stays fixed across all weight uploads.
                    store_split(a.at<f16>(2),t,r,stride,t<rows?square_relu(y):0.f);
                }else if(t<rows&&r<height){
                    a.at(2)[(u64)t*stride+r]=a.n[3]?square_relu(y):y;
                }
            }
        }
    }
}
KERNEL WG256 void panel_split(Args a){panel_split_impl<false>(a);}
KERNEL WG256 void panel_split_up(Args a){panel_split_impl<true>(a);}
