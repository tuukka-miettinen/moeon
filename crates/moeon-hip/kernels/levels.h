// A Q8 level is exactly representable in FP16. Accumulate a group of
// 32 levels before applying its scale. Include the two FP16 fragments
// of the activation in that same FP32 accumulator.
template<bool Weights> DEVICE void pack_levels(Args a){
    const u32 width=a.n[0], row=gy()*16+(tid()/4)%16;
    const u32 block=gx()*2+tid()/128;
    const u32 side=(tid()/64)%2, z=tid()%4;
    const u32 packet=block*32+side*16;
    if(packet>=width)return;
    const u32 base=(row/16)*width+block*32;
    const u32 dst=(base*(Weights?1:2)+side*16+row%16)*4+z;
    if constexpr(Weights){
        if(row>=a.n[1])return;
        auto src=a.at<u8>(0)+34*(row*(width/32)+block);
        a.at<h4>(1)[dst]=q8_bytes(load4(src+2+side*16+4*z));
        if(!side&&!z)a.at<u16>(2)[base/2+row%16]=*reinterpret_cast<const u16 GLOBAL*>(src);
    }else{
        f4 x=row<a.n[1]?a.at<f4>(0)[(row*width+packet)/4+z]:f4{};
        h4 hi=__builtin_convertvector(x,h4);
        a.at<h4>(1)[dst]=hi;
        a.at<h4>(1)[dst+32*4]=__builtin_convertvector(x-__builtin_convertvector(hi,f4),h4);
    }
}
KERNEL WG256 void levels_w(Args a){pack_levels<true>(a);}
KERNEL WG256 void levels_x(Args a){pack_levels<false>(a);}

// A wave holds 32 input rows and 64 output channels. Eight waves
// cover a 128 by 128 tile. Traverse four column tiles at a time,
// keeping the same activation fragments hot for nearby groups.
KERNEL WG256 void levels_product(Args a){
    const u32 lane=tid()%32, u=lane%16, wave=wave_id();
    const u32 width=a.n[0], height=a.n[1], rows=a.n[4];
    // All supported projections have height divisible by 128. Round
    // inputs to 32 rows, skipping whole waves in a partial final tile.
    const u32 nx=height/128, ny=(rows+127)/128;
    const u32 group=gy()*nx+gx();
    const u32 x0=group/(4*ny)*4, rem=group%(4*ny);
    const u32 span=nx-x0<4?nx-x0:4;
    const u32 mt=(rem/span*4+wave/2)*2;
    const u32 nt=((x0+rem%span)*2+wave%2)*4;
    if(16*mt>=rows)return;

    auto w=a.at<h16>(0)+nt*width+u;
    auto x=a.at<h16>(1)+mt*width*2+u;
    auto scales=a.at<f16>(3)+nt*(width/2)+u;
    acc8 acc[2][4]={};
    #pragma clang loop unroll(disable)
    for(u32 k=0;k<width;k+=32){
        h16 h0[2],h1[2],l0[2],l1[2];
        #pragma unroll
        for(int i=0;i<2;i++){
            u32 q=2*(i*width+k);
            h0[i]=x[q];h1[i]=x[q+16];l0[i]=x[q+32];l1[i]=x[q+48];
        }
        #pragma unroll
        for(int j=0;j<4;j++){
            const u32 z=j*width+k;
            h16 w0=w[z], w1=w[z+16];
            float d=scales[z/2];
            #pragma unroll
            for(int i=0;i<2;i++){
                acc8 v=product(h1[i],w1,product(h0[i],w0,acc8{}));
                v=product(l1[i],w1,product(l0[i],w0,v));
                #pragma unroll
                for(int r=0;r<8;r++)acc[i][j][r]=fma(v[r],d,acc[i][j][r]);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<2;i++){
        #pragma unroll
        for(int j=0;j<4;j++){
            #pragma unroll
            for(int z=0;z<8;z++){
                const u32 t=16*(mt+i)+2*z+lane/16,r=16*(nt+j)+u;
                if(t<rows)a.at(2)[(u64)t*a.n[2]+r]=acc[i][j][z];
            }
        }
    }
}

// Independent arithmetic for examples/levels.rs. A single wave reads a
// 16 by 16 tile directly from the GGUF rows and FP32 input. This also
// captures WMMA rounding, which can differ from a serial FP32 dot even
// for signed integer data interspersed with zeros.
KERNEL WG32 void levels_direct(Args a){
    const u32 width=a.n[0], height=a.n[1], rows=a.n[2];
    const u32 col=16*gx()+tid()%16, input=16*gy()+tid()%16;
    acc8 sum={};
    for(u32 g=0;g<width/32;g++){
        const auto src=a.at<u8>(0)+34*(col*(width/32)+g);
        const float d=__builtin_bit_cast(f16,(u16)(src[0]+256*src[1]));
        h16 hi[2],lo[2],w[2];
        #pragma unroll
        for(int i=0;i<32;i++){
            const float x=input<rows?a.at(1)[input*width+32*g+i]:0.f;
            const f16 h=(f16)x;
            hi[i/16][i%16]=h;
            lo[i/16][i%16]=(f16)(x-(float)h);
            w[i/16][i%16]=(f16)(signed char)src[2+i];
        }
        acc8 dot={};
        #pragma unroll
        for(int i=0;i<4;i++)dot=product(i<2?hi[i]:lo[i-2],w[i%2],dot);
        #pragma unroll
        for(int i=0;i<8;i++)sum[i]=fma(dot[i],d,sum[i]);
    }
    #pragma unroll
    for(int i=0;i<8;i++){
        const u32 row=16*gy()+2*i+tid()/16;
        if(row<rows)a.at(2)[row*height+col]=sum[i];
    }
}
