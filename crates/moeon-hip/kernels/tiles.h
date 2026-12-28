// RDNA 3 WMMA fragments. Within a wave, the upper 16 lanes replicate
// the input tiles. The two halves of the wave return alternating rows.
using h16=f16 __attribute__((ext_vector_type(16)));
using vec16=float __attribute__((ext_vector_type(16)));
using acc8=float __attribute__((ext_vector_type(8)));
using bytes16=u8 __attribute__((ext_vector_type(16)));

DEVICE h16 qfragment(const u8 GLOBAL* p, int side){
    bytes16 q;
    __builtin_memcpy(&q,p+2+side*16,16);
    // Materialize each signed byte exactly in f16 with a biased mantissa.
    bytes16 lo=q^u8(128),hi={};
    hi+=u8(0x64);
    auto pairs=__builtin_shufflevector(lo,hi,0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23,
                                        8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31);
    h16 x=__builtin_bit_cast(h16,pairs);
    return (x-(f16)1152)*(*reinterpret_cast<const f16 GLOBAL*>(p));
}
DEVICE h16 afragment(const float GLOBAL* x){
    // Projection widths are multiples of 32. The intermediate in a
    // wave-matrix multiply uses half inputs and FP32 accumulation.
    vec16 v;
    __builtin_memcpy(&v,x,64);
    return __builtin_convertvector(v,h16);
}
DEVICE acc8 product(h16 a,h16 b,acc8 c){
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a,b,c);
}

template<int TM,int TN> DEVICE void dense_tile(Args a){
    int lane=tid()&31, wave=tid()/32, u=lane%16;
    int out=16*TN*(gx()*4+(wave%4));
    int tok=16*TM*(gy()*2+(wave/4));
    int width=a.n[0],height=a.n[1],stride=a.n[2],rows=a.n[4];
    if(out>=height||tok>=rows)return;
    acc8 acc[TM][TN]={};
    for(int k=0;k<width;k+=32){
        #pragma unroll
        for(int half=0;half<2;half++){
            h16 b[TN];
            #pragma unroll
            for(int j=0;j<TN;j++){
                int r=out+16*j+u;
                const auto p=a.at<u8>(0)+((r<height?r:0)*(width/32)+k/32)*34;
                b[j]=qfragment(p,half);
            }
            #pragma unroll
            for(int i=0;i<TM;i++){
                int t=tok+16*i+u;
                const auto x=afragment(a.at(1)+(t<rows?t:0)*width+k+16*half);
                #pragma unroll
                for(int j=0;j<TN;j++)acc[i][j]=product(x,b[j],acc[i][j]);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<TM;i++){
        #pragma unroll
        for(int j=0;j<TN;j++){
            #pragma unroll
            for(int m=0;m<8;m++){
                int t=tok+16*i+2*m+lane/16, r=out+16*j+u;
                float y=acc[i][j][m];
                if(t<rows&&r<height)a.at(2)[t*stride+r]=a.n[3]?square_relu(y):y;
            }
        }
    }
}
KERNEL void tile12(Args a){dense_tile<1,2>(a);}
KERNEL void tile22(Args a){dense_tile<2,2>(a);}
KERNEL void tile24(Args a){dense_tile<2,4>(a);}
KERNEL void tile42(Args a){dense_tile<4,2>(a);}
KERNEL void tile41(Args a){dense_tile<4,1>(a);}
