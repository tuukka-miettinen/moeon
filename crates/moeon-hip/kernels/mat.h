// Each wave handles one output row. Four lanes cover each packed MXFP4
// block. The two nibbles in byte j multiply inputs j and j + 16.
using f4 = float __attribute__((ext_vector_type(4)));
DEVICE u32 load4(const u8 GLOBAL* p) {
    u32 t;
    __builtin_memcpy(&t,p,4);
    return t;
}
DEVICE float mxscale(u32 e) {
    return __builtin_bit_cast(float,e>1 ? ((e-1)<<23) : ((1u<<21)<<e));
}
DEVICE float e2m1(u32 bits) {
    int a=(0xc8643210u>>((bits&7)*4))&15;
    return float((bits&8)?-a:a);
}
// Each compact up plane holds 4096 rows of 384 code bytes followed
// by one 64-bit header per row. See moeon-router host/compact.rs.
DEVICE u32 compact_exponent(const u8 GLOBAL* w,u32 r,u32 b){
    const u64 h=reinterpret_cast<const u64 GLOBAL*>(w+4096*384)[r];
    return (h&255)+((h>>(8+2*b))&3);
}
template<bool Packed=false>
DEVICE float mxrow(const u8 GLOBAL* w,const float GLOBAL* x,int width,u32 row=0) {
    const int lane=tid()&31, q=(lane&3)*4;
    float dot=0;
    for(int b=lane>>2;b<width/32;b+=8){
        const u8 GLOBAL* packet=w+17*b;
        u32 code=Packed?load4(w+row*384+16*b+q):load4(packet+1+q);
        float lo=0, hi=0;
        f4 xx=*reinterpret_cast<const f4 GLOBAL*>(x+b*32+q);
        f4 yy=*reinterpret_cast<const f4 GLOBAL*>(x+b*32+q+16);
        #pragma unroll
        for(int j=0;j<4;j++) {
            lo=fma(e2m1(code>>(j*8)),xx[j],lo);
            hi=fma(e2m1(code>>(j*8+4)),yy[j],hi);
        }
        dot=fma(lo+hi,mxscale(Packed?compact_exponent(w,row,b):*packet),dot);
    }
    return reduce32(dot);
}

DEVICE float qrow(const u8 GLOBAL* w,const float GLOBAL* x,int width) {
    const int lane=tid()&31, q=(lane&7)*4;
    float dot=0;
    for(int b=lane>>3;b<width/32;b+=4) {
        const u8 GLOBAL* packet=w+34*b;
        u32 code=load4(packet+2+q);
        float s=0.f;
        f4 xx=*reinterpret_cast<const f4 GLOBAL*>(x+b*32+q);
        #pragma unroll
        for(int j=0;j<4;j++)s=fma((float)(signed char)(code>>(8*j)),xx[j],s);
        dot=fma(s,(float)*reinterpret_cast<const f16 GLOBAL*>(packet),dot);
    }
    return reduce32(dot);
}

DEVICE float bf16_to_f32(u16 w){
    return __builtin_bit_cast(float,((u32)w)<<16);
}
DEVICE float frow(const float GLOBAL* w,const float GLOBAL* x,int width){
    float dot=0;
    for(int j=tid()&31;j<width;j+=32)dot=fma(w[j],x[j],dot);
    return reduce32(dot);
}
DEVICE float brow(const u16 GLOBAL* w,const float GLOBAL* x,int width){
    float dot=0;
    for(int j=tid()&31;j<width;j+=32)dot=fma(bf16_to_f32(w[j]),x[j],dot);
    return reduce32(dot);
}

template<int Mode> DEVICE void mat(Args a){
    unsigned r=gx()*8+wave_id(), t=gy(), width=a.n[0], height=a.n[1];
    if(r>=height)return;
    const float GLOBAL* x=a.at(1)+t*width;
    float v;
    if constexpr(Mode==1)v=qrow(a.at<u8>(0)+r*(width/32)*34,x,width);
    else if constexpr(Mode==2)v=brow(a.at<u16>(0)+r*width,x,width);
    else v=frow(a.at(0)+r*width,x,width);
    if(!(tid()&31)) a.at(2)[t*a.n[2]+r]=a.n[3]?square_relu(v):v;
}
KERNEL WG256 void mat8(Args a){mat<1>(a);}
KERNEL WG256 void mat32(Args a){mat<0>(a);}
KERNEL WG256 void mat_bf16(Args a){mat<2>(a);}

// The same dispatch can reference resident weights and the staging area.
// A work descriptor contains the two weight addresses and token indices.
struct Task { u64 up,down; u32 input,output; };
static_assert(sizeof(Task)==24);

template<bool Up,bool Packed=false> DEVICE void experts(Args a){
    const Task job=a.at<Task>(0)[gy()];
    const int row=gx()*8+wave_id();
    const int width=Up?768:4096;
    auto w=global_ptr<const u8>(Up?job.up:job.down);
    const float GLOBAL* x=a.at(1)+(Up?job.input:gy())*width;
    float v=Packed ? mxrow<true>(w,x,width,row) : mxrow(w+row*(width/32*17),x,width);
    if(!(tid()&31))a.at(2)[(Up?gy():job.output)*(Up?4096:768)+row]=Up?square_relu(v):v;
}
KERNEL void mx_up(Args a){experts<true>(a);}
KERNEL void compact_mx_up(Args a){experts<true,true>(a);}
KERNEL void mx_down(Args a){experts<false>(a);}
