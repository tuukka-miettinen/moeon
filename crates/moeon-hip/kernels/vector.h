// Decode four E2M1 nibbles together. All levels are exactly representable
// in f16. Convert them to float before any multiply or accumulation.
DEVICE f4 unpack_levels(u32 code){
    u32 hi=mx_high(code);
    f4 v;
    #pragma unroll
    for(int k=0;k<4;k++){
        u16 level=(u16)((hi>>(8*k))<<8);
        v[k]=(float)__builtin_bit_cast(f16,level);
    }
    return v;
}

// The 768-wide up projection has exactly three iterations. Read four
// packets per lane at a time for the 4096-wide down projection.
template<int Steps> DEVICE float mx_packed_row(const u8* w,const float* x,int width){
    const int lane=tid()&31,q=(lane&3)*4;
    float total=0;
    for(int start=lane>>2;start<width/32;start+=8*Steps){
        #pragma unroll
        for(int p=0;p<Steps;p++){
            int b=start+8*p;
            const auto packet=w+17*b;
            u32 code=load4(packet+1+q);
            f4 lo=unpack_levels(code),hi=unpack_levels(code>>4);
            f4 xx=*reinterpret_cast<const f4*>(x+b*32+q);
            f4 yy=*reinterpret_cast<const f4*>(x+b*32+q+16);
            float a=0,bv=0;
            #pragma unroll
            for(int i=0;i<4;i++){
                a=fma(lo[i],xx[i],a);
                bv=fma(hi[i],yy[i],bv);
            }
            total=fma(a+bv,mxscale(*packet),total);
        }
    }
    return reduce32(total);
}
template<bool Up> DEVICE void fast_experts(Args a){
    auto job=a.at<Task>(0)[gy()];
    int r=gx()*8+tid()/32;
    constexpr int width=Up?768:4096;
    auto w=reinterpret_cast<const u8*>(Up?job.up:job.down);
    auto x=a.at(1)+(Up?job.input:gy())*width;
    float v=mx_packed_row<Up?3:4>(w+r*(width/32*17),x,width);
    if(!(tid()&31))a.at(2)[(Up?gy():job.output)*(Up?4096:768)+r]=Up?square_relu(v):v;
}
KERNEL void fast_up(Args a){fast_experts<true>(a);}
KERNEL void fast_down(Args a){fast_experts<false>(a);}
KERNEL void pack3(Args a){packed_q8<3>(a);}
KERNEL void pack5(Args a){packed_q8<5>(a);}
KERNEL void pack6(Args a){packed_q8<6>(a);}

// Descriptor data precedes each layer. The compute stream can read it
// directly from the mapped CPU buffer while SDMA moves expert weights.
KERNEL void transfer_tasks(Args a){
    int i=gx()*256+tid();
    if(i<a.n[0])a.at<u32>(1)[i]=a.at<u32>(0)[i];
}

// Optional CPU route transfers. One workgroup handles exactly one
// 768-float vector. The CPU writes a destination per finished job.
KERNEL void save_latent(Args a){
    int i=gx()*192+tid();
    if(tid()<192)a.at<f4>(1)[i]=a.at<f4>(0)[i];
}
KERNEL void merge_host(Args a){
    if(tid()>=192)return;
    const unsigned slot=a.at<u32>(0)[gx()];
    const auto src=reinterpret_cast<const f4*>(a.at(0)+a.n[0]);
    a.at<f4>(1)[slot*192+tid()]=src[gx()*192+tid()];
}

// Four output features share each read of the 768-float latent.
// One wave covers three consecutive windows of eight weight packets.
KERNEL void quad_up(Args a){
    auto job=a.at<Task>(0)[gy()];
    const int first=(gx()*8+tid()/32)*4;
    const int lane=tid()&31,q=(lane&3)*4;
    auto w=reinterpret_cast<const u8*>(job.up);
    auto x=a.at(1)+job.input*768;
    float total[4]={};
    #pragma unroll
    for(int p=0;p<3;p++){
        const int b=(lane>>2)+8*p;
        const f4 xx=*reinterpret_cast<const f4*>(x+b*32+q);
        const f4 yy=*reinterpret_cast<const f4*>(x+b*32+q+16);
        #pragma unroll
        for(int r=0;r<4;r++){
            auto packet=w+((first+r)*24+b)*17;
            u32 code=load4(packet+1+q);
            f4 lo=unpack_levels(code), hi=unpack_levels(code>>4);
            float left=0,right=0;
            #pragma unroll
            for(int k=0;k<4;k++){
                left=fma(lo[k],xx[k],left);
                right=fma(hi[k],yy[k],right);
            }
            total[r]=fma(left+right,mxscale(*packet),total[r]);
        }
    }
    #pragma unroll
    for(int r=0;r<4;r++){
        float v=reduce32(total[r]);
        if(!lane)a.at(2)[gy()*4096+first+r]=square_relu(v);
    }
}
