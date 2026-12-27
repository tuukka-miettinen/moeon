// MXFP4 E2M1 magnitudes in the high byte of binary16. These numbers
// represent twice the stored magnitude because mxscale includes 0.5.
DEVICE u32 mx_high(u32 q){
    u32 v=__builtin_amdgcn_perm(0x4a484644u,0x42403c00u,q&0x07070707u);
    return v|((q&0x08080808u)<<4);
}
DEVICE h16 mx_fragment(const u8* packet,int half){
    using words=u32 __attribute__((ext_vector_type(4)));
    words q,d;
    __builtin_memcpy(&q,packet+1,16);
    #pragma unroll
    for(int i=0;i<4;i++)d[i]=mx_high(q[i]>>(half*4));
    bytes16 hi=__builtin_bit_cast(bytes16,d),lo={};
    auto pairs=__builtin_shufflevector(lo,hi,0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23,
                                        8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31);
    return __builtin_bit_cast(h16,pairs)*(f16)mxscale(*packet);
}
struct Group{u32 first,count;};
template<bool Up,int TN> DEVICE void expert_tile(Args a){
    Group group=a.at<Group>(3)[gy()];
    int lane=tid()&31, u=lane%16;
    int out=16*TN*(gx()*8+tid()/32);
    constexpr int width=Up?768:4096;
    constexpr int height=Up?4096:768;
    if(out>=height)return;
    const auto tasks=a.at<Task>(0)+group.first;
    auto w=reinterpret_cast<const u8*>(Up?tasks[0].up:tasks[0].down);
    int src=u<group.count?u:0;
    auto x=a.at(1)+(Up?tasks[src].input:group.first+src-a.n[0])*width;
    acc8 acc[TN]={};
    for(int k=0;k<width;k+=32){
        h16 a0=afragment(x+k),a1=afragment(x+k+16);
        #pragma unroll
        for(int j=0;j<TN;j++){
            int r=out+16*j+u;
            auto p=w+((r<height?r:0)*(width/32)+k/32)*17;
            acc[j]=product(a0,mx_fragment(p,0),acc[j]);
            acc[j]=product(a1,mx_fragment(p,1),acc[j]);
        }
    }
    #pragma unroll
    for(int i=0;i<8;i++){
        int t=i*2+lane/16;
        if(t<group.count){
            int dest=Up?group.first+t-a.n[0]:tasks[t].output;
            #pragma unroll
            for(int j=0;j<TN;j++){
                int r=out+16*j+u;
                float y=acc[j][i];
                if(r<height)a.at(2)[dest*height+r]=Up?square_relu(y):y;
            }
        }
    }
}
KERNEL void tile_up(Args a){expert_tile<true,2>(a);}
KERNEL void tile_down(Args a){expert_tile<false,2>(a);}
