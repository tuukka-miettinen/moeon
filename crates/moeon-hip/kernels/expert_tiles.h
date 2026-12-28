// MXFP4 E2M1 magnitudes in the high byte of binary16. These numbers
// represent twice the stored magnitude because mxscale includes 0.5.
DEVICE u32 mx_high(u32 q){
    u32 v=__builtin_amdgcn_perm(0x4a484644u,0x42403c00u,q&0x07070707u);
    return v|((q&0x08080808u)<<4);
}
DEVICE h16 mx_fragment(const u8 GLOBAL* packet,int half){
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
    auto w=global_ptr<const u8>(Up?tasks[0].up:tasks[0].down);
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

// Up writes 16 adjacent features for each token, then starts the
// next 16-feature panel. Down can load both halves of a 32-feature
// packet contiguously, with one binary16 conversion at the producer.
// When two token tiles share a weight packet we decode it only once.
template<bool Up,int TM,int TN,bool Staged=false,int Waves=8>
DEVICE void expert_panel(Args a,Group group,int first=0){
    constexpr int width=Up?768:4096;
    constexpr int height=Up?4096:768;
    const int lane=tid()&31, u=lane%16;
    const int out=16*TN*(gx()*Waves+wave_id());
    if(out>=height)return;
    const auto tasks=a.at<Task>(0)+group.first;
    const auto w=global_ptr<const u8>(Up?tasks[0].up:tasks[0].down);
    const int base=group.first-a.n[0];
    const float GLOBAL* x[TM];
    const h16 GLOBAL* packed[TM];
    #pragma unroll
    for(int i=0;i<TM;i++){
        int src=u+16*i+first;
        src=src<group.count?src:0;
        if constexpr(Up&&!Staged)x[i]=a.at(1)+tasks[src].input*width;
        else packed[i]=a.at<h16>(1)+base*(width/16)+src;
    }
    acc8 acc[TM][TN]={};
    #pragma unroll 1
    for(int k=0;k<width;k+=32){
        h16 v[TM][2];
        #pragma unroll
        for(int i=0;i<TM;i++){
            #pragma unroll
            for(int side=0;side<2;side++){
                if constexpr(Up&&!Staged)v[i][side]=afragment(x[i]+k+side*16);
                else v[i][side]=packed[i][(k/16+side)*group.count];
            }
        }
        #pragma unroll
        for(int j=0;j<TN;j++){
            int r=out+16*j+u;
            auto p=w+(r*(width/32)+k/32)*17;
            h16 lo=mx_fragment(p,0),hi=mx_fragment(p,1);
            #pragma unroll
            for(int i=0;i<TM;i++){
                acc[i][j]=product(v[i][0],lo,acc[i][j]);
                acc[i][j]=product(v[i][1],hi,acc[i][j]);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<TM;i++){
        #pragma unroll
        for(int q=0;q<8;q++){
            int t=i*16+q*2+lane/16+first;
            if(t<group.count){
                #pragma unroll
                for(int j=0;j<TN;j++){
                    int r=out+16*j+u;
                    float y=acc[i][j][q];
                    if constexpr(Up){
                        auto offset=base*height+((r/16)*group.count+t)*16+u;
                        // Preserve the original intermediate rounding. An empty
                        // constraint prevents a fused multiply directly to f16.
                        float z=square_relu(y);
                        asm("" : "+v"(z));
                        a.at<f16>(2)[offset]=(f16)z;
                    }else a.at(2)[tasks[t].output*height+r]=y;
                }
            }
        }
    }
}
template<bool Up,int TN> DEVICE void panel_job(Args a){
    auto g=a.at<Group>(3)[gy()];
    if(g.count>16)expert_panel<Up,2,TN>(a,g);
    else expert_panel<Up,1,TN>(a,g);
}
KERNEL void pair_up(Args a){panel_job<true,2>(a);}
KERNEL void pair_down(Args a){panel_job<false,2>(a);}
KERNEL void thin_up(Args a){panel_job<true,1>(a);}
KERNEL void thin_down(Args a){panel_job<false,1>(a);}

// The gather from independent tokens favors more output features per
// wave. The contiguous down input favors more tokens per weight. Use
// two workgroups in Y per panel to write one common 64-row layout.
KERNEL void spread_up(Args a){
    auto g=a.at<Group>(3)[gy()/2];
    int first=(gy()&1)*32;
    if(first>=g.count)return;
    if(g.count>first+16)expert_panel<true,2,4>(a,g,first);
    else expert_panel<true,1,4>(a,g,first);
}
KERNEL void spread_down(Args a){
    auto g=a.at<Group>(3)[gy()];
    if(g.count>32)expert_panel<false,4,1>(a,g);
    else if(g.count>16)expert_panel<false,2,1>(a,g);
    else expert_panel<false,1,1>(a,g);
}

// Map the current panel's inputs to half fragments, ordered by K and
// then token. The result requires 1536 bytes per route.
KERNEL void pack_expert(Args a){
    auto g=a.at<Group>(3)[gy()];
    int t=8*gx()+tid()/32, pair=tid()%32;
    if(t>=g.count||pair>=24)return;
    const auto tasks=a.at<Task>(0)+g.first;
    int base=g.first-a.n[0];
    const auto input=a.at(1)+tasks[t].input*768+pair*32;
    auto packed=a.at<h16>(2)+base*48+t+pair*2*g.count;
    packed[0]=afragment(input);
    packed[g.count]=afragment(input+16);
}

// One wave covers up to 64 tokens and 32 output features.
// Both projections reuse the same half-fragment layout.
template<bool Up> DEVICE void staged_job(Args a){
    auto g=a.at<Group>(3)[gy()];
    if(g.count>32)expert_panel<Up,4,2,true>(a,g);
    else if(g.count>16)expert_panel<Up,2,2,true>(a,g);
    else expert_panel<Up,1,2,true>(a,g);
}
KERNEL void staged_up(Args a){staged_job<true>(a);}
KERNEL void staged_down(Args a){staged_job<false>(a);}

// Both workgroups must pick the same pair within this stripe. On success
// return the first group so both projections can index its 128 tasks.
template<bool Up> DEVICE bool paired_groups(Args a,Group& group){
    if(group.count!=64 || (gy()^1u)>=a.n[1])return false;
    const auto groups=a.at<Group>(3);
    auto left=groups[gy()&~1u],right=groups[gy()|1u];
    if(left.count!=64 || right.count!=64 || left.first+64!=right.first)return false;
    const auto tasks=a.at<Task>(0);
    const auto& l=tasks[left.first];
    const auto& r=tasks[right.first];
    if(Up?l.up!=r.up:l.down!=r.down)return false;
    group=left;
    return true;
}

// Two full groups of the same expert can share every decoded packet.
// Each Y workgroup takes half the features of both groups. Keep the two
// 64-row panels separate so the down projection can read them as usual.
DEVICE void paired_panel_up(Args a,Group left){
    const int base=left.first-a.n[0], lane=tid()%32, u=lane%16;
    const auto w=global_ptr<const u8>(a.at<Task>(0)[left.first].up);
    const int tile=(gy()&1)*128+gx()*4+wave_id();
    const auto x=a.at<h16>(1)+base*48+u;
    acc8 acc[8]={};
    #pragma unroll 1
    for(int k=0;k<24;k++){
        auto packet=w+((tile*16+u)*24+k)*17;
        h16 lo=mx_fragment(packet,0),hi=mx_fragment(packet,1);
        const auto src=x+k*128;
        #pragma unroll
        for(int side=0;side<2;side++){
            #pragma unroll
            for(int i=0;i<8;i++){
                int rel=(i/4)*64*48+(i%4)*16;
                acc[i]=product(src[rel+side*64],side?hi:lo,acc[i]);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<8;i++){
        auto offset=(base+(i/4)*64)*4096+(tile*64+(i%4)*16+lane/16)*16+u;
        #pragma unroll
        for(int q=0;q<8;q++){
            float z=square_relu(acc[i][q]);
            asm("" : "+v"(z));
            a.at<f16>(2)[offset+32*q]=(f16)z;
        }
    }
}
KERNEL __attribute__((amdgpu_flat_work_group_size(128,128)))
void staged_pairs(Args a){
    auto g=a.at<Group>(3)[gy()];
    if(paired_groups<true>(a,g))paired_panel_up(a,g);
    else if(g.count>48)expert_panel<true,4,2,true,4>(a,g);
    else if(g.count>32)expert_panel<true,3,2,true,4>(a,g);
    else if(g.count>16)expert_panel<true,2,2,true,4>(a,g);
    else expert_panel<true,1,2,true,4>(a,g);
}
