// MXFP4 E2M1 magnitudes in the high byte of binary16. These numbers
// represent twice the stored magnitude because mxscale includes 0.5.
using u32x8 = u32 __attribute__((ext_vector_type(8)));
DEVICE u32 mx_high(u32 q){
    u32 v=__builtin_amdgcn_perm(0x4a484644u,0x42403c00u,q&0x07070707u);
    return v|((q&0x08080808u)<<4);
}
DEVICE u32 mx_high_hi(u32 q){
    u32 v=__builtin_amdgcn_perm(0x4a484644u,0x42403c00u,(q>>4)&0x07070707u);
    return v|(q&0x80808080u);
}
DEVICE h16 mx_unpack_hi_bytes(Word4 d,f16 scale){
    u32x8 p;
    #pragma unroll
    for(int i=0;i<4;i++){
        p[2*i]=__builtin_amdgcn_perm(d[i],0u,0x05000400u);
        p[2*i+1]=__builtin_amdgcn_perm(d[i],0u,0x07000600u);
    }
    return __builtin_bit_cast(h16,p)*scale;
}
DEVICE h16 mx_fragment(const u8 GLOBAL* packet,int half){
    Word4 q,d;
    __builtin_memcpy(&q,packet+1,16);
    if(half){
        #pragma unroll
        for(int i=0;i<4;i++)d[i]=mx_high_hi(q[i]);
    }else{
        #pragma unroll
        for(int i=0;i<4;i++)d[i]=mx_high(q[i]);
    }
    return mx_unpack_hi_bytes(d,(f16)mxscale(*packet));
}
DEVICE Word4 load_mx_codes(const u8 GLOBAL* packet){
    Word4 q;
    __builtin_memcpy(&q,packet+1,16);
    return q;
}
template<bool Compact> DEVICE void mx_fragment_pair(const u8 GLOBAL* w,int row,int blocks,int b,h16& lo,h16& hi){
    Word4 q,d0,d1;
    f16 scale;
    if constexpr(Compact){
        q=*reinterpret_cast<const Word4 GLOBAL*>(w+384*row+16*b);
        scale=(f16)mxscale(compact_exponent(w,row,b));
    }else{
        const auto packet=w+(row*blocks+b)*17;
        q=load_mx_codes(packet);
        scale=(f16)mxscale(*packet);
    }
    #pragma unroll
    for(int i=0;i<4;i++){
        d0[i]=mx_high(q[i]);
        d1[i]=mx_high_hi(q[i]);
    }
    lo=mx_unpack_hi_bytes(d0,scale);
    hi=mx_unpack_hi_bytes(d1,scale);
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
// packet contiguously. Split panels add the residual of each activation.
// When two token tiles share a weight packet we decode it only once.
template<bool Up,int TM,int TN,bool Staged=false,int Waves=8,bool Split=false,bool Compact=false>
DEVICE void expert_panel(Args a,Group group,int first=0){
    constexpr int width=Up?768:4096;
    constexpr int height=Up?4096:768;
    const int lane=tid()&31, u=lane%16;
    static_assert(!Split||Staged);
    static_assert(!Compact||Up);
    constexpr int parts=Split?2:1;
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
        else packed[i]=a.at<h16>(1)+base*parts*(width/16)+src;
    }
    acc8 acc[TM][TN]={},low[TM][TN]={};
    #pragma unroll 1
    for(int k=0;k<width;k+=32){
        h16 v[TM][2],tail[TM][2];
        #pragma unroll
        for(int i=0;i<TM;i++){
            #pragma unroll
            for(int side=0;side<2;side++){
                if constexpr(Up&&!Staged)v[i][side]=afragment(x[i]+k+side*16);
                else{
                    auto src=packed[i]+(k/16+side)*parts*group.count;
                    v[i][side]=src[0];
                    if constexpr(Split)tail[i][side]=src[group.count];
                }
            }
        }
        #pragma unroll
        for(int j=0;j<TN;j++){
            int r=out+16*j+u;
            h16 lo,hi;
            mx_fragment_pair<Compact>(w,r,width/32,k/32,lo,hi);
            #pragma unroll
            for(int i=0;i<TM;i++){
                acc[i][j]=product(v[i][0],lo,acc[i][j]);
                acc[i][j]=product(v[i][1],hi,acc[i][j]);
                if constexpr(Split){
                    low[i][j]=product(tail[i][0],lo,low[i][j]);
                    low[i][j]=product(tail[i][1],hi,low[i][j]);
                }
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
                    if constexpr(Split)y=fma(0x1p-11f,low[i][j][q],y);
                    if constexpr(Up){
                        auto offset=base*parts*height+((r/16)*parts*group.count+t)*16+u;
                        // Preserve the original intermediate rounding. An empty
                        // constraint prevents a fused multiply directly to f16.
                        float z=square_relu(y);
                        asm("" : "+v"(z));
                        f16 high=(f16)z;
                        a.at<f16>(2)[offset]=high;
                        if constexpr(Split){
                            float residual=(z-(float)high)*0x1p11f;
                            asm("" : "+v"(residual));
                            a.at<f16>(2)[offset+16*group.count]=(f16)residual;
                        }
                    }else a.at(2)[tasks[t].output*height+r]=y;
                }
            }
        }
    }
}
template<bool Up,int TN,bool Compact=false> DEVICE void panel_job(Args a){
    auto g=a.at<Group>(3)[gy()];
    if(g.count>16)expert_panel<Up,2,TN,false,8,false,Compact>(a,g);
    else expert_panel<Up,1,TN,false,8,false,Compact>(a,g);
}
KERNEL void pair_up(Args a){panel_job<true,2>(a);}
KERNEL void pair_down(Args a){panel_job<false,2>(a);}
KERNEL void thin_up(Args a){panel_job<true,1>(a);}
KERNEL void compact_thin_up(Args a){panel_job<true,1,true>(a);}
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

// Group the 16-wide fragments by contraction index, then by token.
// In a split panel the leading values of all tokens are followed by
// their scaled residuals. Each wave covers eight consecutive tokens
// (4 lanes per token) so each 64B input load and 256B output store is coalesced.
template<bool Split> DEVICE void pack_expert_inputs(Args a){
    auto g=a.at<Group>(3)[gy()];
    const u32 lane=tid()&31u;
    const u32 t=wave_id()*8u+(lane>>2);
    if(t>=g.count)return;
    const u32 c4=lane&3u;
    const auto tasks=a.at<Task>(0)+g.first;
    const u32 base=g.first-a.n[0];
    const float GLOBAL* input=a.at(1)+(u64)tasks[t].input*768u+gx()*96u+c4*4u;
    constexpr u32 parts=Split?2u:1u;
    const u32 chunk0=gx()*6u;
    h4 GLOBAL* dst=a.at<h4>(2)+((u64)base*48u*parts+(u64)chunk0*parts*g.count+t)*4u+c4;
    #pragma unroll
    for(u32 p=0;p<6u;p++){
        f4 x=*reinterpret_cast<const f4 GLOBAL*>(input+p*16u);
        h4 hi=__builtin_convertvector(x,h4);
        dst[(u64)p*parts*g.count*4u]=hi;
        if constexpr(Split){
            f4 low=(x-__builtin_convertvector(hi,f4))*0x1p11f;
            #pragma unroll
            for(int i=0;i<4;i++){
                // Keep the FP32 subtraction separate from the final half cast.
                float v=low[i];
                asm("" : "+v"(v));
                low[i]=v;
            }
            dst[((u64)p*2u+1u)*g.count*4u]=__builtin_convertvector(low,h4);
        }
    }
}
KERNEL WG256 void pack_expert(Args a){pack_expert_inputs<false>(a);}
KERNEL WG256 void pack_expert_split(Args a){pack_expert_inputs<true>(a);}

// One wave covers up to 64 tokens and 32 output features.
// Both projections reuse the same half-fragment layout.
template<bool Up,bool Split=false,bool Compact=false> DEVICE void staged_job(Args a){
    auto g=a.at<Group>(3)[gy()];
    if(g.count>48)expert_panel<Up,4,2,true,8,Split,Compact>(a,g);
    else if(g.count>32)expert_panel<Up,(Split ? 3 : 4),2,true,8,Split,Compact>(a,g);
    else if(g.count>16)expert_panel<Up,2,2,true,8,Split,Compact>(a,g);
    else expert_panel<Up,1,2,true,8,Split,Compact>(a,g);
}
KERNEL void staged_up(Args a){staged_job<true>(a);}
KERNEL void staged_down(Args a){staged_job<false>(a);}
KERNEL WG256 void staged_split_up(Args a){staged_job<true,true>(a);}
KERNEL WG256 void compact_split_up(Args a){staged_job<true,true,true>(a);}
KERNEL WG256 void staged_split_down(Args a){staged_job<false,true>(a);}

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
template<bool Compact> DEVICE void paired_panel_up(Args a,Group left){
    const int base=left.first-a.n[0], lane=tid()%32, u=lane%16;
    const auto w=global_ptr<const u8>(a.at<Task>(0)[left.first].up);
    const int tile=(gy()&1)*128+gx()*4+wave_id();
    const auto x=a.at<h16>(1)+base*48+u;
    acc8 acc[8]={};
    #pragma unroll 1
    for(int k=0;k<24;k++){
        h16 lo,hi;
        mx_fragment_pair<Compact>(w,tile*16+u,24,k,lo,hi);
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
template<bool Compact> DEVICE void staged_pair_job(Args a){
    auto g=a.at<Group>(3)[gy()];
    if(paired_groups<true>(a,g))paired_panel_up<Compact>(a,g);
    else if(g.count>48)expert_panel<true,4,2,true,4,false,Compact>(a,g);
    else if(g.count>32)expert_panel<true,3,2,true,4,false,Compact>(a,g);
    else if(g.count>16)expert_panel<true,2,2,true,4,false,Compact>(a,g);
    else expert_panel<true,1,2,true,4,false,Compact>(a,g);
}
KERNEL __attribute__((amdgpu_flat_work_group_size(128,128)))
void staged_pairs(Args a){staged_pair_job<false>(a);}
KERNEL __attribute__((amdgpu_flat_work_group_size(128,128)))
void compact_staged_pairs(Args a){staged_pair_job<true>(a);}
