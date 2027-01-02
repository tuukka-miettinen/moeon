// Decode four E2M1 nibbles into two packed f16x2 vectors. All levels are
// exact in f16 (low byte zero). v_fma_mix_f32 consumes each half directly.
using h2 = f16 __attribute__((ext_vector_type(2)));
DEVICE f4 unpack_levels(u32 code){
    u32 hi=mx_high(code);
    h2 p01=__builtin_bit_cast(h2,__builtin_amdgcn_perm(hi,0u,0x05000400u));
    h2 p23=__builtin_bit_cast(h2,__builtin_amdgcn_perm(hi,0u,0x07000600u));
    return f4{(float)p01[0],(float)p01[1],(float)p23[0],(float)p23[1]};
}

// The 768-wide up projection has exactly three iterations. Read four
// packets per lane at a time for the 4096-wide down projection.
template<int Steps> DEVICE float mx_packed_row(const u8 GLOBAL* w,const float GLOBAL* x,u32 width){
    const u32 lane=tid()&31,q=(lane&3)*4;
    float total=0;
    for(u32 start=lane>>2;start<width/32;start+=8*Steps){
        #pragma unroll
        for(u32 p=0;p<Steps;p++){
            u32 b=start+8*p;
            u32 off=17*b;
            u32 code=load4(w+off+1+q);
            f4 lo=unpack_levels(code),hi=unpack_levels(code>>4);
            f4 xx=*reinterpret_cast<const f4 GLOBAL*>(x+(b*32+q));
            f4 yy=*reinterpret_cast<const f4 GLOBAL*>(x+(b*32+q+16));
            float a=0,bv=0;
            #pragma unroll
            for(int i=0;i<4;i++){
                a=fma(lo[i],xx[i],a);
                bv=fma(hi[i],yy[i],bv);
            }
            total=fma(a+bv,mxscale(w[off]),total);
        }
    }
    return reduce32(total);
}
template<bool Up> DEVICE void fast_experts(Args a,u32 pos=gy()){
    auto job=a.at<Task>(0)[pos];
    u32 r=gx()*8+wave_id();
    constexpr u32 width=Up?768:4096;
    auto w=global_ptr<const u8>(Up?job.up:job.down)+(u64)r*(width/32*17);
    auto x=a.at(1)+(u64)(Up?job.input:pos)*width;
    float v=mx_packed_row<Up?3:4>(w,x,width);
    if(!(tid()&31))a.at(2)[(u64)(Up?pos:job.output)*(Up?4096:768)+r]=Up?square_relu(v):v;
}
KERNEL WG256 void fast_up(Args a){fast_experts<true>(a);}
KERNEL WG256 void fast_down(Args a){fast_experts<false>(a);}
KERNEL WG256 void pack3(Args a){packed_q8<3>(a);}
KERNEL WG256 void pack5(Args a){packed_q8<5>(a);}
KERNEL WG256 void pack6(Args a){packed_q8<6>(a);}

// Descriptor data precedes each layer. The compute stream can read it
// directly from the mapped CPU buffer while SDMA moves expert weights.
KERNEL void transfer_tasks(Args a){
    int i=gx()*256+tid();
    if(i<a.n[0])a.at<u32>(1)[i]=a.at<u32>(0)[i];
}

// A prefill tile shares its expert pointers across up to 64 rows.
// Copy the single tasks, group table and weights first, leaving a gap
// after the singles. Independent pairs of waves fill the gap from the
// per-group pointers and one output rank per tiled row.
KERNEL WG256 void transfer_tiles(Args a){
    const u32 singles=a.n[0], tiles=a.n[1], rows=a.n[2], words=a.n[3];
    const u32 blocks=(words+255)/256;
    if(gx()<blocks){
        const u32 i=gx()*256+tid();
        if(i<words)a.at<u32>(1)[i+(i<6*singles?0:6*rows)]=a.at<u32>(0)[i];
        return;
    }
    const u32 g=(gx()-blocks)*4+tid()/64;
    if(g>=tiles)return;
    const auto groups=a.at<u32>(0)+6*singles;
    const u32 begin=groups[2*g], offset=tid()%64;
    if(offset>=groups[2*g+1])return;
    const auto pointers=a.at<u64>(0)+words/2;
    const auto ranks=a.at<u32>(0)+words+4*tiles;
    const u32 i=begin+offset, rank=ranks[i-singles];
    a.at<Task>(1)[i]=Task{pointers[2*g],pointers[2*g+1],rank/10u,rank};
}

// Optional CPU route transfers. One workgroup handles exactly one
// 768-float vector. The CPU writes a destination per finished job.
KERNEL void save_latent(Args a){
    int i=gx()*192+tid();
    if(tid()<192)a.at<f4>(1)[i]=a.at<f4>(0)[i];
}
// CPU placement supplied one index per distinct token row.
KERNEL void gather_latent(Args a){
    if(tid()>=192)return;
    const unsigned i=a.at<u32>(2)[gx()]*192+tid();
    a.at<f4>(1)[i]=a.at<f4>(0)[i];
}
KERNEL void merge_host(Args a){
    if(tid()>=192)return;
    const unsigned slot=a.at<u32>(0)[gx()];
    const auto src=reinterpret_cast<const f4*>(a.at(0)+a.n[0]);
    a.at<f4>(1)[slot*192+tid()]=src[gx()*192+tid()];
}

// Reduce N dots in the same XOR order as reduce32. Each exchange gives
// the two halves of the wave different rows to keep. After log2(N)
// exchanges each lane needs only one sum. The remaining exchanges
// finish that row within a group of 32/N lanes.
template<int N,int Mask=16> DEVICE float reduce_expert_rows(float* v,u32 lane){
    if constexpr(Mask==0)return v[0];
    else if constexpr(N==1){
        v[0]+=partner<Mask>(v[0]);
        return reduce_expert_rows<1,Mask/2>(v,lane);
    }else{
        const bool right=(lane&Mask)!=0;
        #pragma unroll
        for(int r=0;r<N/2;r++){
            float mine=right?v[r+N/2]:v[r], other=right?v[r]:v[r+N/2];
            v[r]=mine+partner<Mask>(other);
        }
        return reduce_expert_rows<N/2,Mask/2>(v,lane);
    }
}

// A wave handles one or two tokens for the same expert. Reuse its
// unpacked weights and keep independent accumulators per token.
template<bool Up,int Rows,int Steps,int Tokens,bool FuseCombine=false,bool Packed=false>
DEVICE void expert_rows(Args a,u32 pos,u32 stripe){
    constexpr u32 width=Up?768:4096;
    constexpr u32 height=Up?4096:768;
    constexpr u32 blocks=width/32;
    const auto jobs=a.at<Task>(0)+pos;
    const u32 first=(stripe*8+wave_id())*Rows;
    const auto w=global_ptr<const u8>(Up?jobs[0].up:jobs[0].down)+(Packed?0:(u64)first*(blocks*17));
    const float GLOBAL* xbase[Tokens];
    #pragma unroll
    for(int t=0;t<Tokens;t++)xbase[t]=a.at(1)+(u64)(Up?jobs[t].input:pos+t)*width;
    const u32 lane=tid()&31,q=(lane&3)*4;
    float total[Rows][Tokens]={};
    for(u32 base=lane>>2;base<blocks;base+=8*Steps){
        #pragma unroll
        for(u32 p=0;p<Steps;p++){
            const u32 b=base+8*p;
            const u32 xoff=b*32+q;
            f4 xx[Tokens],yy[Tokens];
            #pragma unroll
            for(int t=0;t<Tokens;t++){
                xx[t]=*reinterpret_cast<const f4 GLOBAL*>(xbase[t]+xoff);
                yy[t]=*reinterpret_cast<const f4 GLOBAL*>(xbase[t]+xoff+16);
            }
            u32 codes[Rows];
            u8 exps[Rows];
            #pragma unroll
            for(u32 r=0;r<Rows;r++){
                const u32 woff=(r*blocks+b)*17;
                if constexpr(Packed){
                    auto ptr=reinterpret_cast<const u32 GLOBAL*>(w+(first+r)*384+b*16+q);
                    codes[r]=__builtin_nontemporal_load(ptr);
                    exps[r]=compact_exponent(w,first+r,b);
                }else{
                    codes[r]=load4(w+woff+1+q);
                    exps[r]=w[woff];
                }
            }
            #pragma unroll
            for(int r=0;r<Rows;r++){
                f4 lo=unpack_levels(codes[r]), hi=unpack_levels(codes[r]>>4);
                float scale=mxscale(exps[r]);
                #pragma unroll
                for(int t=0;t<Tokens;t++){
                    float left=0,right=0;
                    #pragma unroll
                    for(int k=0;k<4;k++){
                        left=fma(lo[k],xx[t][k],left);
                        right=fma(hi[k],yy[t][k],right);
                    }
                    total[r][t]=fma(left+right,scale,total[r][t]);
                }
            }
        }
    }
    if constexpr(Up && (Rows==8||Packed)){
        constexpr int N=Rows*Tokens, stride=32/N;
        static_assert(N<=32 && (N&(N-1))==0);
        float v[N];
        #pragma unroll
        for(int t=0;t<Tokens;t++){
            #pragma unroll
            for(int r=0;r<Rows;r++)v[t*Rows+r]=total[r][t];
        }
        const float y=reduce_expert_rows<N>(v,lane);
        if(lane%stride==0){
            const u32 i=lane/stride;
            a.at(2)[(u64)(pos+i/Rows)*height+first+i%Rows]=square_relu(y);
        }
    }else{
        #pragma unroll
        for(int t=0;t<Tokens;t++){
            const u64 offset=(u64)(Up?pos+t:jobs[t].output)*height+first;
            #pragma unroll
            for(int r=0;r<Rows;r++){
                float v=reduce32(total[r][t]);
                if(!lane)a.at(2)[offset+r]=Up?square_relu(v):v;
            }
        }
    }
    if constexpr(FuseCombine){
        constexpr u32 total_wgs=(height/(8*Rows))*10u;
        const u32 tok=pos/10u;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
        sync();
        SHARED u32 is_last;
        if(tid()==0){
            u32 old=__scoped_atomic_fetch_add(a.at<u32>(6)+tok,1u,__ATOMIC_ACQ_REL,__MEMORY_SCOPE_DEVICE);
            is_last=(old+1u==total_wgs)?1u:0u;
        }
        sync();
        if(!is_last)return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
        if(tid()==0)__scoped_atomic_store_n(a.at<u32>(6)+tok,0u,__ATOMIC_RELEASE,__MEMORY_SCOPE_DEVICE);
        float v[3], sum=0.f;
        #pragma unroll
        for(int k=0;k<3;k++){
            u32 i=tid()+256u*k;
            float y=0.f;
            #pragma unroll
            for(int p=0;p<10;p++){
                u32 rank=tok*10u+p;
                y=fma(a.at(2)[rank*LATENT+i],a.at(3)[rank],y);
            }
            sum=fma(y,y,sum); v[k]=y;
        }
        float inv=invsqrt(sum_group(sum)/LATENT+1e-5f);
        #pragma unroll
        for(int k=0;k<3;k++){
            u32 i=tid()+256u*k;
            a.at(5)[tok*LATENT+i]=v[k]*inv*a.at(4)[i];
        }
    }
}
// Compact rows have aligned codes. Stream them through the GPU
// while keeping the repeated activations and headers cacheable.
// Four output rows per wave preserve the same XOR reduction order.
KERNEL WG256 void compact_single_up(Args a){expert_rows<true,4,1,1,false,true>(a,gy(),gx());}
KERNEL WG256 void compact_paired_up(Args a){
    const u32 pairs=a.n[0];
    if(gy()<pairs)expert_rows<true,4,1,2,false,true>(a,gy()*2,gx());
    else expert_rows<true,4,1,1,false,true>(a,gy()+pairs,gx());
}
// The draft head and unpacked target keep the original MXFP4 layout.
KERNEL WG256 void single_up(Args a){expert_rows<true,8,1,1>(a,gy(),gx());}
KERNEL WG256 void single_up4(Args a){expert_rows<true,4,3,1>(a,gy(),gx());}
// Fused draft down projection + last-WG rank-ordered combine.
KERNEL WG256 void fast_down4_combine(Args a){expert_rows<false,4,4,1,true>(a,gy(),gx());}

// The paired jobs occupy the prefix of this dispatch. Each remaining
// group reads a single record after those pairs.
KERNEL WG256 void paired_up(Args a){
    const u32 pairs=a.n[0];
    if(gy()<pairs)expert_rows<true,8,1,2>(a,gy()*2,gx());
    else expert_rows<true,8,1,1>(a,gy()+pairs,gx());
}
// Each pair takes 48 blocks, each single takes 96. Skip the unused
// half row of blocks for an odd number of pairs.
KERNEL WG256 void paired_down(Args a){
    const int pairs=a.n[0];
    const int heads=(pairs+1)/2;
    if(gy()<heads){
        const int idx=2*gy()+gx()/48;
        if(idx<pairs)expert_rows<false,2,2,2>(a,idx*2,gx()%48);
    }else fast_experts<false>(a,gy()-heads+2*pairs);
}
