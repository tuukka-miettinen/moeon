// Scan 32 activations per wave and read only active 64-byte columns.
// The AVX2 workers share this layout. A 128 by 32 block begins with
// 128 exponents. Each of the next 32 lines holds one nibble per output.
// The two nibbles of a byte select rows i and i+8 within a 16-row group.
// A short batch writes eight partials to the reusable input workspace.
// The direct path keeps large batches within the original memory budget.
DEVICE f4 unpack_col_levels(u32 code){
    u32 hi=mx_high(code);
    f4 v;
    #pragma unroll
    for(int k=0;k<4;k++){
        u16 level=(u16)((hi>>(8*k))<<8);
        v[k]=(float)__builtin_bit_cast(f16,level);
    }
    return v;
}
template<int Parts,int Step,bool FuseSum=false> DEVICE void stripe_sum(Args a){
    constexpr int Ahead=8;
    const int lane=tid()&31,wave=wave_id(), stripe=gx()/Parts, part=gx()%Parts;
    const auto job=a.at<Task>(0)[gy()];
    const int block0=128*stripe;
    const auto weights=global_ptr<const u8>(job.down)+block0*128*17;
    const float GLOBAL* values=a.at(1)+gy()*4096;
    const int row0=16*(lane/4)+2*(lane&3);
    f4 sum={};
    for(int group=0;group<16/Parts;group+=Step){
    #pragma unroll
    for(int roll=0;roll<Step;roll++){
        int i=part*8+wave+Parts*8*(group+roll);
        const auto w=weights+i*128*17;
        const float mine=values[i*32+lane];
        u32 bits=__builtin_amdgcn_ballot_w32(mine!=0.f);
        f4 partial={};
        const auto s0=*reinterpret_cast<const u16 GLOBAL*>(w+row0);
        const auto s1=*reinterpret_cast<const u16 GLOBAL*>(w+row0+8);
        // Keep several independent cache line reads in flight. Lane
        // indices are uniform within a wave. A sentinel at bit 31
        // makes ctz defined for an empty mask, including a partial
        // last group. Only real columns are loaded and accumulated.
        while(bits){
            u32 codes[Ahead],indices[Ahead];
            const unsigned take=__builtin_popcount(bits);
            #pragma unroll
            for(int j=0;j<Ahead;j++){
                indices[j]=__builtin_ctz(bits | 0x80000000u);
                const auto p=reinterpret_cast<const u16 GLOBAL*>(w+128+indices[j]*64)+lane;
                codes[j]=bits?*p:0;
                bits&=bits-1;
            }
            // Consume in ascending bit order to preserve each FP32 sum.
            #pragma unroll
            for(int k=0;k<Ahead;k++){
                if(k<take){
                    const auto code=codes[k];
                    const f4 f=unpack_col_levels(code|(code<<12));
                    const float value=__builtin_bit_cast(float,__builtin_amdgcn_readlane(__builtin_bit_cast(int,mine),indices[k]));
                    #pragma unroll
                    for(int r=0;r<4;r++)partial[r]=fma(f[r],value,partial[r]);
                }
            }
        }
        const u32 s=s0|((u32)s1<<16);
        #pragma unroll
        for(int r=0;r<4;r++)sum[r]=fma(partial[r],mxscale((s>>(r*8))&255),sum[r]);
    }}
    SHARED f4 tile[256];
    tile[tid()]=sum;
    sync();
    if(tid()<128){
        int i=tid()&31, side=tid()/32, first=16*(i/4)+2*(i&3)+(side&1)+8*(side>>1);
        float out=0;
        #pragma unroll
        for(int k=0;k<8;k++)out+=tile[k*32+i][side];
        a.at(2)[((Parts==1?job.output:gy())*Parts+part)*768+stripe*128+first]=out;
    }
    if constexpr(FuseSum){
        __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
        sync();
        SHARED u32 is_last;
        const u32 slot=gy()*6+(u32)stripe;
        if(tid()==0){
            u32 old=__scoped_atomic_fetch_add(a.at<u32>(4)+slot,1u,__ATOMIC_ACQ_REL,__MEMORY_SCOPE_DEVICE);
            is_last=(old+1u==(u32)Parts)?1u:0u;
        }
        sync();
        if(!is_last)return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
        if(tid()==0)__scoped_atomic_store_n(a.at<u32>(4)+slot,0u,__ATOMIC_RELEASE,__MEMORY_SCOPE_DEVICE);
        if(tid()<128){
            const u32 col=(u32)stripe*128+tid();
            const float GLOBAL* data=a.at(2)+gy()*768*Parts+col;
            float result=0;
            #pragma unroll
            for(int j=0;j<Parts;j++)result+=data[768*j];
            a.at(3)[job.output*768+col]=result;
        }
    }
}
template<int Parts> DEVICE void stripe_reduce(Args a){
    const int idx=gx()*256+tid();
    const float* data=a.at(0)+gy()*768*Parts+idx;
    float result=0;
    #pragma unroll
    for(int j=0;j<Parts;j++)result+=data[768*j];
    a.at(1)[a.at<Task>(2)[gy()].output*768+idx]=result;
}
KERNEL WG256 void column_down(Args a){stripe_sum<1,2>(a);}
KERNEL WG256 void column_parts(Args a){stripe_sum<8,2>(a);}
KERNEL WG256 void column_parts_sum(Args a){stripe_sum<8,2,true>(a);}
KERNEL WG256 void column_sum(Args a){stripe_reduce<8>(a);}

// Four waves share 128 output rows, or 64 when processing two panels.
// One lane per row loads a word from each of four consecutive columns.
// Transpose the bytes for a single aligned load at the WMMA input.
template<int Rows> DEVICE Word4 load_columns(const u8 GLOBAL* cols){
    if(Rows<128 && tid()>=Rows)return {};
    const auto src=reinterpret_cast<const u32 GLOBAL*>(cols+128)+64*(tid()/(Rows/8))+tid()%(Rows/8);
    return Word4{src[0],src[16],src[32],src[48]};
}
template<int Rows> DEVICE void turn(Word4 words,u32* tile){
    if(Rows<128 && tid()>=Rows)return;
    int k=tid()/(Rows/8), j=tid()%(Rows/8);
    auto ab0=__builtin_amdgcn_perm(words[1],words[0],0x05010400);
    auto ab1=__builtin_amdgcn_perm(words[1],words[0],0x07030602);
    auto cd0=__builtin_amdgcn_perm(words[3],words[2],0x05010400);
    auto cd1=__builtin_amdgcn_perm(words[3],words[2],0x07030602);
    // Two 16-channel halves, each with four words per row pair.
    // The four writes below supply one word to four adjacent pairs.
    auto dst=tile+2*Rows*(k/4)+16*j+k%4;
    dst[0]=__builtin_amdgcn_perm(cd0,ab0,0x05040100);
    dst[4]=__builtin_amdgcn_perm(cd0,ab0,0x07060302);
    dst[8]=__builtin_amdgcn_perm(cd1,ab1,0x05040100);
    dst[12]=__builtin_amdgcn_perm(cd1,ab1,0x07060302);
}
template<int Rows> DEVICE h16 unturn(const u32* tile,int row,f16 scale,int side){
    int pair=row/16*8+row%8;
    Word4 src=*reinterpret_cast<const Word4*>(tile+4*pair+2*Rows*side);
    Word4 d;
    #pragma unroll
    for(int i=0;i<4;i++)d[i]=mx_high(src[i]>>((row&8)>>1));
    bytes16 hi=__builtin_bit_cast(bytes16,d),lo={};
    auto pairs=__builtin_shufflevector(lo,hi,0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23,
                                        8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31);
    return __builtin_bit_cast(h16,pairs)*scale;
}
template<int TM,bool Split=false> DEVICE void column_group(Args a,Group group){
    static_assert(!Split||TM<=4);
    constexpr int parts=Split?2:1;
    // Paired groups split each 128-row stripe in half. Both workgroups
    // consume two separate 64-token panels and keep eight accumulators.
    constexpr int width=4096, height=768, TN=TM==8?1:2;
    constexpr int Rows=64*TN;
    const int first=(gy()&1)*(128-Rows);
    constexpr int blocks=width/32, bytes=128*17;
    const int lane=tid()&31, u=lane%16;
    const int out=first+gx()*128+16*TN*wave_id();
    SHARED __attribute__((aligned(16))) u32 buf[2][4*Rows];
    const auto tasks=a.at<Task>(0)+group.first;
    const auto w=global_ptr<const u8>(tasks[0].down)+gx()*blocks*bytes;
    const int base=group.first-a.n[0];
    const h16 GLOBAL* packed[TM];
    #pragma unroll
    for(int i=0;i<TM;i++){
        int src=u+16*(i%4);
        if constexpr(TM!=8)src=src<group.count?src:0;
        packed[i]=a.at<h16>(1)+(base+(i/4)*64)*parts*(width/16)+src;
    }
    acc8 acc[TM][TN]={},low[TM][TN]={};
    Word4 next=load_columns<Rows>(w+first/2);
    #pragma unroll 1
    for(int block=0;block<blocks;block++){
        // Alternating tiles let us write while other waves finish
        // reading the previous tile. One barrier publishes all 128
        // lanes and protects the tile that will be reused next.
        auto tile=buf[block&1];
        turn<Rows>(next,tile);
        sync();
        // Wrap the unused final prefetch inside this stripe.
        next=load_columns<Rows>(w+first/2+((block+1)%blocks)*bytes);
        if constexpr(TM==8){
            // Each wave computes one 16-row output tile. Decode it once
            // and stream both groups of four input tiles through it.
            const int local=out%128+u;
            f16 scale=(f16)mxscale(w[block*bytes+local]);
            h16 lo=unturn<Rows>(tile,local-first,scale,0);
            h16 hi=unturn<Rows>(tile,local-first,scale,1);
            #pragma unroll
            for(int i=0;i<TM;i++){
                acc[i][0]=product(packed[i][2*block*64],lo,acc[i][0]);
                acc[i][0]=product(packed[i][(2*block+1)*64],hi,acc[i][0]);
            }
            continue;
        }
        h16 v[TM][2],tail[TM][2];
        #pragma unroll
        for(int i=0;i<TM;i++){
            #pragma unroll
            for(int side=0;side<2;side++){
                auto src=packed[i]+(2*block+side)*parts*group.count;
                v[i][side]=src[0];
                if constexpr(Split)tail[i][side]=src[group.count];
            }
        }
        #pragma unroll
        for(int j=0;j<TN;j++){
            const int local=(out+16*j+u)%128;
            f16 scale=(f16)mxscale(w[block*bytes+local]);
            h16 lo=unturn<Rows>(tile,local,scale,0),hi=unturn<Rows>(tile,local,scale,1);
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
            int t=i*16+q*2+lane/16;
            if(TM==8 || t<group.count){
                #pragma unroll
                for(int j=0;j<TN;j++){
                    int r=out+16*j+u;
                    float y=acc[i][j][q];
                    if constexpr(Split)y=fma(0x1p-11f,low[i][j][q],y);
                    a.at(2)[tasks[t].output*height+r]=y;
                }
            }
        }
    }
}
template<bool Split> DEVICE void column_job(Args a){
    auto group=a.at<Group>(3)[gy()];
    if(!Split&&paired_groups<false>(a,group))column_group<8>(a,group);
    else if(group.count>48)column_group<4,Split>(a,group);
    else if(group.count>32)column_group<3,Split>(a,group);
    else if(group.count>16)column_group<2,Split>(a,group);
    else column_group<1,Split>(a,group);
}
KERNEL WG128 void column_prefill(Args a){column_job<false>(a);}
KERNEL WG128 void column_split(Args a){column_job<true>(a);}
