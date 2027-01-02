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
template<int Parts,int Step,int Rows=1> DEVICE void stripe_sum(Args a){
    static_assert(Rows==1 || (Rows==2 && Parts==1));
    constexpr int Ahead=Rows==2?16:8;
    const int lane=tid()&31,wave=wave_id(), stripe=gx()/Parts, part=gx()%Parts;
    const auto jobs=a.at<Task>(0)+gy()*Rows;
    const int block0=128*stripe;
    const auto weights=global_ptr<const u8>(jobs[0].down)+block0*128*17;
    const float GLOBAL* values=a.at(1)+gy()*Rows*4096;
    const int row0=16*(lane/4)+2*(lane&3);
    f4 sum[Rows]={};
    for(int group=0;group<16/Parts;group+=Step){
    #pragma unroll
    for(int roll=0;roll<Step;roll++){
        int i=part*8+wave+Parts*8*(group+roll);
        const auto w=weights+i*128*17;
        // The paired up projection puts two rows of the same expert
        // together. Fetch the union of active columns once, then skip
        // zeros independently to retain each row's exact FMA sequence.
        float mine[Rows];
        bool active=false;
        #pragma unroll
        for(int h=0;h<Rows;h++){
            mine[h]=values[h*4096+i*32+lane];
            active|=(mine[h]!=0.f);
        }
        u32 bits=__builtin_amdgcn_ballot_w32(active);
        f4 partial[Rows]={};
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
                    #pragma unroll
                    for(int h=0;h<Rows;h++){
                        const float value=__builtin_bit_cast(float,__builtin_amdgcn_readlane(__builtin_bit_cast(int,mine[h]),indices[k]));
                        if(Rows==1 || value!=0.f){
                            #pragma unroll
                            for(int r=0;r<4;r++)partial[h][r]=fma(f[r],value,partial[h][r]);
                        }
                    }
                }
            }
        }
        const u32 s=s0|((u32)s1<<16);
        #pragma unroll
        for(int r=0;r<4;r++){
            const float scale=mxscale((s>>(r*8))&255);
            #pragma unroll
            for(int h=0;h<Rows;h++)sum[h][r]=fma(partial[h][r],scale,sum[h][r]);
        }
    }}
    SHARED f4 tile[Rows][256];
    #pragma unroll
    for(int h=0;h<Rows;h++)tile[h][tid()]=sum[h];
    sync();
    if(tid()<Rows*128){
        int h=tid()/128, side=wave&3, first=row0+(side&1)+8*(side>>1);
        float out=0;
        #pragma unroll
        for(int k=0;k<8;k++)out+=tile[h][k*32+lane][side];
        a.at(2)[((Parts==1?jobs[h].output:gy())*Parts+part)*768+stripe*128+first]=out;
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
KERNEL WG256 void column_paired_down(Args a){
    const u32 pairs=a.n[0];
    if(gy()<pairs){
        stripe_sum<1,1,2>(a);
    }else{
        // Each preceding workgroup consumed one extra descriptor and row.
        a.p[0]+=(u64)pairs*sizeof(Task);
        a.p[1]+=(u64)pairs*4096*sizeof(float);
        stripe_sum<1,2>(a);
    }
}
KERNEL WG256 void column_parts(Args a){stripe_sum<8,2>(a);}
KERNEL WG256 void column_sum(Args a){stripe_reduce<8>(a);}

// Short batches split each output stripe across eight workgroups. Each
// wave therefore owns exactly two distant packets. Issue reads from both
// active masks before consuming either. Keep their FP32 dots independent
// and apply the scales in the same order as stripe_sum<8,2>.
KERNEL WG256 void column_parts_sum(Args a){
    constexpr int Parts=8, Ahead=4;
    const int lane=tid()&31, stripe=gx()/Parts, part=gx()%Parts;
    const int first=part*8+wave_id();
    const auto job=a.at<Task>(0)[gy()];
    const auto weights=global_ptr<const u8>(job.down)+stripe*128*128*17;
    const auto values=a.at(1)+gy()*4096;
    const int row0=16*(lane/4)+2*(lane&3);
    u32 active[2],scales[2];
    float val[2];
    f4 dots[2]={};
    #pragma unroll
    for(int p=0;p<2;p++){
        const int i=first+64*p;
        const auto w=weights+i*128*17;
        val[p]=values[i*32+lane];
        active[p]=__builtin_amdgcn_ballot_w32(val[p]!=0.f);
        const auto s0=*reinterpret_cast<const u16 GLOBAL*>(w+row0);
        const auto s1=*reinterpret_cast<const u16 GLOBAL*>(w+row0+8);
        scales[p]=s0|((u32)s1<<16);
    }
    #pragma unroll 1
    while(active[0]|active[1]){
        u32 code[2][Ahead],index[2][Ahead],take[2];
        #pragma unroll
        for(int p=0;p<2;p++){
            const auto cols=weights+(first+64*p)*128*17+128;
            take[p]=__builtin_popcount(active[p]);
            #pragma unroll
            for(int j=0;j<Ahead;j++){
                if(!active[p])break;
                const u32 k=__builtin_ctz(active[p]);
                index[p][j]=k;
                const auto src=reinterpret_cast<const u16 GLOBAL*>(cols+64*k)+lane;
                code[p][j]=__builtin_nontemporal_load(src);
                active[p]&=active[p]-1;
            }
        }
        #pragma unroll
        for(int p=0;p<2;p++){
            #pragma unroll
            for(int j=0;j<Ahead;j++){
                if(j<take[p]){
                    const u32 word=code[p][j];
                    const f4 f=unpack_levels(word|(word<<12));
                    const float v=__builtin_bit_cast(float,__builtin_amdgcn_readlane(__builtin_bit_cast(int,val[p]),index[p][j]));
                    #pragma unroll
                    for(int r=0;r<4;r++)dots[p][r]=fma(f[r],v,dots[p][r]);
                }
            }
        }
    }

    f4 sum={};
    #pragma unroll
    for(int p=0;p<2;p++){
        #pragma unroll
        for(int r=0;r<4;r++)sum[r]=fma(dots[p][r],mxscale((scales[p]>>(8*r))&255),sum[r]);
    }
    // A single wave reduces four adjacent components at once. Preserve
    // this order in scratch and restore the row permutation only once.
    SHARED f4 tile[256];
    tile[tid()]=sum;
    sync_lds();
    if(tid()>=32)return;
    f4 row={};
    #pragma unroll
    for(int k=0;k<8;k++)row+=tile[k*32+lane];
    const auto parts=a.at<f4>(2)+gy()*Parts*192+stripe*32+lane;
    parts[part*192]=row;

    // Only the first wave wrote partials. Publish them before electing
    // the last such wave in this stripe. Six counters per job fit in
    // the 1,024-word buffer for up to 170 jobs.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
    __builtin_amdgcn_wave_barrier();
    const u32 slot=gy()*6+(u32)stripe;
    u32 last=0;
    if(!lane){
        u32 old=__scoped_atomic_fetch_add(a.at<u32>(4)+slot,1u,__ATOMIC_ACQ_REL,__MEMORY_SCOPE_DEVICE);
        last=(old+1u==(u32)Parts)?1u:0u;
    }
    if(!__builtin_amdgcn_readfirstlane(last))return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
    if(!lane)__scoped_atomic_store_n(a.at<u32>(4)+slot,0u,__ATOMIC_RELEASE,__MEMORY_SCOPE_DEVICE);

    // Keep the same component and part order as the scalar reduction.
    f4 result={};
    #pragma unroll
    for(int p=0;p<Parts;p++)result+=parts[p*192];
    using PairF=float __attribute__((ext_vector_type(2)));
    auto out=reinterpret_cast<PairF GLOBAL*>(a.at(3)+job.output*768+stripe*128+row0);
    out[0]=PairF{result[0],result[1]};
    out[4]=PairF{result[2],result[3]};
}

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
    return mx_unpack_hi_bytes(d,scale);
}
template<int TM,int TN=2,bool Split=false> DEVICE void column_group(Args a,Group group,u32 (*buf)[512]){
    static_assert(!Split||TM<=4);
    constexpr int parts=Split?2:1;
    // Paired non-split groups process all 128 output rows of the stripe across
    // both 64-token panels in one workgroup (TM=8, TN=2), keeping all 128
    // threads active in load_columns/turn and halving activation reads.
    constexpr int width=4096, height=768;
    constexpr int Rows=64*TN;
    const int first=(TN==1)?((gy()&1)*64):0;
    constexpr int blocks=width/32, bytes=128*17;
    const int lane=tid()&31, u=lane%16;
    const int out=first+gx()*128+16*TN*wave_id();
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
        // reading the previous tile. An LDS-only barrier avoids
        // invalidating the CU L1 cache on every contraction step.
        auto tile=buf[block&1];
        turn<Rows>(next,tile);
        sync_lds();
        // Wrap the unused final prefetch inside this stripe.
        next=load_columns<Rows>(w+first/2+((block+1)%blocks)*bytes);
        if constexpr(TM==8){
            h16 v0[8],v1[8];
            #pragma unroll
            for(int i=0;i<8;i++){
                v0[i]=packed[i][2*block*64];
                v1[i]=packed[i][(2*block+1)*64];
            }
            #pragma unroll
            for(int j=0;j<TN;j++){
                const int local=(out+16*j+u)%128;
                f16 scale=(f16)mxscale(w[block*bytes+local]);
                h16 lo=unturn<Rows>(tile,local-first,scale,0);
                h16 hi=unturn<Rows>(tile,local-first,scale,1);
                #pragma unroll
                for(int i=0;i<8;i++){
                    acc[i][j]=product(v0[i],lo,acc[i][j]);
                    acc[i][j]=product(v1[i],hi,acc[i][j]);
                }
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
    SHARED __attribute__((aligned(16))) u32 buf[2][512];
    auto group=a.at<Group>(3)[gy()];
    if(!Split&&paired_groups<false>(a,group)){
        if(gy()&1)return;
        column_group<8,2,false>(a,group,buf);
    }
    else if(group.count>48)column_group<4,2,Split>(a,group,buf);
    else if(group.count>32)column_group<3,2,Split>(a,group,buf);
    else if(group.count>16)column_group<2,2,Split>(a,group,buf);
    else column_group<1,2,Split>(a,group,buf);
}
KERNEL WG128 void column_prefill(Args a){column_job<false>(a);}
KERNEL WG128 void column_split(Args a){column_job<true>(a);}
