// Select ten routes on-device. Use lexicographic score/id order and
// normalize the unbiased sigmoid values only after the final selection.
struct Candidate{float rank,id;};
DEVICE Candidate better(Candidate a,Candidate b){
    return a.rank>b.rank || (a.rank==b.rank && a.id<b.id)?a:b;
}
template<int Mask> DEVICE Candidate round_best(Candidate c){
    return better(c,{partner<Mask>(c.rank),partner<Mask>(c.id)});
}
DEVICE Candidate winner(Candidate c){
    c=round_best<16>(c); c=round_best<8>(c); c=round_best<4>(c);
    c=round_best<2>(c); return round_best<1>(c);
}
struct Selected{u32 id;float weight;};
DEVICE void select_routes(Args a){
    SHARED Candidate waves[8];
    SHARED Selected chosen[10];
    int i=tid(), t=gx();
    auto logits=a.at(0)+512*t;
    auto bias=a.at(1);
    float s=sigmoid(logits[i]),p=sigmoid(logits[i+256]);
    Candidate x={s+bias[i],(float)i},y={p+bias[i+256],(float)(i+256)};
    for(int k=0;k<10;k++){
        Candidate local=winner(better(x,y));
        if(!(i&31))waves[i/32]=local;
        sync();
        Candidate best=winner(waves[i&7]);
        if(best.id==x.id){
            chosen[k]={u32(best.id),s};x.rank=-__builtin_inff();
        }
        if(best.id==y.id){
            chosen[k]={u32(best.id),p};y.rank=-__builtin_inff();
        }
        sync();
    }
    if(i<10){
        float total=0;
        #pragma unroll
        for(int k=0;k<10;k++)total+=chosen[k].weight;
        a.at<Selected>(2)[10*t+i]={chosen[i].id,chosen[i].weight*(3.16f/total)};
    }
}

KERNEL void routes(Args a){select_routes(a);}

// Use independent groups to publish CPU inputs while the first
// groups choose their ten experts. The route fence covers both.
KERNEL void route_input(Args a){
    if(gx()<a.n[0]){
        select_routes(a);
    }else if(tid()<192){
        int i=(gx()-a.n[0])*192+tid();
        a.at<f4>(4)[i]=a.at<f4>(3)[i];
    }
}

// One wave shares an unquantized router row across eight tokens. Keep
// the accumulation order of frow so fine routing margins are preserved.
template<bool Bf16> DEVICE void gate8_impl(Args a){
    u32 row=gx()*8+wave_id(), first=gy()*8, n=a.n[0], lane=tid()&31;
    const auto wf=a.at(0)+(u64)row*3072;
    const auto wb=a.at<u16>(0)+(u64)row*3072;
    float acc[8]={};
    for(u32 k=lane;k<3072;k+=32){
        float g=Bf16?bf16_to_f32(wb[k]):wf[k];
        #pragma unroll
        for(u32 i=0;i<8;i++){
            u32 t=first+i<n?first+i:first;
            acc[i]=fma(g,a.at(1)[(u64)t*3072+k],acc[i]);
        }
    }
    #pragma unroll
    for(u32 i=0;i<8;i++){
        float r=reduce32(acc[i]);
        if(!lane&&first+i<n)a.at(2)[(u64)(first+i)*512+row]=r;
    }
}
KERNEL WG256 void gate8(Args a){gate8_impl<false>(a);}
KERNEL WG256 void gate8_bf16(Args a){gate8_impl<true>(a);}

// Keep a small rectangle of router scores in each wave. Reuse both
// float inputs while leaving the summation order of each dot unchanged.
template<int R,int T,bool Bf16> DEVICE void gate_block(Args a){
    const u32 row=(gx()*8+wave_id())*R;
    const u32 lane=tid()&31,first=gy()*T,n=a.n[0];
    float sum[R][T]={};
    for(u32 k=lane;k<HIDDEN;k+=32){
        float x[T];
        #pragma unroll
        for(int t=0;t<T;t++){
            u32 i=first+t<n?first+t:first;
            x[t]=a.at(1)[(u64)i*HIDDEN+k];
        }
        #pragma unroll
        for(int r=0;r<R;r++){
            float w=Bf16?bf16_to_f32(a.at<u16>(0)[(u64)(row+r)*HIDDEN+k]):a.at(0)[(u64)(row+r)*HIDDEN+k];
            #pragma unroll
            for(int t=0;t<T;t++)sum[r][t]=fma(w,x[t],sum[r][t]);
        }
    }
    #pragma unroll
    for(int r=0;r<R;r++){
        #pragma unroll
        for(int t=0;t<T;t++){
            float v=reduce32(sum[r][t]);
            if(!lane&&first+t<n)a.at(2)[(u64)(first+t)*512+row+r]=v;
        }
    }
}
KERNEL WG256 void gate4x4(Args a){gate_block<4,4,false>(a);}
KERNEL WG256 void gate4x4_bf16(Args a){gate_block<4,4,true>(a);}

// Pack the same hidden column from four different rows. Consecutive
// columns stay in consecutive lanes, preserving the FP32 dot products.
// The first 128 groups pack all 512 experts, then come the token rows.
KERNEL WG256 void pack_gate(Args a){
    const u32 g=gy(), col=gx()*256+tid();
    const bool weight=g<128;
    const u32 group=weight?g:g-128;
    auto dst=weight?a.at<f4>(2):a.at<f4>(3);
    f4 v;
    #pragma unroll
    for(u32 j=0;j<4;j++){
        const u32 row=4*group+j;
        if(weight){
            v[j]=a.at(0)[(u64)row*HIDDEN+col];
        }else{
            v[j]=row<a.n[0]?a.at(1)[(u64)row*HIDDEN+col]:0.f;
        }
    }
    dst[(u64)group*HIDDEN+col]=v;
}

// Each workgroup scores 32 experts for 32 tokens. Visit the experts in
// two 256-row strips. Each lane still sums k = lane + 32*m in FP32.
KERNEL WG256 void gate_bf16_lds(Args a){
    constexpr int R=8,T=16;
    const u32 n=a.n[0];
    const u32 groups=(n+31)/32, strip=gy()*2+gx()/8;
    const u32 w0=(gx()%8)*32+(strip>=groups?256:0);
    const u32 t0=(strip>=groups?strip-groups:strip)*32;
    const u32 id=tid(), w=wave_id(), lane=id&31u;
    const u32 wr=w%4, wt=w/4;

    // Pad the transposed tiles to put consecutive lanes in different
    // banks. Alternate buffers so the waves need one barrier per step.
    SHARED float s_w[2][32][33];
    SHARED float s_x[2][32][33];

    float sum[R][T]={};
    const u16 GLOBAL* wbase=a.at<u16>(0)+(u64)w0*HIDDEN;
    const float GLOBAL* xbase=a.at(1);
    const u32 c4=id&7u, row_step=id>>3;

    u64 w_tmp;
    f4 x_tmp;
    auto issue_loads=[&](u32 k0){
        w_tmp=*reinterpret_cast<const u64 GLOBAL*>(wbase+(u64)row_step*HIDDEN+k0+c4*4u);
        const u32 tok=t0+row_step<n?t0+row_step:t0;
        x_tmp=*reinterpret_cast<const f4 GLOBAL*>(xbase+(u64)tok*HIDDEN+k0+c4*4u);
    };
    auto commit_lds=[&](int buf){
        #pragma unroll
        for(int j=0;j<4;j++){
            s_w[buf][c4*4u+j][row_step]=bf16_to_f32((u16)(w_tmp>>(16*j)));
            s_x[buf][c4*4u+j][row_step]=x_tmp[j];
        }
    };

    issue_loads(0u);
    commit_lds(0);
    sync_lds();
    int cur=0;
    #pragma unroll 1
    for(u32 k0=0;k0<HIDDEN;k0+=32){
        if(k0+32<HIDDEN)issue_loads(k0+32);
        float wv[R], xv[T];
        #pragma unroll
        for(int r=0;r<R;r++)wv[r]=s_w[cur][lane][wr*R+r];
        #pragma unroll
        for(int t=0;t<T;t++)xv[t]=s_x[cur][lane][wt*T+t];
        #pragma unroll
        for(int t=0;t<T;t+=2){
            #pragma unroll
            for(int r=0;r<R;r+=2){
                sum[r][t]=fma(wv[r],xv[t],sum[r][t]);
                sum[r+1][t+1]=fma(wv[r+1],xv[t+1],sum[r+1][t+1]);
                sum[r+1][t]=fma(wv[r+1],xv[t],sum[r+1][t]);
                sum[r][t+1]=fma(wv[r],xv[t+1],sum[r][t+1]);
            }
        }
        if(k0+32<HIDDEN){
            cur^=1;
            commit_lds(cur);
            sync_lds();
        }
    }
    #pragma unroll
    for(int t=0;t<T;t++){
        const u32 tok=t0+wt*T+t;
        #pragma unroll
        for(int r=0;r<R;r++){
            float v=reduce32(sum[r][t]);
            if(!lane&&tok<n)a.at(2)[(u64)tok*512u+w0+wr*R+r]=v;
        }
    }
}

// Each wave consumes two groups of four experts and three groups of
// four tokens. Keep the same per-lane accumulation and XOR reduction.
KERNEL __attribute__((amdgpu_flat_work_group_size(256,256)))
void gate8x12(Args a){
    const u32 base=(gx()*8+tid()/32)*8,lane=tid()%32,first=gy()*12,n=a.n[0];
    float sum[8][12]={};
    #pragma unroll 1
    for(u32 at=lane;at<HIDDEN;at+=128){
        #pragma unroll
        for(int p=0;p<4;p++){
            u32 k=at+p*32;
            f4 x[3],w[2];
            #pragma unroll
            for(int t=0;t<3;t++){
                // For missing groups, reuse a valid tile and skip the store.
                const u32 i=first+t*4<n?first+t*4:first;
                x[t]=a.at<f4>(1)[i/4*HIDDEN+k];
            }
            #pragma unroll
            for(int j=0;j<2;j++)w[j]=a.at<f4>(0)[(base/4+j)*HIDDEN+k];
            #pragma unroll
            for(int i=0;i<96;i++){
                int t=i/8,r=i%8;
                sum[r][t]=fma(w[r/4][r%4],x[t/4][t%4],sum[r][t]);
            }
        }
    }
    #pragma unroll
    for(int g=0;g<2;g++){
        #pragma unroll
        for(int t=0;t<12;t++){
            f4 v;
            #pragma unroll
            for(int j=0;j<4;j++)v[j]=reduce32(sum[4*g+j][t]);
            if(!lane&&first+t<n)a.at<f4>(2)[(first+t)*128+base/4+g]=v;
        }
    }
}

// Small batches use both projections of the same pre-attention streams.
// Share a launch while preserving every FMA and reduction.
template<int Batch,int GateBatch,bool Bf16=false,int Waves=8,int ShrinkSteps=4>
DEVICE void twin_body(Args a){
    u32 wave=gx()*Waves+wave_id(), lane=tid()&31;
    constexpr u32 gates=(Batch+GateBatch-1)/GateBatch*512;
    if(wave>=gates){
        Args sa=a;
        sa.p[0]=a.p[3];sa.p[2]=a.p[4];
        sa.n[0]=3072;sa.n[1]=768;sa.n[2]=768;sa.n[3]=0;sa.n[4]=Batch;
        packed_row<Batch,ShrinkSteps>(sa,wave-gates);
        return;
    }
    const u32 row=wave%512, first=(wave/512)*GateBatch;
    const float GLOBAL* xbase[GateBatch];
    #pragma unroll
    for(int p=0;p<GateBatch;p++){
        const u32 t=(first+p)<Batch?first+p:first;
        xbase[p]=a.at(1)+(u64)t*HIDDEN;
    }
    float sum[GateBatch]={};
    if constexpr(Bf16){
        const auto weight=a.at<u16>(0)+(u64)row*HIDDEN;
        for(u32 base=0;base<96;base+=8){
            u16 gs[8];
            #pragma unroll
            for(u32 u=0;u<8;u++)gs[u]=weight[(base+u)*32+lane];
            if constexpr(GateBatch==1){
                float xs[8];
                #pragma unroll
                for(u32 u=0;u<8;u++)xs[u]=xbase[0][(base+u)*32+lane];
                #pragma unroll
                for(u32 u=0;u<8;u++)sum[0]=fma(bf16_to_f32(gs[u]),xs[u],sum[0]);
            }else{
                #pragma unroll
                for(u32 u=0;u<8;u++){
                    const u32 col=(base+u)*32+lane;
                    float g=bf16_to_f32(gs[u]);
                    #pragma unroll
                    for(int p=0;p<GateBatch;p++){
                        sum[p]=fma(g,xbase[p][col],sum[p]);
                    }
                }
            }
        }
    }else{
        const auto weight=a.at(0)+(u64)row*HIDDEN;
        #pragma unroll 8
        for(u32 i=0;i<96;i++){
            const u32 col=i*32+lane;
            float g=weight[col];
            #pragma unroll
            for(int p=0;p<GateBatch;p++){
                sum[p]=fma(g,xbase[p][col],sum[p]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<GateBatch;p++){
        float s=reduce32(sum[p]);
        if(!lane && first+p<Batch)a.at(2)[(u64)(first+p)*512+row]=s;
    }
}
template<int Batch,int GateBatch,bool Bf16=false> DEVICE void twin(Args a){
    twin_body<Batch,GateBatch,Bf16,8,4>(a);
}
KERNEL WG256 void twin1(Args a){twin<1,1,false>(a);}
KERNEL WG256 void twin2(Args a){twin<2,1,false>(a);}
KERNEL WG256 void twin3(Args a){twin<3,3,false>(a);}
KERNEL WG256 void twin4(Args a){twin<4,4,false>(a);}
KERNEL WG256 void twin5(Args a){twin<5,5,false>(a);}
KERNEL WG256 void twin6(Args a){twin<6,6,false>(a);}
KERNEL WG256 void twin7(Args a){twin<7,4,false>(a);}
KERNEL WG256 void twin8(Args a){twin<8,4,false>(a);}

KERNEL WG256 void twin_bf16_1(Args a){twin<1,1,true>(a);}
KERNEL WG256 void twin_bf16_2(Args a){twin<2,1,true>(a);}
KERNEL WG256 void twin_bf16_3(Args a){twin<3,3,true>(a);}
KERNEL WG256 void twin_bf16_4(Args a){twin<4,4,true>(a);}
KERNEL WG256 void twin_bf16_5(Args a){twin<5,5,true>(a);}
KERNEL WG256 void twin_bf16_6(Args a){twin<6,6,true>(a);}
KERNEL WG256 void twin_bf16_7(Args a){twin<7,4,true>(a);}
KERNEL WG256 void twin_bf16_8(Args a){twin<8,4,true>(a);}

// Let one wave select the experts for a token.
// Each lane owns 16 consecutive IDs. The lowest winning lane and its
// lowest matching column resolve exact ties in ascending ID order.
// Only ranks include the router bias. Normalize the original sigmoids.
DEVICE float highest_route(float value){
    value=__builtin_fmaxf(value,partner<16>(value));
    value=__builtin_fmaxf(value,partner<8>(value));
    value=__builtin_fmaxf(value,partner<4>(value));
    value=__builtin_fmaxf(value,partner<2>(value));
    return __builtin_fmaxf(value,partner<1>(value));
}
DEVICE void wave_routes(Args a){
    const u32 lane=tid(), t=gx();
    if(lane>=32)return;
    const auto logits=a.at(0)+512*t,bias=a.at(1);
    float scores[16],ranks[16];
    #pragma unroll
    for(int q=0;q<16;q++){
        u32 i=lane*16+q;
        scores[q]=sigmoid(logits[i]);
        ranks[q]=scores[q]+bias[i];
    }
    u32 out=0;
    float total=0,take=0;
    #pragma unroll 1
    for(u32 k=0;k<10;k++){
        float local=ranks[0];
        #pragma unroll
        for(int q=1;q<16;q++)local=__builtin_fmaxf(local,ranks[q]);
        float high=highest_route(local);
        u32 mask=__builtin_amdgcn_ballot_w32(high==local);
        u32 src=mask?__builtin_ctz(mask):0;
        u32 col=0;
        float value=0;
        #pragma unroll
        for(int j=15;j>=0;j--){
            if(ranks[j]==local){
                col=j;
                value=scores[j];
            }
        }
        u32 id=__builtin_amdgcn_readlane(16*lane+col,src);
        int bits=__builtin_amdgcn_readlane(__builtin_bit_cast(int,value),src);
        float win=__builtin_bit_cast(float,bits);
        #pragma unroll
        for(int j=0;j<16;j++){
            if(id==16*lane+j)ranks[j]=-__builtin_inff();
        }
        total+=win;
        if(lane==k){out=id;take=win;}
    }
    if(lane<10)a.at<Selected>(2)[10*t+lane]={out,take*(3.16f/total)};
}

// Multi-wave exact top-10 election: each of `Waves` waves finds its own
// top-10 in ascending ID tie-break order, then merges via exact rank counts
// and sums unbiased sigmoids in rank order 0..9.
template<int Waves> DEVICE void elect_token(
    const float GLOBAL* logits,
    const float GLOBAL* bias,
    Selected GLOBAL* out
){
    constexpr int N=16/Waves;
    const u32 i=tid(), w=wave_id(), lane=i&31;
    SHARED float best[Waves*10];
    SHARED Selected list[Waves*10];
    SHARED Selected picks[10];
    if(w<Waves){
        float rank[N], val[N];
        #pragma unroll
        for(int j=0;j<N;j++){
            const u32 pos=i*N+j;
            val[j]=sigmoid(logits[pos]);
            rank[j]=val[j]+bias[pos];
        }
        #pragma unroll 1
        for(int k=0;k<10;k++){
            float r0=rank[0];
            #pragma unroll
            for(int j=1;j<N;j++)r0=__builtin_fmaxf(r0,rank[j]);
            float high=highest_route(r0);
            u32 mask=__builtin_amdgcn_ballot_w32(high==r0);
            u32 src=mask?__builtin_ctz(mask):0;
            u32 col=0;
            float score=val[0];
            #pragma unroll
            for(int j=N-1;j>=0;j--){
                if(rank[j]==r0){col=j;score=val[j];}
            }
            if(lane==src){
                list[w*10+k]={i*N+col,score};
                best[w*10+k]=high;
            }
            #pragma unroll
            for(int j=0;j<N;j++){
                if(lane==src && col==j)rank[j]=-__builtin_inff();
            }
        }
    }
    sync();
    if(i<Waves*10){
        const int row=i/10, k=i%10;
        float r0=best[i];
        u32 place=k;
        #pragma unroll
        for(int l=0;l<Waves-1;l++){
            const int target=l+(l>=row);
            #pragma unroll
            for(int j=0;j<10;j++){
                float v=best[10*target+j];
                place+=target<row?v>=r0:v>r0;
            }
        }
        if(place<10)picks[place]=list[i];
    }
    sync();
    if(i<10){
        float total=0;
        #pragma unroll
        for(int j=0;j<10;j++)total+=picks[j].weight;
        out[i]={picks[i].id,picks[i].weight*(3.16f/total)};
    }
}

// Parallel per-token fused twin BF16 + exact route selection (+ optional host_latent copy).
// Each token's gate WGs arrive independently on flag[t] so all Batch tokens elect routes
// concurrently on separate CUs, overlapped with pure-u32 q8_rows shrink WGs; shrink WGs
// arrive on flag[Batch] to copy latent -> host_latent when a.p[7] != 0.
template<int Batch,int Waves=8,int ElectWaves=4,int ShrinkSteps=6>
DEVICE void twin_par_route_impl(Args a){
    const u32 wave=gx()*Waves+wave_id(), lane=tid()&31;
    constexpr u32 gates=Batch*512;
    constexpr u32 gate_wgs_per_tok=512/Waves;
    constexpr u32 shrink_wgs=768/Waves;
    SHARED u32 last_wg;
    if(wave>=gates){
        Args sa=a;
        sa.p[0]=a.p[3];sa.p[2]=a.p[4];
        sa.n[0]=3072;sa.n[1]=768;sa.n[2]=768;sa.n[3]=0;sa.n[4]=Batch;
        q8_rows<Batch,ShrinkSteps,1,1>(sa,wave-gates);
        if(!a.p[7])return;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
        sync();
        if(tid()==0){
            u32 old=__scoped_atomic_fetch_add(a.at<u32>(8)+Batch,1u,__ATOMIC_ACQ_REL,__MEMORY_SCOPE_DEVICE);
            last_wg=(old+1u==shrink_wgs)?1u:0u;
        }
        sync();
        if(!last_wg)return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
        if(tid()==0)__scoped_atomic_store_n(a.at<u32>(8)+Batch,0u,__ATOMIC_RELEASE,__MEMORY_SCOPE_DEVICE);
        auto dst=a.at<f4>(7), src=a.at<f4>(4);
        for(u32 i=tid();i<Batch*192;i+=Waves*32)dst[i]=src[i];
        return;
    }
    const u32 row=wave&511, tok=wave>>9;
    const auto xbase=a.at(1)+(u64)tok*HIDDEN;
    const auto weight=a.at<u16>(0)+(u64)row*HIDDEN;
    float sum=0;
    for(u32 base=0;base<96;base+=8){
        u16 gs[8];
        float xs[8];
        #pragma unroll
        for(u32 u=0;u<8;u++)gs[u]=weight[(base+u)*32+lane];
        #pragma unroll
        for(u32 u=0;u<8;u++)xs[u]=xbase[(base+u)*32+lane];
        #pragma unroll
        for(u32 u=0;u<8;u++)sum=fma(bf16_to_f32(gs[u]),xs[u],sum);
    }
    float s=reduce32(sum);
    if(!lane)a.at(2)[(u64)tok*512+row]=s;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
    sync();
    if(tid()==0){
        u32 old=__scoped_atomic_fetch_add(a.at<u32>(8)+tok,1u,__ATOMIC_ACQ_REL,__MEMORY_SCOPE_DEVICE);
        last_wg=(old+1u==gate_wgs_per_tok)?1u:0u;
    }
    sync();
    if(!last_wg)return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
    if(tid()==0)__scoped_atomic_store_n(a.at<u32>(8)+tok,0u,__ATOMIC_RELEASE,__MEMORY_SCOPE_DEVICE);
    elect_token<ElectWaves>(a.at(2)+512*tok, a.at(5), a.at<Selected>(6)+10*tok);
}
KERNEL WG256 void twin_bf16_route_1(Args a){twin_par_route_impl<1,8,8,8>(a);}
KERNEL WG256 void twin_bf16_route_2(Args a){twin_par_route_impl<2,8,4,6>(a);}
KERNEL WG256 void twin_bf16_route_3(Args a){twin_par_route_impl<3,8,4,4>(a);}
KERNEL WG256 void twin_bf16_route_4(Args a){twin_par_route_impl<4,8,4,4>(a);}

// Routing uses the normalized shortcut in y. The last Batch groups
// independently mix and normalize the three residual streams into x.
// All outputs are consumed on this stream after the launch completes.
template<int Batch,int Elect,int Steps> DEVICE void route_read(Args a){
    constexpr u32 first=96+64*Batch;
    if(gx()<first){
        a.p[2]+=sizeof(float)*HIDDEN*Batch;
        twin_par_route_impl<Batch,8,Elect,Steps>(a);
    }else{
        a.p[3]=a.p[2];
        a.p[0]=a.p[9];a.p[1]=a.p[10];a.p[2]=a.p[11];
        read_views<1>(a,gx()-first);
    }
}
KERNEL WG256 void route_read1(Args a){route_read<1,8,8>(a);}
KERNEL WG256 void route_read2(Args a){route_read<2,4,6>(a);}
KERNEL WG256 void route_read3(Args a){route_read<3,4,4>(a);}
KERNEL WG256 void route_read4(Args a){route_read<4,4,4>(a);}

KERNEL WG32 void routes_wave(Args a){wave_routes(a);}
KERNEL WG256 void route_input_wave(Args a){
    if(gx()<a.n[0]){
        wave_routes(a);
    }else if(tid()<192){
        int i=(gx()-a.n[0])*192+tid();
        a.at<f4>(4)[i]=a.at<f4>(3)[i];
    }
}
