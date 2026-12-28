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
KERNEL void gate8(Args a){
    int row=gx()*8+tid()/32, first=gy()*8, n=a.n[0], lane=tid()&31;
    const auto weight=a.at(0)+row*3072;
    float acc[8]={};
    for(int k=lane;k<3072;k+=32){
        float g=weight[k];
        #pragma unroll
        for(int i=0;i<8;i++){
            int t=first+i<n?first+i:first;
            acc[i]=fma(g,a.at(1)[t*3072+k],acc[i]);
        }
    }
    #pragma unroll
    for(int i=0;i<8;i++){
        float r=reduce32(acc[i]);
        if(!lane&&first+i<n)a.at(2)[(first+i)*512+row]=r;
    }
}

// Keep a small rectangle of router scores in each wave. Reuse both
// float inputs while leaving the summation order of each dot unchanged.
template<int R,int T> DEVICE void gate_block(Args a){
    const int row=(gx()*8+tid()/32)*R;
    const int lane=tid()%32,first=gy()*T,n=a.n[0];
    float sum[R][T]={};
    for(int k=lane;k<HIDDEN;k+=32){
        float x[T];
        #pragma unroll
        for(int t=0;t<T;t++){
            int i=first+t<n?first+t:first;
            x[t]=a.at(1)[i*HIDDEN+k];
        }
        #pragma unroll
        for(int r=0;r<R;r++){
            float w=a.at(0)[(row+r)*HIDDEN+k];
            #pragma unroll
            for(int t=0;t<T;t++)sum[r][t]=fma(w,x[t],sum[r][t]);
        }
    }
    #pragma unroll
    for(int r=0;r<R;r++){
        #pragma unroll
        for(int t=0;t<T;t++){
            float v=reduce32(sum[r][t]);
            if(!lane&&first+t<n)a.at(2)[(first+t)*512+row+r]=v;
        }
    }
}
KERNEL void gate4x4(Args a){gate_block<4,4>(a);}

// Pack the same hidden column from four different rows. Consecutive
// columns stay in consecutive lanes, preserving the FP32 dot products.
// The first 128 groups pack all 512 experts, then come the token rows.
KERNEL void pack_gate(Args a){
    const u32 g=gy(), col=gx()*256+tid();
    const bool weight=g<128;
    const u32 group=weight?g:g-128;
    const auto src=weight?a.at(0):a.at(1);
    auto dst=weight?a.at<f4>(2):a.at<f4>(3);
    f4 v;
    #pragma unroll
    for(u32 j=0;j<4;j++){
        const u32 row=4*group+j;
        v[j]=weight||row<a.n[0]?src[row*HIDDEN+col]:0.f;
    }
    dst[group*HIDDEN+col]=v;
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
template<int Batch,int GateBatch> DEVICE void twin(Args a){
    u32 wave=gx()*8+wave_id(), lane=tid()&31;
    constexpr u32 gates=(Batch+GateBatch-1)/GateBatch*512;
    if(wave>=gates){
        a.p[0]=a.p[3];a.p[2]=a.p[4];
        a.n[0]=3072;a.n[1]=768;a.n[2]=768;a.n[3]=0;a.n[4]=Batch;
        packed_row<Batch,4>(a,wave-gates);
        return;
    }
    const u32 row=wave%512, first=(wave/512)*GateBatch;
    const auto weight=a.at(0)+row*HIDDEN;
    float sum[GateBatch]={};
    #pragma unroll 8
    for(u32 i=0;i<96;i++){
        const u32 col=i*32+lane;
        float g=weight[col];
        #pragma unroll
        for(int p=0;p<GateBatch;p++){
           const u32 t=(first+p)<Batch?first+p:first;
           sum[p]=fma(g,a.at(1)[t*HIDDEN+col],sum[p]);
        }
    }
    #pragma unroll
    for(int p=0;p<GateBatch;p++){
       float s=reduce32(sum[p]);
       if(!lane && first+p<Batch)a.at(2)[(first+p)*512+row]=s;
    }
}
KERNEL WG256 void twin1(Args a){twin<1,1>(a);}
KERNEL WG256 void twin2(Args a){twin<2,1>(a);}
KERNEL WG256 void twin3(Args a){twin<3,3>(a);}
KERNEL WG256 void twin4(Args a){twin<4,4>(a);}
KERNEL WG256 void twin5(Args a){twin<5,5>(a);}
KERNEL WG256 void twin6(Args a){twin<6,6>(a);}
KERNEL WG256 void twin7(Args a){twin<7,4>(a);}
KERNEL WG256 void twin8(Args a){twin<8,4>(a);}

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

KERNEL WG32 void routes_wave(Args a){wave_routes(a);}
KERNEL WG256 void route_input_wave(Args a){
    if(gx()<a.n[0]){
        wave_routes(a);
    }else if(tid()<192){
        int i=(gx()-a.n[0])*192+tid();
        a.at<f4>(4)[i]=a.at<f4>(3)[i];
    }
}
