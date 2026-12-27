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
KERNEL void routes(Args a){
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
