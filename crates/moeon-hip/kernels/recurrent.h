// GDP attention. Each sequence owns a [24,64,128] state and the last
// three raw projection rows. Channels are contiguous within each row.
DEVICE float* gdp_memory(Sequence s,int layer){
    return reinterpret_cast<float*>(s.state)+layer*MEMORY;
}
KERNEL void causal_filter(Args a){
    int i=gx()*256+tid(), t=gy();
    Row r=a.at<Row>(1)[t];
    Sequence s=a.at<Sequence>(0)[r.sequence];
    float* prev=gdp_memory(s,a.n[0])+STATE;
    const float* current=a.at(2)+s.start*CHANNELS;
    float sum=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int z=r.offset+j;
        float x=z<3?prev[z*CHANNELS+i]:current[(z-3)*CHANNELS+i];
        sum=fma(a.at(3)[i*4+j],x,sum);
    }
    a.at(4)[t*CHANNELS+i]=sum*sigmoid(sum);
}

// Advance the rolling history after all queries finished reading it.
KERNEL void filter_tail(Args a){
    int i=gx()*256+tid();
    Sequence s=a.at<Sequence>(0)[gy()];
    float* prev=gdp_memory(s,a.n[0])+STATE;
    auto raw=a.at(1)+s.start*CHANNELS;
    // Save the intermediate windows before mutating any previous row.
    u32 start=(s.undo>>16)?s.undo&0xffff:1;
    u32 end=(s.undo>>16)?start+1:s.count;
    if(s.undo)for(u32 k=start;k<end;k++){
        int slot=record_at(s,k-1);
        auto checkpoint=a.at(2)+slot*RECORD+a.n[0]*MEMORY+STATE;
        #pragma unroll
        for(int j=0;j<3;j++){
            int z=j+k;
            checkpoint[j*CHANNELS+i]=z<3?prev[z*CHANNELS+i]:raw[(z-3)*CHANNELS+i];
        }
    }
    #pragma unroll
    for(int j=0;j<3;j++){
        int z=j+s.count;
        prev[j*CHANNELS+i]=z<3?prev[z*CHANNELS+i]:raw[(z-3)*CHANNELS+i];
    }
}
DEVICE float inner4(f4 p,f4 q){
    return fma(p[0],q[0],fma(p[1],q[1],fma(p[2],q[2],p[3]*q[3])));
}

// One wave per 128-dimensional query/key vector.
KERNEL void norm_keys(Args a){
    int vector=gx()*8+tid()/32, t=gy();
    auto p=reinterpret_cast<f4*>(a.at(0)+t*CHANNELS+vector*128)+(tid()&31);
    f4 v=*p;
    *p=v*invsqrt(reduce32(inner4(v,v))+1e-6f);
}

KERNEL void delta_params(Args a){
    int i=tid(), t=gx();
    if(i<24){
        float x=a.at(0)[24*t+i]+a.at(2)[i];
        float softplus=x>16.f?x:0.69314718056f*__builtin_log2f(1.f+fast_exp(x));
        a.at(0)[24*t+i]=fast_exp(a.at(3)[i]*softplus);
    }
    if(i<72)a.at(1)[72*t+i]=sigmoid(a.at(1)[72*t+i]);
}

// A wave keeps a complete state row in registers across the entire chunk.
// Decay once per input and perform three rank-one delta updates in order.
KERNEL void delta_state(Args a){
    Sequence seq=a.at<Sequence>(0)[gy()];
    int i=gx()*8+tid()/32, h=i/64, lane=tid()&31;
    auto memory=reinterpret_cast<f4*>(gdp_memory(seq,a.n[0]))+i*32+lane;
    f4 row=*memory;
    for(u32 t=seq.start;t<seq.start+seq.count;t++){
        const float* qkv=a.at(1)+t*CHANNELS;
        auto proj=reinterpret_cast<const f4*>(qkv+128*h)+lane;
        row*=a.at(2)[24*t+h];
        #pragma unroll
        for(int j=0;j<3;j++){
            f4 key=proj[(1+j)*24*32];
            float val=qkv[12288+j*VALUES+i];
            float beta=a.at(3)[72*t+24*j+h];
            float delta=beta*(val-reduce32(inner4(row,key)));
            row+=key*delta;
        }
        int slot=record_at(seq,t-seq.start);
        if(slot>=0){
            auto checkpoint=a.at(6)+slot*RECORD+a.n[0]*MEMORY;
            reinterpret_cast<f4*>(checkpoint)[i*32+lane]=row;
        }
        float y=reduce32(inner4(row,*proj))*0.08838834765f;
        if(!lane){
            float g=a.at(4)[VALUES*t+i];
            a.at(5)[VALUES*t+i]=y*g*sigmoid(g);
        }
    }
    *memory=row;
}

KERNEL void norm_values(Args a){
    int row=gx()*8+tid()/32,t=gy(), i=row*64+(tid()&31);
    float* p=a.at(0)+t*VALUES+i;
    float u=p[0],v=p[32];
    float inv=invsqrt(reduce32(fma(u,u,v*v))*(1.f/64.f)+1e-5f);
    p[0]=u*inv*a.at(1)[i];
    p[32]=v*inv*a.at(1)[i+32];
}

// Advance several projections in order. Collect future inputs before
// touching the dependent state to overlap their latency with earlier dots.
KERNEL void delta_pair(Args a){
    constexpr int Window=2;
    Sequence seq=a.at<Sequence>(0)[gy()];
    int i=gx()*8+tid()/32, h=i/64, lane=tid()&31;
    auto memory=reinterpret_cast<f4*>(gdp_memory(seq,a.n[0]))+i*32+lane;
    f4 row=*memory;
    for(u32 at=0;at<seq.count;at+=Window){
        f4 query[Window],keys[Window][3];
        float values[Window][3],beta[Window][3],decay[Window],gate[Window];
        #pragma unroll
        for(int p=0;p<Window;p++){
            u32 t=seq.start+(at+p<seq.count?at+p:at);
            const float* qkv=a.at(1)+t*CHANNELS;
            auto proj=reinterpret_cast<const f4*>(qkv+128*h)+lane;
            decay[p]=a.at(2)[24*t+h];
            gate[p]=a.at(4)[VALUES*t+i];
            query[p]=*proj;
            #pragma unroll
            for(int j=0;j<3;j++){
                keys[p][j]=proj[(1+j)*24*32];
                values[p][j]=qkv[12288+j*VALUES+i];
                beta[p][j]=a.at(3)[72*t+24*j+h];
            }
        }
        #pragma unroll
        for(int p=0;p<Window;p++){
            if(at+p<seq.count){
                row*=decay[p];
                #pragma unroll
                for(int j=0;j<3;j++){
                    f4 key=keys[p][j];
                    float delta=beta[p][j]*(values[p][j]-reduce32(inner4(row,key)));
                    row+=key*delta;
                }
                int slot=record_at(seq,at+p);
                if(slot>=0){
                    auto checkpoint=a.at(6)+slot*RECORD+a.n[0]*MEMORY;
                    reinterpret_cast<f4*>(checkpoint)[i*32+lane]=row;
                }
                float y=reduce32(inner4(row,query[p]))*0.08838834765f;
                if(!lane){
                    float g=gate[p];
                    a.at(5)[VALUES*(seq.start+at+p)+i]=y*g*sigmoid(g);
                }
            }
        }
    }
    *memory=row;
}
