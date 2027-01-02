// GDP attention. Each sequence owns a [24,64,128] state and the last
// three raw projection rows. Channels are contiguous within each row.
DEVICE float GLOBAL* gdp_memory(Sequence s,int layer){
    return global_ptr<float>(s.state)+layer*MEMORY;
}
// A packed sequence can begin before this stripe, end inside it, or
// miss it entirely. Offsets into checkpoint records stay sequence-local.
struct GdpSpan { u32 start, count, offset; };
DEVICE GdpSpan gdp_span(Sequence s, Args a){
    u32 base=a.n[1], rows=a.n[2];
    if(!rows)return {s.start,s.count,0}; // whole-pass recurrence benchmark
    u32 lo=s.start>base?s.start:base;
    u32 hi=s.start+s.count<base+rows?s.start+s.count:base+rows;
    return {lo-base,hi>lo?hi-lo:0,lo-s.start};
}
KERNEL void causal_filter(Args a){
    u32 i=gx()*256+tid(), t=gy();
    Row r=a.at<Row>(1)[t];
    Sequence s=a.at<Sequence>(0)[r.sequence];
    float* prev=gdp_memory(s,a.n[0])+STATE;
    // filter_tail already rolled the preceding stripe into prev.
    u32 local=r.offset<t?r.offset:t;
    const float* current=a.at(2)+(t-local)*CHANNELS;
    float sum=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int z=local+j;
        float x=z<3?prev[z*CHANNELS+i]:current[(z-3)*CHANNELS+i];
        sum=fma(a.at(3)[i*4+j],x,sum);
    }
    a.at(4)[t*CHANNELS+i]=sum*sigmoid(sum);
}

// Advance the rolling history after all queries finished reading it.
KERNEL void filter_tail(Args a){
    int i=gx()*256+tid();
    Sequence s=a.at<Sequence>(0)[gy()];
    GdpSpan span=gdp_span(s,a);
    if(!span.count)return;
    float* prev=gdp_memory(s,a.n[0])+STATE;
    auto raw=a.at(1)+span.start*CHANNELS;
    // Save the intermediate windows before mutating any previous row.
    u32 tag=s.undo>>16;
    u32 saves=tag?(tag>8?2:1):s.count-1;
    if(s.undo)for(u32 record=0;record<saves;record++){
        u32 cut=tag?(record?tag:s.undo&0xffff):record+1;
        if(cut<=span.offset || cut>span.offset+span.count)continue;
        u32 k=cut-span.offset;
        int slot=record_at(s,cut-1);
        auto checkpoint=a.at(2)+slot*RECORD+a.n[0]*MEMORY+STATE;
        #pragma unroll
        for(int j=0;j<3;j++){
            int z=j+k;
            checkpoint[j*CHANNELS+i]=z<3?prev[z*CHANNELS+i]:raw[(z-3)*CHANNELS+i];
        }
    }
    #pragma unroll
    for(int j=0;j<3;j++){
        int z=j+span.count;
        prev[j*CHANNELS+i]=z<3?prev[z*CHANNELS+i]:raw[(z-3)*CHANNELS+i];
    }
}
DEVICE float inner4(f4 p,f4 q){
    return fma(p[0],q[0],fma(p[1],q[1],fma(p[2],q[2],p[3]*q[3])));
}

// Four adjacent channels per lane put each 128-wide query or key in
// one wave. Keep the four taps and the normalization in FP32.
DEVICE f4 filter_channels(const f4* coeff,f4 a0,f4 a1,f4 a2,f4 a3,int column){
    f4 v;
    #pragma unroll
    for(int i=0;i<4;i++){
        float z=fma(coeff[i][0],a0[i],0.f);
        z=fma(coeff[i][1],a1[i],z);
        z=fma(coeff[i][2],a2[i],z);
        z=fma(coeff[i][3],a3[i],z);
        v[i]=z*sigmoid(z);
    }
    if(column<12288/4)v*=invsqrt(reduce32(inner4(v,v))+1e-6f);
    return v;
}

// Each stripe reads the preceding three inputs from the sequence state
// until enough rows of this same sequence are available in the stripe.
template<bool ByHead> DEVICE void filter_rows(Args a){
    constexpr int stride=CHANNELS/4;
    int column=gx()*128+tid(),t=gy();
    Row r=a.at<Row>(1)[t];
    Sequence s=a.at<Sequence>(0)[r.sequence];
    auto prev=reinterpret_cast<const f4 GLOBAL*>(gdp_memory(s,a.n[0])+STATE)+column;
    const auto raw=a.at<f4>(2)+column;
    int local=t<(int)r.offset?t:(int)r.offset;
    f4 coeff[4],history[3];
    #pragma unroll
    for(int i=0;i<4;i++)coeff[i]=a.at<f4>(3)[column*4+i];
    #pragma unroll
    for(int i=0;i<3;i++){
        history[i]=local+i<3?prev[(local+i)*stride]:raw[(t+i-3)*stride];
    }
    f4 y=filter_channels(coeff,history[0],history[1],history[2],raw[t*stride],column);
    if constexpr (ByHead){
        // A long recurrence stays on one head. Lay out its four 128-wide
        // projections and three 64-wide values consecutively for each row.
        u32 row,offset;
        if(column<4*24*32){
            row=(column/32)%24;
            offset=column/(24*32)*32+column%32;
        }else{
            u32 v=column-4*24*32;
            row=(v/16)%24;
            offset=128+v/(24*16)*16+v%16;
        }
        a.at<f4>(4)[(row*a.n[2]+t)*176+offset]=y;
        if(column<24){
            u32 beta=72*t+column;
            a.at<f4>(7)[24*t+column]=f4{
                a.at(5)[24*t+column],a.at(6)[beta],a.at(6)[beta+24],a.at(6)[beta+48]};
        }
    }else{
        a.at<f4>(4)[t*stride+column]=y;
    }
}
KERNEL WG128 void filter_norm(Args a){filter_rows<false>(a);}
KERNEL WG128 void filter_heads(Args a){filter_rows<true>(a);}

// One wave per 128-dimensional query/key vector.
KERNEL WG256 void norm_keys(Args a){
    int vector=gx()*8+wave_id(), t=gy();
    auto p=reinterpret_cast<f4 GLOBAL*>(a.at(0)+t*CHANNELS+vector*128)+(tid()&31);
    f4 v=*p;
    *p=v*invsqrt(reduce32(inner4(v,v))+1e-6f);
}

KERNEL void delta_params(Args a){
    int i=tid(), t=gx();
    if(i<24){
        float x=a.at(0)[24*t+i]+a.at(2)[i];
        float softplus=delta_softplus(x);
        a.at(0)[24*t+i]=fast_exp(a.at(3)[i]*softplus);
    }
    if(i<72)a.at(1)[72*t+i]=sigmoid(a.at(1)[72*t+i]);
}

// A wave keeps a complete state row in registers across the entire chunk.
// Decay once per input and perform three rank-one delta updates in order.
KERNEL void delta_state(Args a){
    Sequence seq=a.at<Sequence>(0)[gy()];
    GdpSpan span=gdp_span(seq,a);
    if(!span.count)return;
    int i=gx()*8+wave_id(), h=i/64, lane=tid()&31;
    auto memory=reinterpret_cast<f4 GLOBAL*>(gdp_memory(seq,a.n[0]))+i*32+lane;
    f4 row=*memory;
    for(u32 t=span.start;t<span.start+span.count;t++){
        const float GLOBAL* qkv=a.at(1)+t*CHANNELS;
        auto proj=reinterpret_cast<const f4 GLOBAL*>(qkv+128*h)+lane;
        row*=a.at(2)[24*t+h];
        #pragma unroll
        for(int j=0;j<3;j++){
            f4 key=proj[(1+j)*24*32];
            float val=qkv[12288+j*VALUES+i];
            float beta=a.at(3)[72*t+24*j+h];
            float delta=beta*(val-reduce32(inner4(row,key)));
            row+=key*delta;
        }
        int slot=record_at(seq,span.offset+t-span.start);
        if(slot>=0){
            auto checkpoint=a.at(6)+slot*RECORD+a.n[0]*MEMORY;
            reinterpret_cast<f4 GLOBAL*>(checkpoint)[i*32+lane]=row;
        }
        float y=reduce32(inner4(row,*proj))*0.08838834765f;
        if(!lane){
            float g=a.at(4)[VALUES*t+i];
            a.at(5)[VALUES*t+i]=y*g*sigmoid(g);
        }
    }
    *memory=row;
}

template<bool Gate> DEVICE void normalize_values(Args a){
    int row=gx()*8+tid()/32,t=gy(), i=row*64+(tid()&31);
    float* p=a.at(0)+t*VALUES+i;
    float u=p[0],v=p[32];
    if constexpr(Gate){
        const auto gate=a.at(2)+t*VALUES+i;
        const float g=gate[0],h=gate[32];
        u=u*g*sigmoid(g);
        v=v*h*sigmoid(h);
    }
    float inv=invsqrt(reduce32(fma(u,u,v*v))*(1.f/64.f)+1e-5f);
    p[0]=u*inv*a.at(1)[i];
    p[32]=v*inv*a.at(1)[i+32];
}
KERNEL void norm_values(Args a){normalize_values<false>(a);}
KERNEL void norm_gated_values(Args a){normalize_values<true>(a);}

// Each lane owns the float4s that meet in the first XOR steps of
// reduce32. With eight lanes we add offsets 16 and then 8 locally.
// This keeps the original FP32 tree for one, two or four rows per wave.
template<int Parts> DEVICE float dot_lanes(f4* state,const f4* input){
    float terms[Parts];
    #pragma unroll
    for(int i=0;i<Parts;i++)terms[i]=inner4(state[i],input[i]);
    float v;
    static_assert(Parts==1 || Parts==2 || Parts==4);
    if constexpr(Parts==4){
        v=(terms[0]+terms[2])+(terms[1]+terms[3]);
    }else if constexpr(Parts==2){
        v=terms[0]+terms[1];
    }else{v=terms[0];}
    if constexpr(Parts==1)v+=partner<16>(v);
    if constexpr(Parts<=2)v+=partner<8>(v);
    v+=partner<4>(v);v+=partner<2>(v);v+=partner<1>(v);
    return v;
}

// Read the next inputs together, then visit the rows in temporal
// order. Only the valid tail can write state, checkpoints or outputs.
template<int Parts,int Window,bool FuseNorm=false,bool DeferGate=false,bool ByHead=false>
DEVICE void recurrence_rows(Args a){
    static_assert(!DeferGate || !FuseNorm);
    static_assert(!ByHead || DeferGate);
    constexpr int Lanes=32/Parts;
    Sequence seq=a.at<Sequence>(0)[gy()];
    // Only the long kernel can receive a stripe of a prompt.
    GdpSpan span{seq.start,seq.count,0};
    if constexpr(DeferGate){
        span=gdp_span(seq,a);
        if(!span.count)return;
    }
    int i=(gx()*256+tid())/Lanes, h=i/64, lane=tid()%Lanes;
    if constexpr(DeferGate)h=__builtin_amdgcn_readfirstlane(h);
    auto memory=reinterpret_cast<f4 GLOBAL*>(gdp_memory(seq,a.n[0]))+i*32+lane;
    f4 state[Parts];
    #pragma unroll
    for(int z=0;z<Parts;z++)state[z]=memory[z*Lanes];
    #pragma unroll 1
    for(u32 at=0;at<span.count;at+=Window){
        f4 vectors[Window][4][Parts];
        float values[Window][3],beta[Window][3],decay[Window],gate[Window];
        #pragma unroll
        for(int p=0;p<Window;p++){
            u32 t=span.start+(at+p<span.count?at+p:at);
            const float GLOBAL* qkv=a.at(1)+(ByHead?(h*a.n[2]+t)*704:t*CHANNELS);
            auto proj=reinterpret_cast<const f4 GLOBAL*>(qkv+(ByHead?0:128*h))+lane;
            if constexpr(ByHead){
                f4 rates=a.at<f4>(7)[24*t+h];
                decay[p]=rates[0];
                #pragma unroll
                for(int j=0;j<3;j++)beta[p][j]=rates[j+1];
            }else{
                decay[p]=a.at(2)[24*t+h];
            }
            if constexpr(!DeferGate)gate[p]=a.at(4)[VALUES*t+i];
            #pragma unroll
            for(int j=0;j<4;j++){
                #pragma unroll
                for(int z=0;z<Parts;z++)vectors[p][j][z]=proj[j*(ByHead?1:24)*32+z*Lanes];
            }
            #pragma unroll
            for(int j=0;j<3;j++){
                values[p][j]=qkv[ByHead?512+64*j+(i%64):12288+j*VALUES+i];
                if constexpr(!ByHead)beta[p][j]=a.at(3)[72*t+24*j+h];
            }
        }
        #pragma unroll
        for(int p=0;p<Window;p++){
            if(at+p<span.count){
                #pragma unroll
                for(int z=0;z<Parts;z++)state[z]*=decay[p];
                #pragma unroll
                for(int j=0;j<3;j++){
                    const auto key=vectors[p][j+1];
                    float adjust=beta[p][j]*(values[p][j]-dot_lanes<Parts>(state,key));
                    #pragma unroll
                    for(int z=0;z<Parts;z++)state[z]+=key[z]*adjust;
                }
                int slot=record_at(seq,span.offset+at+p);
                if(slot>=0){
                    auto checkpoint=reinterpret_cast<f4 GLOBAL*>(a.at(6)+slot*RECORD+a.n[0]*MEMORY)+i*32+lane;
                    #pragma unroll
                    for(int z=0;z<Parts;z++)checkpoint[z*Lanes]=state[z];
                }
                float y=dot_lanes<Parts>(state,vectors[p][0])*0.08838834765f;
                if(!lane){
                    if constexpr(!DeferGate){
                        float g=gate[p];
                        y=y*g*sigmoid(g);
                    }
                    a.at(5)[VALUES*(span.start+at+p)+i]=y;
                }
            }
        }
    }
    #pragma unroll
    for(int z=0;z<Parts;z++)memory[z*Lanes]=state[z];
    if constexpr(FuseNorm){
        constexpr u32 wgs_per_head=64/(8*Parts);
        const u32 slot=gy()*24+(u32)h;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
        sync();
        SHARED u32 is_last;
        if(tid()==0){
            u32 old=__scoped_atomic_fetch_add(a.at<u32>(8)+slot,1u,__ATOMIC_ACQ_REL,__MEMORY_SCOPE_DEVICE);
            is_last=(old+1u==wgs_per_head)?1u:0u;
        }
        sync();
        if(!is_last)return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
        if(tid()==0)__scoped_atomic_store_n(a.at<u32>(8)+slot,0u,__ATOMIC_RELEASE,__MEMORY_SCOPE_DEVICE);
        const u32 w=wave_id(), l=tid()&31, ni=(u32)h*64+l;
        const float w0=a.at(7)[ni], w1=a.at(7)[ni+32];
        for(u32 k=w;k<span.count;k+=8){
            float GLOBAL* p=a.at(5)+(span.start+k)*VALUES+ni;
            float u=p[0], v=p[32];
            float inv=invsqrt(reduce32(fma(u,u,v*v))*(1.f/64.f)+1e-5f);
            p[0]=u*inv*w0;
            p[32]=v*inv*w1;
        }
    }
}

KERNEL WG256 void delta_pair(Args a){recurrence_rows<1,2>(a);}
KERNEL WG256 void delta_short(Args a){recurrence_rows<2,2>(a);}
KERNEL WG256 void delta_short_norm(Args a){recurrence_rows<2,2,true>(a);}

// Fused advance_filter + delta_short + norm_values for short batches.
// Eliminates advance_filter launches and scratch.filtered global traffic.
// All 4 WGs per head read prev[q,k] read-only; each WG updates its own
// disjoint 16 rows of prev[v], and the 4th WG (after the existing atomic
// barrier) writes updated prev[q,k] and runs norm_values.
KERNEL WG256 void delta_filter_norm(Args a){
    constexpr int Parts=2, Lanes=16, Window=2, stride=CHANNELS/4;
    const Sequence seq=a.at<Sequence>(0)[gy()];
    const GdpSpan span{seq.start,seq.count,0};
    if(!span.count)return;
    const u32 h=gx()>>2, sub=gx()&3, w=wave_id(), l=tid()&31;
    const u32 i=gx()*16+(tid()>>4), lane=tid()&15, local_row=tid()>>4;
    auto prev_base=reinterpret_cast<f4 GLOBAL*>(gdp_memory(seq,a.n[0])+STATE);
    auto coeff_base=a.at<f4>(2);
    auto raw_base=a.at<f4>(1);

    // Waves 0..3 own q, k0, k1, k2 for head h (128 floats = 32 f4s each).
    const u32 qk_col=(w*24u+h)*32u+l;
    f4 qk_a0={}, qk_a1={}, qk_a2={}, qk_c[4]={};
    if(w<4){
        qk_a0=prev_base[qk_col];
        qk_a1=prev_base[stride+qk_col];
        qk_a2=prev_base[2*stride+qk_col];
        #pragma unroll
        for(int c=0;c<4;c++)qk_c[c]=coeff_base[qk_col*4u+c];
    }
    // Waves 4..6 (lanes 0..3) own this WG's disjoint 16 rows of v0, v1, v2.
    const u32 vj=w>=4?w-4u:0u;
    const u32 v_col=12288u/4u+(vj*24u+h)*16u+sub*4u+(l&3u);
    f4 v_a0={}, v_a1={}, v_a2={}, v_c[4]={};
    const bool is_v=(w>=4 && w<7 && l<4);
    if(is_v){
        v_a0=prev_base[v_col];
        v_a1=prev_base[stride+v_col];
        v_a2=prev_base[2*stride+v_col];
        #pragma unroll
        for(int c=0;c<4;c++)v_c[c]=coeff_base[v_col*4u+c];
    }
    const float dt_h=a.at(5)[h], ga_h=a.at(6)[h];

    auto memory=reinterpret_cast<f4 GLOBAL*>(gdp_memory(seq,a.n[0]))+i*32+lane;
    f4 state[Parts];
    #pragma unroll
    for(int z=0;z<Parts;z++)state[z]=memory[z*Lanes];

    SHARED f4 s_qk[Window][4][32];
    SHARED float s_val[Window][3][16];
    SHARED float s_decay[Window];
    SHARED float s_beta[Window][3];

    #pragma unroll 1
    for(u32 at=0;at<span.count;at+=Window){
        #pragma unroll
        for(int p=0;p<Window;p++){
            if(at+p<span.count){
                const u32 t=span.start+at+p;
                const int slot=record_at(seq,at+p);
                if(w<4){
                    f4 a3=raw_base[t*stride+qk_col];
                    s_qk[p][w][l]=filter_channels(qk_c,qk_a0,qk_a1,qk_a2,a3,(int)qk_col);
                    qk_a0=qk_a1; qk_a1=qk_a2; qk_a2=a3;
                    if(slot>=0 && sub==0){
                        auto cp=reinterpret_cast<f4 GLOBAL*>(a.at(9)+slot*RECORD+a.n[0]*MEMORY+STATE)+qk_col;
                        cp[0]=qk_a0; cp[stride]=qk_a1; cp[2*stride]=qk_a2;
                    }
                }else if(is_v){
                    f4 a3=raw_base[t*stride+v_col];
                    f4 fv=filter_channels(v_c,v_a0,v_a1,v_a2,a3,(int)v_col);
                    #pragma unroll
                    for(int c=0;c<4;c++)s_val[p][vj][l*4u+c]=fv[c];
                    v_a0=v_a1; v_a1=v_a2; v_a2=a3;
                    if(slot>=0){
                        auto cp=reinterpret_cast<f4 GLOBAL*>(a.at(9)+slot*RECORD+a.n[0]*MEMORY+STATE)+v_col;
                        cp[0]=v_a0; cp[stride]=v_a1; cp[2*stride]=v_a2;
                    }
                }else if(w==7){
                    if(l==0){
                        float x=a.at(3)[24*t+h]+dt_h;
                        float sp=delta_softplus(x);
                        s_decay[p]=fast_exp(ga_h*sp);
                    }
                    if(l<3){
                        s_beta[p][l]=sigmoid(a.at(4)[72*t+24*l+h]);
                    }
                }
            }
        }
        sync();
        float gate[Window];
        #pragma unroll
        for(int p=0;p<Window;p++){
            u32 t=span.start+(at+p<span.count?at+p:at);
            gate[p]=a.at(7)[VALUES*t+i];
        }
        #pragma unroll
        for(int p=0;p<Window;p++){
            if(at+p<span.count){
                const float dec=s_decay[p];
                #pragma unroll
                for(int z=0;z<Parts;z++)state[z]*=dec;
                #pragma unroll
                for(int j=0;j<3;j++){
                    f4 key[Parts];
                    #pragma unroll
                    for(int z=0;z<Parts;z++)key[z]=s_qk[p][j+1][lane+z*Lanes];
                    float adjust=s_beta[p][j]*(s_val[p][j][local_row]-dot_lanes<Parts>(state,key));
                    #pragma unroll
                    for(int z=0;z<Parts;z++)state[z]+=key[z]*adjust;
                }
                int slot=record_at(seq,at+p);
                if(slot>=0){
                    auto checkpoint=reinterpret_cast<f4 GLOBAL*>(a.at(9)+slot*RECORD+a.n[0]*MEMORY)+i*32+lane;
                    #pragma unroll
                    for(int z=0;z<Parts;z++)checkpoint[z*Lanes]=state[z];
                }
                f4 qv[Parts];
                #pragma unroll
                for(int z=0;z<Parts;z++)qv[z]=s_qk[p][0][lane+z*Lanes];
                float y=dot_lanes<Parts>(state,qv)*0.08838834765f;
                if(!lane){
                    float g=gate[p];
                    a.at(8)[VALUES*(span.start+at+p)+i]=y*g*sigmoid(g);
                }
            }
        }
        if(at+Window<span.count)sync();
    }
    #pragma unroll
    for(int z=0;z<Parts;z++)memory[z*Lanes]=state[z];
    if(is_v){
        prev_base[v_col]=v_a0;
        prev_base[stride+v_col]=v_a1;
        prev_base[2*stride+v_col]=v_a2;
    }
    const u32 slot=gy()*24u+h;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
    sync();
    SHARED u32 is_last;
    if(tid()==0){
        u32 old=__scoped_atomic_fetch_add(a.at<u32>(11)+slot,1u,__ATOMIC_ACQ_REL,__MEMORY_SCOPE_DEVICE);
        is_last=(old+1u==4u)?1u:0u;
    }
    sync();
    if(!is_last)return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
    if(tid()==0)__scoped_atomic_store_n(a.at<u32>(11)+slot,0u,__ATOMIC_RELEASE,__MEMORY_SCOPE_DEVICE);
    if(w<4){
        prev_base[qk_col]=qk_a0;
        prev_base[stride+qk_col]=qk_a1;
        prev_base[2*stride+qk_col]=qk_a2;
    }
    const u32 ni=h*64u+l;
    const float w0=a.at(10)[ni], w1=a.at(10)[ni+32];
    for(u32 k=w;k<span.count;k+=8){
        float GLOBAL* p=a.at(8)+(span.start+k)*VALUES+ni;
        float u=p[0], v=p[32];
        float inv=invsqrt(reduce32(fma(u,u,v*v))*(1.f/64.f)+1e-5f);
        p[0]=u*inv*w0;
        p[32]=v*inv*w1;
    }
}
// The output gate has no effect on future state. For long stripes
// leave it to norm_gated_values, where every lane can apply a gate.
// Two rows per wave keep four timesteps of projections in registers.
KERNEL __attribute__((amdgpu_flat_work_group_size(256,256)))
void delta_long(Args a){recurrence_rows<2,4,false,true>(a);}
KERNEL WG256 void delta_heads(Args a){recurrence_rows<2,4,false,true,true>(a);}
