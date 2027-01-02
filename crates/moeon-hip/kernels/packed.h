using h4=f16 __attribute__((ext_vector_type(4)));

// Bias signed bytes into [1024, 1279] in the binary16 mantissa.
// The subtraction is exact for every byte, including zero. The head
// widens the integers back to FP32 before using the original dot order.
DEVICE h4 q8_bytes(u32 code){
    const u32 flip=code^0x80808080u;
    const u32 lo=__builtin_amdgcn_perm(0x64646464u,flip,0x04010400u);
    const u32 hi=__builtin_amdgcn_perm(0x64646464u,flip,0x04030402u);
    h4 d=__builtin_bit_cast(h4,((u64)hi<<32)|lo)-(f16)1152;
    asm("" : "+v"(d));
    return d;
}

// Reuse a Q8 weight tile across short multi-agent batches. Keeping the
// per-row dot order identical to mat8 also makes packed replay testable.
template<int Batch,int Steps=1> DEVICE void packed_row(Args a,u32 row){
    const u32 first=gy()*Batch;
    const u32 width=a.n[0], height=a.n[1], stride=a.n[2];
    if(row>=height)return;
    const u32 blocks=width/32;
    const auto weight=a.at<u8>(0)+(u64)row*blocks*34;
    const float GLOBAL* xbase[Batch];
    #pragma unroll
    for(int k=0;k<Batch;k++){
        u32 t=first+k<a.n[4]?first+k:first;
        xbase[k]=a.at(1)+(u64)t*width;
    }
    const u32 lane=tid()&31, q=(lane&7)*4;
    float acc[Batch]={};
    // Four 128-element stripes give the wave independent loads while
    // preserving the order of every multiply-add in the accumulator.
    for(u32 base=lane>>3;base<blocks;base+=4*Steps){
        u32 codes[Steps];
        f16 scales[Steps];
        #pragma unroll
        for(u32 part=0;part<Steps;part++){
            u32 off=(base+4*part)*34;
            codes[part]=load4(weight+off+2+q);
            scales[part]=*reinterpret_cast<const f16 GLOBAL*>(weight+off);
        }
        #pragma unroll
        for(u32 part=0;part<Steps;part++){
            u32 xoff=(base+4*part)*32+q;
            float scale=(float)scales[part];
            f4 decoded;
            #pragma unroll
            for(int j=0;j<4;j++)decoded[j]=(float)(signed char)(codes[part]>>(8*j));
            #pragma unroll
            for(int k=0;k<Batch;k++){
                f4 x=*reinterpret_cast<const f4 GLOBAL*>(xbase[k]+xoff);
                float sum=0;
                #pragma unroll
                for(int j=0;j<4;j++)sum=fma(decoded[j],x[j],sum);
                acc[k]=fma(sum,scale,acc[k]);
            }
        }
    }
    #pragma unroll
    for(int k=0;k<Batch;k++){
        float y=reduce32(acc[k]);
        if(!lane && first+k<a.n[4])
            a.at(2)[(u64)(first+k)*stride+row]=a.n[3]?square_relu(y):y;
    }
}
template<int Batch> DEVICE void packed_q8(Args a){
    u32 row=gx()*8+wave_id();
    if(a.n[0]%512==0)packed_row<Batch,4>(a,row);
    else packed_row<Batch>(a,row);
}
KERNEL WG256 void pack1(Args a){packed_q8<1>(a);}
KERNEL WG256 void pack2(Args a){packed_q8<2>(a);}
KERNEL WG256 void pack4(Args a){packed_q8<4>(a);}
KERNEL WG256 void pack8(Args a){packed_q8<8>(a);}

// Only the GDP rate projections consume the reduced values in place.
template<int Batch,int Rows>
DEVICE void store_params(Args a,u32 row,const float (&acc)[Rows][Batch]){
    static_assert(Batch*Rows<=32);
    const u32 lane=tid()&31;
    const bool alpha=gx()==0;
    float selected=0;
    #pragma unroll
    for(int r=0;r<Rows;r++){
        #pragma unroll
        for(int k=0;k<Batch;k++){
            float y=reduce32(acc[r][k]);
            if(lane==k*Rows+r)selected=y;
        }
    }
    const u32 t=gy()*Batch+lane/Rows,i=row+lane%Rows;
    if(lane>=Rows*Batch || t>=a.n[4])return;
    asm("" : "+v"(selected)); // preserve the projection's FP32 rounding
    if(alpha){
        float x=selected+a.at(5)[i];
        a.at(2)[t*24+i]=fast_exp(a.at(6)[i]*delta_softplus(x));
    }else a.at(4)[t*72+i]=sigmoid(selected);
}

// Accumulate an activation stripe once for several output rows. Each
// accumulator keeps the same lane mapping and operation order as pack8.
template<int Batch,int Steps,int Rows=2,int Spacing=8,bool StreamWeights=false,bool CacheHidden=false,bool PackedBytes=false>
DEVICE void q8_accum(Args a, u32 row, float (&acc)[Rows][Batch]){
    const u32 width=a.n[0];
    const u32 first=gy()*Batch, lane=tid()&31, q=(lane&7)*4;
    const u32 blocks=width/32;
    // In two- and three-row GDP projections all eight waves read the
    // same input. Stage its 3,072 floats per token once per workgroup.
    SHARED f4 hidden[CacheHidden?Batch*(HIDDEN/4):1];
    if constexpr(CacheHidden){
        static_assert(Batch==2 || Batch==3);
        #pragma unroll
        for(int i=0;i<Batch*(HIDDEN/4);i+=256)hidden[i+tid()]=a.at<f4>(1)[i+tid()];
        sync_lds();
    }
    for(u32 base=lane>>3;base<blocks;base+=4*Steps){
        #pragma unroll
        for(int p=0;p<Steps;p++){
            const u32 b=base+4*p;
            f4 levels[Rows];float scales[Rows];
            #pragma unroll
            for(int r=0;r<Rows;r++){
                u32 i=row+Spacing*r;
                const auto block=a.at<u8>(0)+(i*blocks+b)*34;
                const auto scale=reinterpret_cast<const f16 GLOBAL*>(block);
                u32 code;
                if constexpr(StreamWeights){
                    // A 34-byte Q8 block need not be word-aligned.
                    using Bytes=u8 __attribute__((ext_vector_type(4),aligned(1),may_alias));
                    const auto p=reinterpret_cast<const Bytes GLOBAL*>(block+2+q);
                    code=__builtin_bit_cast(u32,__builtin_nontemporal_load(p));
                    scales[r]=(float)__builtin_nontemporal_load(scale);
                }else{
                    code=load4(block+2+q);
                    scales[r]=(float)*scale;
                }
                if constexpr(PackedBytes){
                    levels[r]=__builtin_convertvector(q8_bytes(code),f4);
                }else{
                    #pragma unroll
                    for(int l=0;l<4;l++)levels[r][l]=(float)(signed char)(code>>(8*l));
                }
            }
            #pragma unroll
            for(int k=0;k<Batch;k++){
                const u32 t=Batch<8 || first+k<a.n[4]?first+k:first;
                f4 x;
                if constexpr(CacheHidden)x=hidden[t*(HIDDEN/4)+b*8+(lane&7)];
                else x=*reinterpret_cast<const f4 GLOBAL*>(a.at(1)+t*width+b*32+q);
                #pragma unroll
                for(int r=0;r<Rows;r++){
                    float v=0;
                    #pragma unroll
                    for(int l=0;l<4;l++)v=fma(levels[r][l],x[l],v);
                    acc[r][k]=fma(v,scales[r],acc[r][k]);
                }
            }
        }
    }
}
template<int Batch,int Rows=2,int Spacing=8,bool WriteStreams=false,bool ReadNext=false,int DraftNorm=0,bool Params=false>
DEVICE void q8_finish(Args a, u32 row, float (&acc)[Rows][Batch]){
    const u32 stride=a.n[2];
    const u32 first=gy()*Batch, lane=tid()&31;
    if constexpr(Params){
        store_params<Batch,Rows>(a,row,acc);
    }else if constexpr(WriteStreams){
        float ys[Rows][Batch];
        #pragma unroll
        for(int r=0;r<Rows;r++){
            #pragma unroll
            for(int k=0;k<Batch;k++)ys[r][k]=reduce32(acc[r][k]);
        }
        // Butterfly reduce32 leaves every lane holding the full sum, so
        // lanes 0..Rows*Batch-1 update all (row, token) streams in parallel.
        if(lane<Rows*Batch){
            const u32 my_r=lane%Rows, my_k=lane/Rows;
            if(Batch<8 || first+my_k<a.n[4]){
                float y=0;
                #pragma unroll
                for(int r=0;r<Rows;r++){
                    #pragma unroll
                    for(int k=0;k<Batch;k++){
                        if(my_r==(u32)r && my_k==(u32)k)y=ys[r][k];
                    }
                }
                const auto mix=a.at<f16>(3);
                const auto coeff=a.at(4);
                const float GLOBAL* add=a.p[5]?a.at(5):nullptr;
                const u32 col=row+Spacing*my_r, t=first+my_k;
                float update=add?(add[t*HIDDEN+col]+y):y;
                float GLOBAL* s=a.at(2)+3*HIDDEN*t+col;
                float p=s[0], qv=s[HIDDEN], rv=s[HIDDEN*2];
                float out[3];
                #pragma unroll
                for(int j=0;j<3;j++){
                    const auto m=mix+j*3;
                    float prev=fma(p,(float)m[0],fma(qv,(float)m[1],rv*(float)m[2]));
                    out[j]=fma(coeff[j],update,prev);
                    s[j*HIDDEN]=out[j];
                }
                if constexpr(ReadNext){
                    // Mix the next read while all three streams are in
                    // registers. Only its RMS normalization needs a fence.
                    const auto rw=a.at(6);
                    float h=fma(out[2],rw[2],fma(out[1],rw[1],out[0]*rw[0]));
                    a.at(10)[t*HIDDEN+col]=h;
                }
            }
        }
        if constexpr(ReadNext){
            constexpr u32 total_wgs=HIDDEN/(8*Rows);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
            sync();
            SHARED u32 is_last;
            if(tid()==0){
                u32 old=__scoped_atomic_fetch_add(a.at<u32>(9),1u,__ATOMIC_ACQ_REL,__MEMORY_SCOPE_DEVICE);
                is_last=(old+1u==total_wgs)?1u:0u;
            }
            sync();
            if(!is_last)return;
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
            if(tid()==0)__scoped_atomic_store_n(a.at<u32>(9),0u,__ATOMIC_RELEASE,__MEMORY_SCOPE_DEVICE);
            const auto rn=a.at(7);
            const u32 w=wave_id(), t0=tid();
            float rnv[12];
            #pragma unroll
            for(int k=0;k<12;k++)rnv[k]=rn[k*256+t0];
            if constexpr(Batch<=4){
                SHARED float parts[Batch][8];
                float v[Batch][12];
                float sums[Batch]={};
                #pragma unroll
                for(u32 tok=0;tok<Batch;tok++){
                    const auto mixed=a.at(10)+HIDDEN*tok;
                    #pragma unroll
                    for(int k=0;k<12;k++){
                        u32 idx=k*256+t0;
                        float h=mixed[idx];
                        v[tok][k]=h;
                        sums[tok]=fma(h,h,sums[tok]);
                    }
                }
                #pragma unroll
                for(u32 tok=0;tok<Batch;tok++){
                    float psum=reduce32(sums[tok]);
                    if(!lane)parts[tok][w]=psum;
                }
                sync_lds();
                #pragma unroll
                for(u32 tok=0;tok<Batch;tok++){
                    float total=reduce32(lane<8?parts[tok][lane]:0.f);
                    float inv=invsqrt(total/HIDDEN+1e-5f);
                    auto dst=a.at(8)+tok*HIDDEN;
                    #pragma unroll
                    for(int k=0;k<12;k++){
                        dst[k*256+t0]=v[tok][k]*inv*rnv[k];
                    }
                }
            }else{
                SHARED float parts[2][8];
                #pragma unroll 1
                for(u32 tok0=0;tok0<Batch;tok0+=2){
                    const u32 rem=Batch-tok0<2?Batch-tok0:2;
                    float v[2][12], sums[2]={};
                    #pragma unroll
                    for(u32 u=0;u<2;u++){
                        if(u<rem){
                            const auto mixed=a.at(10)+HIDDEN*(tok0+u);
                            #pragma unroll
                            for(int k=0;k<12;k++){
                                float h=mixed[k*256+t0];
                                v[u][k]=h;
                                sums[u]=fma(h,h,sums[u]);
                            }
                        }
                    }
                    #pragma unroll
                    for(u32 u=0;u<2;u++){
                        float psum=reduce32(sums[u]);
                        if(!lane)parts[u][w]=psum;
                    }
                    sync_lds();
                    #pragma unroll
                    for(u32 u=0;u<2;u++){
                        if(u<rem){
                            float total=reduce32(lane<8?parts[u][lane]:0.f);
                            float inv=invsqrt(total/HIDDEN+1e-5f);
                            auto dst=a.at(8)+(tok0+u)*HIDDEN;
                            #pragma unroll
                            for(int k=0;k<12;k++)dst[k*256+t0]=v[u][k]*inv*rnv[k];
                        }
                    }
                    if(tok0+2<Batch)sync_lds();
                }
            }
        }
    }else if constexpr(DraftNorm!=0){
        if constexpr(DraftNorm==2){
            float ys[Rows][Batch];
            #pragma unroll
            for(int r=0;r<Rows;r++){
                #pragma unroll
                for(int k=0;k<Batch;k++)ys[r][k]=reduce32(acc[r][k]);
            }
            if(lane<Rows*Batch){
                const u32 my_r=lane%Rows, my_k=lane/Rows;
                float y=0;
                #pragma unroll
                for(int r=0;r<Rows;r++){
                    #pragma unroll
                    for(int k=0;k<Batch;k++){
                        if(my_r==(u32)r && my_k==(u32)k)y=ys[r][k];
                    }
                }
                const u32 col=row+Spacing*my_r, t=first+my_k;
                float update=a.at(5)[t*HIDDEN+col]+y;
                float GLOBAL* s=a.at(2)+t*HIDDEN+col;
                *s=*s+update;
            }
        }else{
            #pragma unroll
            for(int r=0;r<Rows;r++){
                #pragma unroll
                for(int k=0;k<Batch;k++){
                    float y=reduce32(acc[r][k]);
                    if(!lane)a.at(2)[(first+k)*stride+row+Spacing*r]=y;
                }
            }
        }
        constexpr u32 total_wgs=HIDDEN/(8*Rows);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
        sync();
        SHARED u32 is_last;
        if(tid()==0){
            u32 old=__scoped_atomic_fetch_add(a.at<u32>(6),1u,__ATOMIC_ACQ_REL,__MEMORY_SCOPE_DEVICE);
            is_last=(old+1u==total_wgs)?1u:0u;
        }
        sync();
        if(!is_last)return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
        if(tid()==0)__scoped_atomic_store_n(a.at<u32>(6),0u,__ATOMIC_RELEASE,__MEMORY_SCOPE_DEVICE);
        SHARED float dparts[8];
        const u32 w=wave_id(), t0=tid();
        const auto nw=a.at(3);
        const auto rbase=DraftNorm==2?a.at(2):a.at(5);
        #pragma unroll 1
        for(u32 tok=0;tok<Batch;tok++){
            const auto residual=rbase+tok*HIDDEN;
            float sum=0.f, buf[12];
            #pragma unroll
            for(int k=0;k<12;k++){
                float v=residual[k*256+t0];
                sum=fma(v,v,sum);
                buf[k]=v;
            }
            float ps=reduce32(sum);
            if(!lane)dparts[w]=ps;
            sync();
            float total=reduce32(lane<8?dparts[lane]:0.f);
            float inv=invsqrt(total/HIDDEN+1e-5f);
            auto ndst=a.at(4)+tok*HIDDEN;
            #pragma unroll
            for(int k=0;k<12;k++){
                u32 j=k*256+t0;
                ndst[j]=buf[k]*inv*nw[j];
            }
            if(tok+1<Batch)sync();
        }
    }else{
        #pragma unroll
        for(int r=0;r<Rows;r++){
            #pragma unroll
            for(int k=0;k<Batch;k++){
                float y=reduce32(acc[r][k]);
                if(!lane && (Batch<8 || first+k<a.n[4]))
                    a.at(2)[(first+k)*stride+row+Spacing*r]=a.n[3]?square_relu(y):y;
            }
        }
    }
}
// Read an activation stripe once for several output rows.
template<int Batch,int Steps,int Rows=2,int Spacing=8,bool StreamWeights=false,bool Params=false>
DEVICE void q8_rows(Args a, u32 row=gx()*(8*Rows)+wave_id()){
    float acc[Rows][Batch]={};
    q8_accum<Batch,Steps,Rows,Spacing,StreamWeights>(a,row,acc);
    q8_finish<Batch,Rows,Spacing,false,false,0,Params>(a,row,acc);
}
// Short routed blocks need one 4096 -> 3072 projection and a small
// descriptor upload. These read independent buffers. Dispatch them
// together so the wavefronts streaming the matrix hide the PCIe read.
// This is the 4096-wide specialization of paired_q8 below.
template<int Batch> DEVICE void shared_down_tasks(Args a){
    const u32 words=a.n[5], groups=(words+255)/256;
    if(gx()<groups){
        const u32 i=gx()*256+tid();
        if(i<words)a.at<u32>(4)[i]=a.at<u32>(3)[i];
        return;
    }
    const u32 row=(gx()-groups)*16+wave_id();
    q8_rows<Batch,2,2,8,(Batch<=4)>(a,row);
}
KERNEL WG256 void shared_down1(Args a){shared_down_tasks<1>(a);}
KERNEL WG256 void shared_down2(Args a){shared_down_tasks<2>(a);}
KERNEL WG256 void shared_down3(Args a){shared_down_tasks<3>(a);}
KERNEL WG256 void shared_down4(Args a){shared_down_tasks<4>(a);}
KERNEL WG256 void shared_down5(Args a){shared_down_tasks<5>(a);}
KERNEL WG256 void shared_down6(Args a){shared_down_tasks<6>(a);}
KERNEL WG256 void shared_down7(Args a){shared_down_tasks<7>(a);}
KERNEL WG256 void shared_down8(Args a){shared_down_tasks<8>(a);}

// The dispatcher supplies whole pairs of eight rows. Only the last
// group of the eight-token path can have fewer inputs than its width.
// Share the epilogue across Steps=4 and Steps=2 to keep code object compact.
template<int Batch,bool WriteStreams=false,bool ReadNext=false,int DraftNorm=0> DEVICE void paired_q8(Args a){
    const u32 row=gx()*16+wave_id();
    float acc[2][Batch]={};
    if constexpr(Batch<=4){
        // The shared FFN down and MQA output both stream 4,096
        // weights per row. Keep two packets in flight on these paths.
        if(!DraftNorm && (!WriteStreams || ReadNext) && a.n[0]==4096)
            q8_accum<Batch,2,2,8,true>(a,row,acc);
        else if(!(a.n[0]%512))q8_accum<Batch,4,2,8>(a,row,acc);
        else q8_accum<Batch,2,2,8>(a,row,acc);
    }else{
        q8_accum<Batch,2,2,8>(a,row,acc);
    }
    q8_finish<Batch,2,8,WriteStreams,ReadNext,DraftNorm,false>(a,row,acc);
}
KERNEL WG256 void duo1(Args a){paired_q8<1>(a);}
KERNEL WG256 void duo2(Args a){paired_q8<2>(a);}
KERNEL WG256 void duo3(Args a){paired_q8<3>(a);}
KERNEL WG256 void duo4(Args a){paired_q8<4>(a);}
KERNEL WG256 void duo5(Args a){paired_q8<5>(a);}
KERNEL WG256 void duo6(Args a){paired_q8<6>(a);}
KERNEL WG256 void duo7(Args a){paired_q8<7>(a);}
KERNEL WG256 void duo8(Args a){paired_q8<8>(a);}

// Distribute 32 dot products across a wave. At each XOR step each
// lane keeps its half of the outputs and sends the other half to
// its partner. This preserves reduce32's addition tree with only one
// exchange per pair of outputs. Each lane finishes with one result.
template<int Bit> DEVICE void reduce_scatter(float (&v)[32],u32 lane){
    #pragma unroll
    for(int i=0;i<Bit;i++){
        float x=v[i], y=v[i+Bit];
        float keep=(lane&Bit)?y:x;
        float send=(lane&Bit)?x:y;
        v[i]=keep+partner<Bit>(send);
    }
    if constexpr(Bit>1)reduce_scatter<Bit/2>(v,lane);
}

// Eight short-prompt tokens share four adjacent Q8 rows per wave.
KERNEL WG256 void quad8(Args a){
    const u32 row=gx()*32+wave_id()*4, lane=tid()&31;
    float acc[4][8]={};
    // Unpack signed Q8 bytes together before the ordinary FP32 dot.
    q8_accum<8,2,4,1,false,false,true>(a,row,acc);
    float v[32];
    #pragma unroll
    for(int r=0;r<4;r++){
        #pragma unroll
        for(int k=0;k<8;k++)v[4*k+r]=acc[r][k];
    }
    reduce_scatter<16>(v,lane);
    const u32 t=gy()*8+lane/4;
    if(t<a.n[4])a.at(2)[t*a.n[2]+row+lane%4]=a.n[3]?square_relu(v[0]):v[0];
}

// Fused Q8 projection + residual stream update (eliminates write_streams launches).
KERNEL WG256 void duo_write1(Args a){paired_q8<1,true>(a);}
KERNEL WG256 void duo_write2(Args a){paired_q8<2,true>(a);}
KERNEL WG256 void duo_write3(Args a){paired_q8<3,true>(a);}
KERNEL WG256 void duo_write4(Args a){paired_q8<4,true>(a);}
KERNEL WG256 void duo_write5(Args a){paired_q8<5,true>(a);}
KERNEL WG256 void duo_write6(Args a){paired_q8<6,true>(a);}
KERNEL WG256 void duo_write7(Args a){paired_q8<7,true>(a);}
KERNEL WG256 void duo_write8(Args a){paired_q8<8,true>(a);}
// Fused Q8 projection + residual stream update + last-WG read_streams for next sublayer.
KERNEL WG256 void duo_wr1(Args a){paired_q8<1,true,true>(a);}
KERNEL WG256 void duo_wr2(Args a){paired_q8<2,true,true>(a);}
KERNEL WG256 void duo_wr3(Args a){paired_q8<3,true,true>(a);}
KERNEL WG256 void duo_wr4(Args a){paired_q8<4,true,true>(a);}
KERNEL WG256 void duo_wr5(Args a){paired_q8<5,true,true>(a);}
KERNEL WG256 void duo_wr6(Args a){paired_q8<6,true,true>(a);}
KERNEL WG256 void duo_wr7(Args a){paired_q8<7,true,true>(a);}
KERNEL WG256 void duo_wr8(Args a){paired_q8<8,true,true>(a);}
// Fused Q8 projection + last-WG draft_norm (head.eh -> attn, head.out -> shortcut, head.expand -> head).
KERNEL WG256 void duo_dnorm1(Args a){paired_q8<1,false,false,1>(a);}
KERNEL WG256 void duo_dnorm2(Args a){paired_q8<2,false,false,1>(a);}
KERNEL WG256 void duo_dnorm3(Args a){paired_q8<3,false,false,1>(a);}
KERNEL WG256 void duo_dnorm4(Args a){paired_q8<4,false,false,1>(a);}
KERNEL WG256 void duo_dnorm_add1(Args a){paired_q8<1,false,false,2>(a);}
KERNEL WG256 void duo_dnorm_add2(Args a){paired_q8<2,false,false,2>(a);}
KERNEL WG256 void duo_dnorm_add3(Args a){paired_q8<3,false,false,2>(a);}
KERNEL WG256 void duo_dnorm_add4(Args a){paired_q8<4,false,false,2>(a);}

// Fused combine_mapped + duo_wr(expand) for routed FFN decode (eliminates
// 28 serial combine_mapped launches right before short_route / b.routed).
// Each WG computes the 768-float combined latent per token into LDS from L2-hot
// expert outputs, then runs the exact Q8 expand + write_streams + last-WG read.
template<int Batch,bool Mapped=true,bool ReadNext=true>
DEVICE void combine_expand_impl(Args a){
    constexpr u32 width=LATENT, blocks=width/32;
    SHARED float latent[Batch][LATENT];
    const u32 t0=tid(), lane=t0&31, w=wave_id();
    const auto r_norm=a.at(10);
    // Compute exact combine_ranks into LDS for each token.
    #pragma unroll
    for(u32 tok=0;tok<Batch;tok++){
        float v[3], sum=0.f;
        #pragma unroll
        for(int k=0;k<3;k++){
            u32 i=t0+256u*k;
            float y=0.f;
            #pragma unroll
            for(int p=0;p<10;p++){
                u32 rank=tok*10u+p;
                const float GLOBAL* row;
                if constexpr(Mapped)row=global_ptr<const float>(a.at<u64>(1)[rank]);
                else row=a.at(1)+rank*LATENT;
                y=fma(row[i],a.at(11)[rank],y);
            }
            sum=fma(y,y,sum); v[k]=y;
        }
        float inv=invsqrt(sum_group(sum)/LATENT+1e-5f);
        #pragma unroll
        for(int k=0;k<3;k++){
            u32 i=t0+256u*k;
            latent[tok][i]=v[k]*inv*r_norm[i];
        }
        if(tok+1<Batch)sync();
    }
    sync();
    // Exact q8_rows<Batch, 2, 2, 8> reading from LDS latent instead of VRAM.
    const u32 row=gx()*16u+w, q=(lane&7u)*4u;
    float acc[2][Batch]={};
    for(u32 base=lane>>3;base<blocks;base+=8){
        #pragma unroll
        for(int p=0;p<2;p++){
            const u32 b=base+4u*p;
            f4 levels[2]; float scales[2];
            #pragma unroll
            for(int r=0;r<2;r++){
                u32 i=row+8u*r;
                const auto block=a.at<u8>(0)+(i*blocks+b)*34;
                const u32 code=load4(block+2+q);
                scales[r]=(float)*reinterpret_cast<const f16 GLOBAL*>(block);
                #pragma unroll
                for(int l=0;l<4;l++)levels[r][l]=(float)(signed char)(code>>(8*l));
            }
            #pragma unroll
            for(int k=0;k<Batch;k++){
                f4 x=*reinterpret_cast<const f4*>(&latent[k][b*32u+q]);
                #pragma unroll
                for(int r=0;r<2;r++){
                    float v=0;
                    #pragma unroll
                    for(int l=0;l<4;l++)v=fma(levels[r][l],x[l],v);
                    acc[r][k]=fma(v,scales[r],acc[r][k]);
                }
            }
        }
    }
    float ys[2][Batch];
    #pragma unroll
    for(int r=0;r<2;r++){
        #pragma unroll
        for(int k=0;k<Batch;k++)ys[r][k]=reduce32(acc[r][k]);
    }
    if(lane<2*Batch){
        const u32 my_r=lane&1u, my_k=lane>>1;
        float y=0;
        #pragma unroll
        for(int r=0;r<2;r++){
            #pragma unroll
            for(int k=0;k<Batch;k++){
                if(my_r==(u32)r && my_k==(u32)k)y=ys[r][k];
            }
        }
        const auto mix=a.at<f16>(3);
        const auto coeff=a.at(4);
        const float GLOBAL* add=a.at(5);
        const u32 col=row+8u*my_r;
        float update=add[my_k*HIDDEN+col]+y;
        float GLOBAL* s=a.at(2)+3*HIDDEN*my_k+col;
        float p=s[0], qv=s[HIDDEN], rv=s[HIDDEN*2];
        #pragma unroll
        for(int j=0;j<3;j++){
            const auto m=mix+j*3;
            float prev=fma(p,(float)m[0],fma(qv,(float)m[1],rv*(float)m[2]));
            s[j*HIDDEN]=fma(coeff[j],update,prev);
        }
    }
    if constexpr(ReadNext){
        constexpr u32 total_wgs=HIDDEN/16;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
        sync();
        SHARED u32 is_last;
        if(tid()==0){
            u32 old=__scoped_atomic_fetch_add(a.at<u32>(9),1u,__ATOMIC_ACQ_REL,__MEMORY_SCOPE_DEVICE);
            is_last=(old+1u==total_wgs)?1u:0u;
        }
        sync();
        if(!is_last)return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
        if(tid()==0)__scoped_atomic_store_n(a.at<u32>(9),0u,__ATOMIC_RELEASE,__MEMORY_SCOPE_DEVICE);
        const auto rw=a.at(6), rn=a.at(7);
        const float w0=rw[0], w1=rw[1], w2=rw[2];
        SHARED float parts[Batch][8];
        float rnv[12];
        #pragma unroll
        for(int k=0;k<12;k++)rnv[k]=rn[k*256+t0];
        float v[Batch][12];
        float sums[Batch]={};
        #pragma unroll
        for(u32 tok=0;tok<Batch;tok++){
            const auto sx=a.at(2)+3*HIDDEN*tok;
            #pragma unroll
            for(int k=0;k<12;k++){
                u32 idx=k*256+t0;
                float h=fma(sx[2*HIDDEN+idx],w2,fma(sx[HIDDEN+idx],w1,sx[idx]*w0));
                v[tok][k]=h;
                sums[tok]=fma(h,h,sums[tok]);
            }
        }
        #pragma unroll
        for(u32 tok=0;tok<Batch;tok++){
            float psum=reduce32(sums[tok]);
            if(!lane)parts[tok][w]=psum;
        }
        sync();
        #pragma unroll
        for(u32 tok=0;tok<Batch;tok++){
            float total=reduce32(lane<8?parts[tok][lane]:0.f);
            float inv=invsqrt(total/HIDDEN+1e-5f);
            auto dst=a.at(8)+tok*HIDDEN;
            #pragma unroll
            for(int k=0;k<12;k++)dst[k*256+t0]=v[tok][k]*inv*rnv[k];
        }
    }
}
KERNEL WG256 void combine_expand_direct1(Args a){combine_expand_impl<1,false,true>(a);}
KERNEL WG256 void combine_expand_direct2(Args a){combine_expand_impl<2,false,true>(a);}
KERNEL WG256 void combine_expand_direct3(Args a){combine_expand_impl<3,false,true>(a);}
KERNEL WG256 void combine_expand_direct4(Args a){combine_expand_impl<4,false,true>(a);}

// Fused center_query (3072-wide LayerNorm) + Q8 indexer query projection (3072 -> 512).
// Launches 64 WGs (1 row/wave, 8 rows/WG); each WG computes exact center<3072> into LDS
// from L2-hot x and projects 8 rows of m.query, eliminating 10.5 center_query launches/step.
template<int Batch> DEVICE void center_mquery_impl(Args a){
    constexpr u32 blocks=HIDDEN/32;
    SHARED float qin[Batch][HIDDEN];
    const u32 t0=tid(), lane=t0&31;
    const auto qn=a.at(3), qb=a.at(4);
    #pragma unroll 1
    for(u32 tok=0;tok<Batch;tok++){
        const auto in=a.at(1)+tok*HIDDEN;
        float vals[12], sum=0.f;
        #pragma unroll
        for(int k=0;k<12;k++){
            float v=in[k*256+t0];
            vals[k]=v;
            sum+=v;
        }
        float mean=sum_group(sum)/HIDDEN;
        sync();
        float ss=0.f;
        #pragma unroll
        for(int k=0;k<12;k++){
            float d=vals[k]-mean;
            ss=fma(d,d,ss);
        }
        float inv=invsqrt(sum_group(ss)/HIDDEN+1e-6f);
        #pragma unroll
        for(int k=0;k<12;k++){
            u32 i=k*256+t0;
            qin[tok][i]=fma((vals[k]-mean)*inv,qn[i],qb[i]);
        }
        if(tok+1<Batch)sync();
    }
    sync();
    const u32 row=gx()*8u+wave_id(), q=(lane&7u)*4u;
    float acc[Batch]={};
    constexpr int Steps=Batch<=2?6:4;
    for(u32 base=lane>>3;base<blocks;base+=4*Steps){
        #pragma unroll
        for(int p=0;p<Steps;p++){
            const u32 b=base+4u*p;
            const auto block=a.at<u8>(0)+(row*blocks+b)*34;
            const u32 code=load4(block+2+q);
            float scale=(float)*reinterpret_cast<const f16 GLOBAL*>(block);
            f4 levels;
            #pragma unroll
            for(int l=0;l<4;l++)levels[l]=(float)(signed char)(code>>(8*l));
            #pragma unroll
            for(int k=0;k<Batch;k++){
                f4 x=*reinterpret_cast<const f4*>(&qin[k][b*32u+q]);
                float v=0;
                #pragma unroll
                for(int l=0;l<4;l++)v=fma(levels[l],x[l],v);
                acc[k]=fma(v,scale,acc[k]);
            }
        }
    }
    #pragma unroll
    for(int k=0;k<Batch;k++){
        float y=reduce32(acc[k]);
        if(!lane)a.at(2)[(u64)k*512+row]=y;
    }
}
KERNEL WG256 void center_mquery1(Args a){center_mquery_impl<1>(a);}
KERNEL WG256 void center_mquery2(Args a){center_mquery_impl<2>(a);}
KERNEL WG256 void center_mquery3(Args a){center_mquery_impl<3>(a);}
KERNEL WG256 void center_mquery4(Args a){center_mquery_impl<4>(a);}

// Single-row-per-wave Q8 decode for tall matrices (height >= 4096, width % 1024 == 0 or % 768 == 0).
KERNEL WG256 void q8_r1_1(Args a){q8_rows<1,8,1,1,true>(a);}
KERNEL WG256 void q8_r1_2(Args a){q8_rows<2,4,1,1,true>(a);}
KERNEL WG256 void q8_r1_3(Args a){q8_rows<3,4,1,1,true>(a);}
KERNEL WG256 void q8_r1_4(Args a){q8_rows<4,4,1,1,true>(a);}

// Four workgroups cover alpha (24 outputs) and beta (72) together.
// A wave computes 3 outputs for each of 9 tokens. Its first 27 lanes
// apply the parameter transforms after the original FP32 reduction.
KERNEL WG256 void prefill_params(Args a){
    constexpr u32 Batch=9, Rows=3;
    const bool alpha=gx()==0;
    const u32 row=((alpha?0:gx()-1)*8+wave_id())*Rows;
    if(!alpha)a.p[0]=a.p[3];
    a.n[0]=HIDDEN;
    q8_rows<Batch,2,Rows,1,false,true>(a,row);
}

// Twelve tokens share each packet. Four rows per wave cover the
// 128/256 MQA outputs without padding. q8_rows masks the token tail.
KERNEL WG256
void prefill_keys(Args a){
    a.n[0]=HIDDEN;
    a.n[3]=0;
    q8_rows<12,1,4,1>(a,(gx()*8+wave_id())*4);
}

// Interleave four 128-element stripes of a Q8 vocabulary row. Each
// lane gets one 16-byte load per group. Scales occupy the first 192
// bytes and the full row still uses 3,264 bytes.
using Word4 = u32 __attribute__((ext_vector_type(4)));
using Scale4 = f16 __attribute__((ext_vector_type(4)));
KERNEL void head_pack(Args a){
    auto line=a.at<u8>(0)+gx()*3264;
    // 96 blocks x 8 words. Each lane gathers a word from each of four
    // adjacent stripes, and the first 24 lanes also collect four scales.
    int t=tid(),lane=t&31,s=t/32;
    Word4 q={};Scale4 k={};
    if(t<192){
        #pragma unroll
        for(int p=0;p<4;p++){
            int b=s*16+lane/8+4*p;
            q[p]=load4(line+b*34+2+(lane&7)*4);
        }
    }
    if(t<24){
        #pragma unroll
        for(int p=0;p<4;p++){
            int b=(t/4)*16+(t&3)+4*p;
            k[p]=*reinterpret_cast<const f16 GLOBAL*>(line+b*34);
        }
    }
    // Entries stay in registers until the entire row has been read.
    sync();
    if(t<192)reinterpret_cast<Word4 GLOBAL*>(line+192)[t]=q;
    if(t<24)reinterpret_cast<Scale4 GLOBAL*>(line)[t]=k;
}
template<int Batch,int Rows,int Unroll=1> DEVICE void head(Args a){
    const u32 first=gy()*Batch, lane=tid()&31;
    const u32 row=gx()*(8*Rows)+wave_id(), stride=a.n[1];
    const u8 GLOBAL* base=a.at<u8>(0)+(u64)row*3264;
    const float GLOBAL* xbase[Batch];
    #pragma unroll
    for(int k=0;k<Batch;k++){
        const u32 t=Batch<5 || first+k<a.n[4]?first+k:first;
        xbase[k]=a.at(1)+(u64)t*3072;
    }
    // For narrow projections, each wave reads a different row of
    // weights against the same hidden vectors. Load these vectors once
    // per workgroup. Wider batches need the shared memory for occupancy.
    constexpr bool stage=Batch<=3;
    SHARED f4 hidden[stage?Batch*768:1];
    if constexpr(stage){
        #pragma unroll
        for(int k=0;k<Batch;k++){
            #pragma unroll
            for(int j=0;j<768;j+=256){
                hidden[k*768+j+tid()]=reinterpret_cast<const f4 GLOBAL*>(xbase[k])[j+tid()];
            }
        }
        sync_lds();
    }
    float acc[Rows][Batch]={};
    #pragma unroll Unroll
    for(u32 s=0;s<6;s++){
        Word4 words[Rows];
        Scale4 scales[Rows];
        #pragma unroll
        for(u32 r=0;r<Rows;r++){
            const auto line=base+(r*8u)*3264u;
            auto qw=reinterpret_cast<const Word4 GLOBAL*>(line+192)+s*32+lane;
            auto sc=reinterpret_cast<const Scale4 GLOBAL*>(line)+s*4+(lane>>3);
            if constexpr(stage){
                words[r]=__builtin_nontemporal_load(qw);
                scales[r]=__builtin_nontemporal_load(sc);
            }else{
                words[r]=*qw;
                scales[r]=*sc;
            }
        }
        #pragma unroll
        for(u32 p=0;p<4;p++){
            f4 levels[Rows];
            #pragma unroll
            for(int r=0;r<Rows;r++){
                if constexpr(Batch>=6){
                    levels[r]=__builtin_convertvector(q8_bytes(words[r][p]),f4);
                }else{
                    #pragma unroll
                    for(int l=0;l<4;l++)levels[r][l]=(float)(signed char)(words[r][p]>>(8*l));
                }
            }
            #pragma unroll
            for(int k=0;k<Batch;k++){
                f4 x;
                if constexpr(stage)x=hidden[k*768+s*128+p*32+lane];
                else x=*reinterpret_cast<const f4 GLOBAL*>(xbase[k]+s*512+p*128+lane*4);
                #pragma unroll
                for(int r=0;r<Rows;r++){
                    float sum=0;
                    #pragma unroll
                    for(int l=0;l<4;l++)sum=fma(levels[r][l],x[l],sum);
                    acc[r][k]=fma(sum,(float)scales[r][p],acc[r][k]);
                }
            }
        }
    }
    #pragma unroll
    for(u32 r=0;r<Rows;r++){
        #pragma unroll
        for(int k=0;k<Batch;k++){
            float y=reduce32(acc[r][k]);
            if(!lane && (Batch<5 || first+k<a.n[4]))a.at(2)[(u64)(first+k)*stride+row+r*8]=y;
        }
    }
}

KERNEL WG256 void head1(Args a){head<1,1,6>(a);}
KERNEL WG256 void head2(Args a){head<2,1,3>(a);}
KERNEL WG256 void head3(Args a){head<3,1,3>(a);}
KERNEL WG256 void head4(Args a){head<4,2,2>(a);}
// Wider batches reuse each activation across four vocabulary rows.
// Limit unrolling to keep one stripe of weights live at a time.
KERNEL WG256 void head5(Args a){head<5,4,1>(a);}
KERNEL WG256 void head6(Args a){head<6,4,1>(a);}
KERNEL WG256 void head7(Args a){head<7,4,1>(a);}
KERNEL WG256 void head8(Args a){head<8,4,1>(a);}

// Fused MQA projections sharing the same 3072-wide input x:
// q(4096) + k(256) + v(256) + idx_k(128) + optional idx_p(4).
// Single-row-per-wave for Batch <= 4 saturates all 96 CUs cleanly.
template<int Batch> DEVICE void mqa_fused(Args a){
    constexpr u32 Rows=Batch<=4?1:2;
    u32 g=(gx()*8+wave_id())*Rows;
    u64 w, dst;
    u32 row, height;
    if(g<4096){
        w=a.p[0]; dst=a.p[6]; row=g; height=4096;
    }else if(g<4352){
        w=a.p[2]; dst=a.p[7]; row=g-4096; height=256;
    }else if(g<4608){
        w=a.p[3]; dst=a.p[8]; row=g-4352; height=256;
    }else if(g<4736){
        w=a.p[4]; dst=a.p[9]; row=g-4608; height=128;
    }else if(g<4736+a.n[0]){
        if constexpr(Batch<=4){
            if(a.n[1]){
                const u32 r=g-4736, lane=tid()&31;
                const float GLOBAL* wp=a.at(5)+r*3072;
                #pragma unroll
                for(u32 tok=0;tok<Batch;tok++){
                    float v=frow(wp,a.at(1)+tok*3072,3072);
                    if(!lane)a.at(10)[tok*4+r]=v;
                }
                return;
            }
        }
        w=a.p[5]; dst=a.p[10]; row=g-4736; height=a.n[0];
    }else{
        return;
    }
    a.p[0]=w; a.p[2]=dst;
    a.n[0]=3072; a.n[1]=height; a.n[2]=height; a.n[3]=0;
    constexpr int Steps=Batch==1?8:(Batch==2?6:(Batch<=4?4:2));
    q8_rows<Batch,Steps,Rows,1,(Batch<=3)>(a,row);
}
KERNEL WG256 void mqa_proj1(Args a){mqa_fused<1>(a);}
KERNEL WG256 void mqa_proj2(Args a){mqa_fused<2>(a);}
KERNEL WG256 void mqa_proj3(Args a){mqa_fused<3>(a);}
KERNEL WG256 void mqa_proj4(Args a){mqa_fused<4>(a);}
KERNEL WG256 void mqa_proj5(Args a){mqa_fused<5>(a);}
KERNEL WG256 void mqa_proj6(Args a){mqa_fused<6>(a);}
KERNEL WG256 void mqa_proj7(Args a){mqa_fused<7>(a);}
KERNEL WG256 void mqa_proj8(Args a){mqa_fused<8>(a);}

// Fused K+V+idx_k for draft_keys (256+256+128 = 640 rows).
template<int Batch> DEVICE void mqa_kv_fused(Args a){
    constexpr u32 Rows=Batch<=4?1:2;
    u32 g=(gx()*8+wave_id())*Rows;
    u64 w, dst;
    u32 row, height;
    if(g<256){
        w=a.p[0]; dst=a.p[4]; row=g; height=256;
    }else if(g<512){
        w=a.p[2]; dst=a.p[5]; row=g-256; height=256;
    }else{
        w=a.p[3]; dst=a.p[6]; row=g-512; height=128;
    }
    a.p[0]=w; a.p[2]=dst;
    a.n[0]=3072; a.n[1]=height; a.n[2]=height; a.n[3]=0;
    constexpr int Steps=Batch<=2?6:(Batch<=4?4:2);
    q8_rows<Batch,Steps,Rows,1>(a,row);
}
KERNEL WG256 void mqa_kv1(Args a){mqa_kv_fused<1>(a);}
KERNEL WG256 void mqa_kv2(Args a){mqa_kv_fused<2>(a);}
KERNEL WG256 void mqa_kv3(Args a){mqa_kv_fused<3>(a);}
KERNEL WG256 void mqa_kv4(Args a){mqa_kv_fused<4>(a);}
KERNEL WG256 void mqa_kv5(Args a){mqa_kv_fused<5>(a);}
KERNEL WG256 void mqa_kv6(Args a){mqa_kv_fused<6>(a);}
KERNEL WG256 void mqa_kv7(Args a){mqa_kv_fused<7>(a);}
KERNEL WG256 void mqa_kv8(Args a){mqa_kv_fused<8>(a);}
