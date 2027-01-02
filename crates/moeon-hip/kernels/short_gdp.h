// The six GDP projections share a 3072-wide input. From four inputs on,
// reuse each activation load across adjacent outputs. All six heights
// are multiples of four, so a wave never straddles two projections.
template<int Batch> DEVICE void project_gdp(Args a){
    constexpr u32 Rows=Batch<=3?1:(Batch==8?4:2);
    u32 row=(gx()*8+wave_id())*Rows;
    u64 w,dst;
    u32 rows,stride;
    // Keep source indices constant so they can be scalarized by Clang.
    if(row<3072){
        w=a.p[0];dst=a.p[7];rows=3072;stride=CHANNELS;
    }else if(row<12288){
        row-=3072;w=a.p[1];dst=a.p[7]+4*3072;rows=9216;stride=CHANNELS;
    }else if(row<CHANNELS){
        row-=12288;w=a.p[2];dst=a.p[7]+4*12288;rows=4608;stride=CHANNELS;
    }else if(row<CHANNELS+24){
        row-=CHANNELS;w=a.p[3];dst=a.p[8];rows=stride=24;
    }else if(row<CHANNELS+96){
        row-=CHANNELS+24;w=a.p[4];dst=a.p[9];rows=stride=72;
    }else{
        row-=CHANNELS+96;w=a.p[5];dst=a.p[10];rows=stride=1536;
    }
    a.p[0]=w;a.p[1]=a.p[6];a.p[2]=dst;
    a.n[0]=HIDDEN;a.n[1]=rows;a.n[2]=stride;a.n[3]=0;
    // At four inputs, unroll three steps for two outputs instead of six
    // for one. Each lane still visits all 24 stripes in the same order.
    constexpr int Steps=Batch<=2?8:(Batch==3?6:(Batch==4?3:2));
    // At draft verification widths, hint that the weights are read
    // once. The much smaller activation vectors are reused by every row.
    if constexpr(Batch==2 || Batch==3){
        float acc[Rows][Batch]={};
        q8_accum<Batch,Steps,Rows,1,true,true>(a,row,acc);
        q8_finish<Batch,Rows,1>(a,row,acc);
    }else q8_rows<Batch,Steps,Rows,1>(a,row);
}
KERNEL WG256 void gdp1(Args a){project_gdp<1>(a);}
KERNEL WG256 void gdp2(Args a){project_gdp<2>(a);}
KERNEL WG256 void gdp3(Args a){project_gdp<3>(a);}
KERNEL WG256 void gdp4(Args a){project_gdp<4>(a);}
KERNEL WG256 void gdp5(Args a){project_gdp<5>(a);}
KERNEL WG256 void gdp6(Args a){project_gdp<6>(a);}
KERNEL WG256 void gdp8(Args a){project_gdp<8>(a);}

// With few rows each thread can keep the three prior filter inputs in
// registers. Q/K normalization uses the same reduction order as the long
// path. Spare waves compute the time constants and update strengths.
KERNEL WG256 void advance_filter(Args a){
    u32 column=gx()*256+tid();
    Sequence s=a.at<Sequence>(0)[gy()];
    if(column>=CHANNELS/4){
        int i=column-CHANNELS/4;
        for(u32 t=s.start;t<s.start+s.count;t++){
            if(i<24){
                float x=a.at(4)[24*t+i]+a.at(6)[i];
                float softplus=delta_softplus(x);
                a.at(4)[24*t+i]=fast_exp(a.at(7)[i]*softplus);
            }
            if(i<72)a.at(5)[72*t+i]=sigmoid(a.at(5)[72*t+i]);
        }
        return;
    }
    constexpr int stride=CHANNELS/4;
    auto prev=reinterpret_cast<f4 GLOBAL*>(gdp_memory(s,a.n[0])+STATE)+column;
    f4 a0=prev[0],a1=prev[stride],a2=prev[2*stride];
    f4 coeff[4];
    #pragma unroll
    for(int i=0;i<4;i++)coeff[i]=a.at<f4>(2)[column*4+i];
    for(u32 t=s.start;t<s.start+s.count;t++){
        f4 a3=a.at<f4>(1)[t*stride+column];
        a.at<f4>(3)[t*stride+column]=filter_channels(coeff,a0,a1,a2,a3,column);
        a0=a1;a1=a2;a2=a3;
        int slot=record_at(s,t-s.start);
        if(slot>=0){
            auto record=a.at(8)+slot*RECORD+a.n[0]*MEMORY+STATE;
            auto p=reinterpret_cast<f4 GLOBAL*>(record)+column;
            p[0]=a0;p[stride]=a1;p[2*stride]=a2;
        }
    }
    prev[0]=a0;prev[stride]=a1;prev[2*stride]=a2;
}
