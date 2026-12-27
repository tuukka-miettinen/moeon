// The six GDP projections share a 3072-wide input. Each matrix
// has an even number of rows. A wave can handle two adjacent outputs
// and reuse each activation without ever crossing a matrix boundary.
template<int Batch> DEVICE void project_gdp(Args a){
    int row=(gx()*8+tid()/32)*2;
    u64 w,dst;
    int rows,stride;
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
    // At three tokens, unrolling three packets beat four on gfx1100.
    constexpr int Steps=Batch==3?3:(Batch<5?4:2);
    double_row<Batch,Steps,1>(a,row);
}
KERNEL void gdp1(Args a){project_gdp<1>(a);}
KERNEL void gdp2(Args a){project_gdp<2>(a);}
KERNEL void gdp3(Args a){project_gdp<3>(a);}
KERNEL void gdp4(Args a){project_gdp<4>(a);}
KERNEL void gdp5(Args a){project_gdp<5>(a);}
KERNEL void gdp6(Args a){project_gdp<6>(a);}
KERNEL void gdp8(Args a){project_gdp<8>(a);}

// With few rows each thread can keep the three prior filter inputs in
// registers. Q/K normalization uses the same reduction order as the long
// path. Spare waves compute the time constants and update strengths.
KERNEL void advance_filter(Args a){
    u32 column=gx()*256+tid();
    Sequence s=a.at<Sequence>(0)[gy()];
    if(column>=CHANNELS/4){
        int i=column-CHANNELS/4;
        for(u32 t=s.start;t<s.start+s.count;t++){
            if(i<24){
                float x=a.at(4)[24*t+i]+a.at(6)[i];
                float softplus=x>16.f?x:0.69314718056f*__builtin_log2f(1.f+fast_exp(x));
                a.at(4)[24*t+i]=fast_exp(a.at(7)[i]*softplus);
            }
            if(i<72)a.at(5)[72*t+i]=sigmoid(a.at(5)[72*t+i]);
        }
        return;
    }
    constexpr int stride=CHANNELS/4;
    auto prev=reinterpret_cast<f4*>(gdp_memory(s,a.n[0])+STATE)+column;
    f4 a0=prev[0],a1=prev[stride],a2=prev[2*stride];
    f4 coeff[4];
    #pragma unroll
    for(int i=0;i<4;i++)coeff[i]=a.at<f4>(2)[column*4+i];
    for(u32 t=s.start;t<s.start+s.count;t++){
        f4 a3=a.at<f4>(1)[t*stride+column], v;
        #pragma unroll
        for(int i=0;i<4;i++){
            float z=fma(coeff[i][0],a0[i],0.f);
            z=fma(coeff[i][1],a1[i],z);
            z=fma(coeff[i][2],a2[i],z);
            z=fma(coeff[i][3],a3[i],z);
            v[i]=z*sigmoid(z);
        }
        if(column<12288/4)v*=invsqrt(reduce32(inner4(v,v))+1e-6f);
        a.at<f4>(3)[t*stride+column]=v;
        a0=a1;a1=a2;a2=a3;
        int slot=record_at(s,t-s.start);
        if(slot>=0){
            auto record=a.at(8)+slot*RECORD+a.n[0]*MEMORY+STATE;
            auto p=reinterpret_cast<f4*>(record)+column;
            p[0]=a0;p[stride]=a1;p[2*stride]=a2;
        }
    }
    prev[0]=a0;prev[stride]=a1;prev[2*stride]=a2;
}
