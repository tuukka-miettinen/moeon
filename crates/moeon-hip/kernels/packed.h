// Reuse a Q8 weight tile across short multi-agent batches. Keeping the
// per-row dot order identical to mat8 also makes packed replay testable.
template<int Batch,int Steps=1> DEVICE void packed_row(Args a,int row){
    int first=gy()*Batch;
    int width=a.n[0], height=a.n[1], stride=a.n[2];
    if(row>=height)return;
    const auto weight=a.at<u8>(0)+row*(width/32)*34;
    int lane=tid()&31, q=(lane&7)*4;
    float acc[Batch]={};
    // Four 128-element stripes give the wave independent loads while
    // preserving the order of every multiply-add in the accumulator.
    for(int base=lane>>3;base<width/32;base+=4*Steps){
        #pragma unroll
        for(int part=0;part<Steps;part++){
            int b=base+4*part;
            const auto packet=weight+34*b;
            u32 code=load4(packet+2+q);
            float scale=(float)*reinterpret_cast<const f16*>(packet);
            f4 decoded;
            #pragma unroll
            for(int j=0;j<4;j++)decoded[j]=(float)(signed char)(code>>(8*j));
            #pragma unroll
            for(int k=0;k<Batch;k++){
                int t=first+k<a.n[4]?first+k:first;
                auto p=a.at(1)+t*width+b*32+q;
                f4 x=*reinterpret_cast<const f4*>(p);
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
            a.at(2)[(first+k)*stride+row]=a.n[3]?square_relu(y):y;
    }
}
template<int Batch> DEVICE void packed_q8(Args a){
    int row=gx()*8+tid()/32;
    if(a.n[0]%512==0)packed_row<Batch,4>(a,row);
    else packed_row<Batch>(a,row);
}
KERNEL void pack1(Args a){packed_q8<1>(a);}
KERNEL void pack2(Args a){packed_q8<2>(a);}
KERNEL void pack4(Args a){packed_q8<4>(a);}
KERNEL void pack8(Args a){packed_q8<8>(a);}
