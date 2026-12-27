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

// Read an activation stripe once for several output rows. Each
// accumulator keeps the same lane mapping and operation order as pack8.
template<int Batch,int Steps,int Spacing=8> DEVICE void double_row(Args a, u32 row=gx()*16+tid()/32){
    constexpr int Rows=2;
    const u32 width=a.n[0],height=a.n[1],stride=a.n[2];
    const u32 first=gy()*Batch, lane=tid()&31, q=(lane&7)*4;
    const u32 blocks=width/32;
    float acc[Rows][Batch]={};
    for(u32 base=lane>>3;base<blocks;base+=4*Steps){
        #pragma unroll
        for(int p=0;p<Steps;p++){
            const u32 b=base+4*p;
            f4 levels[Rows];float scales[Rows];
            #pragma unroll
            for(int r=0;r<Rows;r++){
                u32 i=row+Spacing*r;
                const auto block=a.at<u8>(0)+(i*blocks+b)*34;
                const u32 code=load4(block+2+q);
                scales[r]=(float)*reinterpret_cast<const f16*>(block);
                #pragma unroll
                for(int l=0;l<4;l++)levels[r][l]=(float)(signed char)(code>>(8*l));
            }
            #pragma unroll
            for(int k=0;k<Batch;k++){
                const u32 t=Batch<8 || first+k<a.n[4]?first+k:first;
                f4 x=*reinterpret_cast<const f4*>(a.at(1)+t*width+b*32+q);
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
// The dispatcher supplies whole pairs of eight rows. Only the last
// group of the eight-token path can have fewer inputs than its width.
template<int Batch> DEVICE void paired_q8(Args a){
    if(Batch<=4 && !(a.n[0]%512))double_row<Batch,4>(a);
    else double_row<Batch,2>(a);
}
KERNEL void duo1(Args a){paired_q8<1>(a);}
KERNEL void duo2(Args a){paired_q8<2>(a);}
KERNEL void duo3(Args a){paired_q8<3>(a);}
KERNEL void duo4(Args a){paired_q8<4>(a);}
KERNEL void duo5(Args a){paired_q8<5>(a);}
KERNEL void duo6(Args a){paired_q8<6>(a);}
KERNEL void duo7(Args a){paired_q8<7>(a);}
KERNEL void duo8(Args a){paired_q8<8>(a);}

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
            k[p]=*reinterpret_cast<const f16*>(line+b*34);
        }
    }
    // Entries stay in registers until the entire row has been read.
    sync();
    if(t<192)reinterpret_cast<Word4*>(line+192)[t]=q;
    if(t<24)reinterpret_cast<Scale4*>(line)[t]=k;
}
template<int Batch,int Rows,int Unroll=1> DEVICE void head(Args a){
    const int first=gy()*Batch,lane=tid()&31;
    const int row=gx()*(8*Rows)+tid()/32, stride=a.n[1];
    float acc[Rows][Batch]={};
    #pragma unroll Unroll
    for(int s=0;s<6;s++){
        Word4 words[Rows];
        Scale4 scales[Rows];
        #pragma unroll
        for(int r=0;r<Rows;r++){
            const auto line=a.at<u8>(0)+(row+r*8)*3264;
            words[r]=reinterpret_cast<const Word4*>(line+192)[s*32+lane];
            scales[r]=reinterpret_cast<const Scale4*>(line)[s*4+lane/8];
        }
        #pragma unroll
        for(int p=0;p<4;p++){
            f4 levels[Rows];
            #pragma unroll
            for(int r=0;r<Rows;r++){
                #pragma unroll
                for(int l=0;l<4;l++)levels[r][l]=(float)(signed char)(words[r][p]>>(8*l));
            }
            #pragma unroll
            for(int k=0;k<Batch;k++){
                const int t=Batch<5 || first+k<a.n[4]? first+k:first;
                auto x=*reinterpret_cast<const f4*>(a.at(1)+t*3072+s*512+p*128+lane*4);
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
    for(int r=0;r<Rows;r++){
        #pragma unroll
        for(int k=0;k<Batch;k++){
            float y=reduce32(acc[r][k]);
            if(!lane && (Batch<5 || first+k<a.n[4]))a.at(2)[(first+k)*stride+row+r*8]=y;
        }
    }
}

KERNEL void head1(Args a){head<1,1,6>(a);}
KERNEL void head2(Args a){head<2,1,6>(a);}
KERNEL void head3(Args a){head<3,2,2>(a);}
KERNEL void head4(Args a){head<4,2,2>(a);}
KERNEL void head5(Args a){head<5,2,1>(a);}
KERNEL void head6(Args a){head<6,2,1>(a);}
KERNEL void head7(Args a){head<7,2,2>(a);}
KERNEL void head8(Args a){head<8,2,2>(a);}
