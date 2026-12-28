// Pack 16 consecutive rows across the same contraction interval.
// A lane then reads one half16 vector per 16-wide operand and the
// wave's 16 distinct lane addresses span exactly 512 contiguous bytes.
template<bool Quantized> DEVICE void panels(Args a){
    const int width=a.n[0], rows=a.n[1];
    const int packet=32*gx()+tid()%32, r=8*gy()+tid()/32;
    if(packet>=width/32)return;
    if(r>=rows){
        const auto out=a.at<h16>(1)+(r/16)*width+32*packet+r%16;
        out[0]={};out[16]={};return;
    }
    h16 x,y;
    if(Quantized){
        const auto src=a.at<u8>(0)+34*(r*(width/32)+packet);
        x=qfragment(src,0); y=qfragment(src,1);
    }else{
        const auto src=a.at(0)+r*width+32*packet;
        x=afragment(src); y=afragment(src+16);
    }
    const auto out=a.at<h16>(1)+(r/16)*width+32*packet+r%16;
    out[0]=x;out[16]=y;
}
KERNEL WG256 void panel_w(Args a){panels<true>(a);}
KERNEL WG256 void panel_x(Args a){panels<false>(a);}

template<int TM,int TN,int WX=4,bool Pack=false> DEVICE void product_panels(Args a){
    constexpr int WY=8/WX;
    int lane=tid()&31, u=lane%16, wave=wave_id();
    int mt=(gy()*WY+wave/WX)*TM, nt=(gx()*WX+wave%WX)*TN;
    int width=a.n[0],height=a.n[1],stride=a.n[2],rows=a.n[4];
    if(16*nt>=height||16*mt>=rows)return;
    auto x=a.at<h16>(1)+mt*width+u;
    auto w=a.at<h16>(0)+nt*width+u;
    acc8 acc[TM][TN]={};
    // Both operands use 32-element blocks.
    for(int k=0;k<width;k+=32){
        #pragma unroll
        for(int p=0;p<2;p++){
            h16 b[TN];
            #pragma unroll
            for(int j=0;j<TN;j++)b[j]=w[j*width+k+p*16];
            #pragma unroll
            for(int i=0;i<TM;i++){
                h16 v=x[i*width+k+p*16];
                #pragma unroll
                for(int j=0;j<TN;j++)acc[i][j]=product(v,b[j],acc[i][j]);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<TM;i++){
        #pragma unroll
        for(int j=0;j<TN;j++){
            #pragma unroll
            for(int z=0;z<8;z++){
                int t=16*(mt+i)+2*z+lane/16, r=16*(nt+j)+u;
                float y=acc[i][j][z];
                if constexpr(Pack){
                    // Store the exact fragment layout needed by the down
                    // projection. panel_x supplied zeros for the final
                    // partial tile, and both passes have the same TM.
                    float z=square_relu(y);
                    asm("" : "+v"(z)); // round the square before the f16 cast
                    int row=(mt+i)*height+16*(nt+j)+t%16;
                    a.at<f16>(2)[16*row+u]=(f16)z;
                }else if(t<rows&&r<height)a.at(2)[t*stride+r]=a.n[3]?square_relu(y):y;
            }
        }
    }
}

KERNEL WG256 void panel22(Args a){product_panels<2,2>(a);}
KERNEL WG256 void panel33(Args a){product_panels<3,3>(a);}

// Stack all eight waves along the input-token axis. They read the same
// 64 weight rows and write disjoint 48 by 64 output tiles.
KERNEL WG256 void panel34(Args a){product_panels<3,4,1>(a);}
KERNEL WG256 void panel_up34(Args a){product_panels<3,4,1,true>(a);}
