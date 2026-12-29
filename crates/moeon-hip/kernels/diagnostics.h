// Record activation sparsity per group of 32 for the routed down
// projection. Counts only. This kernel is disabled during normal runs.
KERNEL void nonzero_groups(Args a){
    auto x=a.at(0)+(gy()*4096+gx()*256);
    int present=x[tid()]!=0.f;
    float nonzero=reduce32((float)present);
    if(!(tid()&31))
        __atomic_fetch_add(a.at<u32>(1)+(u32)nonzero,1u,__ATOMIC_RELAXED);
}

// The standalone waves example checks each lane against CPU arithmetic.
KERNEL void wave_test(Args a){
    u32 i=gx()*256+tid(), n=a.n[0];
    float x=a.at(0)[i];
    a.at(1)[i]=reduce32(x);
    a.at(1)[n+i]=max_wave(x);
    a.at(1)[2*n+i]=winner({x,(float)(tid()%32)}).id;
}

// Exercise the exact helpers used by the projection and recurrence
// kernels, including inputs where rounding can erase a positive term.
KERNEL void activation_test(Args a){
    u32 i=gx()*256+tid();
    if(i>=a.n[0])return;
    float x=a.at(0)[i];
    a.at(1)[2*i]=square_relu(x);
    a.at(1)[2*i+1]=delta_softplus(x);
}
