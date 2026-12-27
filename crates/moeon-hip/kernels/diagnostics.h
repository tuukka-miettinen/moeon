// Record activation sparsity per group of 32 for the routed down
// projection. Counts only. This kernel is disabled during normal runs.
KERNEL void nonzero_groups(Args a){
    auto x=a.at(0)+(gy()*4096+gx()*256);
    int present=x[tid()]!=0.f;
    float nonzero=reduce32((float)present);
    if(!(tid()&31))
        __atomic_fetch_add(a.at<u32>(1)+(u32)nonzero,1u,__ATOMIC_RELAXED);
}
