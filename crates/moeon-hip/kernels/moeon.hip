// One trivially copyable kernel argument. Same ABI as Launch in lib.rs.
// No device library, host-side CUDA, or framework wrapper is required.
using u8 = unsigned char;
using u16 = unsigned short;
using u32 = unsigned int;
using u64 = unsigned long long;
using f16 = _Float16;
#define DEVICE __attribute__((device,always_inline)) inline
#define KERNEL extern "C" __attribute__((global))
#define SHARED __attribute__((shared))
#define GLOBAL __attribute__((address_space(1)))
#define WG1024 __attribute__((amdgpu_flat_work_group_size(1024,1024)))
#define WG256 __attribute__((amdgpu_flat_work_group_size(256,256)))
#define WG128 __attribute__((amdgpu_flat_work_group_size(128,128)))
#define WG32 __attribute__((amdgpu_flat_work_group_size(32,32)))
template<typename T=float> DEVICE T GLOBAL* global_ptr(u64 addr){
    return reinterpret_cast<T GLOBAL*>(addr);
}
struct Args {
    u64 p[12];
    u32 n[12];
    template<typename T=float> __attribute__((device,always_inline)) T GLOBAL* at(int i) const {
        return reinterpret_cast<T GLOBAL*>(p[i]);
    }
};
static_assert(sizeof(Args)==144);
DEVICE unsigned tid() {return __builtin_amdgcn_workitem_id_x();}
DEVICE unsigned wave_id() {return __builtin_amdgcn_readfirstlane(tid()>>5);}
DEVICE unsigned gx() {return __builtin_amdgcn_workgroup_id_x();}
DEVICE unsigned gy() {return __builtin_amdgcn_workgroup_id_y();}
DEVICE unsigned gz() {return __builtin_amdgcn_workgroup_id_z();}
DEVICE void sync() {__builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"workgroup");}
// Workgroup barrier for kernels that only communicate through LDS (SHARED).
// Avoids global L1 invalidation (buffer_gl0_inv) inside tight loops.
DEVICE void sync_lds() {__builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup","local");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"workgroup","local");}
DEVICE float fma(float a,float b,float c){return __builtin_fmaf(a,b,c);}
DEVICE float invsqrt(float x){return __builtin_amdgcn_rsqf(x);}
DEVICE float fast_exp(float x){return __builtin_exp2f(x*1.4426950408889634f);}
DEVICE float sigmoid(float x){return 1.f/(1.f+fast_exp(-x));}
DEVICE float delta_softplus(float x){
    // Compensate for rounding in 1+z. For very negative x, adding z
    // to 1 can discard the entire positive decay term.
    float z=fast_exp(-__builtin_fabsf(x));
    float sum=1.f+z;
    asm("" : "+v"(sum)); // Keep the rounded sum for the correction.
    float tail=sum==1.f?z:0.69314718056f*__builtin_log2f(sum)*(z/(sum-1.f));
    return __builtin_fmaxf(x,0.f)+tail;
}
DEVICE float square_relu(float x){
    // Soft clamp at 16 before squaring. Avoid cancellation near zero.
    x=__builtin_fmaxf(x,0.f);
    // Interpolate (tanh(sqrt(z))/sqrt(z)-1)/z at five Chebyshev
    // nodes on [0, (9/16)^2]. Form x + x*z*p(z) without subtracting
    // nearly equal numbers near zero.
    if(x<=9.f){
        float z=x*x*0x1p-8f;
        float p=fma(z,-0.00652557239f,0.0212633535f);
        p=fma(z,p,-0.0539017543f);
        p=fma(z,p,0.133330733f);
        p=fma(z,p,-0.333333313f);
        float t=fma(x*z,p,x);
        return t*t;
    }
    float t=16.f-32.f/(1.f+fast_exp(0.125f*x));
    return t*t;
}
// Butterfly exchange for the 32-lane reductions used throughout the
// runtime. A row is 16 lanes. Preserve the reference XOR order so the
// optimized path has the same FP32 rounding as ds_bpermute.
template<int Mask> DEVICE float partner(float x){
    int v=__builtin_bit_cast(int,x);
    int y;
    if constexpr(Mask==16){
        y=__builtin_amdgcn_permlanex16(v,v,0x76543210u,0xfedcba98u,false,false);
    }else{
        y=__builtin_amdgcn_update_dpp(0,v,0x160+Mask,15,15,true);
    }
    return __builtin_bit_cast(float,y);
}
DEVICE float reduce32(float v) {
    v+=partner<16>(v); v+=partner<8>(v); v+=partner<4>(v);
    v+=partner<2>(v); v+=partner<1>(v);
    return v;
}
KERNEL void smoke(Args a){
    unsigned i=256*gx()+tid();
    if(i<a.n[0]) a.at(1)[i]=fma(a.at(0)[i],2.f,1.f);
}
#include "mat.h"
#include "flash.h"

#include "streams.h"
#include "recurrent.h"
#include "attention.h"
#include "index.h"
#ifndef MOEON_FP32
#include "screen.h"
#endif
#include "packed.h"
#include "tiles.h"
#include "panels.h"
#include "levels.h"
#include "expert_tiles.h"
#include "routing.h"
#include "split.h"
#ifndef MOEON_FP32
#include "mqa_tiles.h"
#endif
#include "draft.h"
#include "diagnostics.h"
#include "vector.h"
#include "short_gdp.h"
#include "compact.h"
#include "columns.h"
#include "vision.h"
