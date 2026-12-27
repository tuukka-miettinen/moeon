// One trivially copyable kernel argument. Same ABI as Launch in lib.rs.
// No device library, host-side CUDA, or framework wrapper is required.
using u8 = unsigned char;
using u16 = unsigned short;
using u32 = unsigned int;
using u64 = unsigned long long;
using f16 = _Float16;
struct Args {
    u64 p[12];
    u32 n[12];
    template<typename T=float> __attribute__((device,always_inline)) T* at(int i) const {
        return reinterpret_cast<T*>(p[i]);
    }
};
static_assert(sizeof(Args)==144);
#define DEVICE __attribute__((device,always_inline)) inline
#define KERNEL extern "C" __attribute__((global))
#define SHARED __attribute__((shared))
DEVICE unsigned tid() {return __builtin_amdgcn_workitem_id_x();}
DEVICE unsigned gx() {return __builtin_amdgcn_workgroup_id_x();}
DEVICE unsigned gy() {return __builtin_amdgcn_workgroup_id_y();}
DEVICE unsigned gz() {return __builtin_amdgcn_workgroup_id_z();}
DEVICE void sync() {__builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"workgroup");}
DEVICE float fma(float a,float b,float c){return __builtin_fmaf(a,b,c);}
DEVICE float invsqrt(float x){return __builtin_amdgcn_rsqf(x);}
DEVICE float fast_exp(float x){return __builtin_exp2f(x*1.4426950408889634f);}
DEVICE float sigmoid(float x){return 1.f/(1.f+fast_exp(-x));}
DEVICE float square_relu(float x){
    // Soft clamp at 16 before squaring. Avoid cancellation near zero.
    x=__builtin_fmaxf(x,0.f);
    float t=x<0.125f ? fma(-x*x,1.f/768.f,1.f)*x : 16.f-32.f/(1.f+fast_exp(0.125f*x));
    return t*t;
}
DEVICE float shuffle(float v, int lane){
    return __builtin_bit_cast(float,__builtin_amdgcn_ds_bpermute(lane*4,__builtin_bit_cast(u32,v)));
}
DEVICE float reduce32(float v) {
    #pragma unroll
    for(int k=16;k;k>>=1)v+=shuffle(v,(tid()&31)^k);
    return v;
}
KERNEL void smoke(Args a){
    unsigned i=256*gx()+tid();
    if(i<a.n[0]) a.at(1)[i]=fma(a.at(0)[i],2.f,1.f);
}
#include "mat.h"

#include "streams.h"
#include "recurrent.h"
#include "attention.h"
#include "index.h"
#include "packed.h"
#include "tiles.h"
#include "panels.h"
#include "expert_tiles.h"
#include "routing.h"
#include "split.h"
#include "mqa_tiles.h"
#include "draft.h"
#include "diagnostics.h"
#include "vector.h"
#include "short_gdp.h"
#include "compact.h"
