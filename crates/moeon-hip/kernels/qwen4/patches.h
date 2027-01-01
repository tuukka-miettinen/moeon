// Qwen4 still images. The two temporal patch matrices were summed once at
// load time. Project eight adjacent patches together and add the bilinear
// interpolation of their positions in the learned 48 x 48 grid.
#pragma once
struct PatchArgs {
    const u8* rgb;
    const f32* w;
    const f32* bias;
    const f32* pos;
    f32* x;
    u32 width, count, height;
};

KERNEL WG(128) void v_patches(PatchArgs a) {
    LDS f32 px[8][768];
    const u32 first = gidy() * 8, lane = tid(), d = gid() * 128 + lane;
    for (u32 j = lane; j < 8 * 768; j += 128) {
        const u32 cell = j / 768, t = first + cell, k = j % 768;
        const u32 x = (t % a.width) * 16 + k % 16;
        const u32 y = (t / a.width) * 16 + (k / 16) % 16;
        const u32 at = (y * a.width * 16 + x) * 3 + k / 256;
        px[cell][k] = t < a.count ? ((f32)a.rgb[at] / 255.0f - 0.5f) * 2.0f : 0.f;
    }
    barrier();
    f32 v[8] = {};
#pragma unroll 8
    for (int k = 0; k < 768; ++k) {
        const f32 weight = a.w[k * VD + d];
#pragma unroll
        for (int c = 0; c < 8; ++c) v[c] += px[c][k] * weight;
    }
#pragma unroll
    for (u32 i = 0; i < 8; ++i) {
        const u32 t = first + i;
        if (t >= a.count) break;
        const f32 x = (f32)(t % a.width) * (47.0f / (f32)(a.width - 1));
        const f32 y = (f32)(t / a.width) * (47.0f / (f32)(a.height - 1));
        const u32 x0 = (u32)x, y0 = (u32)y;
        const u32 x1 = x0 < 47 ? x0 + 1 : 47, y1 = y0 < 47 ? y0 + 1 : 47;
        const auto place = [&](u32 r,u32 c){return a.pos[(r*48+c)*VD+d];};
        const f32 dx = x - x0, dy = y - y0;
        f32 result = v[i] + a.bias[d];
        result += place(y0,x0) * ((1.f-dx)*(1.f-dy));
        result += place(y0,x1) * (dx*(1.f-dy));
        result += place(y1,x0) * ((1.f-dx)*dy);
        result += place(y1,x1) * (dx*dy);
        a.x[t * VD + d] = result;
    }
}
