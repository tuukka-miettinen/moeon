// Adapted for Moeon from Pyroclast's MIT-licensed RDNA kernels.
// Copyright (c) 2026 AlienTekOrigin and the Pyroclast contributors.
// See third_party/Pyroclast-LICENSE and docs/qwen4.md.
// The recurrence of one value head over the tokens of a pass: the body of a kernel. Included twice by qwen4.hip, for one chat and for
// several (--slots), so that the kernel for one chat stays what it is.
// GDN_HEAD: the head; GDN_FROM: the state before the first token; GDN_TO(t): where the state after token t goes.
    LDS f32 c[384];                                        // q | k | v, 128 each
    LDS f32 o[128];
    const int h = GDN_HEAD, hk = h % HK, l = tid(), wave = l >> 5, lane = l & 31;
    int chan[2]; f32 s0[2], s1[2], s2[2], w[2][4];
    const f32* conv_in = (const f32*)(GDN_FROM + a.c_off);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = l + j * 256;
        if (i >= 384) break;
        const int ch = i < 128 ? hk * D + i : i < 256 ? 2048 + hk * D + i - 128 : 4096 + h * D + i - 256;
        chan[j] = ch;
        const f32* p = conv_in + ch * 3;
        s0[j] = p[0]; s1[j] = p[1]; s2[j] = p[2];
#pragma unroll
        for (int q = 0; q < 4; ++q) w[j][q] = a.conv[ch * 4 + q];
    }
    const i64 base = ((i64)h * D + wave * 16) * D + lane * 4;
    f32x4 s[16];
    const f32* ssm_in = a.state;
#pragma unroll
    for (int r = 0; r < 16; ++r) s[r] = *(const f32x4*)(ssm_in + base + r * D);
#pragma unroll 1
    for (int t = 0; t < a.T; ++t) {
        const f32* xt = a.x + (i64)t * GDIM;
        u8* next = GDN_TO(t);
        f32* conv_out = (f32*)(next + a.c_off);
        f32* change = a.changes + (h * SPEC + (t > 0 ? t - 1 : 0)) * CHANGE;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = l + j * 256;
            if (i >= 384) break;
            const f32 x = xt[chan[j]];
            c[i] = silu(s0[j] * w[j][0] + s1[j] * w[j][1] + s2[j] * w[j][2] + x * w[j][3]);
            s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = x;
            f32* d = conv_out + chan[j] * 3;               // only one writer per shared key head
            if (i >= 256 || h < HK) { d[0] = s0[j]; d[1] = s1[j]; d[2] = x; }
        }
        barrier();
        const f32 decay = qexp(a.a_neg[h] * softplus(xt[GALPHA + h] + a.dt_bias[h])), beta = sigmoid(xt[GBETA + h]);
        f32x4 k = *(const f32x4*)(c + 128 + lane * 4), q = *(const f32x4*)(c + lane * 4);
        k *= rsqrt(lane_sum<32>(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w) + 1e-6f);
        q *= rsqrt(lane_sum<32>(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) + 1e-6f) * 0.08838834764831845f; // 1/sqrt(128)
        if (t && !wave) {
            *(f32x4*)(change+lane*4)=k;
            if (!lane) change[2*D]=decay;
        }
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r] *= decay;
            const f32 mem = lane_sum<32>(s[r].x * k.x + s[r].y * k.y + s[r].z * k.z + s[r].w * k.w);
            const f32 correction=(c[256 + wave * 16 + r] - mem) * beta;
            s[r]=update_row(s[r],k,correction);
            if (t && !lane) change[D+wave*16+r]=correction;
            const f32 y = lane_sum<32>(s[r].x * q.x + s[r].y * q.y + s[r].z * q.z + s[r].w * q.w);
            if (lane == 0) o[wave * 16 + r] = y;
            if (!t) *(f32x4*)(a.state + base + r * D) = s[r];
        }
        barrier();
        if (wave == 0) {
            f32 y[4], n = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) { y[i] = o[lane * 4 + i]; n += y[i] * y[i]; }
            n = rsqrt(lane_sum<32>(n) / (f32)D + a.eps);
#pragma unroll
            for (int i = 0; i < 4; ++i) a.out[(i64)t * HV * D + h * D + lane * 4 + i] = y[i] * n * a.norm[lane * 4 + i] * sigmoid(xt[GZ + h * D + lane * 4 + i]);
        }
        barrier();
    }
