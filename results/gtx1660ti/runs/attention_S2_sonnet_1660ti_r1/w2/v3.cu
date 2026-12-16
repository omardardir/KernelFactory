// w2 v3: d=64, quad-per-4-rows. 128 thr/block, BQ=128, BK=32 tiles. Each thread: 4 query rows x quarter of d.
// 16 FFMA per LDS.128 (K/V smem broadcast by quad lane). S partials reduced across the quad with shuffles.
#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float4 ld4(const float* p, bool valid, bool vec) {
    float4 r;
    if (!valid) { r.x = 0.f; r.y = 0.f; r.z = 0.f; r.w = 0.f; return r; }
    if (vec) { r = *reinterpret_cast<const float4*>(p); }
    else { r.x = p[0]; r.y = p[1]; r.z = p[2]; r.w = p[3]; }
    return r;
}

template <bool VEC>
__device__ __forceinline__ void attn64q_body(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    float* __restrict__ O, int H, int Nq, int Nk, float scale,
    long long qs0, long long qs1, long long qs2,
    long long ks0, long long ks1, long long ks2,
    long long vs0, long long vs1, long long vs2,
    long long os0, long long os1, long long os2)
{
    __shared__ float4 sK4[512];
    __shared__ float4 sV4[512];

    const int t = threadIdx.x;
    const int w = t >> 5;
    const int jq = t & 3;
    const int gi = (t >> 2) & 7;
    const int qb = (int)gridDim.x - 1 - (int)blockIdx.x;   // heavy blocks first
    const int bh = blockIdx.y;
    const int b = bh / H, h = bh - b * H;
    const float* Qp = Q + b * qs0 + h * qs1;
    const float* Kp = K + b * ks0 + h * ks1;
    const float* Vp = V + b * vs0 + h * vs1;
    float* Op = O + b * os0 + h * os1;
    const int q0 = qb * 128;
    const int rbase = q0 + 32 * w + gi;
    const float cc = scale * 1.4426950408889634f;
    const int Nk1 = Nk - 1;

    float q[4][16];
    int lim[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = rbase + 8 * i;
        const bool valid = row < Nq;
        const float* src = Qp + (long long)row * qs2 + jq * 16;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float4 v = ld4(src + e * 4, valid, VEC);
            q[i][e * 4 + 0] = v.x * cc; q[i][e * 4 + 1] = v.y * cc;
            q[i][e * 4 + 2] = v.z * cc; q[i][e * 4 + 3] = v.w * cc;
        }
        lim[i] = min(row, Nk1);
    }
    float o[4][16], m[4], l[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        m[i] = NEG_INF; l[i] = 0.f;
#pragma unroll
        for (int c = 0; c < 16; ++c) o[i][c] = 0.f;
    }

    const int wmin = q0 + 32 * w;
    const int wlimmax = min(wmin + 31, Nk1);
    const int wlimmin = min(wmin, Nk1);
    const int kmax = min(q0 + 127, Nk1);
    const int nkt = kmax / 32 + 1;

    float4 kr[4], vr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = t + 128 * i;
        const int key = idx >> 4, d4 = idx & 15;
        const bool valid = key < Nk;
        kr[i] = ld4(Kp + (long long)key * ks2 + d4 * 4, valid, VEC);
        vr[i] = ld4(Vp + (long long)key * vs2 + d4 * 4, valid, VEC);
    }

    for (int kt = 0; kt < nkt; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sK4[t + 128 * i] = kr[i];
            sV4[t + 128 * i] = vr[i];
        }
        __syncthreads();

        if (kt + 1 < nkt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = t + 128 * i;
                const int key = (kt + 1) * 32 + (idx >> 4), d4 = idx & 15;
                const bool valid = key < Nk;
                kr[i] = ld4(Kp + (long long)key * ks2 + d4 * 4, valid, VEC);
                vr[i] = ld4(Vp + (long long)key * vs2 + d4 * 4, valid, VEC);
            }
        }

#pragma unroll 1
        for (int ch = 0; ch < 4; ++ch) {
            const int c0 = kt * 32 + ch * 8;
            if (c0 <= wlimmax) {
                float s[4][8];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) s[i][j] = 0.f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float4 kv = sK4[(ch * 8 + j) * 16 + jq * 4 + e];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            s[i][j] = fmaf(q[i][e * 4 + 0], kv.x, s[i][j]);
                            s[i][j] = fmaf(q[i][e * 4 + 1], kv.y, s[i][j]);
                            s[i][j] = fmaf(q[i][e * 4 + 2], kv.z, s[i][j]);
                            s[i][j] = fmaf(q[i][e * 4 + 3], kv.w, s[i][j]);
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float x = s[i][j];
                        x += __shfl_xor_sync(0xffffffffu, x, 1);
                        x += __shfl_xor_sync(0xffffffffu, x, 2);
                        s[i][j] = x;
                    }
                if (c0 + 7 > wlimmin) {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            if (c0 + j > lim[i]) s[i][j] = NEG_INF;
                }
                float mnew[4];
                bool chg = false;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float mx = fmaxf(fmaxf(fmaxf(s[i][0], s[i][1]), fmaxf(s[i][2], s[i][3])),
                                           fmaxf(fmaxf(s[i][4], s[i][5]), fmaxf(s[i][6], s[i][7])));
                    mnew[i] = fmaxf(m[i], mx);
                    chg = chg || (mnew[i] > m[i]);
                }
                if (__any_sync(0xffffffffu, chg)) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float alpha = exp2f(m[i] - mnew[i]);
                        l[i] *= alpha;
#pragma unroll
                        for (int c = 0; c < 16; ++c) o[i][c] *= alpha;
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    m[i] = mnew[i];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float p = exp2f(s[i][j] - mnew[i]);
                        s[i][j] = p;
                        l[i] += p;
                    }
                }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float4 vv = sV4[(ch * 8 + j) * 16 + jq * 4 + e];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            o[i][e * 4 + 0] = fmaf(s[i][j], vv.x, o[i][e * 4 + 0]);
                            o[i][e * 4 + 1] = fmaf(s[i][j], vv.y, o[i][e * 4 + 1]);
                            o[i][e * 4 + 2] = fmaf(s[i][j], vv.z, o[i][e * 4 + 2]);
                            o[i][e * 4 + 3] = fmaf(s[i][j], vv.w, o[i][e * 4 + 3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = rbase + 8 * i;
        if (row < Nq) {
            const float inv = 1.0f / l[i];
            float* dst = Op + (long long)row * os2 + jq * 16;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float4 r;
                r.x = o[i][e * 4 + 0] * inv; r.y = o[i][e * 4 + 1] * inv;
                r.z = o[i][e * 4 + 2] * inv; r.w = o[i][e * 4 + 3] * inv;
                if (VEC) {
                    *reinterpret_cast<float4*>(dst + e * 4) = r;
                } else {
                    dst[e * 4 + 0] = r.x; dst[e * 4 + 1] = r.y; dst[e * 4 + 2] = r.z; dst[e * 4 + 3] = r.w;
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) attn64q_vec(
    const float* Q, const float* K, const float* V, float* O, int H, int Nq, int Nk, float scale,
    long long qs0, long long qs1, long long qs2, long long ks0, long long ks1, long long ks2,
    long long vs0, long long vs1, long long vs2, long long os0, long long os1, long long os2)
{
    attn64q_body<true>(Q, K, V, O, H, Nq, Nk, scale, qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2, os0, os1, os2);
}

extern "C" __global__ void __launch_bounds__(128, 2) attn64q_sca(
    const float* Q, const float* K, const float* V, float* O, int H, int Nq, int Nk, float scale,
    long long qs0, long long qs1, long long qs2, long long ks0, long long ks1, long long ks2,
    long long vs0, long long vs1, long long vs2, long long os0, long long os1, long long os2)
{
    attn64q_body<false>(Q, K, V, O, H, Nq, Nk, scale, qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2, os0, os1, os2);
}
