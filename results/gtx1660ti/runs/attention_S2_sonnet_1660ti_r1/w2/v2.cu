// w2 v2: d=64, row-per-thread FA. 128 thr/block, BQ=128, BK=32 tiles, Q row + O row in registers,
// K/V tiles in smem read as warp-broadcast float4. Chunks of 8 keys, warp-level chunk skipping.
#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float4 ld4(const float* p, bool valid, bool vec) {
    float4 r;
    if (!valid) { r.x = 0.f; r.y = 0.f; r.z = 0.f; r.w = 0.f; return r; }
    if (vec) { r = *reinterpret_cast<const float4*>(p); }
    else { r.x = p[0]; r.y = p[1]; r.z = p[2]; r.w = p[3]; }
    return r;
}

template <bool VEC>
__device__ __forceinline__ void attn64r_body(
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
    const int qb = (int)gridDim.x - 1 - (int)blockIdx.x;   // heavy blocks first
    const int bh = blockIdx.y;
    const int b = bh / H, h = bh - b * H;
    const float* Qp = Q + b * qs0 + h * qs1;
    const float* Kp = K + b * ks0 + h * ks1;
    const float* Vp = V + b * vs0 + h * vs1;
    float* Op = O + b * os0 + h * os1;
    const int q0 = qb * 128;
    const int qrow = q0 + t;
    const float cc = scale * 1.4426950408889634f;

    float q[64];
    {
        const bool valid = qrow < Nq;
        const float* src = Qp + (long long)qrow * qs2;
#pragma unroll
        for (int d4 = 0; d4 < 16; ++d4) {
            float4 v = ld4(src + d4 * 4, valid, VEC);
            q[d4 * 4 + 0] = v.x * cc; q[d4 * 4 + 1] = v.y * cc;
            q[d4 * 4 + 2] = v.z * cc; q[d4 * 4 + 3] = v.w * cc;
        }
    }
    float o[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) o[i] = 0.f;
    float m = NEG_INF, l = 0.f;

    const int Nk1 = Nk - 1;
    const int lim = min(qrow, Nk1);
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
                float s[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) s[j] = 0.f;
#pragma unroll
                for (int d4 = 0; d4 < 16; ++d4) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float4 kv = sK4[(ch * 8 + j) * 16 + d4];
                        s[j] = fmaf(q[d4 * 4 + 0], kv.x, s[j]);
                        s[j] = fmaf(q[d4 * 4 + 1], kv.y, s[j]);
                        s[j] = fmaf(q[d4 * 4 + 2], kv.z, s[j]);
                        s[j] = fmaf(q[d4 * 4 + 3], kv.w, s[j]);
                    }
                }
                if (c0 + 7 > wlimmin) {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        if (c0 + j > lim) s[j] = NEG_INF;
                }
                float mx = fmaxf(fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])),
                                 fmaxf(fmaxf(s[4], s[5]), fmaxf(s[6], s[7])));
                const float mnew = fmaxf(m, mx);
                if (__any_sync(0xffffffffu, mnew > m)) {
                    const float alpha = exp2f(m - mnew);
                    l *= alpha;
#pragma unroll
                    for (int i = 0; i < 64; ++i) o[i] *= alpha;
                }
                m = mnew;
                float p[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    p[j] = exp2f(s[j] - mnew);
                    l += p[j];
                }
#pragma unroll
                for (int d4 = 0; d4 < 16; ++d4) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float4 vv = sV4[(ch * 8 + j) * 16 + d4];
                        o[d4 * 4 + 0] = fmaf(p[j], vv.x, o[d4 * 4 + 0]);
                        o[d4 * 4 + 1] = fmaf(p[j], vv.y, o[d4 * 4 + 1]);
                        o[d4 * 4 + 2] = fmaf(p[j], vv.z, o[d4 * 4 + 2]);
                        o[d4 * 4 + 3] = fmaf(p[j], vv.w, o[d4 * 4 + 3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (qrow < Nq) {
        const float inv = 1.0f / l;
        float* dst = Op + (long long)qrow * os2;
#pragma unroll
        for (int d4 = 0; d4 < 16; ++d4) {
            float4 r;
            r.x = o[d4 * 4 + 0] * inv; r.y = o[d4 * 4 + 1] * inv;
            r.z = o[d4 * 4 + 2] * inv; r.w = o[d4 * 4 + 3] * inv;
            if (VEC) {
                *reinterpret_cast<float4*>(dst + d4 * 4) = r;
            } else {
                dst[d4 * 4 + 0] = r.x; dst[d4 * 4 + 1] = r.y; dst[d4 * 4 + 2] = r.z; dst[d4 * 4 + 3] = r.w;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) attn64r_vec(
    const float* Q, const float* K, const float* V, float* O, int H, int Nq, int Nk, float scale,
    long long qs0, long long qs1, long long qs2, long long ks0, long long ks1, long long ks2,
    long long vs0, long long vs1, long long vs2, long long os0, long long os1, long long os2)
{
    attn64r_body<true>(Q, K, V, O, H, Nq, Nk, scale, qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2, os0, os1, os2);
}

extern "C" __global__ void __launch_bounds__(128, 2) attn64r_sca(
    const float* Q, const float* K, const float* V, float* O, int H, int Nq, int Nk, float scale,
    long long qs0, long long qs1, long long qs2, long long ks0, long long ks1, long long ks2,
    long long vs0, long long vs1, long long vs2, long long os0, long long os1, long long os2)
{
    attn64r_body<false>(Q, K, V, O, H, Nq, Nk, scale, qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2, os0, os1, os2);
}
