// w2 v4: d=64, 4 lanes per query row (d quarter each), 256 thr = 64 rows/block, BK=32, chunk of 16 keys.
#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float4 ld4(const float* p, bool valid, bool vec) {
    float4 r;
    if (!valid) { r.x = 0.f; r.y = 0.f; r.z = 0.f; r.w = 0.f; return r; }
    if (vec) { r = *reinterpret_cast<const float4*>(p); }
    else { r.x = p[0]; r.y = p[1]; r.z = p[2]; r.w = p[3]; }
    return r;
}

template <bool VEC>
__device__ __forceinline__ void attn64s_body(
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
    const int qb = (int)gridDim.x - 1 - (int)blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H, h = bh - b * H;
    const float* Qp = Q + b * qs0 + h * qs1;
    const float* Kp = K + b * ks0 + h * ks1;
    const float* Vp = V + b * vs0 + h * vs1;
    float* Op = O + b * os0 + h * os1;
    const int q0 = qb * 64;
    const int row = q0 + 8 * w + gi;
    const float cc = scale * 1.4426950408889634f;
    const int Nk1 = Nk - 1;

    float q[16];
    {
        const bool valid = row < Nq;
        const float* src = Qp + (long long)row * qs2 + jq * 16;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float4 v = ld4(src + e * 4, valid, VEC);
            q[e * 4 + 0] = v.x * cc; q[e * 4 + 1] = v.y * cc;
            q[e * 4 + 2] = v.z * cc; q[e * 4 + 3] = v.w * cc;
        }
    }
    const int lim = min(row, Nk1);
    float o[16], m = NEG_INF, l = 0.f;
#pragma unroll
    for (int c = 0; c < 16; ++c) o[c] = 0.f;

    const int wmin = q0 + 8 * w;
    const int wlimmax = min(wmin + 7, Nk1);
    const int wlimmin = min(wmin, Nk1);
    const int kmax = min(q0 + 63, Nk1);
    const int nkt = kmax / 32 + 1;

    float4 kr[2], vr[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = t + 256 * i;
        const int key = idx >> 4, d4 = idx & 15;
        const bool valid = key < Nk;
        kr[i] = ld4(Kp + (long long)key * ks2 + d4 * 4, valid, VEC);
        vr[i] = ld4(Vp + (long long)key * vs2 + d4 * 4, valid, VEC);
    }

    for (int kt = 0; kt < nkt; ++kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sK4[t + 256 * i] = kr[i];
            sV4[t + 256 * i] = vr[i];
        }
        __syncthreads();

        if (kt + 1 < nkt) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = t + 256 * i;
                const int key = (kt + 1) * 32 + (idx >> 4), d4 = idx & 15;
                const bool valid = key < Nk;
                kr[i] = ld4(Kp + (long long)key * ks2 + d4 * 4, valid, VEC);
                vr[i] = ld4(Vp + (long long)key * vs2 + d4 * 4, valid, VEC);
            }
        }

#pragma unroll 1
        for (int ch = 0; ch < 2; ++ch) {
            const int c0 = kt * 32 + ch * 16;
            if (c0 <= wlimmax) {
                float s[16];
#pragma unroll
                for (int j = 0; j < 16; ++j) s[j] = 0.f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float4 kv = sK4[(ch * 16 + j) * 16 + jq * 4 + e];
                        s[j] = fmaf(q[e * 4 + 0], kv.x, s[j]);
                        s[j] = fmaf(q[e * 4 + 1], kv.y, s[j]);
                        s[j] = fmaf(q[e * 4 + 2], kv.z, s[j]);
                        s[j] = fmaf(q[e * 4 + 3], kv.w, s[j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float x = s[j];
                    x += __shfl_xor_sync(0xffffffffu, x, 1);
                    x += __shfl_xor_sync(0xffffffffu, x, 2);
                    s[j] = x;
                }
                if (c0 + 15 > wlimmin) {
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                        if (c0 + j > lim) s[j] = NEG_INF;
                }
                float mx = s[0];
#pragma unroll
                for (int j = 1; j < 16; ++j) mx = fmaxf(mx, s[j]);
                const float mnew = fmaxf(m, mx);
                if (__any_sync(0xffffffffu, mnew > m)) {
                    const float alpha = exp2f(m - mnew);
                    l *= alpha;
#pragma unroll
                    for (int c = 0; c < 16; ++c) o[c] *= alpha;
                }
                m = mnew;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float p = exp2f(s[j] - mnew);
                    s[j] = p;
                    l += p;
                }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float4 vv = sV4[(ch * 16 + j) * 16 + jq * 4 + e];
                        o[e * 4 + 0] = fmaf(s[j], vv.x, o[e * 4 + 0]);
                        o[e * 4 + 1] = fmaf(s[j], vv.y, o[e * 4 + 1]);
                        o[e * 4 + 2] = fmaf(s[j], vv.z, o[e * 4 + 2]);
                        o[e * 4 + 3] = fmaf(s[j], vv.w, o[e * 4 + 3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < Nq) {
        const float inv = 1.0f / l;
        float* dst = Op + (long long)row * os2 + jq * 16;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float4 r;
            r.x = o[e * 4 + 0] * inv; r.y = o[e * 4 + 1] * inv;
            r.z = o[e * 4 + 2] * inv; r.w = o[e * 4 + 3] * inv;
            if (VEC) {
                *reinterpret_cast<float4*>(dst + e * 4) = r;
            } else {
                dst[e * 4 + 0] = r.x; dst[e * 4 + 1] = r.y; dst[e * 4 + 2] = r.z; dst[e * 4 + 3] = r.w;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) attn64s_vec(
    const float* Q, const float* K, const float* V, float* O, int H, int Nq, int Nk, float scale,
    long long qs0, long long qs1, long long qs2, long long ks0, long long ks1, long long ks2,
    long long vs0, long long vs1, long long vs2, long long os0, long long os1, long long os2)
{
    attn64s_body<true>(Q, K, V, O, H, Nq, Nk, scale, qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2, os0, os1, os2);
}

extern "C" __global__ void __launch_bounds__(256, 2) attn64s_sca(
    const float* Q, const float* K, const float* V, float* O, int H, int Nq, int Nk, float scale,
    long long qs0, long long qs1, long long qs2, long long ks0, long long ks1, long long ks2,
    long long vs0, long long vs1, long long vs2, long long os0, long long os1, long long os2)
{
    attn64s_body<false>(Q, K, V, O, H, Nq, Nk, scale, qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2, os0, os1, os2);
}
