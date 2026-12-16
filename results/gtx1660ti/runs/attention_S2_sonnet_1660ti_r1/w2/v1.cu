// w2 v1: D=64 fast path, FA2-style, BQ=64, BK=64, 256 threads (16x16), 4x4 register microtiles.
#define NEG_INF __int_as_float(0xff800000)
#define LDQ 68
#define LDK 68

__device__ __forceinline__ float4 ld4(const float* p, bool valid, bool vec) {
    float4 r;
    if (!valid) { r.x = 0.f; r.y = 0.f; r.z = 0.f; r.w = 0.f; return r; }
    if (vec) { r = *reinterpret_cast<const float4*>(p); }
    else { r.x = p[0]; r.y = p[1]; r.z = p[2]; r.w = p[3]; }
    return r;
}

template <bool VEC>
__device__ __forceinline__ void attn64_body(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    float* __restrict__ O, int H, int Nq, int Nk, float scale,
    long long qs0, long long qs1, long long qs2,
    long long ks0, long long ks1, long long ks2,
    long long vs0, long long vs1, long long vs2,
    long long os0, long long os1, long long os2)
{
    extern __shared__ float4 smem4[];
    float* sQ = reinterpret_cast<float*>(smem4);
    float* sA = sQ + 64 * LDQ;
    float* sV = sA + 64 * LDK;

    const int t = threadIdx.x;
    const int ty = t >> 4, tx = t & 15;
    const int qb = (int)gridDim.x - 1 - (int)blockIdx.x;   // heavy blocks first
    const int bh = blockIdx.y;
    const int b = bh / H, h = bh - b * H;
    const float* Qp = Q + b * qs0 + h * qs1;
    const float* Kp = K + b * ks0 + h * ks1;
    const float* Vp = V + b * vs0 + h * vs1;
    float* Op = O + b * os0 + h * os1;
    const int q0 = qb * 64;
    const float c = scale * 1.4426950408889634f;

    // ---- load Q tile transposed (pre-scaled by scale*log2e) ----
    {
        const int r = t & 63, g = t >> 6;
        const int qrow = q0 + r;
        const bool valid = qrow < Nq;
        const float* src = Qp + (long long)qrow * qs2;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d4 = g * 4 + j;
            float4 v = ld4(src + d4 * 4, valid, VEC);
            sQ[(d4 * 4 + 0) * LDQ + r] = v.x * c;
            sQ[(d4 * 4 + 1) * LDQ + r] = v.y * c;
            sQ[(d4 * 4 + 2) * LDQ + r] = v.z * c;
            sQ[(d4 * 4 + 3) * LDQ + r] = v.w * c;
        }
    }

    float m[4], l[4], o[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        m[i] = NEG_INF; l[i] = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) o[i][j] = 0.f;
    }

    int kmax = q0 + 63;
    if (kmax > Nk - 1) kmax = Nk - 1;
    const int nkt = kmax / 64 + 1;

    float4 kr[4], vr[4];
    const int kkey_l = t & 63, kg4 = t >> 6;
    const int vrow_l = t >> 4, vd4 = t & 15;

    // prefetch tile 0
    {
        const int key = kkey_l;
        const bool kv = key < Nk;
        const float* ksrc = Kp + (long long)key * ks2;
#pragma unroll
        for (int j = 0; j < 4; ++j) kr[j] = ld4(ksrc + (kg4 * 4 + j) * 4, kv, VEC);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int vkey = vrow_l + 16 * p;
            vr[p] = ld4(Vp + (long long)vkey * vs2 + vd4 * 4, vkey < Nk, VEC);
        }
    }

    for (int kt = 0; kt < nkt; ++kt) {
        // store tile kt into smem
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d4 = kg4 * 4 + j;
            sA[(d4 * 4 + 0) * LDK + kkey_l] = kr[j].x;
            sA[(d4 * 4 + 1) * LDK + kkey_l] = kr[j].y;
            sA[(d4 * 4 + 2) * LDK + kkey_l] = kr[j].z;
            sA[(d4 * 4 + 3) * LDK + kkey_l] = kr[j].w;
        }
#pragma unroll
        for (int p = 0; p < 4; ++p)
            *reinterpret_cast<float4*>(&sV[(vrow_l + 16 * p) * 64 + vd4 * 4]) = vr[p];
        __syncthreads();

        // prefetch next tile
        if (kt + 1 < nkt) {
            const int key = (kt + 1) * 64 + kkey_l;
            const bool kv = key < Nk;
            const float* ksrc = Kp + (long long)key * ks2;
#pragma unroll
            for (int j = 0; j < 4; ++j) kr[j] = ld4(ksrc + (kg4 * 4 + j) * 4, kv, VEC);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int vkey = (kt + 1) * 64 + vrow_l + 16 * p;
                vr[p] = ld4(Vp + (long long)vkey * vs2 + vd4 * 4, vkey < Nk, VEC);
            }
        }

        // S = Q K^T
        float s[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) s[i][j] = 0.f;
#pragma unroll 16
        for (int kk = 0; kk < 64; ++kk) {
            const float4 a = *reinterpret_cast<const float4*>(&sQ[kk * LDQ + ty * 4]);
            const float4 bb = *reinterpret_cast<const float4*>(&sA[kk * LDK + tx * 4]);
            s[0][0] = fmaf(a.x, bb.x, s[0][0]); s[0][1] = fmaf(a.x, bb.y, s[0][1]);
            s[0][2] = fmaf(a.x, bb.z, s[0][2]); s[0][3] = fmaf(a.x, bb.w, s[0][3]);
            s[1][0] = fmaf(a.y, bb.x, s[1][0]); s[1][1] = fmaf(a.y, bb.y, s[1][1]);
            s[1][2] = fmaf(a.y, bb.z, s[1][2]); s[1][3] = fmaf(a.y, bb.w, s[1][3]);
            s[2][0] = fmaf(a.z, bb.x, s[2][0]); s[2][1] = fmaf(a.z, bb.y, s[2][1]);
            s[2][2] = fmaf(a.z, bb.z, s[2][2]); s[2][3] = fmaf(a.z, bb.w, s[2][3]);
            s[3][0] = fmaf(a.w, bb.x, s[3][0]); s[3][1] = fmaf(a.w, bb.y, s[3][1]);
            s[3][2] = fmaf(a.w, bb.z, s[3][2]); s[3][3] = fmaf(a.w, bb.w, s[3][3]);
        }

        // mask
        const int klast = kt * 64 + 63;
        if (klast > q0 || klast >= Nk) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int qg = q0 + ty * 4 + i;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int kg = kt * 64 + tx * 4 + j;
                    if (kg > qg || kg >= Nk) s[i][j] = NEG_INF;
                }
            }
        }

        // online softmax
        float alpha[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float mx = fmaxf(fmaxf(s[i][0], s[i][1]), fmaxf(s[i][2], s[i][3]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const float mnew = fmaxf(m[i], mx);
            alpha[i] = exp2f(m[i] - mnew);
            m[i] = mnew;
            float ls = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p = exp2f(s[i][j] - mnew);
                s[i][j] = p;
                ls += p;
            }
            l[i] = l[i] * alpha[i] + ls;
#pragma unroll
            for (int j = 0; j < 4; ++j) o[i][j] *= alpha[i];
        }

        __syncthreads();   // everyone done reading K^T
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 pv;
            pv.x = s[0][j]; pv.y = s[1][j]; pv.z = s[2][j]; pv.w = s[3][j];
            *reinterpret_cast<float4*>(&sA[(tx * 4 + j) * LDK + ty * 4]) = pv;
        }
        __syncthreads();

        // O += P V
#pragma unroll 16
        for (int kk = 0; kk < 64; ++kk) {
            const float4 a = *reinterpret_cast<const float4*>(&sA[kk * LDK + ty * 4]);
            const float4 bb = *reinterpret_cast<const float4*>(&sV[kk * 64 + tx * 4]);
            o[0][0] = fmaf(a.x, bb.x, o[0][0]); o[0][1] = fmaf(a.x, bb.y, o[0][1]);
            o[0][2] = fmaf(a.x, bb.z, o[0][2]); o[0][3] = fmaf(a.x, bb.w, o[0][3]);
            o[1][0] = fmaf(a.y, bb.x, o[1][0]); o[1][1] = fmaf(a.y, bb.y, o[1][1]);
            o[1][2] = fmaf(a.y, bb.z, o[1][2]); o[1][3] = fmaf(a.y, bb.w, o[1][3]);
            o[2][0] = fmaf(a.z, bb.x, o[2][0]); o[2][1] = fmaf(a.z, bb.y, o[2][1]);
            o[2][2] = fmaf(a.z, bb.z, o[2][2]); o[2][3] = fmaf(a.z, bb.w, o[2][3]);
            o[3][0] = fmaf(a.w, bb.x, o[3][0]); o[3][1] = fmaf(a.w, bb.y, o[3][1]);
            o[3][2] = fmaf(a.w, bb.z, o[3][2]); o[3][3] = fmaf(a.w, bb.w, o[3][3]);
        }
        __syncthreads();
    }

    // epilogue
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float lt = l[i];
        lt += __shfl_xor_sync(0xffffffffu, lt, 8);
        lt += __shfl_xor_sync(0xffffffffu, lt, 4);
        lt += __shfl_xor_sync(0xffffffffu, lt, 2);
        lt += __shfl_xor_sync(0xffffffffu, lt, 1);
        const float inv = 1.0f / lt;
        const int qg = q0 + ty * 4 + i;
        if (qg < Nq) {
            float* dst = Op + (long long)qg * os2 + tx * 4;
            if (VEC) {
                float4 r;
                r.x = o[i][0] * inv; r.y = o[i][1] * inv; r.z = o[i][2] * inv; r.w = o[i][3] * inv;
                *reinterpret_cast<float4*>(dst) = r;
            } else {
                dst[0] = o[i][0] * inv; dst[1] = o[i][1] * inv;
                dst[2] = o[i][2] * inv; dst[3] = o[i][3] * inv;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) attn64_vec(
    const float* Q, const float* K, const float* V, float* O, int H, int Nq, int Nk, float scale,
    long long qs0, long long qs1, long long qs2, long long ks0, long long ks1, long long ks2,
    long long vs0, long long vs1, long long vs2, long long os0, long long os1, long long os2)
{
    attn64_body<true>(Q, K, V, O, H, Nq, Nk, scale, qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2, os0, os1, os2);
}

extern "C" __global__ void __launch_bounds__(256, 1) attn64_sca(
    const float* Q, const float* K, const float* V, float* O, int H, int Nq, int Nk, float scale,
    long long qs0, long long qs1, long long qs2, long long ks0, long long ks1, long long ks2,
    long long vs0, long long vs1, long long vs2, long long os0, long long os1, long long os2)
{
    attn64_body<false>(Q, K, V, O, H, Nq, Nk, scale, qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2, os0, os1, os2);
}
