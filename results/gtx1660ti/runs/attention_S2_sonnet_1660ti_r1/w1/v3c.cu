#define LOG2E 1.4426950408889634f
#define NEG_BIG (-1e30f)

template <int DP, int BK>
__device__ __forceinline__ void attn_impl(
    float* smem,
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O,
    int H, int Nq, int Nk, int d, int nqb, float scale,
    long long sq0, long long sq1, long long sq2,
    long long sk0, long long sk1, long long sk2,
    long long sv0, long long sv1, long long sv2,
    long long so0, long long so1, long long so2)
{
    constexpr int BQ = 64, NT = 256;
    constexpr int TX = BK / 4, TY = NT / TX, RT = BQ / TY, NC = DP / (4 * TX);
    constexpr int QS = BQ + 4, KS = BK + 4, PS = BQ + 4;
    float* Qs = smem;
    float* Ks = Qs + DP * QS;
    float* Ps = Ks + DP * KS;
    float* Vs = Ks;  // aliases Ks (K tile is dead once S is computed)

    const int tid = threadIdx.x;
    const int tx = tid & (TX - 1), ty = tid / TX;
    const int kl = tid & 7, rl = tid >> 3;

    const int BH = gridDim.x / nqb;
    const int idx = blockIdx.x;
    const int bh = idx % BH;
    const int qb = nqb - 1 - idx / BH;  // heaviest query blocks first
    const int b = bh / H, h = bh - b * H;
    const int q0 = qb * BQ;

    const float* Qp = Q + (long long)b * sq0 + (long long)h * sq1;
    const float* Kp = K + (long long)b * sk0 + (long long)h * sk1;
    const float* Vp = V + (long long)b * sv0 + (long long)h * sv1;
    float* Op = O + (long long)b * so0 + (long long)h * so1;

    int kmax = q0 + BQ - 1;
    if (kmax > Nk - 1) kmax = Nk - 1;
    const int nt = (kmax + BK) / BK;  // ceil((kmax+1)/BK)
    const int dk = (d + 3) & ~3;

    // load Q tile (transposed into smem: Qs[k][r])
#pragma unroll
    for (int kb = 0; kb < DP / 8; ++kb) {
#pragma unroll
        for (int rb = 0; rb < BQ / 32; ++rb) {
            const int k = kb * 8 + kl, r = rb * 32 + rl;
            const int qi = q0 + r;
            float v = 0.f;
            if (qi < Nq && k < d) v = __ldg(Qp + (long long)qi * sq2 + k);
            Qs[k * QS + r] = v;
        }
    }

    float acc[NC][RT][4];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int i = 0; i < RT; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[c][i][j] = 0.f;
    float m[RT], l[RT];
#pragma unroll
    for (int i = 0; i < RT; ++i) { m[i] = NEG_BIG; l[i] = 0.f; }
    const float sc = scale * LOG2E;

    for (int kt = 0; kt < nt; ++kt) {
        const int k0 = kt * BK;
        __syncthreads();
        // load K tile transposed: Ks[k][r]
#pragma unroll
        for (int kb = 0; kb < DP / 8; ++kb) {
#pragma unroll
            for (int rb = 0; rb < BK / 32; ++rb) {
                const int k = kb * 8 + kl, r = rb * 32 + rl;
                const int kj = k0 + r;
                float v = 0.f;
                if (kj < Nk && k < d) v = __ldg(Kp + (long long)kj * sk2 + k);
                Ks[k * KS + r] = v;
            }
        }
        __syncthreads();

        float s[RT][4];
#pragma unroll
        for (int i = 0; i < RT; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) s[i][j] = 0.f;
        for (int k = 0; k < dk; k += 4) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                float qv[RT];
                if (RT == 4) {
                    float4 t = *reinterpret_cast<const float4*>(&Qs[(k + kk) * QS + ty * RT]);
                    qv[0] = t.x; qv[RT > 1 ? 1 : 0] = t.y; qv[RT > 2 ? 2 : 0] = t.z; qv[RT > 3 ? 3 : 0] = t.w;
                } else {
                    float2 t = *reinterpret_cast<const float2*>(&Qs[(k + kk) * QS + ty * RT]);
                    qv[0] = t.x; qv[RT > 1 ? 1 : 0] = t.y;
                }
                const float4 kv = *reinterpret_cast<const float4*>(&Ks[(k + kk) * KS + tx * 4]);
#pragma unroll
                for (int i = 0; i < RT; ++i) {
                    s[i][0] = fmaf(qv[i], kv.x, s[i][0]);
                    s[i][1] = fmaf(qv[i], kv.y, s[i][1]);
                    s[i][2] = fmaf(qv[i], kv.z, s[i][2]);
                    s[i][3] = fmaf(qv[i], kv.w, s[i][3]);
                }
            }
        }

        // mask, scale, online softmax
        const bool need_mask = (k0 + BK - 1 > q0) || (k0 + BK > Nk);
#pragma unroll
        for (int i = 0; i < RT; ++i) {
            const int qi = q0 + ty * RT + i;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kj = k0 + tx * 4 + j;
                float v = s[i][j] * sc;
                if (need_mask && !(kj <= qi && kj < Nk)) v = NEG_BIG;
                s[i][j] = v;
            }
            float mx = fmaxf(fmaxf(s[i][0], s[i][1]), fmaxf(s[i][2], s[i][3]));
#pragma unroll
            for (int off = TX / 2; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            const float mn = fmaxf(m[i], mx);
            const float alpha = exp2f(m[i] - mn);
            m[i] = mn;
            float ps = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p = exp2f(s[i][j] - mn);
                ps += p;
                Ps[(tx * 4 + j) * PS + ty * RT + i] = p;
            }
            l[i] = l[i] * alpha + ps;
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[c][i][j] *= alpha;
        }
        __syncthreads();

        // load V tile: Vs[r][k]
        for (int e = tid; e < BK * DP; e += NT) {
            const int r = e / DP, k = e & (DP - 1);
            const int kj = k0 + r;
            float v = 0.f;
            if (kj < Nk && k < d) v = __ldg(Vp + (long long)kj * sv2 + k);
            Vs[e] = v;
        }
        __syncthreads();

        for (int kk = 0; kk < BK; ++kk) {
            float pv[RT];
            if (RT == 4) {
                float4 t = *reinterpret_cast<const float4*>(&Ps[kk * PS + ty * RT]);
                pv[0] = t.x; pv[RT > 1 ? 1 : 0] = t.y; pv[RT > 2 ? 2 : 0] = t.z; pv[RT > 3 ? 3 : 0] = t.w;
            } else {
                float2 t = *reinterpret_cast<const float2*>(&Ps[kk * PS + ty * RT]);
                pv[0] = t.x; pv[RT > 1 ? 1 : 0] = t.y;
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 vv = *reinterpret_cast<const float4*>(&Vs[kk * DP + c * 4 * TX + tx * 4]);
#pragma unroll
                for (int i = 0; i < RT; ++i) {
                    acc[c][i][0] = fmaf(pv[i], vv.x, acc[c][i][0]);
                    acc[c][i][1] = fmaf(pv[i], vv.y, acc[c][i][1]);
                    acc[c][i][2] = fmaf(pv[i], vv.z, acc[c][i][2]);
                    acc[c][i][3] = fmaf(pv[i], vv.w, acc[c][i][3]);
                }
            }
        }
    }

    // finalize
#pragma unroll
    for (int i = 0; i < RT; ++i) {
        float lt = l[i];
#pragma unroll
        for (int off = TX / 2; off >= 1; off >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, off);
        const float inv = 1.0f / lt;
        const int qi = q0 + ty * RT + i;
        if (qi < Nq) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = c * 4 * TX + tx * 4 + j;
                    if (col < d) Op[(long long)qi * so2 + col] = acc[c][i][j] * inv;
                }
        }
    }
}

// ---------------- v3: DP=64, BQ=64, BK=64, 256 threads, 4x4 tiles, register prefetch, optional float4 loads ----------------
// reg[16] layout for a 64x64 tile.
// K/Q ("transposed") mapping:   scalar: it=kb*2+rb, k=kb*8+(tid&7), r=rb*32+(tid>>3)
//                               vec   : item=it*256+tid, k=((item>>8)*4+(item&3))*4, r=(item>>2)&63, 4 consecutive k
// V ("row-major") mapping:      scalar: e=it*256+tid, r=e>>6, k=e&63
//                               vec   : item=it*256+tid, r=item>>4, k=(item&15)*4
template <bool VEC>
__device__ __forceinline__ void gld_t(float* reg, const float* __restrict__ P, long long s2, int row0, int nrows, int d, int tid)
{
    if (VEC) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int item = it * 256 + tid;
            const int k = (((item >> 8) << 2) + (item & 3)) << 2;
            const int r = (item >> 2) & 63;
            const int rr = row0 + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (rr < nrows && k < d) v = __ldg(reinterpret_cast<const float4*>(P + (long long)rr * s2 + k));
            reg[it * 4 + 0] = v.x; reg[it * 4 + 1] = v.y; reg[it * 4 + 2] = v.z; reg[it * 4 + 3] = v.w;
        }
    } else {
        const int kl = tid & 7, rl = tid >> 3;
#pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int k = (it >> 1) * 8 + kl, r = (it & 1) * 32 + rl;
            const int rr = row0 + r;
            float v = 0.f;
            if (rr < nrows && k < d) v = __ldg(P + (long long)rr * s2 + k);
            reg[it] = v;
        }
    }
}

template <bool VEC>
__device__ __forceinline__ void sst_t(const float* reg, float* S, int tid)
{
    if (VEC) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int item = it * 256 + tid;
            const int k = (((item >> 8) << 2) + (item & 3)) << 2;
            const int r = (item >> 2) & 63;
            S[(k + 0) * 68 + r] = reg[it * 4 + 0];
            S[(k + 1) * 68 + r] = reg[it * 4 + 1];
            S[(k + 2) * 68 + r] = reg[it * 4 + 2];
            S[(k + 3) * 68 + r] = reg[it * 4 + 3];
        }
    } else {
        const int kl = tid & 7, rl = tid >> 3;
#pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int k = (it >> 1) * 8 + kl, r = (it & 1) * 32 + rl;
            S[k * 68 + r] = reg[it];
        }
    }
}

template <bool VEC>
__device__ __forceinline__ void gld_v(float* reg, const float* __restrict__ P, long long s2, int row0, int nrows, int d, int tid)
{
    if (VEC) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int item = it * 256 + tid;
            const int r = item >> 4, k = (item & 15) << 2;
            const int rr = row0 + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (rr < nrows && k < d) v = __ldg(reinterpret_cast<const float4*>(P + (long long)rr * s2 + k));
            reg[it * 4 + 0] = v.x; reg[it * 4 + 1] = v.y; reg[it * 4 + 2] = v.z; reg[it * 4 + 3] = v.w;
        }
    } else {
#pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int e = it * 256 + tid;
            const int r = e >> 6, k = e & 63;
            const int rr = row0 + r;
            float v = 0.f;
            if (rr < nrows && k < d) v = __ldg(P + (long long)rr * s2 + k);
            reg[it] = v;
        }
    }
}

template <bool VEC>
__device__ __forceinline__ void sst_v(const float* reg, float* Vs, int tid)
{
    if (VEC) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int item = it * 256 + tid;
            *reinterpret_cast<float4*>(&Vs[item * 4]) = make_float4(reg[it * 4 + 0], reg[it * 4 + 1], reg[it * 4 + 2], reg[it * 4 + 3]);
        }
    } else {
#pragma unroll
        for (int it = 0; it < 16; ++it) Vs[it * 256 + tid] = reg[it];
    }
}

template <bool VEC>
__device__ __forceinline__ void attn_impl64(
    float* smem,
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O,
    int H, int Nq, int Nk, int d, int nqb, float scale,
    long long sq0, long long sq1, long long sq2,
    long long sk0, long long sk1, long long sk2,
    long long sv0, long long sv1, long long sv2,
    long long so0, long long so1, long long so2)
{
    constexpr int BQ = 64, BK = 64, DP = 64, NT = 256, TX = 16, RT = 4;
    constexpr int QS = 68, KS = 68, PS = 68;
    float* Qs = smem;
    float* Ks = Qs + DP * QS;
    float* Ps = Ks + DP * KS;
    float* Vs = Ks;

    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;

    const int BH = gridDim.x / nqb;
    const int idx = blockIdx.x;
    const int bh = idx % BH;
    const int qb = nqb - 1 - idx / BH;
    const int b = bh / H, h = bh - b * H;
    const int q0 = qb * BQ;

    const float* Qp = Q + (long long)b * sq0 + (long long)h * sq1;
    const float* Kp = K + (long long)b * sk0 + (long long)h * sk1;
    const float* Vp = V + (long long)b * sv0 + (long long)h * sv1;
    float* Op = O + (long long)b * so0 + (long long)h * so1;

    int kmax = q0 + BQ - 1;
    if (kmax > Nk - 1) kmax = Nk - 1;
    const int nt = (kmax + BK) / BK;
    const int dk = (d + 15) & ~15;

    float kreg[16], vreg[16];
    gld_t<VEC>(kreg, Qp + 0, sq2, q0, Nq, d, tid);
    sst_t<VEC>(kreg, Qs, tid);
    gld_t<VEC>(kreg, Kp, sk2, 0, Nk, d, tid);
    sst_t<VEC>(kreg, Ks, tid);

    float acc[RT][4];
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    float m[RT], l[RT];
#pragma unroll
    for (int i = 0; i < RT; ++i) { m[i] = NEG_BIG; l[i] = 0.f; }
    const float sc = scale * LOG2E;

    for (int kt = 0; kt < nt; ++kt) {
        const int k0 = kt * BK;
        __syncthreads();  // Qs, Ks(K_kt) visible; previous tile's PV done

        gld_v<VEC>(vreg, Vp, sv2, k0, Nk, d, tid);

        float s[RT][4];
#pragma unroll
        for (int i = 0; i < RT; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) s[i][j] = 0.f;
        if (dk == 64) {
#pragma unroll
            for (int kk = 0; kk < 64; ++kk) {
                const float4 t = *reinterpret_cast<const float4*>(&Qs[kk * QS + ty * RT]);
                const float qv[4] = {t.x, t.y, t.z, t.w};
                const float4 kv = *reinterpret_cast<const float4*>(&Ks[kk * KS + tx * 4]);
#pragma unroll
                for (int i = 0; i < RT; ++i) {
                    s[i][0] = fmaf(qv[i], kv.x, s[i][0]);
                    s[i][1] = fmaf(qv[i], kv.y, s[i][1]);
                    s[i][2] = fmaf(qv[i], kv.z, s[i][2]);
                    s[i][3] = fmaf(qv[i], kv.w, s[i][3]);
                }
            }
        } else {
        for (int k = 0; k < dk; k += 16) {
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const float4 t = *reinterpret_cast<const float4*>(&Qs[(k + kk) * QS + ty * RT]);
                const float qv[4] = {t.x, t.y, t.z, t.w};
                const float4 kv = *reinterpret_cast<const float4*>(&Ks[(k + kk) * KS + tx * 4]);
#pragma unroll
                for (int i = 0; i < RT; ++i) {
                    s[i][0] = fmaf(qv[i], kv.x, s[i][0]);
                    s[i][1] = fmaf(qv[i], kv.y, s[i][1]);
                    s[i][2] = fmaf(qv[i], kv.z, s[i][2]);
                    s[i][3] = fmaf(qv[i], kv.w, s[i][3]);
                }
            }
        }
        }

        const bool need_mask = (k0 + BK - 1 > q0) || (k0 + BK > Nk);
#pragma unroll
        for (int i = 0; i < RT; ++i) {
            const int qi = q0 + ty * RT + i;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kj = k0 + tx * 4 + j;
                float v = s[i][j] * sc;
                if (need_mask && !(kj <= qi && kj < Nk)) v = NEG_BIG;
                s[i][j] = v;
            }
            float mx = fmaxf(fmaxf(s[i][0], s[i][1]), fmaxf(s[i][2], s[i][3]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const float mn = fmaxf(m[i], mx);
            const float alpha = exp2f(m[i] - mn);
            m[i] = mn;
            float ps = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p = exp2f(s[i][j] - mn);
                ps += p;
                Ps[(tx * 4 + j) * PS + ty * RT + i] = p;
            }
            l[i] = l[i] * alpha + ps;
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] *= alpha;
        }
        __syncthreads();  // Ps ready; Ks free

        sst_v<VEC>(vreg, Vs, tid);
        if (kt + 1 < nt) gld_t<VEC>(kreg, Kp, sk2, k0 + BK, Nk, d, tid);
        __syncthreads();  // Vs visible

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float4 t = *reinterpret_cast<const float4*>(&Ps[kk * PS + ty * RT]);
            const float pv[4] = {t.x, t.y, t.z, t.w};
            const float4 vv = *reinterpret_cast<const float4*>(&Vs[kk * DP + tx * 4]);
#pragma unroll
            for (int i = 0; i < RT; ++i) {
                acc[i][0] = fmaf(pv[i], vv.x, acc[i][0]);
                acc[i][1] = fmaf(pv[i], vv.y, acc[i][1]);
                acc[i][2] = fmaf(pv[i], vv.z, acc[i][2]);
                acc[i][3] = fmaf(pv[i], vv.w, acc[i][3]);
            }
        }
        __syncthreads();  // Vs free
        if (kt + 1 < nt) sst_t<VEC>(kreg, Ks, tid);
    }

#pragma unroll
    for (int i = 0; i < RT; ++i) {
        float lt = l[i];
        lt += __shfl_xor_sync(0xffffffffu, lt, 8);
        lt += __shfl_xor_sync(0xffffffffu, lt, 4);
        lt += __shfl_xor_sync(0xffffffffu, lt, 2);
        lt += __shfl_xor_sync(0xffffffffu, lt, 1);
        const float inv = 1.0f / lt;
        const int qi = q0 + ty * RT + i;
        if (qi < Nq) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = tx * 4 + j;
                if (col < d) Op[(long long)qi * so2 + col] = acc[i][j] * inv;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) attn64(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O,
    int H, int Nq, int Nk, int d, int nqb, float scale, int vec,
    long long sq0, long long sq1, long long sq2,
    long long sk0, long long sk1, long long sk2,
    long long sv0, long long sv1, long long sv2,
    long long so0, long long so1, long long so2)
{
    extern __shared__ __align__(16) float smem_dyn[];
    if (vec)
        attn_impl64<true>(smem_dyn, Q, K, V, O, H, Nq, Nk, d, nqb, scale, sq0, sq1, sq2, sk0, sk1, sk2, sv0, sv1, sv2, so0, so1, so2);
    else
        attn_impl64<false>(smem_dyn, Q, K, V, O, H, Nq, Nk, d, nqb, scale, sq0, sq1, sq2, sk0, sk1, sk2, sv0, sv1, sv2, so0, so1, so2);
}

extern "C" __global__ void __launch_bounds__(256) attn128(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O,
    int H, int Nq, int Nk, int d, int nqb, float scale,
    long long sq0, long long sq1, long long sq2,
    long long sk0, long long sk1, long long sk2,
    long long sv0, long long sv1, long long sv2,
    long long so0, long long so1, long long so2)
{
    extern __shared__ __align__(16) float smem_dyn[];
    attn_impl<128, 32>(smem_dyn, Q, K, V, O, H, Nq, Nk, d, nqb, scale, sq0, sq1, sq2, sk0, sk1, sk2, sv0, sv1, sv2, so0, so1, so2);
}
